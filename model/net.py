"""Multi-frame ingredient model: ingredient queries over ResNet-50 tokens,
a presence head and a mass head per ingredient, and a fixed nutrient lookup.

    frames (B, V, 3, 224, 224), mask (B, V) True for real frames
    -> ResNet-50 through layer4 on real frames only        (N, 2048, 7, 7)
    -> 1x1 conv to d, + learned 2D position embedding       (B, V*49, d)
    -> K ingredient queries, TransformerDecoder (query self-attention and
       joint cross-attention over the tokens of all real frames)
    -> p_k = sigmoid(presence logit), r_k = typical_grams_k * softplus(mass)
    -> gated mass m_k = p_k * r_k,  nutrients = m @ per_gram (calories, fat, carb, protein)

No view-order embedding: the frames are an unordered set, so outputs do not
depend on their order or on padding (see test_net.py).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

TOKENS_PER_FRAME = 49  # 7 x 7 layer4 grid at 224 px
FREEZE_MODES = ("frozen", "layer4", "full")


class Encoder(nn.Module):
    """ResNet-50 up to layer4, returning the spatial map.

    Keeps the torchvision module (and so its child names) instead of slicing it
    into an nn.Sequential, so freeze modes can match "layer4" by name.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.resnet = torchvision.models.resnet50(weights=weights)
        self.resnet.fc = nn.Identity()  # unused, removed so its params do not count as trainable

    def forward(self, x):
        r = self.resnet
        x = r.maxpool(r.relu(r.bn1(r.conv1(x))))
        return r.layer4(r.layer3(r.layer2(r.layer1(x))))


class IngredientNet(nn.Module):
    """per_gram: (K, 4) nutrients per gram for the K vocabulary ingredients."""

    def __init__(self, per_gram, d=256, heads=8, layers=2, dropout=0.1,
                 freeze_mode="full", pretrained=True, mass_parameterization="normalized"):
        super().__init__()
        if mass_parameterization not in ("normalized", "additive"):
            raise ValueError(f"bad mass parameterization {mass_parameterization}")
        self.mass_parameterization = mass_parameterization
        self.num_ingredients = per_gram.shape[0]
        self.register_buffer("per_gram", per_gram.float().clone())
        if mass_parameterization == "normalized":
            self.register_buffer("typical_grams", torch.ones(self.num_ingredients))

        self.encoder = Encoder(pretrained)
        self.proj = nn.Conv2d(2048, d, kernel_size=1)
        self.pos = nn.Parameter(torch.randn(TOKENS_PER_FRAME, d) * 0.02)

        self.queries = nn.Parameter(torch.randn(self.num_ingredients, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, heads, dim_feedforward=4 * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d))

        # Presence: one weight vector per ingredient on its own query output.
        self.presence_w = nn.Parameter(torch.randn(self.num_ingredients, d) * 0.02)
        self.presence_b = nn.Parameter(torch.zeros(self.num_ingredients))
        # Mass: a shared MLP on [query output ; global token] plus a per-ingredient bias
        # (init_mass_prior sets it from train grams).
        self.mass_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.mass_b = nn.Parameter(torch.zeros(self.num_ingredients))
        if mass_parameterization == "normalized":
            # Exactly one typical portion initially, independent of random features.
            nn.init.zeros_(self.mass_mlp[-1].weight)
            nn.init.zeros_(self.mass_mlp[-1].bias)
            with torch.no_grad():
                self.mass_b.fill_(torch.log(torch.expm1(torch.tensor(1.0))).item())
        # Auxiliary dish-mass head on the global token.
        self.total_mass = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

        self.freeze_mode = None
        self.set_freeze_mode(freeze_mode)

    # Freezing, same semantics as baseline/model.py
    def set_freeze_mode(self, mode):
        assert mode in FREEZE_MODES, f"bad freeze mode {mode}"
        self.freeze_mode = mode
        for name, p in self.encoder.resnet.named_parameters():
            p.requires_grad = mode == "full" or (mode == "layer4" and name.startswith("layer4"))

    def train(self, mode=True):
        # BatchNorm in frozen parts stays in eval so its running stats do not drift.
        super().train(mode)
        if mode and self.freeze_mode != "full":
            for name, child in self.encoder.resnet.named_children():
                if self.freeze_mode == "frozen" or name != "layer4":
                    child.eval()
        return self

    @torch.no_grad()
    def init_presence_prior(self, prevalence):
        """Start p_k at each ingredient's train prevalence instead of 0.5. With 0.5 on every
        ingredient, the summed gated mass starts far above any real dish."""
        q = prevalence.clamp(1e-4, 1 - 1e-4).to(self.presence_b)
        self.presence_b.copy_(torch.log(q / (1 - q)))

    @torch.no_grad()
    def init_mass_prior(self, median_grams):
        """Start r_k near each ingredient's median train grams (when present)."""
        g = median_grams.clamp(min=1.0).to(self.mass_b)
        if self.mass_parameterization == "normalized":
            self.typical_grams.copy_(g)
            self.mass_b.fill_(torch.log(torch.expm1(g.new_tensor(1.0))).item())
        else:
            self.mass_b.copy_(g + torch.log(-torch.expm1(-g)))  # inverse softplus

    def tokens(self, images, mask):
        """(B, V*49, d) tokens; only real frames go through the encoder."""
        b, v = mask.shape
        feats = self.proj(self.encoder(images[mask]))              # (N, d, 7, 7)
        feats = feats.flatten(2).transpose(1, 2) + self.pos        # (N, 49, d)
        out = feats.new_zeros(b, v, TOKENS_PER_FRAME, feats.shape[-1])
        out[mask] = feats
        return out.flatten(1, 2)

    def forward(self, images, mask=None):
        b, v = images.shape[:2]
        if mask is None:
            mask = torch.ones(b, v, dtype=torch.bool, device=images.device)
        if not mask.any(dim=1).all():
            raise ValueError("every example needs at least one real frame")

        tokens = self.tokens(images, mask)
        valid = mask.repeat_interleave(TOKENS_PER_FRAME, dim=1)    # (B, V*49) True = real
        w = valid.unsqueeze(-1).to(tokens.dtype)
        g = (tokens * w).sum(1) / w.sum(1)                          # mean over real tokens

        q = self.decoder(self.queries.expand(b, -1, -1), tokens,
                         memory_key_padding_mask=~valid)            # PyTorch: True = ignore
        logits = (q * self.presence_w).sum(-1) + self.presence_b
        mass_in = torch.cat([q, g.unsqueeze(1).expand_as(q)], dim=-1)
        r = F.softplus(self.mass_mlp(mass_in).squeeze(-1) + self.mass_b)
        if self.mass_parameterization == "normalized":
            r = r * self.typical_grams
        p = torch.sigmoid(logits)
        return {
            "logits": logits,                       # (B, K)
            "p": p,                                 # (B, K)
            "r": r,                                 # (B, K) grams if present
            "total_mass": self.total_mass(g).squeeze(-1),
        }

    def decode(self, p, r, threshold=None):
        """Gated masses and nutrients. threshold=None gives soft p*r, else 1[p>=t]*r."""
        gate = p if threshold is None else (p >= threshold).to(r.dtype)
        m = gate * r
        return m, m @ self.per_gram, m.sum(-1)     # masses, (calories, fat, carb, protein), sum mass
