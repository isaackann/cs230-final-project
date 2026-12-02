# main model: multi-view ingredient attention with presence and mass heads
#
#   frames -> resnet-50 -> one token per frame (or per 7x7 grid cell)
#   K learned ingredient queries attend over the tokens of the dish
#   per ingredient k: p_k = chance it is in the dish, r_k = its grams if it is
#   expected grams m_k = p_k * r_k, dish nutrients n = sum_k m_k * per_gram[k]
#   hybrid (optional): n = lookup + a small correction predicted directly from the dish's tokens
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

FEAT_DIM = 2048  # resnet-50 layer4 channels
GRID = 49        # 7x7 layer4 grid per frame


# ---------- backbone, same resnet-50 and freezing as the baseline ----------

def build_encoder(pretrained=True):
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    resnet = torchvision.models.resnet50(weights=weights)
    resnet.fc = nn.Identity()  # no imagenet classifier
    return resnet


def resnet_features(resnet, x):
    # (N, 3, 224, 224) -> (N, 2048, 7, 7), resnet-50 up to layer4
    x = resnet.maxpool(resnet.relu(resnet.bn1(resnet.conv1(x))))
    return resnet.layer4(resnet.layer3(resnet.layer2(resnet.layer1(x))))


def set_freeze_mode(resnet, mode):
    # frozen: nothing trains. layer4: only layer4 trains. full: everything trains
    assert mode in ["frozen", "layer4", "full"], "bad freeze mode " + str(mode)
    for name, p in resnet.named_parameters():
        p.requires_grad = mode == "full" or (mode == "layer4" and name.startswith("layer4"))


# ---------- main model ----------

def small_mlp(d_in, hidden, dropout):
    head = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, 1))
    # last layer starts at 0, so the per ingredient biases set the starting predictions
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class IngredientModel(nn.Module):
    """per_gram (K, 4): calories, protein, carbs, fat per gram of each modeled ingredient
    ingr_idx (K,): which of the dataset's 555 ingredients these are
    prior (K,): share of train dishes with each ingredient, the starting presence
    typical_grams (K,): average grams when present, the starting mass
    mass_scale: average grams of a present ingredient, only used to scale the mass loss
    hybrid: add the correction head. target_std (4,): train std of the targets, the
            correction is predicted in std units and scaled back to kcal and grams
    """

    def __init__(self, per_gram, ingr_idx, prior, typical_grams, mass_scale,
                 freeze_mode="layer4", token_mode="view", attn_dim=512, attn_heads=8,
                 ingr_hidden=128, dropout=0.2, pretrained=True, hybrid=False, target_std=None):
        super().__init__()
        assert token_mode in ["view", "spatial"], "bad token mode " + str(token_mode)
        k, d = per_gram.shape[0], attn_dim
        self.num_ingr = k
        self.token_mode = token_mode

        self.encoder = build_encoder(pretrained)
        self.freeze_mode = freeze_mode
        set_freeze_mode(self.encoder, freeze_mode)

        # fixed tables: saved in the checkpoint, never trained
        self.register_buffer("per_gram", per_gram.float().clone())
        self.register_buffer("ingr_idx", ingr_idx.long().clone())
        self.register_buffer("typical_grams", typical_grams.float().clone())
        self.register_buffer("mass_scale", torch.tensor(float(mass_scale)))

        # each frame (or grid cell) becomes a d-dim token
        self.proj = nn.Sequential(nn.Linear(FEAT_DIM, d), nn.LayerNorm(d), nn.ReLU())
        if token_mode == "spatial":
            self.grid_pos = nn.Parameter(torch.randn(GRID, d) * 0.02)  # which grid cell

        # one learned query per ingredient, attends over every real token of the dish
        self.queries = nn.Parameter(torch.randn(k, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, attn_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.norm2 = nn.LayerNorm(d)

        # two heads shared by all ingredients, plus one bias per ingredient
        self.presence_head = small_mlp(d, ingr_hidden, dropout)
        self.mass_head = small_mlp(d, ingr_hidden, dropout)
        p = prior.float().clamp(1e-4, 0.5)
        self.presence_bias = nn.Parameter(torch.log(p / (1 - p)))       # p_k starts at the prior
        self.mass_bias = nn.Parameter(torch.full((k,), math.log(math.e - 1)))  # r_k starts at typical

        # hybrid: direct correction from the average token of the dish, like the baseline head.
        # last layer starts at 0, so training starts from the pure lookup
        self.hybrid = hybrid
        if hybrid:
            self.register_buffer("target_std", target_std.float().clone())
            self.corr_head = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(dropout),
                                           nn.Linear(256, 4))
            nn.init.zeros_(self.corr_head[-1].weight)
            nn.init.zeros_(self.corr_head[-1].bias)

    def train(self, mode=True):
        # batchnorm in frozen resnet parts stays in eval mode so its running stats dont drift
        super().train(mode)
        if mode and self.freeze_mode != "full":
            for name, child in self.encoder.named_children():
                if self.freeze_mode == "frozen" or name != "layer4":
                    child.eval()
        return self

    def tokens(self, images, mask):
        # images (B, V, 3, 224, 224), mask (B, V) -> tokens (B, T, d), pad (B, T) true = ignore
        b, v = mask.shape
        fmap = resnet_features(self.encoder, images[mask])   # real frames only: (M, 2048, 7, 7)
        if self.token_mode == "view":
            tok = self.proj(fmap.mean(dim=(2, 3)))           # (M, d), same pooling as the baseline
            out = tok.new_zeros(b, v, tok.shape[-1])
            out[mask] = tok
            return out, ~mask
        tok = self.proj(fmap.flatten(2).transpose(1, 2)) + self.grid_pos   # (M, 49, d)
        out = tok.new_zeros(b, v, GRID, tok.shape[-1])
        out[mask] = tok
        return out.reshape(b, v * GRID, -1), (~mask).repeat_interleave(GRID, dim=1)

    def forward(self, images, mask=None, return_attn=False):
        b, v = images.shape[:2]
        if mask is None:
            mask = torch.ones(b, v, dtype=torch.bool, device=images.device)

        # ingredient queries attend over the dish's tokens
        kv, pad = self.tokens(images, mask)
        q = self.queries.unsqueeze(0).expand(b, -1, -1)
        att, attn_weights = self.attn(q, kv, kv, key_padding_mask=pad, need_weights=return_attn)
        x = self.norm1(q + att)
        x = self.norm2(x + self.ffn(x))                                   # (B, K, d)

        # presence and grams for every ingredient, then the nutrient lookup
        presence_logits = self.presence_head(x).squeeze(-1) + self.presence_bias   # (B, K)
        mass = self.typical_grams * F.softplus(self.mass_head(x).squeeze(-1) + self.mass_bias)
        expected_mass = torch.sigmoid(presence_logits) * mass                     # (B, K) grams
        lookup = expected_mass @ self.per_gram                                     # (B, 4)

        correction = torch.zeros_like(lookup)
        if self.hybrid:
            real = (~pad).unsqueeze(-1).float()
            pooled = (kv * real).sum(dim=1) / real.sum(dim=1)                      # (B, d)
            correction = self.corr_head(pooled) * self.target_std                  # (B, 4)

        out = {
            "presence_logits": presence_logits,
            "mass": mass,
            "expected_mass": expected_mass,
            "lookup": lookup,           # nutrients from the ingredients alone
            "correction": correction,   # 0 unless hybrid
            "totals": lookup + correction,   # calories, protein, carbs, fat in kcal and grams
        }
        if return_attn:
            out["attn"] = attn_weights   # (B, K, T), averaged over heads
        return out


def build_model(cfg, stats=None, state_dict=None):
    # new model: pass stats from data.ingredient_stats. from a checkpoint: pass its state_dict
    if state_dict is not None:
        k = state_dict["ingr_idx"].shape[0]
        # placeholders of the right size, load_state_dict fills in the real tables
        stats = {"per_gram": torch.zeros(k, 4), "ingr_idx": torch.zeros(k, dtype=torch.long),
                 "prior": torch.full((k,), 0.01), "typical_grams": torch.ones(k), "mass_scale": 1.0,
                 "target_std": torch.ones(4)}
    model = IngredientModel(**stats, freeze_mode=cfg.freeze_mode, token_mode=cfg.token_mode,
                            hybrid=cfg.hybrid,
                            attn_dim=cfg.attn_dim, attn_heads=cfg.attn_heads,
                            ingr_hidden=cfg.ingr_hidden, dropout=cfg.dropout,
                            pretrained=cfg.pretrained and state_dict is None)
    if state_dict is not None:
        model.load_state_dict(state_dict)
    return model
