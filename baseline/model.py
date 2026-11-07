# multi view resnet50 baseline
# same resnet for every view, average features, mlp head gives 4 numbers
import torch
import torch.nn as nn
import torchvision

from config import TARGET_NAMES


def build_encoder(pretrained=True):
    if pretrained:
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
    else:
        weights = None
    resnet = torchvision.models.resnet50(weights=weights)
    # no imagenet classifier, just want the 2048 features
    resnet.fc = nn.Identity()
    return resnet


class MultiViewResNet(nn.Module):
    def __init__(self, freeze_mode="layer4", hidden_dim=512, dropout=0.2, pretrained=True):
        super().__init__()
        self.encoder = build_encoder(pretrained)
        self.feat_dim = 2048
        self.num_outputs = len(TARGET_NAMES)

        self.head = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_outputs),
        )

        self.freeze_mode = None
        self.set_freeze_mode(freeze_mode)

    def set_freeze_mode(self, mode):
        assert mode in ["frozen", "layer4", "full"], "bad freeze mode " + str(mode)
        self.freeze_mode = mode

        # turn everything on first then turn stuff off
        for p in self.encoder.parameters():
            p.requires_grad = True

        if mode == "frozen":
            for p in self.encoder.parameters():
                p.requires_grad = False
        elif mode == "layer4":
            for name, p in self.encoder.named_parameters():
                if not name.startswith("layer4"):
                    p.requires_grad = False

    def train(self, mode=True):
        # batchnorm in frozen parts stays in eval so running stats dont drfit
        super().train(mode)
        if mode:
            if self.freeze_mode == "frozen":
                self.encoder.eval()
            elif self.freeze_mode == "layer4":
                for name, child in self.encoder.named_children():
                    if name != "layer4":
                        child.eval()
        return self

    def forward(self, images, mask=None):
        # images (B, V, 3, 224, 224), mask (B, V) true for real frames
        b, v, c, h, w = images.shape
        if mask is None:
            mask = torch.ones(b, v, dtype=torch.bool, device=images.device)

        # only real frames go through resnet, padding messes up batchnorm
        real = images[mask]
        real_feats = self.encoder(real)
        # print("real", real.shape, "feats", real_feats.shape)

        feats = torch.zeros(b, v, self.feat_dim, device=images.device, dtype=real_feats.dtype)
        feats[mask] = real_feats

        # averge over the real views only
        m = mask.unsqueeze(-1).to(feats.dtype)
        summed = (feats * m).sum(dim=1)
        num_real = m.sum(dim=1).clamp(min=1)
        pooled = summed / num_real

        out = self.head(pooled)
        return out
