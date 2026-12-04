"""Checks for net.py and losses.py on fake tensors (no data, no pretrained weights).

    .venv/bin/python model/test_net.py
"""

import torch

from losses import LossWeights, asymmetric_loss, ingredient_losses
from net import TOKENS_PER_FRAME, IngredientNet

K = 12
torch.manual_seed(0)
PER_GRAM = torch.rand(K, 4) * torch.tensor([5.0, 0.5, 0.5, 0.5])


def make(freeze_mode="layer4", mass_parameterization="normalized"):
    return IngredientNet(PER_GRAM, d=64, heads=4, layers=2, freeze_mode=freeze_mode,
                         pretrained=False, mass_parameterization=mass_parameterization)


def close(a, b, tol=1e-4):
    return all(torch.allclose(a[k], b[k], atol=tol, rtol=tol) for k in ("logits", "r", "total_mass"))


def test_shapes(model, images, mask):
    out = model(images, mask)
    assert out["logits"].shape == (2, K) and out["r"].shape == (2, K)
    assert out["total_mass"].shape == (2,)
    assert (out["r"] > 0).all()
    m, nutrients, total = model.decode(out["p"], out["r"])
    assert nutrients.shape == (2, 4) and torch.allclose(nutrients, m @ PER_GRAM)
    assert torch.allclose(total, m.sum(1))


def test_permutation_invariance(model, images, mask):
    perm = torch.tensor([2, 0, 1])
    assert close(model(images, mask), model(images[:, perm], mask[:, perm]))


def test_padding_invariance(model, images, mask):
    # A 4th padded frame full of noise must change nothing.
    pad = torch.randn(2, 1, *images.shape[2:]) * 10
    images4 = torch.cat([images, pad], 1)
    mask4 = torch.cat([mask, torch.zeros(2, 1, dtype=torch.bool)], 1)
    assert close(model(images, mask), model(images4, mask4))
    # Example 1 has a padded frame already: its output equals running it alone on its real frames.
    alone = model(images[1:, :2], mask[1:, :2])
    both = model(images, mask)
    assert torch.allclose(both["logits"][1], alone["logits"][0], atol=1e-4)


def test_real_frames_matter(model, images, mask):
    # Catches an inverted attention mask: every real frame must affect its own example only.
    base = model(images, mask)
    for v in range(2):
        changed = images.clone()
        changed[1, v] = torch.randn_like(changed[1, v])
        out = model(changed, mask)
        assert not torch.allclose(out["logits"][1], base["logits"][1], atol=1e-4), f"frame {v} ignored"
        assert torch.allclose(out["logits"][0], base["logits"][0], atol=1e-5), "leak across examples"


def test_encoder_sees_only_real_frames(model, images, mask):
    # In train mode BatchNorm uses batch stats, so padded frames must never reach the encoder.
    seen = []
    hook = model.encoder.register_forward_hook(lambda m, i, o: seen.append(i[0].shape[0]))
    model(images, mask)
    hook.remove()
    assert seen == [int(mask.sum())], f"encoder saw {seen}, expected {int(mask.sum())} frames"


def test_global_token_denominator(model, images, mask):
    tokens = model.tokens(images, mask)
    valid = mask.repeat_interleave(TOKENS_PER_FRAME, 1)
    assert (tokens[~valid] == 0).all()
    manual = tokens[1, : 2 * TOKENS_PER_FRAME].mean(0)   # example 1: 2 real frames
    w = valid.unsqueeze(-1).float()
    assert torch.allclose(((tokens * w).sum(1) / w.sum(1))[1], manual, atol=1e-5)


def test_all_masked_rejected(model, images):
    mask = torch.tensor([[True, False, False], [False, False, False]])
    try:
        model(images, mask)
    except ValueError:
        return
    raise AssertionError("all-masked example was accepted")


def test_freeze_modes():
    model = make("layer4")
    enc = {n for n, p in model.encoder.resnet.named_parameters() if p.requires_grad}
    assert enc and all(n.startswith("layer4") for n in enc), "layer4 mode must train layer4 only"
    assert all(p.requires_grad for n, p in model.named_parameters() if not n.startswith("encoder"))
    model.train()
    assert model.encoder.resnet.layer4.training and not model.encoder.resnet.layer1.training
    assert not model.encoder.resnet.bn1.training
    assert model.decoder.training
    model = make("frozen").train()
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert not model.encoder.resnet.layer4.training
    model = make("full").train()
    assert all(p.requires_grad for p in model.encoder.parameters()) and model.encoder.resnet.layer1.training


def test_mass_prior():
    med = torch.linspace(2, 300, K)
    images = torch.randn(1, 1, 3, 224, 224)
    for mode in ("normalized", "additive"):
        model = make(mass_parameterization=mode).eval()
        model.init_mass_prior(med)
        with torch.no_grad():
            if mode == "additive":
                model.mass_mlp[-1].weight.zero_(); model.mass_mlp[-1].bias.zero_()
            out = model(images)
        assert torch.allclose(out["r"][0], med, rtol=1e-3)
        restored = make(mass_parameterization=mode).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            assert torch.allclose(restored(images)["r"], out["r"])

        if mode == "normalized":
            # A single shared latent shift doubles every ingredient's typical grams.
            with torch.no_grad():
                shift = torch.log(torch.expm1(torch.tensor(2.0))) - model.mass_b[0]
                model.mass_mlp[-1].bias.fill_(shift)
            out = model(images)
            assert torch.allclose(out["r"][0], 2 * med, rtol=1e-4)
            out["r"].sum().backward()
            grad_per_gram = model.mass_b.grad / med
            assert (grad_per_gram > 0).all() and torch.isfinite(grad_per_gram).all()
            assert torch.allclose(grad_per_gram, grad_per_gram[0].expand_as(grad_per_gram))


def test_presence_prior():
    model = make().eval()
    prev = torch.linspace(0.001, 0.3, K)
    model.init_presence_prior(prev)
    with torch.no_grad():
        model.presence_w.zero_()
        out = model(torch.randn(1, 1, 3, 224, 224))
    assert torch.allclose(out["p"][0], prev, rtol=1e-3)


def test_losses_and_grads():
    model = make().train()
    images = torch.randn(2, 2, 3, 224, 224)
    present = torch.zeros(2, K); present[0, [0, 3]] = 1; present[1, 5] = 1
    grams = present * torch.tensor([50.0] * K)
    nutr = grams @ PER_GRAM
    totals = torch.stack([nutr[:, 0], grams.sum(1), nutr[:, 1], nutr[:, 2], nutr[:, 3]], 1)
    out = model(images)
    loss, parts = ingredient_losses(out, model, present, grams, totals, torch.ones(5))
    assert torch.isfinite(loss) and set(parts) == {
        "presence", "mass", "nutrients", "total_mass", "sum_mass",
        "gated_mass_present", "gated_mass_absent"}
    loss.backward()
    assert model.queries.grad is not None and model.encoder.resnet.layer4[0].conv1.weight.grad is not None
    assert model.encoder.resnet.layer1[0].conv1.weight.grad is None

    # L_r ignores absent ingredients: changing r on an absent ingredient leaves it unchanged.
    out2 = {k: v.detach().clone() for k, v in out.items()}
    _, a = ingredient_losses(out2, model, present, grams, totals, torch.ones(5))
    out2["r"][0, 7] += 100.0
    _, b = ingredient_losses(out2, model, present, grams, totals, torch.ones(5))
    assert a["mass"] == b["mass"] and a["sum_mass"] != b["sum_mass"]

    # Dish with no vocabulary ingredient is rejected.
    try:
        ingredient_losses(out2, model, torch.zeros(2, K), grams, totals, torch.ones(5))
    except ValueError:
        pass
    else:
        raise AssertionError("dish without ingredients accepted")

    # BCE fallback runs, ASL is ~0 for confident correct predictions.
    ingredient_losses(out2, model, present, grams, totals, torch.ones(5), LossWeights(use_asl=False))
    big = torch.tensor([[20.0, -20.0]])
    assert asymmetric_loss(big, torch.tensor([[1.0, 0.0]])).sum() < 1e-6


def test_correction_curves():
    from evaluate import correction_curves
    torch.manual_seed(1)
    n, k = 50, 4                       # K <= MAX_CORRECTIONS, so j = K corrects everything
    per_gram = torch.rand(k, 4) + 0.5
    present = (torch.rand(n, k) < 0.5).float(); present[:, 0] = 1
    grams = present * torch.rand(n, k) * 200
    p, r = torch.rand(n, k), torch.rand(n, k) * 200
    totals = torch.zeros(n, 5); totals[:, 0] = grams @ per_gram[:, 0]
    res = {"p": p, "r": r, "present": present, "grams": grams, "totals": totals}
    rows = correction_curves(res, per_gram)
    get = lambda i, pol, j: next(x["calories_mae"] for x in rows
                                 if x["intervention"] == i and x["policy"] == pol and x["corrections"] == j)
    hard = correction_curves(res, per_gram, tau=0.5)
    hard0 = (((p >= 0.5).float() * r) @ per_gram[:, 0] - totals[:, 0]).abs().mean().item()
    assert all(abs(x["calories_mae"] - hard0) < 1e-3 for x in hard if x["corrections"] == 0)
    assert next(x["calories_mae"] for x in hard if x["intervention"] == "mass"
                and x["policy"] == "oracle" and x["corrections"] == k) < 1e-3
    soft = ((p * r) @ per_gram[:, 0] - totals[:, 0]).abs().mean().item()
    for i, pol in [("presence", "uncertainty"), ("mass", "contribution"), ("mass", "oracle"), ("presence", "random")]:
        assert abs(get(i, pol, 0) - soft) < 1e-3, (i, pol)              # j=0 is the uncorrected model
    assert get("mass", "oracle", k) < 1e-3                              # correcting all masses is exact
    presence_all = ((present * r) @ per_gram[:, 0] - totals[:, 0]).abs().mean().item()
    assert abs(get("presence", "oracle", k) - presence_all) < 1e-3     # presence fix keeps predicted r
    assert get("mass", "oracle", 1) <= get("mass", "random", 1) + 1e-6


def test_gated_mass_supervision():
    # Equal nutrient densities let wrong ingredient masses cancel in every total.
    class Lookup:
        def decode(self, p, r):
            m = p * r
            return m, m.sum(1, keepdim=True).expand(-1, 4), m.sum(1)

    model = Lookup()
    logits = torch.zeros(1, 2, requires_grad=True)
    r = torch.tensor([[20.0, 20.0]], requires_grad=True)
    out = {"logits": logits, "p": logits.sigmoid(), "r": r, "total_mass": torch.tensor([20.0])}
    y, g = torch.tensor([[1.0, 0.0]]), torch.tensor([[20.0, 0.0]])
    totals, std = torch.full((1, 5), 20.0), torch.ones(5)
    weights = LossWeights(presence=0, mass=0, nutrients=0, total_mass=0, sum_mass=0)
    loss, parts = ingredient_losses(out, model, y, g, totals, std, weights, mass_scale=20.0)
    assert parts["nutrients"] == parts["sum_mass"] == 0
    assert parts["gated_mass_present"] == parts["gated_mass_absent"] == 0.5
    assert loss.item() == 1.0   # final masses are wrong even though all totals match
    loss.backward()
    # Gradient descent increases true-ingredient quantities and suppresses leakage.
    assert logits.grad[0, 0] < 0 and logits.grad[0, 1] > 0
    assert r.grad[0, 0] < 0 and r.grad[0, 1] > 0

    # Duplicating absent classes does not multiply the absent group's penalty.
    out_more = {"logits": torch.zeros(1, 3), "p": torch.full((1, 3), 0.5),
                "r": torch.full((1, 3), 20.0), "total_mass": torch.tensor([20.0])}
    _, more = ingredient_losses(out_more, model, torch.tensor([[1., 0., 0.]]),
                                torch.tensor([[20., 0., 0.]]), totals, std,
                                weights, mass_scale=20.0)
    assert more["gated_mass_absent"] == parts["gated_mass_absent"]
    _, scaled = ingredient_losses(out, model, y, g, totals, std, weights, mass_scale=40.0)
    assert scaled["gated_mass_present"] == scaled["gated_mass_absent"] == 0.25

    _, all_present = ingredient_losses(out, model, torch.ones_like(y), torch.full_like(g, 20),
                                       totals, std, weights, mass_scale=20.0)
    assert all_present["gated_mass_absent"] == 0

    # Disabling the new terms recovers the original weighted objective exactly.
    legacy = LossWeights(gated_mass_present=0, gated_mass_absent=0)
    old_loss, old_parts = ingredient_losses(out, model, y, g, totals, std, legacy, mass_scale=20.0)
    expected = (old_parts["presence"] + old_parts["mass"] + old_parts["nutrients"]
                + 0.5 * old_parts["total_mass"] + 0.5 * old_parts["sum_mass"])
    assert abs(old_loss.item() - expected) < 1e-6


def main():
    model = make().eval()
    images = torch.randn(2, 3, 3, 224, 224)
    mask = torch.tensor([[True, True, True], [True, True, False]])
    with torch.no_grad():
        test_shapes(model, images, mask)
        test_permutation_invariance(model, images, mask)
        test_padding_invariance(model, images, mask)
        test_real_frames_matter(model, images, mask)
        test_encoder_sees_only_real_frames(model, images, mask)
        test_global_token_denominator(model, images, mask)
        test_all_masked_rejected(model, images)
    test_freeze_modes()
    test_mass_prior()
    test_presence_prior()
    test_losses_and_grads()
    test_gated_mass_supervision()
    test_correction_curves()
    print("all ingredient model tests passed")


if __name__ == "__main__":
    main()
