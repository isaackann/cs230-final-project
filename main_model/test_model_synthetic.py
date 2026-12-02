# checks for the main model with fake tensors, no data needed
#   python3 test_model_synthetic.py   -> should end with "all main model tests passed"
from dataclasses import replace

import torch

from config import Config
from losses import main_loss
from model import IngredientModel, build_model

K = 12                                    # fake ingredients
STD = torch.tensor([200.0, 18.0, 15.0, 12.0])
CFG = replace(Config(), attn_dim=64, attn_heads=4, ingr_hidden=32)   # small, so tests are fast


def make_model(token_mode="view", freeze_mode="layer4", seed=0, hybrid=False):
    g = torch.Generator().manual_seed(seed)
    return IngredientModel(
        per_gram=torch.rand(K, 4, generator=g) * 3,
        ingr_idx=torch.arange(K),
        prior=torch.rand(K, generator=g) * 0.2,
        typical_grams=torch.rand(K, generator=g) * 50 + 5,
        mass_scale=30.0,
        freeze_mode=freeze_mode, token_mode=token_mode, attn_dim=CFG.attn_dim,
        attn_heads=CFG.attn_heads, ingr_hidden=CFG.ingr_hidden, pretrained=False,
        hybrid=hybrid, target_std=STD,
    )


def fake_batch(model, b=3, v=4, seed=0):
    # dish i has 1 + i real frames, the rest is padding. labels follow the lookup exactly
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(b, v, 3, 224, 224, generator=g)
    mask = torch.zeros(b, v, dtype=torch.bool)
    for i in range(b):
        mask[i, : 1 + i % v] = True
    present = (torch.rand(b, K, generator=g) < 0.3).float()
    grams = present * (torch.rand(b, K, generator=g) * 80 + 5)
    labels = grams @ model.per_gram
    return images, mask, present, grams, labels


def test_shapes():
    for token_mode in ["view", "spatial"]:
        model = make_model(token_mode).eval()
        for v in [1, 2, 4]:
            images, mask, _, _, _ = fake_batch(model, b=2, v=v)
            with torch.no_grad():
                out = model(images, mask, return_attn=True)
            tokens = v if token_mode == "view" else v * 49
            assert out["presence_logits"].shape == (2, K)
            assert out["mass"].shape == (2, K) and (out["mass"] >= 0).all()
            assert out["totals"].shape == (2, 4)
            assert out["attn"].shape == (2, K, tokens)
        print(token_mode, "tokens: shapes ok for 1, 2, 4 views")


def test_padding_ignored():
    # whatever is in the padded frames must not change the output or get attention
    for token_mode in ["view", "spatial"]:
        model = make_model(token_mode).eval()
        images, mask, _, _, _ = fake_batch(model)
        noisy = images.clone()
        noisy[~mask] = torch.randn_like(noisy[~mask]) * 10
        with torch.no_grad():
            a = model(images, mask, return_attn=True)
            b = model(noisy, mask)
        assert torch.allclose(a["totals"], b["totals"], atol=1e-5)
        pad = ~mask if token_mode == "view" else (~mask).repeat_interleave(49, dim=1)
        assert a["attn"][pad.unsqueeze(1).expand_as(a["attn"])].abs().max() < 1e-6
        print(token_mode, "tokens: padded frames ignored")


def test_start_values_and_lookup():
    model = make_model().eval()
    images, mask, _, _, _ = fake_batch(model)
    with torch.no_grad():
        out = model(images, mask)
    p = torch.sigmoid(out["presence_logits"])
    # at the start, presence = each ingredient's prior and grams = its typical amount
    assert torch.allclose(p[0], model.presence_bias.sigmoid(), atol=1e-6)
    assert torch.allclose(out["mass"][0], model.typical_grams, atol=1e-4)
    # nutrients = sum over ingredients of p * r * per_gram
    assert torch.allclose(out["expected_mass"], p * out["mass"])
    assert torch.allclose(out["totals"], out["expected_mass"] @ model.per_gram, atol=1e-4)
    print("start values and nutrient lookup ok")


def test_loss_parts():
    model = make_model().eval()
    images, mask, present, grams, labels = fake_batch(model)
    # a perfect prediction gives ~0 for every loss part
    perfect = {"presence_logits": (present * 2 - 1) * 30, "mass": grams.clone(),
               "expected_mass": grams.clone(), "lookup": labels.clone(),
               "correction": torch.zeros_like(labels), "totals": labels.clone()}
    _, parts = main_loss(perfect, present, grams, labels, STD, CFG, model)
    assert all(v < 1e-6 for v in parts.values()), parts
    with torch.no_grad():
        loss, parts = main_loss(model(images, mask), present, grams, labels, STD, CFG, model)
    assert torch.isfinite(loss)
    print("loss parts ok. untrained:", {k: round(v, 3) for k, v in parts.items()})


def test_gradients_and_freezing():
    model = make_model(freeze_mode="layer4").train()
    images, mask, present, grams, labels = fake_batch(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    # the heads' last layers start at 0, so upstream layers only get gradients after one step
    for _ in range(2):
        opt.zero_grad()
        loss, _ = main_loss(model(images, mask), present, grams, labels, STD, CFG, model)
        loss.backward()
        opt.step()
    params = dict(model.named_parameters())
    for name in ["queries", "presence_bias", "mass_bias", "attn.in_proj_weight", "proj.0.weight",
                 "presence_head.0.weight", "mass_head.0.weight", "encoder.layer4.0.conv1.weight"]:
        assert params[name].grad is not None and params[name].grad.norm() > 0, name
    assert params["encoder.conv1.weight"].grad is None
    assert not model.encoder.bn1.training and model.encoder.layer4.training
    print("gradients reach heads, attention, queries and layer4; conv1 frozen, its batchnorm in eval")


def test_absent_term_only_moves_presence():
    # lambda_absent must change presence gradients but leave the gram (mass) head alone
    model = make_model().eval()
    images, mask, present, grams, labels = fake_batch(model)
    grads = {}
    for lam in [0.0, 1.0]:
        model.zero_grad()
        loss, parts = main_loss(model(images, mask), present, grams, labels, STD,
                                replace(CFG, lambda_absent=lam), model)
        loss.backward()
        grads[lam] = (model.mass_bias.grad.clone(), model.presence_bias.grad.clone())
    assert parts["absent"] > 0
    assert torch.allclose(grads[0.0][0], grads[1.0][0])          # mass head untouched
    assert not torch.allclose(grads[0.0][1], grads[1.0][1])      # presence pushed
    print("absent term moves presence only. untrained absent =", round(parts["absent"], 3))


def test_overfit_tiny():
    # the loss should drop a lot when training on one small fixed batch
    torch.manual_seed(0)
    model = make_model(freeze_mode="frozen").train()
    images, mask, present, grams, labels = fake_batch(model, b=4, v=2)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    losses = []
    for step in range(60):
        opt.zero_grad()
        loss, parts = main_loss(model(images, mask), present, grams, labels, STD, CFG, model)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 20 == 0:
            print("  step", step, "loss", round(loss.item(), 3), {k: round(v, 3) for k, v in parts.items()})
    print("overfit: first", round(losses[0], 3), "last", round(losses[-1], 3))
    assert losses[-1] < 0.5 * losses[0]


def test_checkpoint_roundtrip():
    # evaluate.py rebuilds the model from a checkpoint's state_dict
    cfg = replace(CFG, token_mode="spatial")
    model = make_model("spatial").eval()
    rebuilt = build_model(cfg, state_dict=model.state_dict()).eval()
    images, mask, _, _, _ = fake_batch(model)
    with torch.no_grad():
        assert torch.allclose(model(images, mask)["totals"], rebuilt(images, mask)["totals"])
    print("checkpoint round trip ok")


def test_hybrid_starts_at_lookup_and_ignores_padding():
    # correction is 0 at the start, so totals = lookup. once it is nonzero, padded frames
    # still must not change it
    model = make_model("spatial", hybrid=True).eval()
    images, mask, _, _, _ = fake_batch(model)
    with torch.no_grad():
        out = model(images, mask)
        assert out["correction"].abs().max() == 0
        assert torch.allclose(out["totals"], out["lookup"])
        torch.nn.init.normal_(model.corr_head[-1].weight)
        a = model(images, mask)["correction"]
        images2 = images.clone()
        images2[~mask] = torch.randn_like(images2[~mask])
        b = model(images2, mask)["correction"]
    assert a.abs().max() > 0 and torch.allclose(a, b, atol=1e-4)
    print("hybrid: starts at the lookup, padding ignored")


def test_hybrid_correction_and_penalty():
    # labels 150 kcal above the lookup. training only the correction head should learn the
    # offset with a small penalty, and stay near 0 with a huge one
    def train_corr(lambda_corr):
        torch.manual_seed(0)
        model = make_model(freeze_mode="frozen", hybrid=True).train()
        images, mask, present, grams, labels = fake_batch(model, b=4, v=2)
        labels = labels + torch.tensor([150.0, 0, 0, 0])
        cfg = replace(CFG, lambda_corr=lambda_corr)
        opt = torch.optim.Adam(model.corr_head.parameters(), lr=1e-2)
        for _ in range(150):
            opt.zero_grad()
            loss, _ = main_loss(model(images, mask), present, grams, labels, STD, cfg, model)
            loss.backward()
            opt.step()
        with torch.no_grad():
            return model.eval()(images, mask)["correction"][:, 0].mean().item()
    small, huge = train_corr(0.1), train_corr(10.0)
    print("hybrid: learned calorie correction", round(small, 1), "with lambda 0.1,",
          round(huge, 1), "with lambda 10")
    assert small > 60 and abs(huge) < 15


def test_hybrid_checkpoint_roundtrip():
    cfg = replace(CFG, token_mode="spatial", hybrid=True)
    model = make_model("spatial", hybrid=True).eval()
    torch.nn.init.normal_(model.corr_head[-1].weight)
    rebuilt = build_model(cfg, state_dict=model.state_dict()).eval()
    images, mask, _, _, _ = fake_batch(model)
    with torch.no_grad():
        assert torch.allclose(model(images, mask)["totals"], rebuilt(images, mask)["totals"])
        assert torch.equal(rebuilt.target_std, STD)
    print("hybrid checkpoint round trip ok")


if __name__ == "__main__":
    test_shapes()
    test_padding_ignored()
    test_start_values_and_lookup()
    test_loss_parts()
    test_gradients_and_freezing()
    test_absent_term_only_moves_presence()
    test_overfit_tiny()
    test_checkpoint_roundtrip()
    test_hybrid_starts_at_lookup_and_ignores_padding()
    test_hybrid_correction_and_penalty()
    test_hybrid_checkpoint_roundtrip()
    print("all main model tests passed")
