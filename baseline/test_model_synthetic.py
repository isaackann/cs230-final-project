# phase 1 sanity checks using fake tensors (no real data yet)
import torch
import torch.nn as nn

from model import MultiViewResNet


def count_trainable(m):
    total = 0
    for p in m.parameters():
        if p.requires_grad:
            total += p.numel()
    return total


def test_shapes():
    model = MultiViewResNet(freeze_mode="layer4")
    model.eval()
    for v in [1, 2, 4]:
        x = torch.randn(2, v, 3, 224, 224)
        with torch.no_grad():
            y = model(x)
        print("views", v, "out shape", tuple(y.shape))
        assert y.shape == (2, 4)


def test_freeze_modes():
    model = MultiViewResNet()
    for mode in ["frozen", "layer4", "full"]:
        model.set_freeze_mode(mode)
        n = count_trainable(model)
        print(mode, "trainable params", n)

    # frozen should be just the head
    model.set_freeze_mode("frozen")
    head_n = sum(p.numel() for p in model.head.parameters())
    assert count_trainable(model) == head_n

    # check layer4 mode actually freezes layer1 but not layer4
    model.set_freeze_mode("layer4")
    assert not model.encoder.layer1[0].conv1.weight.requires_grad
    assert model.encoder.layer4[0].conv1.weight.requires_grad


def test_backward():
    model = MultiViewResNet(freeze_mode="layer4")
    model.train()
    x = torch.randn(2, 3, 3, 224, 224)
    y = torch.randn(2, 4)
    loss = nn.L1Loss()(model(x), y)
    loss.backward()

    # grads should exist on head and layer4 but not on conv1
    head_grad = model.head[0].weight.grad
    l4_grad = model.encoder.layer4[0].conv1.weight.grad
    conv1_grad = model.encoder.conv1.weight.grad
    print("head grad norm", head_grad.norm().item())
    print("layer4 grad norm", l4_grad.norm().item())
    print("conv1 grad", conv1_grad)
    assert head_grad is not None and head_grad.norm() > 0
    assert l4_grad is not None and l4_grad.norm() > 0
    assert conv1_grad is None

    # bn in frozen part should be in eval mode
    assert not model.encoder.bn1.training
    assert model.encoder.layer4.training


def test_overfit_tiny():
    # loss should go down if we train on one tiny fixed batch
    torch.manual_seed(0)
    model = MultiViewResNet(freeze_mode="frozen")
    model.train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss_fn = nn.L1Loss()

    x = torch.randn(4, 2, 3, 224, 224)
    y = torch.randn(4, 4)

    losses = []
    for step in range(30):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 10 == 0:
            print("step", step, "loss", loss.item())

    print("first", losses[0], "last", losses[-1])
    assert losses[-1] < losses[0]


if __name__ == "__main__":
    test_shapes()
    test_freeze_modes()
    test_backward()
    test_overfit_tiny()
    print("all phase 1 tests passed")
