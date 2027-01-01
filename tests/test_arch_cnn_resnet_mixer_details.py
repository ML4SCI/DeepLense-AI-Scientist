"""What the cnn, resnet and mlpmixer builders compute, not only that they build.

The comment above the cnn/resnet builders in ``dlens/tools/_torch_backends.py`` says
the published runs depend on their exact behaviour, and ``tests/test_arch_family_details.py``
pins that for vit, hybrid and equivariant. This file is the same question for cnn,
resnet and mlpmixer: each test below fails when one detail of the builder is
changed, because a checkpoint saved today still loads after most of those changes
(the weights keep their shapes) and quietly gives different predictions.

Offline: no LLM, no network, CPU only, small images.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from dlens.schemas._model_design import ArchFamily, ArchitectureSpec  # noqa: E402
from dlens.tools._arch_families import _patch_for  # noqa: E402
from dlens.tools._torch_backends import build_model  # noqa: E402

HW = 32


def _model(family: ArchFamily, depths=(1, 1), widths=(8, 16), hw=HW, classes=3):
    torch.manual_seed(0)
    return build_model(ArchitectureSpec(
        name=f"{family.value}_details", family=family, input_shape=(hw, hw),
        channels=1, num_classes=classes, depths=list(depths), widths=list(widths),
    )).eval()


def _pooling(model):
    return [m for m in model.modules() if isinstance(m, (nn.MaxPool2d, nn.AvgPool2d))]


def _resnet_stages(model):
    """The stage Sequentials that follow the 4 stem layers."""
    return [m for m in model.children()][4:-4]


# ------------------------------------------------------------------------ cnn --


def test_cnn_pools_with_max_pooling_after_every_stage():
    model = _model(ArchFamily.CNN, depths=(2, 2, 1), widths=(8, 16, 32))
    pools = _pooling(model)
    assert len(pools) == 3
    assert all(isinstance(p, nn.MaxPool2d) for p in pools)
    assert all(int(p.kernel_size) == 2 and int(p.stride) == 2 for p in pools)


def test_cnn_pools_after_the_last_stage():
    """The last stage is pooled too, so a 32x32 input reaches the head as 4x4."""
    model = _model(ArchFamily.CNN, depths=(1, 1, 1), widths=(8, 16, 32))
    seen = []
    for pool in _pooling(model):
        pool.register_forward_hook(lambda _m, _i, out: seen.append(tuple(out.shape[-2:])))
    with torch.no_grad():
        model(torch.randn(1, 1, HW, HW))
    assert seen == [(16, 16), (8, 8), (4, 4)]


def test_cnn_averages_the_final_map():
    model = _model(ArchFamily.CNN)
    head = [m for m in model.modules() if isinstance(m, (nn.AdaptiveAvgPool2d,
                                                           nn.AdaptiveMaxPool2d))]
    assert len(head) == 1
    assert isinstance(head[0], nn.AdaptiveAvgPool2d)
    assert head[0].output_size == 1


# --------------------------------------------------------------------- resnet --


def test_resnet_stem_keeps_its_convolution_and_pooling():
    model = _model(ArchFamily.RESNET, depths=(1, 1, 1, 1), widths=(8, 16, 32, 64))
    conv, bn, act, pool = list(model.children())[:4]
    assert isinstance(conv, nn.Conv2d)
    assert conv.kernel_size == (7, 7)
    assert conv.stride == (2, 2)
    assert conv.padding == (3, 3)
    assert conv.bias is None
    assert isinstance(bn, nn.BatchNorm2d) and isinstance(act, nn.ReLU)
    assert isinstance(pool, nn.MaxPool2d)
    assert pool.kernel_size == 3 and pool.stride == 2 and pool.padding == 1


def test_resnet_first_stage_keeps_the_map_and_later_stages_halve_it():
    model = _model(ArchFamily.RESNET, depths=(1, 1, 1, 1), widths=(8, 16, 32, 64))
    strides = [stage[0].conv1.stride for stage in _resnet_stages(model)]
    assert strides == [(1, 1), (2, 2), (2, 2), (2, 2)]


def test_resnet_block_applies_the_relu_before_the_second_convolution():
    """The block feeds ``relu(bn1(conv1(x)))`` to the second convolution."""
    block = _resnet_stages(_model(ArchFamily.RESNET, depths=(1, 1, 1, 1),
                                  widths=(8, 16, 32, 64)))[0][0]
    seen = {}
    block.conv2.register_forward_hook(lambda _m, inp, _o: seen.update(inp=inp[0]))
    x = torch.randn(2, 8, HW // 4, HW // 4)
    with torch.no_grad():
        block(x)
        expected = block.act(block.bn1(block.conv1(x)))
    torch.testing.assert_close(seen["inp"], expected)


def test_resnet_block_adds_the_skip_connection_and_applies_the_relu_after_it():
    """With the residual branch zeroed, the block returns relu(identity)."""
    block = _resnet_stages(_model(ArchFamily.RESNET, depths=(1, 1, 1, 1),
                                  widths=(8, 16, 32, 64)))[0][0]
    with torch.no_grad():
        block.conv2.weight.zero_()
        positive = torch.rand(2, 8, HW // 4, HW // 4) + 0.5
        negative = -positive
        torch.testing.assert_close(block(positive), positive)
        torch.testing.assert_close(block(negative), torch.zeros_like(negative))


def test_resnet_averages_the_final_map():
    model = _model(ArchFamily.RESNET, depths=(1, 1, 1, 1), widths=(8, 16, 32, 64))
    head = [m for m in model.modules() if isinstance(m, (nn.AdaptiveAvgPool2d,
                                                           nn.AdaptiveMaxPool2d))]
    assert len(head) == 1
    assert isinstance(head[0], nn.AdaptiveAvgPool2d)
    assert head[0].output_size == 1


# ------------------------------------------------------------------- mlpmixer --


def test_patch_embedding_pads_the_bottom_and_right():
    """A size that is not a whole number of patches is padded after, not before."""
    model = _model(ArchFamily.MLPMIXER, hw=HW)
    patch = model.embed.patch
    side = patch * 2 - 3                      # 3 pixels short of two whole patches
    x = torch.randn(1, 1, side, side)
    with torch.no_grad():
        got = model.embed(x)
        padded = torch.nn.functional.pad(x, (0, 3, 0, 3))
        expected = model.embed.proj(padded).flatten(2).transpose(1, 2)
    torch.testing.assert_close(got, expected)
    # The last row and column of tokens must come from the padding, which is zero.
    assert got.shape[1] == 4


def test_mixer_block_keeps_the_residual_around_token_mixing():
    block = _model(ArchFamily.MLPMIXER).blocks[0]
    x = torch.randn(2, 4, 16)
    with torch.no_grad():
        block.token[-1].weight.zero_()
        block.token[-1].bias.zero_()
        expected = x + block.chan(block.n2(x))
        torch.testing.assert_close(block(x), expected)


def test_mixer_block_keeps_the_residual_around_channel_mixing():
    block = _model(ArchFamily.MLPMIXER).blocks[0]
    x = torch.randn(2, 4, 16)
    with torch.no_grad():
        block.chan[-1].weight.zero_()
        block.chan[-1].bias.zero_()
        expected = x + block.token(block.n1(x).transpose(1, 2)).transpose(1, 2)
        torch.testing.assert_close(block(x), expected)


def test_mixer_classifies_from_the_average_token():
    model = _model(ArchFamily.MLPMIXER)
    seen = {}
    model.norm.register_forward_hook(lambda _m, _i, out: seen.update(tokens=out))
    model.head.register_forward_hook(lambda _m, inp, _o: seen.update(head=inp[0]))
    with torch.no_grad():
        model(torch.randn(2, 1, HW, HW))
    torch.testing.assert_close(seen["head"], seen["tokens"].mean(dim=1))


@pytest.mark.parametrize("family", [ArchFamily.VIT, ArchFamily.MLPMIXER])
@pytest.mark.parametrize("hw", [64, 150])
def test_patch_size_comes_from_the_image(family, hw):
    model = _model(family, hw=hw)
    assert model.embed.patch == _patch_for(hw)
