"""What the vit, hybrid and equivariant networks compute, not only that they build.

Each test fails when one detail of ``dlens/tools/_arch_families.py`` is switched off.
Offline: no LLM, no network, CPU only, small images.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dlens.schemas._model_design import ArchFamily, ArchitectureSpec  # noqa: E402
from dlens.tools._arch_families import _heads_for, _patch_for  # noqa: E402
from dlens.tools._torch_backends import build_model  # noqa: E402

HW = 64
ATTENTION = [ArchFamily.VIT, ArchFamily.HYBRID]


def _model(family: ArchFamily, widths=(16, 32)):
    torch.manual_seed(0)
    return build_model(ArchitectureSpec(
        name=f"{family.value}_test", family=family, input_shape=(HW, HW),
        channels=1, num_classes=3, depths=[1, 1], widths=list(widths),
    )).eval()


def test_equivariant_stays_invariant_after_training():
    """An untrained network has zero biases and neutral normalisation, so it can't show
    whether the bias order and the shared normalisation keep the symmetry."""
    model = _model(ArchFamily.EQUIVARIANT, widths=(8, 16)).train()
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(24, 1, HW, HW, generator=generator)
    x += torch.linspace(-2, 2, HW)  # brighter on one side, so the four orientations differ
    y = torch.arange(24) % 3
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(15):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        base = model(x)
        for turns in (1, 2, 3):
            torch.testing.assert_close(
                model(torch.rot90(x, turns, dims=(2, 3))), base, atol=1e-5, rtol=0
            )


@pytest.mark.parametrize("family", ATTENTION)
def test_position_embedding_is_used(family):
    model = _model(family)
    x = torch.randn(2, 1, HW, HW)
    with torch.no_grad():
        before = model(x)
        model.pos.zero_()
        assert not torch.allclose(model(x), before, atol=1e-4)


def test_vit_classifies_from_the_class_token():
    model = _model(ArchFamily.VIT)
    seen = {}
    model.norm.register_forward_hook(lambda _m, _i, out: seen.update(tokens=out))
    model.head.register_forward_hook(lambda _m, inp, _o: seen.update(head=inp[0]))
    with torch.no_grad():
        model(torch.randn(2, 1, HW, HW))
    assert torch.equal(seen["head"], seen["tokens"][:, 0])


@pytest.mark.parametrize("family", ATTENTION)
def test_transformer_blocks_keep_their_residual_paths(family):
    """With both branches zeroed, a residual block returns its input."""
    block = _model(family).blocks[0]
    x = torch.randn(1, 5, 32)
    with torch.no_grad():
        for layer in (block.attn.out_proj, block.mlp[-1]):
            layer.weight.zero_()
            layer.bias.zero_()
        torch.testing.assert_close(block(x), x)


@pytest.mark.parametrize("dim, heads", [(64, 8), (36, 4), (18, 2), (15, 1)])
def test_head_count_is_the_largest_that_divides_the_width(dim, heads):
    assert _heads_for(dim) == heads


@pytest.mark.parametrize("family", ATTENTION)
def test_attention_uses_that_head_count(family):
    assert _model(family, widths=(16, 36)).blocks[0].attn.num_heads == 4


@pytest.mark.parametrize("size, patch", [(150, 15), (64, 16), (84, 14), (100, 10), (97, 15)])
def test_patch_size_divides_the_image_when_it_can(size, patch):
    assert _patch_for(size) == patch
