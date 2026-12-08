"""Shifted window attention must not mix pixels from opposite image edges.

Offline: CPU only, tiny tensors.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dlens.sr_advanced_models import AdvancedSR, WindowAttentionBlock  # noqa: E402


def _influence(block, size, src, dst):
    """|d out[dst] / d in[src]|, summed over channels."""
    torch.manual_seed(0)
    x = torch.randn(1, 8, size, size, requires_grad=True)
    block(x)[0, :, dst[0], dst[1]].sum().backward()
    return float(x.grad[0, :, src[0], src[1]].abs().sum())


@pytest.mark.parametrize("size", [15, 12])  # 12 is not a multiple of the window, so it is padded
def test_shifted_block_does_not_attend_across_the_wrap(size: int):
    torch.manual_seed(0)
    block = WindowAttentionBlock(8, "swinir", shifted=True).eval()
    last = size - 1
    # The roll puts the bottom-right corner in the same window as the top-left one.
    assert _influence(block, size, src=(last, last), dst=(0, 0)) == 0.0
    assert _influence(block, size, src=(last, size // 2), dst=(0, size // 2)) == 0.0
    # Neighbours in the same window still attend to each other.
    assert _influence(block, size, src=(1, 1), dst=(0, 0)) > 0.0


def test_shift_mask_only_blocks_pixels_from_different_regions():
    block = WindowAttentionBlock(8, "swinir", shifted=True)
    mask = block._shift_mask(batch=2, height=10, width=10, device=torch.device("cpu"))
    heads = block.attn.num_heads
    assert mask.shape == (2 * 4 * heads, 25, 25)
    assert not mask[0].any()  # top-left window lies away from the seam
    assert mask[-1].any()  # bottom-right window holds all four regions
    assert not mask.diagonal(dim1=1, dim2=2).any()  # every pixel attends to itself


def test_swinir_top_left_output_does_not_depend_on_bottom_right_input():
    torch.manual_seed(0)
    model = AdvancedSR("swinir", 8, 2).eval()
    lr = torch.rand(1, 1, 30, 30, requires_grad=True)
    model(lr)[0, 0, 0, 0].backward()
    assert float(lr.grad[0, 0, 29, 29]) == 0.0
    assert float(lr.grad[0, 0, 1, 1]) != 0.0


def _plain_window_attention(block, x):
    """The unshifted block as it was before the mask: windows, attention, MLP."""
    batch, channels, height, width = x.shape
    w = block.window
    tokens = x.reshape(batch, channels, height // w, w, width // w, w)
    tokens = tokens.permute(0, 2, 4, 3, 5, 1).reshape(-1, w * w, channels)
    normalized = block.norm1(tokens)
    tokens = tokens + block.attn(normalized, normalized, normalized, need_weights=False)[0]
    tokens = tokens + block.mlp(block.norm2(tokens))
    y = tokens.reshape(batch, height // w, width // w, w, w, channels)
    y = y.permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, height, width)
    if block.channel is not None:
        y = y + block.channel(x)
    if block.cross is not None:
        y = y + block.cross(y)
    return y


@pytest.mark.parametrize("kind", ["swinir", "hat"])
def test_unshifted_block_output_is_unchanged(kind: str):
    torch.manual_seed(0)
    block = WindowAttentionBlock(8, kind, shifted=False).eval()
    x = torch.randn(2, 8, 15, 15)
    with torch.no_grad():
        torch.testing.assert_close(block(x), _plain_window_attention(block, x))
