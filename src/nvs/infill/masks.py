"""The binary inpaint mask (M4/T08, T09): ``mask > 0.5`` dilated by ``k`` px. Needs torch (imported lazily)."""

from __future__ import annotations


def inpaint_mask(mask, k: int = 2):
    """``mask`` [H, W] float in [0, 1] (the feathered hole mask of ``compose_background``) to a bool tensor."""
    import torch.nn.functional as F

    binary = (mask > 0.5).float()
    if k > 0:
        binary = F.max_pool2d(binary[None, None], 2 * k + 1, stride=1, padding=k)[0, 0]
    return binary > 0
