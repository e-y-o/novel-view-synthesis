"""The binary inpaint mask (M4/T08, T09): ``mask > 0.5`` dilated by ``k`` px. Needs torch (imported lazily).

``MASK_DILATE_PX`` is 4 (M4/T12, real disocclusion masks): with 0 or 2 px a faint line stayed along the photo's own
border, where the stand-in mixes into the original; 4 px removed it (6 px gave no further visible gain).
"""

from __future__ import annotations

MASK_DILATE_PX = 4


def inpaint_mask(mask, k: int = MASK_DILATE_PX):
    """``mask`` [H, W] float in [0, 1] (the feathered hole mask of ``compose_background``) to a bool tensor."""
    import torch.nn.functional as F

    binary = (mask > 0.5).float()
    if k > 0:
        binary = F.max_pool2d(binary[None, None], 2 * k + 1, stride=1, padding=k)[0, 0]
    return binary > 0
