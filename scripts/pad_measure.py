"""M4/T01: fraction of the canvas beyond the padded layer, far-plane model (worst case for the pad).

Content at infinity shifts by f*tan(yaw) px; the layer covers the photo plus pad_frac per side. Prints a table.
"""

import math

W_EQ = 36.0  # mm, full-frame width


def beyond(focal_mm: float, yaw: float, pitch: float, pad: float) -> float:
    f = focal_mm / W_EQ  # focal in units of image width
    h = 2 / 3  # height / width
    sx = f * math.tan(math.radians(yaw))
    sy = f * math.tan(math.radians(pitch))
    ux = max(0.0, sx - pad)  # uncovered strip, width units
    uy = max(0.0, sy - pad * h)
    return min(1.0, ux + uy * h / h - ux * uy / 1.0 if False else ux + uy / h - ux * uy / h)


if __name__ == "__main__":
    print("focal  yaw pitch   15%    25%")
    for focal in (16, 24, 31, 50, 85):
        for yaw, pitch in ((10, 6), (15, 6), (20, 8)):
            a, b = beyond(focal, yaw, pitch, 0.15), beyond(focal, yaw, pitch, 0.25)
            print(f"{focal:>4}mm {yaw:>3} {pitch:>4}  {100 * a:5.1f}% {100 * b:5.1f}%")
