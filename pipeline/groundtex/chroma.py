"""Keep night asphalt from going reddish-brown without washing out lane paint.

Tail-lamp pools and a per-channel gain on dark pixels can push asphalt toward
red. These helpers bound chroma, neutralize red-cast asphalt at export, and
score the leftover brown fraction. Lane markings are left alone.
"""

import cv2 as cv
import numpy as np

CHROMA_LIMIT = 0.055
RED_DELTA = 10
RED_MIN = 18
RED_KEEP = 4
PAINT_GRAY = 118
ASPHALT_MIN = 12
DARK_LUMA = 18
DARK_GAIN_MIX = 0.45


def _channels(bgr):
    im = np.asarray(bgr)
    if im.ndim != 3 or im.shape[2] < 3:
        raise ValueError("chroma helpers expect a BGR image")
    b = im[:, :, 0].astype(np.int16)
    g = im[:, :, 1].astype(np.int16)
    r = im[:, :, 2].astype(np.int16)
    gray = cv.cvtColor(im[:, :, :3].astype(np.uint8), cv.COLOR_BGR2GRAY)
    return b, g, r, gray


def paint_mask(bgr):
    gray = cv.cvtColor(np.asarray(bgr)[:, :, :3].astype(np.uint8), cv.COLOR_BGR2GRAY)
    return gray > PAINT_GRAY


def red_cast_mask(bgr, valid=None):
    """Asphalt pixels whose red channel sits well above green and blue."""
    b, g, r, gray = _channels(bgr)
    mask = (r >= RED_MIN) & (r > g + RED_DELTA) & (r > b + RED_DELTA) & (gray <= PAINT_GRAY)
    if valid is not None:
        mask &= np.asarray(valid).astype(bool)
    return mask


def red_cast_samples(bgr):
    """Red-cast flags for an (n, 3) BGR sample list."""
    pix = np.asarray(bgr, np.int16).reshape(-1, 3)
    b, g, r = pix[:, 0], pix[:, 1], pix[:, 2]
    gray = (0.114 * b + 0.587 * g + 0.299 * r).astype(np.int16)
    return (r >= RED_MIN) & (r > g + RED_DELTA) & (r > b + RED_DELTA) & (gray <= PAINT_GRAY)


def bound_chroma(gain, limit=CHROMA_LIMIT):
    """Keep a BGR gain near neutral chroma while preserving its luminance."""
    g = np.asarray(gain, np.float32).reshape(-1, 3)
    luma = g.mean(1, keepdims=True)
    chroma = g - luma
    scale = np.maximum(np.max(np.abs(chroma), axis=1, keepdims=True) / max(limit, 1e-6), 1.0)
    out = luma + chroma / scale
    return np.clip(out, 0.86, 1.14).reshape(np.asarray(gain).shape).astype(np.float32)


def mix_dark_gain(gain, luma, dark=DARK_LUMA, mix=DARK_GAIN_MIX):
    """Pull gains on very dark pixels toward 1 so amplified noise stays grey."""
    g = np.asarray(gain, np.float32)
    y = np.asarray(luma, np.float32)
    w = np.clip((dark - y) / max(dark, 1e-3), 0, 1) * mix
    if g.ndim == 1:
        return (1.0 - w) * g + w
    return (1.0 - w[..., None]) * g + w[..., None]


def neutralize_asphalt(bgr, valid=None):
    """Pull red-cast asphalt toward the local green/blue level. Paint is unchanged."""
    out = np.array(bgr, copy=True)
    mask = red_cast_mask(out, valid)
    if not mask.any():
        return out
    b, g, r, _gray = _channels(out)
    target = np.maximum(g, b)
    pulled = np.minimum(r, target + RED_KEEP)
    # Banding scores the mean of the log channels. Scale green and blue so that
    # mean stays put when red is pulled down. A luma lift left a band step.
    scale = np.sqrt(np.maximum(r, 1).astype(np.float32) / np.maximum(pulled, 1).astype(np.float32))
    out[:, :, 2] = np.where(mask, pulled, r).astype(out.dtype)
    out[:, :, 1] = np.where(mask, np.clip(np.rint(g * scale), 0, 255), g).astype(out.dtype)
    out[:, :, 0] = np.where(mask, np.clip(np.rint(b * scale), 0, 255), b).astype(out.dtype)
    return out


def brown_fraction(bgr, alpha=None):
    """Share of covered asphalt pixels that still read as reddish-brown."""
    _b, _g, _r, gray = _channels(bgr)
    covered = np.ones(gray.shape, bool) if alpha is None else np.asarray(alpha) > 0.98
    asphalt = covered & (gray >= ASPHALT_MIN) & (gray <= PAINT_GRAY)
    n = int(asphalt.sum())
    if n == 0:
        return 0.0
    return float(red_cast_mask(bgr, asphalt).sum() / n)
