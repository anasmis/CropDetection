"""Decode Landsat Collection 2 QA_PIXEL into a clear-sky land validity mask."""
import numpy as np

# QA_PIXEL bit positions (CFMask), Landsat Collection 2.
_FILL          = 1 << 0
_DILATED_CLOUD = 1 << 1
_CIRRUS        = 1 << 2
_CLOUD         = 1 << 3
_CLOUD_SHADOW  = 1 << 4
_SNOW          = 1 << 5

# A pixel is rejected if any of these bits are set.
_REJECT = (_FILL | _DILATED_CLOUD | _CIRRUS | _CLOUD | _CLOUD_SHADOW | _SNOW)


def valid_mask(qa):
    """Return a boolean array: True where the pixel is clear-sky land.

    Water (bit 7) is intentionally left valid; it is handled later in the
    GMM stage via MNDWI rather than dropped here.
    """
    qa = np.asarray(qa).astype(np.uint16)
    # qa == 0 means no observation flags at all (out-of-swath / fill pad) -> invalid.
    return (qa != 0) & ((qa & _REJECT) == 0)


def fill_mask(qa):
    """Return a boolean array: True where the pixel is out-of-footprint FILL.

    This is the *geometry* nodata (the tilted WRS-2 scene edge), distinct from
    weather nodata (cloud/shadow). A chip that overlaps a scene's parallelogram
    edge shows a triangular wedge of these pixels -> an irregular, off-nadir
    crop. Callers reject such chips so every kept image is a full rectangle.
    """
    qa = np.asarray(qa).astype(np.uint16)
    return (qa == 0) | ((qa & _FILL) != 0)
