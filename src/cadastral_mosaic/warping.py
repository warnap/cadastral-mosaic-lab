"""Resampling images: straightening frames and bending fragments."""

import numpy as np
from numpy.typing import DTypeLike
from scipy import ndimage
from skimage.transform import ProjectiveTransform, warp

from cadastral_mosaic.geometry import Side


def coons_grid(
    corners: np.ndarray,
    edges: dict[Side, np.ndarray] | None,
    width: int,
    height: int,
) -> np.ndarray:
    """Return where each pixel of a straightened frame lies on the scan.

    A Coons patch: the four sides (sampled points from corner to corner,
    clockwise, or straight between the corners when ``edges`` is None)
    become the rectangle's edges exactly, and the inside is blended
    between them, so a bowed sheet is straightened along its frame.
    Return the scan's (row, column) of every pixel, shape (2, h, w).
    """
    corners = np.asarray(corners, dtype=float)

    def curve(side: Side, count: int, reverse: bool) -> np.ndarray:
        first, second = side.corners
        points = None if edges is None else edges.get(side)
        if points is None:
            points = np.array([corners[first], corners[second]])
        points = np.asarray(points, dtype=float)
        if reverse:
            points = points[::-1]
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        place = np.r_[0.0, np.cumsum(steps)] / max(steps.sum(), 1e-9)
        wanted = np.arange(count) / count
        return np.stack(
            [np.interp(wanted, place, points[:, axis]) for axis in (0, 1)],
            axis=1,
        )

    top = curve(Side.TOP, width, False)
    bottom = curve(Side.BOTTOM, width, True)
    left = curve(Side.LEFT, height, True)
    right = curve(Side.RIGHT, height, False)
    across = (np.arange(width) / width)[None, :, None]
    down = (np.arange(height) / height)[:, None, None]
    bilinear = (
        (1 - across) * (1 - down) * corners[0]
        + across * (1 - down) * corners[1]
        + across * down * corners[2]
        + (1 - across) * down * corners[3]
    )
    points = (
        (1 - down) * top[None]
        + down * bottom[None]
        + (1 - across) * left[:, None]
        + across * right[:, None]
        - bilinear
    ).astype(np.float32)
    return np.stack([points[..., 1], points[..., 0]])


def map_channels(
    image: np.ndarray,
    coordinates: np.ndarray,
    *,
    mode: str = "constant",
    output: DTypeLike | None = None,
) -> np.ndarray:
    """Return an image sampled bilinearly at coordinates (rows, columns).

    Each channel, if any, is sampled alike and stays last; ``mode`` and
    ``output`` go to ``ndimage.map_coordinates``, outside is 0.
    """
    planes = image[..., None] if image.ndim == 2 else image
    sampled = [
        ndimage.map_coordinates(
            planes[..., channel],
            coordinates,
            output=output,
            order=1,
            mode=mode,
            cval=0,
        )
        for channel in range(planes.shape[2])
    ]
    return sampled[0] if image.ndim == 2 else np.stack(sampled, axis=-1)


def sample_image(image: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Return an image sampled at grid points (coons_grid), 0 to 1.

    Bytes are scaled to 0-1; outside the image is 0.
    """
    scale = 1 / 255 if image.dtype == np.uint8 else 1.0
    sampled = map_channels(image, grid, output=np.float32)
    sampled *= scale
    return sampled


def bend_image(
    image: np.ndarray,
    bends: list[tuple[Side, float, float]],
    fade: float,
    factor: float = 1.0,
) -> np.ndarray:
    """Shift an image's content along its sides, fading inwards.

    ``bends``: (side, shift, tilt) in px at the mosaic's scale, the shift
    along the side growing by tilt per px; ``factor`` scales them to a
    larger copy. At the side the content moves by the whole shift,
    ``fade`` px (at the mosaic's scale) inwards not at all.
    """
    if not bends:
        return image
    height, width = image.shape[:2]
    fade_px = fade * factor
    rows = np.arange(height, dtype=np.float32)[:, None]
    columns = np.arange(width, dtype=np.float32)[None, :]
    down = np.zeros((height, width), dtype=np.float32)
    across = np.zeros((height, width), dtype=np.float32)
    for side, shift, tilt in bends:
        if not side.is_horizontal:
            depth = columns if side == Side.LEFT else (width - 1 - columns)
            weight = np.clip(1 - depth / fade_px, 0, 1)
            down += (shift * factor + tilt * rows) * weight
        else:
            depth = rows if side == Side.TOP else (height - 1 - rows)
            weight = np.clip(1 - depth / fade_px, 0, 1)
            across += (shift * factor + tilt * columns) * weight
    grid = np.stack([rows - down, columns - across])
    bent = map_channels(image, grid, mode="nearest")
    return bent.astype(image.dtype, copy=False)


def rectify(image: np.ndarray, corners: np.ndarray) -> np.ndarray | None:
    """Cut a quadrilateral out as an upright rectangle (None: degenerate).

    Its size is the mean length of the opposite sides.
    """
    corners = np.asarray(corners, dtype=float)

    def length(first: int, second: int) -> float:
        return float(np.linalg.norm(corners[second] - corners[first]))

    width = int((length(0, 1) + length(3, 2)) / 2)
    height = int((length(0, 3) + length(1, 2)) / 2)
    target = np.array([(0, 0), (width, 0), (width, height), (0, height)])
    transform = ProjectiveTransform.from_estimate(target, corners)
    if min(width, height) < 2 or not transform:
        return None
    return warp(image, transform, output_shape=(height, width))
