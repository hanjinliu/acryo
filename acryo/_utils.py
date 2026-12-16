# pyright: reportPrivateImportUsage=false
from __future__ import annotations

from typing import Sequence, TYPE_CHECKING
from functools import lru_cache, reduce

import numpy as np
from numpy.typing import NDArray
from dask import array as da
from scipy.spatial.transform import Rotation
from acryo._typed_scipy import fftn, rfftn, irfftn, sum_labels, map_coordinates

if TYPE_CHECKING:
    from acryo._types import degree


class SubvolumeOutOfBoundError(ValueError):
    """Raised when a subvolume is out of bound."""

    def __init__(
        self,
        sl: slice,
        size: int,
        msg: str | None = None,
        index: int | None = None,
    ):
        if msg is None:
            msg = (
                f"Cannot slice by {sl.start}:{sl.stop} in the axis " f"of size {size}."
            )
        super().__init__(msg)
        self._slice = sl
        self._size = size
        self._index = index

    @property
    def slice(self) -> slice:
        return self._slice

    @property
    def size(self) -> int:
        return self._size

    @property
    def index(self) -> int | None:
        """Index of the subvolume that caused the error, if available."""
        return self._index

    @property
    def msg(self) -> str:
        return self.args[0]

    def with_msg(self, msg: str) -> SubvolumeOutOfBoundError:
        return SubvolumeOutOfBoundError(self.slice, self.size, msg, index=self.index)


def make_slice_and_pad(
    z0: int, z1: int, size: int
) -> tuple[slice, tuple[int, int], bool]:
    """
    Helper function for cropping images.

    This function calculates what slicing and padding are needed when an array
    is sliced by ``z0:z1``. Array must be padded when z0 is negative or z1 is
    outside the array size.
    """
    z0_pad = z1_pad = 0
    if z0 < 0:
        z0_pad = -z0
        z0 = 0
    elif size < z0:
        raise SubvolumeOutOfBoundError(slice(z0, z1), size)

    if size < z1:
        z1_pad = z1 - size
        z1 = size
    elif z1 < 0:
        raise SubvolumeOutOfBoundError(slice(z0, z1), size)

    out_of_bound = z0_pad != 0 or z1_pad != 0
    return slice(z0, z1), (z0_pad, z1_pad), out_of_bound


def compose_matrices(
    center: Sequence[float] | np.ndarray,
    rotators: Rotation | list[Rotation],
    output_center: Sequence[float] | np.ndarray | None = None,
) -> list[NDArray[np.float32]]:
    """Compose Affine matrices from an array shape and a Rotation object."""

    dz, dy, dx = center
    if output_center is None:
        output_center = center
    # center to corner
    translation_0 = np.array(
        [
            [1.0, 0.0, 0.0, dz],
            [0.0, 1.0, 0.0, dy],
            [0.0, 0.0, 1.0, dx],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    # corner to center
    dz, dy, dx = output_center
    translation_1 = np.array(
        [
            [1.0, 0.0, 0.0, -dz],
            [0.0, 1.0, 0.0, -dy],
            [0.0, 0.0, 1.0, -dx],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    matrices: list[np.ndarray] = []
    for rot in rotators:
        e_ = np.eye(4, dtype=np.float32)
        e_[:3, :3] = rot.as_matrix()
        matrices.append(translation_0 @ e_ @ translation_1)
    return matrices


def fourier_shell_correlation(
    img0: np.ndarray,
    img1: np.ndarray,
    dfreq: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate Fourier shell correlation for resolution analysis.

    Parameters
    ----------
    img0 : np.ndarray
        First input image.
    img1 : np.ndarray
        Second input image.
    dfreq : float, default is 0.02
        Difference of sampling frequency.

    Returns
    -------
    np.ndarray and np.ndarray
        Frequency and FSC.
    """
    shape = img0.shape

    freqs = np.meshgrid(
        *[np.fft.fftshift(np.fft.fftfreq(s, d=1.0)) for s in shape], indexing="ij"
    )

    r: np.ndarray = np.sqrt(sum(f**2 for f in freqs))

    # make radially separated labels
    labels = (r / dfreq).astype(np.uint16)
    nlabels = labels.max()

    out = np.empty(nlabels, dtype=np.float32)

    def radial_sum(arr: NDArray[np.float32]) -> NDArray[np.float32]:
        arr = np.asarray(arr)
        return sum_labels(arr, labels=labels, index=np.arange(0, nlabels))

    f0 = np.fft.fftshift(fftn(img0))
    f1 = np.fft.fftshift(fftn(img1))

    cov = f0.real * f1.real + f0.imag * f1.imag
    pw0 = f0.real**2 + f0.imag**2
    pw1 = f1.real**2 + f1.imag**2
    out = radial_sum(cov) / np.sqrt(radial_sum(pw0) * radial_sum(pw1))
    freq = (np.arange(len(out)) + 0.5) * dfreq
    return freq, out


def bin_image(img: np.ndarray | da.Array, binsize: int):
    """Bin an image."""
    _slices: list[slice] = []
    _shapes: list[int] = []
    for s in img.shape:
        npix, res = divmod(s, binsize)
        _slices.append(slice(None, s - res))
        _shapes.extend([npix, binsize])
    slices = tuple(_slices)
    shapes = tuple(_shapes)
    img_reshaped = img[slices].reshape(shapes)
    axis = tuple(i * 2 + 1 for i in range(img.ndim))
    return img_reshaped.sum(axis=axis)


def prepare_affine_regions(
    centers: NDArray[np.floating],
    rotator: Rotation,
    img_shape: Sequence[int],
    output_shape: Sequence[int],
    order: int = 3,
    corner_safe: bool = False,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float32]]:
    """Calculate the image regions and the affine matrices for subvolume cropping.

    All the molecules are processed at once. The float arithmetic is the same as
    cropping the molecules one by one, so that the results are identical.

    Parameters
    ----------
    centers : (N, 3) array
        Centers of subvolumes in pixel.
    rotator : Rotation
        Rotations of the N subvolumes.
    img_shape : tuple of int
        Shape of the image to be cropped.
    output_shape : tuple of int
        Shape of the output subvolumes.
    order : int, default is 3
        Interpolation order, which determines the margin of the regions.
    corner_safe : bool, default is False
        If true, the regions are large enough to contain the corners of rotated
        subvolumes.

    Returns
    -------
    (N, 3) int array, (N, 3) int array and (N, 4, 4) float32 array
        Start and stop indices of the regions (they may be out of the image, which
        means padding is needed) and the affine matrices that map the output
        coordinates to the coordinates of the cropped (and padded) regions.
    """
    dtype = centers.dtype
    shape = np.asarray(output_shape, dtype=np.intp)
    if corner_safe:
        max_len = np.sqrt(np.sum(np.asarray(output_shape, dtype=np.float32) ** 2))
        half_len = max_len / 2
        starts = np.trunc(centers - half_len - dtype.type(order)).astype(np.intp)
        stops = np.trunc(
            starts.astype(np.float32) + max_len + np.float32(2 * order) + np.float32(1)
        ).astype(np.intp)
    else:
        half = (shape / 2).astype(dtype)
        starts = np.trunc(centers - half - dtype.type(order)).astype(np.intp)
        stops = starts + shape + (2 * order + 1)

    for starts_i, stops_i, size in zip(starts.T, stops.T, img_shape):
        if (bad := (starts_i >= size) | (stops_i <= 0)).any():
            i = int(np.argmax(bad))
            raise SubvolumeOutOfBoundError(
                slice(int(starts_i[i]), int(stops_i[i])), size, index=i
            )

    nmole = centers.shape[0]
    output_center = np.array(output_shape) / 2 - 0.5
    translation_0 = np.tile(np.eye(4, dtype=np.float32), (nmole, 1, 1))
    translation_0[:, :3, 3] = centers - starts.astype(dtype)
    rot_mat = np.tile(np.eye(4, dtype=np.float32), (nmole, 1, 1))
    rot_mat[:, :3, :3] = rotator.as_matrix()
    translation_1 = np.eye(4, dtype=np.float32)
    translation_1[:3, 3] = -output_center
    matrices = np.matmul(np.matmul(translation_0, rot_mat), translation_1)
    return starts, stops, matrices


def missing_wedge_mask(
    rotator: Rotation,
    tilt_range: tuple[degree, degree],
    shape: tuple[int, int, int],
) -> NDArray[np.float32]:
    """
    Create a binary mask that covers tomographical missing wedge.

    Note that the mask is not shifted to the center of the Fourier domain.
    ``np.fft.fftn(img) * mask`` will be the correct way to apply the mask.

    Parameters
    ----------
    rotator : Rotation
        The rotation object that describes the direction of the mask.
    tilt_range : tuple of float
        The range of tilt angles in degrees.
    shape : tuple of int
        The shape of the mask.

    Returns
    -------
    np.ndarray or float
        Missing wedge mask. If ``tilt_range`` is None, 1 will be returned.
    """
    normal0, normal1 = _get_unrotated_normals(tilt_range)
    shape_vector = np.array(shape, dtype=np.float32)
    rotator_inv = rotator.inv()
    # Normals are rotated in the frequency space and then converted to the space of FFT
    # indices (frequency = index / shape).
    normal0 = rotator_inv.apply(normal0) / shape_vector
    normal1 = rotator_inv.apply(normal1) / shape_vector
    vectors = _get_indices(shape)
    dot0 = vectors.dot(normal0)
    dot1 = vectors.dot(normal1)
    missing = dot0 * dot1 <= 0
    return missing


@lru_cache(maxsize=8)
def _get_unrotated_normals(
    tilt_range: tuple[degree, degree]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    radmin, radmax = np.deg2rad(tilt_range)
    ang0 = np.pi - radmin
    ang1 = np.pi - radmax
    return (
        np.array([np.cos(ang0), 0, np.sin(ang0)], dtype=np.float32),
        np.array([np.cos(ang1), 0, np.sin(ang1)], dtype=np.float32),
    )


@lru_cache(maxsize=32)
def _get_indices(shape: tuple[int, ...]) -> NDArray[np.float32]:
    inds = np.indices(shape, dtype=np.float32)
    for ind, s in zip(inds, shape):
        # Zero frequency is at s // 2 after fftshift, so the centered indices are
        # shifted back by ifftshift (not fftshift, which differs for odd sizes).
        ind -= s // 2
    return np.fft.ifftshift(np.stack(list(inds), axis=-1), axes=(0, 1, 2))


# lowpass filter


def lowpass_filter_ft(
    img: NDArray[np.float32], cutoff: float, order: int = 2
) -> NDArray[np.complex64]:
    """Apply a low-pass filter and return the result in Fourier space."""
    if cutoff >= 0.5 * np.sqrt(img.ndim) or cutoff <= 0:
        return fftn(img)
    weight = nd_butterworth_weight(
        img.shape,
        cutoff,
        order,
        real=False,
    )
    return weight * fftn(img)


def lowpass_filter(
    img: NDArray[np.float32], cutoff: float, order: int = 2
) -> NDArray[np.float32]:
    """Apply a low-pass filter and return the result in real space."""
    if cutoff >= 0.5 * np.sqrt(img.ndim) or cutoff <= 0:
        return img
    weight = nd_butterworth_weight(
        img.shape,
        cutoff,
        order,
        real=True,
    )
    out = irfftn(weight * rfftn(img), s=img.shape)
    return out.real


def highpass_filter_ft(
    img: NDArray[np.float32], cutoff: float, order: int = 2
) -> NDArray[np.complex64]:
    """Apply a high-pass filter and return the result in Fourier space."""
    if cutoff >= 0.5 * np.sqrt(img.ndim) or cutoff <= 0:
        return np.zeros_like(img)
    weight = 1 - nd_butterworth_weight(
        img.shape,
        cutoff,
        order,
        real=False,
    )
    return weight * fftn(img)


def highpass_filter(
    img: NDArray[np.float32], cutoff: float, order: int = 2
) -> NDArray[np.float32]:
    """Apply a high-pass filter and return the result in real space."""
    if cutoff >= 0.5 * np.sqrt(img.ndim) or cutoff <= 0:
        return np.zeros_like(img)
    weight = 1 - nd_butterworth_weight(
        img.shape,
        cutoff,
        order,
        real=True,
    )
    out = irfftn(weight * rfftn(img), s=img.shape)
    return out.real


# Modified from skimage.filters._fft_based
@lru_cache(maxsize=4)
def nd_butterworth_weight(
    shape: tuple[int, ...],
    cutoff: float,
    order: int,
    real: bool,
) -> NDArray[np.float32]:
    ranges = []
    for d in shape:
        axis = np.arange(-(d - 1) // 2, (d - 1) // 2 + 1, dtype=np.float32) / (
            d * cutoff
        )
        ranges.append(np.fft.ifftshift(axis**2))
    if real:
        limit = shape[-1] // 2 + 1
        ranges[-1] = ranges[-1][:limit]
    q2 = reduce(np.add, np.meshgrid(*ranges, indexing="ij", sparse=True))
    wfilt = 1 / (1 + q2**order)
    return wfilt


def reshape_image(
    img: NDArray[np.float32], new_shape: tuple[int, int, int]
) -> NDArray[np.float32]:
    """Reshape an image to a new shape by cropping or padding with zeros."""
    old_shape = img.shape
    old_center = np.array(old_shape) / 2 - 0.5
    new_center = np.array(new_shape) / 2 - 0.5
    center_shift = new_center - old_center
    zz, yy, xx = np.indices(new_shape, dtype=np.float32)
    zz = zz - center_shift[0]
    yy = yy - center_shift[1]
    xx = xx - center_shift[2]
    coords = np.stack([zz, yy, xx], axis=0)
    reshaped = map_coordinates(img, coords, order=1, mode="constant", cval=0.0)
    return reshaped
