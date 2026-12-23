from __future__ import annotations
from functools import lru_cache
import numpy as np
from numpy.typing import NDArray
from scipy import fft as sp_fft
from scipy.fft import next_fast_len

from acryo._types import pixel
from acryo.backend import Backend, AnyArray
from ._upsample import upsample
from ._workspace import temp_array, temp_array_or_empty

# Normalized cross correlation
UPSAMPLE = 20

# NOTE: The landscape functions work on the last three axes, so that images can be stacked
# along the first axis.
AXES = (-3, -2, -1)

# Maximum size of the array for the FFT-based convolution when images are stacked. If
# images are small, the threads frequently wait for each other to call short functions.
# If they are large, stacking them has no benefit and the arrays are out of the CPU cache.
MAX_BATCH_NBYTES = 2**22


def get_batch_size(shape: tuple[int, ...], max_shifts: tuple[float, ...]) -> int:
    """Number of images that should be stacked in the landscape calculation."""
    pad_width = _get_padding_width(tuple(max_shifts))
    size = 1
    for n, (w0, w1) in zip(shape, pad_width):
        size *= next_fast_len(n + w0 + w1, False)
    return max(MAX_BATCH_NBYTES // (size * np.dtype(np.complex64).itemsize), 1)


def ncc_landscape(
    img0: AnyArray[np.float32],
    img1: AnyArray[np.float32],
    max_shifts: tuple[float, ...],
    backend: Backend,
    constant_values: float | AnyArray[np.float32] = 0,
    zero_mean: bool = False,
) -> AnyArray[np.float32]:
    """Calculate the NCC landscape.

    If ``zero_mean`` is true, the mean values will be subtracted from the images before
    padding ``img0`` with ``constant_values``.
    """
    pad_width = _get_padding_width(tuple(max_shifts))
    inner = tuple(slice(w0, w0 + n) for n, (w0, _) in zip(img0.shape[-3:], pad_width))
    padded = tuple(w0 + n + w1 for n, (w0, w1) in zip(img0.shape[-3:], pad_width))
    stack = temp_array_or_empty(
        backend, "stack", (2, *img0.shape[:-3], *padded), img0.dtype
    )
    stack[0] = constant_values
    if zero_mean:
        backend.subtract(img0, _mean(img0), out=stack[0][(..., *inner)])
        img1 = backend.subtract(
            img1,
            _mean(img1),
            out=temp_array(backend, "img1", img1.shape, img1.dtype),
        )
    else:
        stack[0][(..., *inner)] = img0
    backend.multiply(stack[0], stack[0], out=stack[1])
    return _ncc_landscape_stacked(stack, img1, backend, template_is_centered=zero_mean)


def ncc_landscape_no_pad(
    img0: AnyArray[np.float32],
    img1: AnyArray[np.float32],
    backend: Backend,
) -> AnyArray[np.float32]:
    return _ncc_landscape_stacked(
        backend.stack([img0, img0**2], axis=0), img1, backend=backend
    )


def _ncc_landscape_stacked(
    stack: AnyArray[np.float32],
    img1: AnyArray[np.float32],
    backend: Backend,
    template_is_centered: bool = False,
) -> AnyArray[np.float32]:
    """Calculate NCC from the stack of images and their squares."""
    win_sum1, win_sum2 = _window_sum_3d(stack, img1.shape[-3:], backend=backend)

    if template_is_centered:
        template_mean = 0.0
        img1_centered = img1
    else:
        template_mean = _mean(img1)
        img1_centered = img1 - template_mean
    img1_sq = backend.multiply(
        img1_centered,
        img1_centered,
        out=temp_array(backend, "img1_sq", img1.shape, img1.dtype),
    )
    template_ssd = img1_sq.sum(axis=AXES, keepdims=True)  # type: ignore
    template_volume = np.prod(img1.shape[-3:], dtype=np.float32)  # type: ignore

    corr = fftconvolve_valid(
        stack[0],
        img1[..., ::-1, ::-1, ::-1],
        backend,
        ssq1=win_sum2.max(axis=AXES, keepdims=True),  # type: ignore
        ssq2=template_ssd + template_volume * template_mean**2,
    )[..., 1:-1, 1:-1, 1:-1]

    var = (win_sum2 - win_sum1**2 / template_volume) * template_ssd

    # zero division happens when perfectly matched
    invalid = ~(var > 0)
    var[invalid] = 1.0
    response = (corr - win_sum1 * template_mean) / backend.sqrt(var)
    response[invalid] = 0.0
    return response


def _mean(img: AnyArray[np.float32]) -> AnyArray[np.float32]:
    """Mean value of each image."""
    return img.mean(axis=AXES, keepdims=True)  # type: ignore


def _crop_landscape(
    response: AnyArray[np.float32], max_shifts: tuple[float, ...]
) -> AnyArray[np.float32]:
    pad_width_eff = tuple(
        (s - int(m) * 2 - 1) // 2 for m, s in zip(max_shifts, response.shape[-3:])
    )
    return response[(..., *(slice(w, -w, None) for w in pad_width_eff))]


def ncc_landscape_with_crop(
    img0: AnyArray[np.float32],
    img1: AnyArray[np.float32],
    max_shifts: tuple[float, ...],
    backend: Backend,
) -> AnyArray[np.float32]:
    response = ncc_landscape(
        img0, img1, max_shifts, backend=backend, constant_values=_mean(img0)
    )
    return _crop_landscape(response, max_shifts)


def zncc_landscape_with_crop(
    img0: AnyArray[np.float32],
    img1: AnyArray[np.float32],
    max_shifts: tuple[float, ...],
    backend: Backend,
) -> AnyArray[np.float32]:
    response = ncc_landscape(img0, img1, max_shifts, backend=backend, zero_mean=True)
    return _crop_landscape(response, max_shifts)


def subpixel_ncc(
    img0: AnyArray[np.float32],
    img1: AnyArray[np.float32],
    max_shifts: pixel | tuple[pixel, ...],
    backend: Backend,
) -> tuple[NDArray[np.float32], float]:
    if isinstance(max_shifts, (int, float)):
        max_shifts = (max_shifts,) * img0.ndim
    response = ncc_landscape(
        img0,
        img1,
        max_shifts,
        backend=backend,
        constant_values=img0.mean(),
    )
    pad_width_eff = tuple(
        (s - int(m) * 2 - 1) // 2 for m, s in zip(max_shifts, response.shape)
    )
    sl_res = tuple(slice(w, -w, None) for w in pad_width_eff)
    response_center = response[sl_res]
    return upsample(
        response_center, response, max_shifts, pad_width_eff, backend=backend
    )


def subpixel_zncc(
    img0: AnyArray[np.float32],
    img1: AnyArray[np.float32],
    max_shifts: pixel | tuple[pixel, ...],
    backend: Backend,
) -> tuple[NDArray[np.float32], float]:
    """Get the optimal subpixel shift and the score."""
    if isinstance(max_shifts, (int, float)):
        max_shifts = (max_shifts,) * img0.ndim
    response = ncc_landscape(img0, img1, max_shifts, backend=backend, zero_mean=True)
    pad_width_eff = tuple(
        (s - int(m) * 2 - 1) // 2 for m, s in zip(max_shifts, response.shape)
    )
    sl_res = tuple(slice(w, -w, None) for w in pad_width_eff)
    response_center = response[sl_res]
    return upsample(
        response_center, response, max_shifts, pad_width_eff, backend=backend
    )


def ncc(
    img0: AnyArray[np.float32],
    img1: AnyArray[np.float32],
    backend: Backend,
) -> float:
    return backend.sum(img0 * img1) / backend.sqrt(
        backend.sum(img0**2) * backend.sum(img1**2)
    )


def zncc(
    img0: AnyArray[np.float32],
    img1: AnyArray[np.float32],
    backend: Backend,
) -> float:
    return ncc(img0 - img0.mean(), img1 - img1.mean(), backend=backend)


def _window_sum_3d(
    image: AnyArray[np.float32],
    window_shape: tuple[int, ...],
    backend: Backend,
) -> AnyArray[np.float32]:
    """Sum in the windows along the last three axes."""
    window_sum = image
    for axis, size in zip(AXES, window_shape):
        shape = list(window_sum.shape)
        cumsum = backend.cumsum(
            window_sum,
            axis=axis,
            out=temp_array(backend, f"cumsum{axis}", tuple(shape), image.dtype),
        )
        after = (slice(None),) * (-1 - axis)
        shape[axis] = max(shape[axis] - size - 1, 0)
        window_sum = backend.subtract(
            cumsum[(..., slice(size, -1), *after)],
            cumsum[(..., slice(None, -size - 1), *after)],
            # the last one is the output
            out=(
                temp_array(backend, f"window_sum{axis}", tuple(shape), image.dtype)
                if axis != -1
                else None
            ),
        )
    return window_sum


@lru_cache(maxsize=12)
def _get_padding_width(max_shifts: tuple[int, ...]) -> list[tuple[int, int]]:
    pad_width: list[tuple[int, int]] = []
    for w in max_shifts:
        w_int = int(np.ceil(w + 3))
        pad_width.append((w_int, w_int))

    return pad_width


def fftconvolve_valid(
    in1: AnyArray[np.float32],
    in2: AnyArray[np.float32],
    backend: Backend,
    ssq1: float | AnyArray[np.float32] = 1.0,
    ssq2: float | AnyArray[np.float32] = 1.0,
) -> AnyArray[np.float32]:
    """Convolution in the region where ``in2`` is completely inside ``in1``.

    ``ssq1`` and ``ssq2`` are the approximate sums of squares of the inputs. Only their
    ratio is used, to keep the precision if the scales of the inputs are different.
    """
    s1 = in1.shape[-3:]
    s2 = in2.shape[-3:]
    valid = tuple(slice(n2 - 1, n1) for n1, n2 in zip(s1, s2))

    # The circular convolution of this size wraps only the elements after `s1` of the
    # full convolution, which are added to the elements before `s2 - 1`. The valid
    # region is not affected, so padding to `s1 + s2 - 1` is not needed.
    fshape = tuple(next_fast_len(n, False) for n in s1)

    if backend.name == "numpy" and all(n2 <= n1 for n1, n2 in zip(s1, s2)):
        return _fftconvolve_valid_packed(in1, in2, fshape, valid, backend, ssq1, ssq2)

    sp1 = backend.rfftn(in1, fshape, axes=AXES)
    sp2 = backend.rfftn(in2, fshape, axes=AXES)
    ret = backend.irfftn(sp1 * sp2, fshape, axes=AXES)

    return ret[(..., *valid)]


def _fftconvolve_valid_packed(
    in1: NDArray[np.float32],
    in2: NDArray[np.float32],
    fshape: tuple[int, ...],
    valid: tuple[slice, ...],
    backend: Backend,
    ssq1: float | NDArray[np.float32],
    ssq2: float | NDArray[np.float32],
) -> NDArray[np.float32]:
    """Convolution of two real arrays by in-place FFTs of a single complex array.

    The imaginary part of the self-convolution of ``in1 + 1j * in2`` is twice the
    convolution of ``in1`` and ``in2``. The calculation cost is similar to that of the
    real FFTs, but this is much more efficient in multi-threading because there are only
    a few function calls and no allocation of large arrays (see ``_workspace.py``).
    """
    dtype = np.result_type(in1.dtype, in2.dtype, np.complex64)
    with np.errstate(all="ignore"):
        scale = np.sqrt(np.divide(ssq1, ssq2))
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    scale = scale.astype(np.finfo(dtype).dtype)

    arr = temp_array_or_empty(backend, "packed", (*in1.shape[:-3], *fshape), dtype)
    arr.fill(0)
    arr.real[(..., *(slice(n) for n in in1.shape[-3:]))] = in1
    np.multiply(in2, scale, out=arr.imag[(..., *(slice(n) for n in in2.shape[-3:]))])

    arr = sp_fft.fftn(arr, axes=AXES, overwrite_x=True)
    np.multiply(arr, arr, out=arr)
    # only the valid region is needed
    for axis, sl in zip(AXES, valid):
        arr = sp_fft.ifft(arr, axis=axis, overwrite_x=True)
        arr = arr[(..., sl, *(slice(None),) * (-1 - axis))]
    return arr.imag / (2 * scale)
