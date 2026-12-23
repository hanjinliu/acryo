from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._base import TomographyInput
from acryo._types import pixel
from acryo.backend import Backend, AnyArray
from acryo.backend._pcc import subpixel_pcc, pcc_landscape
from acryo.backend._zncc import (
    subpixel_ncc,
    subpixel_zncc,
    ncc_landscape_with_crop,
    zncc_landscape_with_crop,
    get_batch_size,
    AXES,
)
from acryo.backend._fsc import subpixel_fsc, fsc_landscape
from acryo.backend._zncc import subpixel_zncc, zncc_landscape_with_crop, ncc, zncc
from acryo.backend._fsc import subpixel_fsc, fsc_landscape, fsc
from acryo.backend._workspace import temp_array, temp_array_or_empty


def _masked_ifft(
    ft: AnyArray[np.complex64],
    mw: AnyArray[np.float32],
    name: str,
    backend: Backend,
) -> AnyArray[np.float32]:
    """Real part of the inverse FFT after masking (images can be stacked).

    The output may be a temporary array, which will be overwritten by the next call with
    the same name.
    """
    dtype = np.result_type(ft.dtype, mw.dtype)
    out = temp_array(backend, name, ft.shape, dtype)
    return backend.ifftn(
        backend.multiply(ft, mw, out=out), axes=AXES, overwrite_x=True
    ).real


class _CrossCorrelationAlignment(TomographyInput):
    """Base class of the models using cross correlation in the real space."""

    @staticmethod
    def _landscape_with_crop(
        img0: AnyArray[np.float32],
        img1: AnyArray[np.float32],
        max_shifts: tuple[float, ...],
        backend: Backend,
    ) -> AnyArray[np.float32]:
        """Compute landscape of the (stacked) images."""
        raise NotImplementedError

    def _landscape(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        max_shifts: tuple[float, float, float],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> AnyArray[np.float32]:
        """Compute landscape."""
        mw = self._get_missing_wedge_mask(quaternion, backend)
        return self._landscape_with_crop(
            _masked_ifft(subvolume, mw, "subvolume", backend),
            _masked_ifft(template, mw, "template", backend),
            max_shifts=max_shifts,
            backend=backend,
        )

    def _landscape_multiple(
        self,
        subvolume: AnyArray[np.float32],
        template_list: AnyArray[np.complex64],
        mask_list: AnyArray[np.float32],
        max_shifts: tuple[float, float, float],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> AnyArray[np.float32]:
        cls = type(self)
        if (
            cls.pre_transform is not TomographyInput.pre_transform
            or cls._landscape is not _CrossCorrelationAlignment._landscape
        ):
            # customized methods may not support stacked images
            return super()._landscape_multiple(
                subvolume,
                template_list,
                mask_list,
                max_shifts,
                quaternion,
                pos,
                backend,
            )

        # Templates and rotations are stacked for efficient multi-threading.
        step = get_batch_size(subvolume.shape, max_shifts)
        out: list[AnyArray[np.float32]] = []
        for start in range(0, len(template_list), step):  # type: ignore
            template = template_list[start : start + step]
            mask = mask_list[start : start + step]
            masked = temp_array_or_empty(
                backend, "masked", mask.shape, np.dtype(np.complex64)
            )
            backend.multiply(subvolume, mask, out=masked)
            subvolume_ft = backend.lowpass_filter_ft(
                masked, cutoff=self._cutoff, axes=AXES, overwrite_x=True
            )
            lnd = self._landscape(
                subvolume_ft,
                template,
                max_shifts=max_shifts,
                quaternion=quaternion,
                pos=pos,
                backend=backend,
            )
            out.extend(lnd)  # type: ignore
        return backend.stack(out, axis=0)


class PCCAlignment(TomographyInput):
    """Alignment model using phase cross correlation."""

    def _optimize(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        max_shifts: tuple[pixel, pixel, pixel],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
        """Optimize."""
        mw = self._get_missing_wedge_mask(quaternion, backend)
        shift, pcc = subpixel_pcc(
            subvolume * mw,
            template * mw,
            upsample_factor=20,
            max_shifts=max_shifts,
            backend=backend,
        )
        return shift, self._DUMMY_QUAT, pcc

    def _score(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> float:
        """Score."""
        mw = self._get_missing_wedge_mask(quaternion, backend)
        return subpixel_pcc(
            subvolume * mw,
            template * mw,
            upsample_factor=1,
            max_shifts=(0, 0, 0),
            backend=backend,
        )[1]

    def _landscape(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        max_shifts: tuple[float, float, float],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> AnyArray[np.float32]:
        """Compute landscape."""
        mw = self._get_missing_wedge_mask(quaternion, backend)
        return pcc_landscape(
            subvolume * mw,
            template * mw,
            max_shifts=max_shifts,
            backend=backend,
        )


class NCCAlignment(_CrossCorrelationAlignment):
    """Alignment model using zero-mean cross correlation."""

    _landscape_with_crop = staticmethod(ncc_landscape_with_crop)

    def _optimize(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        max_shifts: tuple[pixel, pixel, pixel],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
        """Optimize."""
        mw = self._get_missing_wedge_mask(quaternion, backend)
        shift, zncc = subpixel_ncc(
            _masked_ifft(subvolume, mw, "subvolume", backend),
            _masked_ifft(template, mw, "template", backend),
            max_shifts=max_shifts,
            backend=backend,
        )
        return shift, self._DUMMY_QUAT, zncc

    def _score(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> float:
        mw = self._get_missing_wedge_mask(quaternion, backend)
        return ncc(
            _masked_ifft(subvolume, mw, "subvolume", backend),
            _masked_ifft(template, mw, "template", backend),
            backend=backend,
        )


class ZNCCAlignment(_CrossCorrelationAlignment):
    """Alignment model using zero-mean normalized cross correlation."""

    _landscape_with_crop = staticmethod(zncc_landscape_with_crop)

    def _optimize(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        max_shifts: tuple[pixel, pixel, pixel],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
        """Optimize."""
        mw = self._get_missing_wedge_mask(quaternion, backend)
        shift, zncc = subpixel_zncc(
            _masked_ifft(subvolume, mw, "subvolume", backend),
            _masked_ifft(template, mw, "template", backend),
            max_shifts=max_shifts,
            backend=backend,
        )
        return shift, self._DUMMY_QUAT, zncc

    def _score(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> float:
        mw = self._get_missing_wedge_mask(quaternion, backend)
        return zncc(
            _masked_ifft(subvolume, mw, "subvolume", backend),
            _masked_ifft(template, mw, "template", backend),
            backend=backend,
        )


class FSCAlignment(TomographyInput):
    """Alignment model using Fourier shell correlation."""

    def _optimize(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        max_shifts: tuple[pixel, pixel, pixel],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
        """Optimize."""
        mw = self._get_missing_wedge_mask(quaternion, backend)
        shift, fsc = subpixel_fsc(
            subvolume * mw,
            template * mw,
            max_shifts=max_shifts,
            backend=backend,
        )
        return shift, self._DUMMY_QUAT, fsc

    def _score(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> float:
        """Score."""
        mw = self._get_missing_wedge_mask(quaternion, backend)
        return fsc(subvolume * mw, template * mw, backend=backend)

    def _landscape(
        self,
        subvolume: AnyArray[np.complex64],
        template: AnyArray[np.complex64],
        max_shifts: tuple[float, float, float],
        quaternion: NDArray[np.float32],
        pos: NDArray[np.float32],
        backend: Backend,
    ) -> AnyArray[np.float32]:
        """Compute landscape."""
        mw = self._get_missing_wedge_mask(quaternion, backend)
        return fsc_landscape(
            subvolume * mw,
            template * mw,
            max_shifts=max_shifts,
            backend=backend,
        )
