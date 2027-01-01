from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
import json
from typing import TYPE_CHECKING, Any, Literal, Sequence
import warnings
import polars as pl

import numpy as np
from numpy.typing import ArrayLike, NDArray

from acryo._types import nm
from acryo.ctf import PatchCTFCorrection, TiltSeriesCTF, _ImodDefocus, _warn_ignored
from acryo.projection._local_shifts import (
    AffineShifts2D,
    LocalAlignment,
    LocalShiftFunction,
    LocalShiftModel,
    _readonly,
    as_local_shift_model,
)
from acryo.projection._mdoc import read_mdoc_dose

if TYPE_CHECKING:
    from typing_extensions import Self

_ANGSTROM_PER_NM = 10.0


@dataclass(frozen=True, eq=False)
class TiltSeries:
    """Alignment geometry of a tilt series, and the projection of 3D points.

    The geometry and the reconstruction from tilt series in :mod:`acryo.projection` are
    ported from `torch-reconstruct-tomogram
    <https://github.com/teamtomo/torch-reconstruct-tomogram>`_ and its tilt series
    model, `torch-tilt-series <https://github.com/teamtomo/torch-tilt-series>`_, in
    numpy and scipy. All the lengths are in nm instead of Å. Coordinates are in
    (z, y, x) order. Points in the tomogram space are projected to the detector by

    1. ``tomo2sample`` (tomogram space -> sample space),
    2. ``local_shifts`` (deformation of the sample, optional),
    3. ``sample2scope`` (rotation by ``x_tilts`` around the x axis, followed by the
       rotation by ``tilt_angles`` around the y axis),
    4. ``scope2detector`` (rotation by ``tilt_axis_angle`` around the optical axis,
       followed by the translation by ``sample_translations``),
    5. ``local_shifts_2d`` (shifts on the detector, optional), which may depend on
       the points in the sample space (see :class:`LocalShiftModel`).

    Instances are immutable. Use :meth:`replace` to create a modified one.

    Parameters
    ----------
    tilt_angles : (T,) array
        Tilt angles in degrees.
    tilt_axis_angle : float or (T,) array
        Angle of the tilt axis on the detector in degrees.
    sample_translations : (T, 2) array, optional
        (y, x) translations of the projections on the detector in nm.
    x_tilts : float or (T,) array, default is 0.0
        Tilt of the sample around the x axis in degrees.
    sample2levelled, levelled2tomo : (4, 4) array, optional
        Affine matrices (translation in nm) from the sample space to the levelled
        sample space, and from the levelled sample space to the tomogram space.
    local_shifts : callable, optional
        Function that maps (N, 3) points in the sample space (nm) to their shifts.
    local_shifts_2d : LocalShiftModel or callable, optional
        Model of the shifts of the projected points on the detector, such as
        :class:`LocalShifts2D` and :class:`LocalAlignment`. A function that maps
        (N, T, 2) projected points (nm) to their shifts is converted to a
        :class:`FunctionShifts`, which cannot be serialized.
    image_path : str, Path or sequence of them, optional
        Path to the MRC file of the stack of the tilt images, or the paths to the MRC
        files of each tilt image (such as the motion-corrected tilt images of RELION).
    image_indices : (T,) array of int, optional
        Indices of the images in the stack corresponding to the tilts. If
        ``image_path`` is a sequence, indices of the images in each file (0 by
        default).
    scale : float, optional
        Pixel size of the tilt images in nm.
    ctf : TiltSeriesCTF, optional
        CTF parameters of each tilt. If given, the CTF of the tilt images is corrected
        by :class:`BackProjectionLoader` (see :meth:`ctf_correction`).
    cumulative_dose : (T,) array, optional
        Cumulative electron dose in e⁻/Å² that the sample had received before each tilt
        image was taken (the dose of the image itself is not included), as
        ``rlnMicrographPreExposure`` of RELION. It is not used for the reconstruction
        by default. See also :meth:`with_dose_per_tilt`.
    acquisition_order : (T,) array of int, optional
        Order in which the tilt images were taken (0 for the first image). Numbers may
        be skipped if some of the images are not in the tilt series.
    """

    tilt_angles: NDArray[np.float64]
    tilt_axis_angle: NDArray[np.float64]
    sample_translations: NDArray[np.float64] = None  # type: ignore
    x_tilts: NDArray[np.float64] = 0.0  # type: ignore
    sample2levelled: NDArray[np.float64] = None  # type: ignore
    levelled2tomo: NDArray[np.float64] = None  # type: ignore
    local_shifts: LocalShiftFunction | None = None
    local_shifts_2d: LocalShiftModel | None = None
    image_path: Path | tuple[Path, ...] | None = None
    image_indices: NDArray[np.intp] | None = None
    scale: nm | None = None
    ctf: TiltSeriesCTF | None = None
    cumulative_dose: NDArray[np.float64] | None = None
    acquisition_order: NDArray[np.intp] | None = None

    def __post_init__(self):
        tilt_angles = _readonly(np.asarray(self.tilt_angles, dtype=np.float64))
        if tilt_angles.ndim != 1 or tilt_angles.size == 0:
            raise ValueError(
                f"'tilt_angles' must be a non-empty 1D array, got {tilt_angles.shape}."
            )
        ntilts = tilt_angles.size
        _set = object.__setattr__
        _set(self, "tilt_angles", tilt_angles)
        _set(
            self,
            "tilt_axis_angle",
            _per_tilt(self.tilt_axis_angle, ntilts, "tilt_axis_angle"),
        )
        _set(self, "x_tilts", _per_tilt(self.x_tilts, ntilts, "x_tilts"))
        if self.sample_translations is None:
            translations = np.zeros((ntilts, 2))
        else:
            translations = np.asarray(self.sample_translations, dtype=np.float64)
        if translations.shape != (ntilts, 2):
            raise ValueError(
                f"Shape of 'sample_translations' must be ({ntilts}, 2), got "
                f"{translations.shape}."
            )
        _set(self, "sample_translations", _readonly(translations))
        _set(self, "local_shifts_2d", as_local_shift_model(self.local_shifts_2d))
        for name in ["sample2levelled", "levelled2tomo"]:
            value = getattr(self, name)
            mtx = np.eye(4) if value is None else np.asarray(value, dtype=np.float64)
            if mtx.shape != (4, 4):
                raise ValueError(f"Shape of '{name}' must be (4, 4), got {mtx.shape}.")
            _set(self, name, _readonly(mtx))
        if self.image_path is not None:
            _set(self, "image_path", _normalize_image_path(self.image_path, ntilts))
        if self.image_indices is not None:
            indices = np.asarray(self.image_indices)
            if indices.shape != (ntilts,) or not np.issubdtype(
                indices.dtype, np.integer
            ):
                raise ValueError(
                    f"'image_indices' must be ({ntilts},) integers, got {indices.shape} "
                    f"{indices.dtype}."
                )
            _set(self, "image_indices", _readonly(indices.astype(np.intp)))
        if self.scale is not None:
            if self.scale <= 0:
                raise ValueError(f"'scale' must be positive, got {self.scale}.")
            _set(self, "scale", float(self.scale))
        if self.ctf is not None:
            if not isinstance(self.ctf, TiltSeriesCTF):
                raise TypeError(f"'ctf' must be a TiltSeriesCTF, got {type(self.ctf)}.")
            if self.ctf.ntilts != ntilts:
                raise ValueError(
                    f"'ctf' has the parameters of {self.ctf.ntilts} tilts, but the "
                    f"tilt series has {ntilts} tilts."
                )
        if self.cumulative_dose is not None:
            dose = np.asarray(self.cumulative_dose, dtype=np.float64)
            if dose.shape != (ntilts,):
                raise ValueError(
                    f"'cumulative_dose' must be a ({ntilts},) array, got {dose.shape}."
                )
            if not np.all(np.isfinite(dose) & (dose >= 0)):
                raise ValueError("'cumulative_dose' must be finite and non-negative.")
            _set(self, "cumulative_dose", _readonly(dose))
        if self.acquisition_order is not None:
            order = np.asarray(self.acquisition_order)
            if order.shape != (ntilts,) or not np.issubdtype(order.dtype, np.integer):
                raise ValueError(
                    f"'acquisition_order' must be ({ntilts},) integers, got "
                    f"{order.shape} {order.dtype}."
                )
            if order.min() < 0 or np.unique(order).size != ntilts:
                raise ValueError(
                    "'acquisition_order' must be unique non-negative integers."
                )
            _set(self, "acquisition_order", _readonly(order.astype(np.intp)))
        elif self.cumulative_dose is not None:
            # [40, 10, 0, 20, 30] -> argsort x2 -> [4, 1, 0, 2, 3]
            order = np.argsort(np.argsort(self.cumulative_dose))
            _set(self, "acquisition_order", _readonly(order.astype(np.intp)))

    def __repr__(self) -> str:
        angles = self.tilt_angles
        if isinstance(self.image_path, tuple):
            image_path = (
                f"<{len(self.image_path)} files in {self.image_path[0].parent}>"
            )
        else:
            image_path = str(self.image_path)
        return (
            f"{type(self).__name__}(ntilts={self.ntilts}, tilt_range=({angles.min():.1f}, "
            f"{angles.max():.1f}), scale={self.scale}, image_path={image_path})"
        )

    @property
    def ntilts(self) -> int:
        """Number of tilts."""
        return self.tilt_angles.size

    def replace(self, **kwargs: Any) -> Self:
        """Return a new tilt series with the given attributes replaced."""
        return dataclasses.replace(self, **kwargs)

    def with_dose_per_tilt(
        self,
        dose_per_tilt: float,
        *,
        acquisition_order: NDArray[np.integer] | None = None,
    ) -> Self:
        """Return a new tilt series with the dose accumulated by a constant dose.

        ``cumulative_dose`` is set to ``acquisition_order * dose_per_tilt``, so the dose
        of the images that were taken but are not in the tilt series, such as the
        excluded views, is included. This is useful if the dose was not calibrated in
        SerialEM and is not recorded in the .mdoc file.

        Parameters
        ----------
        dose_per_tilt : float
            Dose of each tilt image in e⁻/Å².
        acquisition_order : NDArray[np.integer] or None, optional
            Acquisition order of the tilts to override.

        Examples
        --------
        >>> ts = TiltSeries.from_etomo_directory(path, scale=0.217)
        >>> ts = ts.with_dose_per_tilt(3.0)
        """
        if not (np.isfinite(dose_per_tilt) and dose_per_tilt > 0):
            raise ValueError(f"'dose_per_tilt' must be positive, got {dose_per_tilt}.")
        if acquisition_order is None:
            if self.acquisition_order is not None:
                acquisition_order = self.acquisition_order
            else:
                raise ValueError("Cannot determine acquisition order.")
        else:
            acquisition_order = np.asarray(acquisition_order)
            self = self.replace(acquisition_order=acquisition_order)
        return self.replace(cumulative_dose=acquisition_order * dose_per_tilt)

    def select_tilts(self, indices: ArrayLike) -> Self:
        """Return the tilt series of the selected tilts.

        The alignment, ``local_shifts_2d``, ``image_path``, ``image_indices``, ``ctf``,
        ``cumulative_dose`` and ``acquisition_order`` of the selected tilts are kept, so
        the selected tilts are projected and read from the same images as before.

        Parameters
        ----------
        indices : sequence of int
            Indices of the tilts to keep (such as ``tilt_angles[i]``), in the order of
            the new tilt series. They are not the indices of the images in the file.
        """
        idx = np.asarray(indices)
        if idx.ndim != 1 or idx.size == 0 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(
                f"'indices' must be a non-empty sequence of int, got {indices!r}."
            )
        idx = np.arange(self.ntilts)[idx]  # IndexError if out of range
        image_path = self.image_path
        image_indices = self.image_indices
        if image_indices is not None:
            image_indices = image_indices[idx]
        elif isinstance(image_path, Path):
            # all the images in the stack are the tilts
            image_indices = idx
        if isinstance(image_path, tuple):
            image_path = tuple(image_path[i] for i in idx)
        return self.replace(
            tilt_angles=self.tilt_angles[idx],
            tilt_axis_angle=self.tilt_axis_angle[idx],
            sample_translations=self.sample_translations[idx],
            x_tilts=self.x_tilts[idx],
            local_shifts_2d=(
                self.local_shifts_2d.select_tilts(idx)
                if self.local_shifts_2d is not None
                else None
            ),
            image_path=image_path,
            image_indices=image_indices,
            ctf=self.ctf.select_tilts(idx) if self.ctf is not None else None,
            cumulative_dose=(
                self.cumulative_dose[idx] if self.cumulative_dose is not None else None
            ),
            acquisition_order=(
                self.acquisition_order[idx]
                if self.acquisition_order is not None
                else None
            ),
        )

    @property
    def sample2tomo(self) -> NDArray[np.float64]:
        """(4, 4) affine matrix from the sample space to the tomogram space."""
        return self.levelled2tomo @ self.sample2levelled

    @property
    def tomo2sample(self) -> NDArray[np.float64]:
        """(4, 4) affine matrix from the tomogram space to the sample space."""
        return np.linalg.inv(self.sample2tomo)

    @property
    def sample2scope(self) -> NDArray[np.float64]:
        """(T, 4, 4) rotations from the sample space to the microscope space."""
        return _rotation(self.tilt_angles, "y") @ _rotation(self.x_tilts, "x")

    @property
    def scope2detector(self) -> NDArray[np.float64]:
        """(T, 4, 4) affine matrices from the microscope space to the detector."""
        shifts = np.zeros((self.ntilts, 3))
        shifts[:, 1:] = self.sample_translations
        return _translation(shifts) @ _rotation(self.tilt_axis_angle, "z")

    @property
    def projection_matrices(self) -> NDArray[np.float64]:
        """(T, 4, 4) affine matrices from the sample space to the detector."""
        return self.scope2detector @ self.sample2scope

    @property
    def detector2tomo(self) -> NDArray[np.float64]:
        """(T, 3, 3) rotations from the detector (z, y, x) to the tomogram space.

        The image plane of each tilt (z = 0) is mapped to the central slice of the
        tomogram space, which is used for the reconstruction.
        """
        linear = self.projection_matrices[:, :3, :3] @ self.tomo2sample[:3, :3]
        return np.linalg.pinv(linear)

    @property
    def local_detector2tomo(self) -> NDArray[np.float64]:
        """(T, 3, 3) linear maps from the detector (z, y, x) to the tomogram space.

        Same as :attr:`detector2tomo`, but the linear part of ``local_shifts_2d``
        (:meth:`LocalShiftModel.linear_part`, such as the change of magnification of
        :class:`AffineShifts2D`) is also inverted, so that the (y, x) offsets from the
        projection of a point on each tilt image are mapped to the offsets from the
        point in the tomogram space. The patches of the tilt images around the
        projected points are reconstructed by these maps. The position-dependent
        shifts are not included (see :meth:`local_detector2tomo_at`).
        """
        rotations = self.detector2tomo
        if self.local_shifts_2d is None:
            return rotations
        if (linear := self.local_shifts_2d.linear_part()) is None:
            return rotations
        inverse = np.zeros((self.ntilts, 3, 3))
        inverse[:, 0, 0] = 1.0
        inverse[:, 1:, 1:] = np.linalg.inv(linear)
        return rotations @ inverse

    @property
    def position_dependent(self) -> bool:
        """Whether the linear map of the projection around a point depends on it.

        True if the tilt series has ``local_shifts``, or ``local_shifts_2d`` that is
        not affine (:attr:`LocalShiftModel.position_dependent`), such as the local
        alignments of IMOD (:class:`LocalAlignment` of ``mode="full"``). Then, the
        subtomograms are reconstructed by :meth:`local_detector2tomo_at` of each point
        instead of :attr:`local_detector2tomo`.
        """
        if self.local_shifts is not None:
            return True
        return (
            self.local_shifts_2d is not None and self.local_shifts_2d.position_dependent
        )

    def local_detector2tomo_at(
        self, points: ArrayLike, step: nm = 0.5
    ) -> NDArray[np.float64]:
        """Linear maps from the detector (z, y, x) to the tomogram space around points.

        Same as :attr:`local_detector2tomo`, but the image plane is mapped by the
        linear part of the projection around each point, including the
        position-dependent shifts (``local_shifts`` and ``local_shifts_2d``), so that
        the patches of the tilt images around the projected point are reconstructed
        consistently with the projection of its neighborhood. For example, the local
        alignments of IMOD change the tilt angles, the rotation and the magnification
        of each local area. The linear part is computed by the central differences of
        :meth:`project_points`.

        Parameters
        ----------
        points : (..., 3) array
            (z, y, x) coordinates in nm relative to the center of the tomogram.
        step : float, default is 0.5
            Step of the central differences in nm.

        Returns
        -------
        (..., T, 3, 3) array
            The linear maps of each point and tilt. They are the same as
            :attr:`local_detector2tomo` if the projection is affine.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.shape[-1:] != (3,):
            raise ValueError(f"Shape of points must be (..., 3), got {points.shape}.")
        batch_shape = points.shape[:-1]
        points = points.reshape(-1, 3)
        npoints, ntilts = points.shape[0], self.ntilts
        offsets = np.concatenate([np.eye(3), -np.eye(3)]) * step
        shifted = points[:, np.newaxis, :] + offsets  # (N, 6, 3)
        projected = self.project_points(shifted).reshape(npoints, 2, 3, ntilts, 2)
        # (N, T, 2, 3) derivatives of the projected (y, x) by the (z, y, x) of points
        jacobian = (projected[:, 0] - projected[:, 1]) / (2 * step)
        jacobian = jacobian.transpose(0, 2, 3, 1)
        # The depth of the projection is not used for the reconstruction, so that of
        # the tilt series is used, as `detector2tomo`.
        linear = self.projection_matrices[:, :3, :3] @ self.tomo2sample[:3, :3]
        linear = np.repeat(linear[np.newaxis], npoints, axis=0)
        linear[:, :, 1:, :] = jacobian
        out = np.linalg.inv(linear)
        return out.reshape(batch_shape + (ntilts, 3, 3))

    def project_points(self, points: ArrayLike) -> NDArray[np.float64]:
        """Project points in the tomogram space to the detector.

        Parameters
        ----------
        points : (..., 3) array
            (z, y, x) coordinates in nm relative to the center of the tomogram.

        Returns
        -------
        (..., T, 2) array
            (y, x) coordinates in nm relative to the center of the detector.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.shape[-1:] != (3,):
            raise ValueError(f"Shape of points must be (..., 3), got {points.shape}.")
        batch_shape = points.shape[:-1]
        points = points.reshape(-1, 3)
        points = _homogenize(points) @ self.tomo2sample.T
        points = points[:, :3]
        if self.local_shifts is not None:
            points = points + self.local_shifts(points)
        matrices = self.projection_matrices[:, 1:3, :]  # (T, 2, 4)
        projected = _homogenize(points) @ matrices.reshape(-1, 4).T
        projected = projected.reshape(-1, self.ntilts, 2)
        if self.local_shifts_2d is not None:
            projected = projected + self.local_shifts_2d.shifts(self, points, projected)
        return projected.reshape(batch_shape + projected.shape[1:])

    def point_depths(self, points: ArrayLike) -> NDArray[np.float64]:
        """Depths of points in the microscope relative to the tomogram center.

        The depth is the coordinate of a point along the optical axis (the z axis of
        the microscope space), which depends on the position of the point and the tilt
        angles. The defocus of a point is that of the tomogram center (``ctf``)
        changed by its depth (see :class:`acryo.ctf.PatchCTFCorrection`). The local
        shifts of the sample (``local_shifts``) are included.

        Parameters
        ----------
        points : (..., 3) array
            (z, y, x) coordinates in nm relative to the center of the tomogram.

        Returns
        -------
        (..., T) array
            Depths of the points in each tilt in nm.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.shape[-1:] != (3,):
            raise ValueError(f"Shape of points must be (..., 3), got {points.shape}.")
        batch_shape = points.shape[:-1]
        # the tomogram center first
        points = np.concatenate([np.zeros((1, 3)), points.reshape(-1, 3)])
        points = (_homogenize(points) @ self.tomo2sample.T)[:, :3]
        if self.local_shifts is not None:
            points = points + self.local_shifts(points)
        depths = _homogenize(points) @ self.projection_matrices[:, 0, :].T  # (1+N, T)
        depths = depths[1:] - depths[0]
        return depths.reshape(batch_shape + (self.ntilts,))

    def ctf_correction(self, hand: int = -1) -> PatchCTFCorrection:
        """The CTF correction of the tilt images by phase flipping of each patch.

        The returned filter can be added to :class:`TiltImagePreprocessor`. Each patch
        of the tilt images is phase-flipped by the CTF at the center of the patch. The
        defocus there is that of the plane z = 0 of the tomogram, which is the defocus
        of ``ctf`` at the projection of the tomogram center (or at the center of the
        tilt images, see :attr:`TiltSeriesCTF.defocus_at`), changed by the depth of
        the plane in the microscope (by the tilt angle and the position). The local
        shifts are not considered.

        Parameters
        ----------
        hand : {1, -1}, default is -1
            Handedness of the defocus gradient (see
            :class:`acryo.ctf.PatchCTFCorrection`). -1 is the standard geometry, as
            ``rlnTomoHand = -1`` of RELION, or IMOD without ``InvertTiltAngles``.
        """
        if self.ctf is None:
            raise ValueError("'ctf' of the tilt series is not set.")
        mtx = self.projection_matrices @ self.tomo2sample  # (T, 4, 4)
        # The plane z = 0 of the tomogram is projected to the detector by `linear`
        # (relative to the projection of the tomogram center), and its depth is
        # `depth` @ (y, x).
        linear = mtx[:, 1:3, 1:3]
        depth = mtx[:, 0, 1:3]
        gradient = np.linalg.solve(linear.transpose(0, 2, 1), depth[..., np.newaxis])
        if self.ctf.defocus_at == "tomogram_center":
            center = mtx[:, 1:3, 3]
        else:
            center = np.zeros((self.ntilts, 2))
        return PatchCTFCorrection(self.ctf, gradient[..., 0], center, hand=hand)

    @classmethod
    def from_etomo_directory(
        cls,
        path: str | Path,
        scale: nm,
        *,
        local_alignment: Literal["none", "shift", "full"] = "none",
        local_alignment_file: str | Path | None = None,
        ctf: bool | str | Path = True,
        mdoc: str | Path | None = None,
    ) -> TiltSeries:
        """Read the alignment of an IMOD etomo directory.

        ``etomofiles`` is required. Excluded views are dropped. The tilt axis angle of
        each view is the rotation of the transformation (.xf) of the view, and the
        rest of the transformation, such as the change of magnification, is given as
        ``local_shifts_2d`` (:class:`AffineShifts2D`).

        If the fine alignment is not done yet (no .xf), the coarse alignment by
        cross-correlation is read with a warning. The transformation of each view is
        that of the coarse aligned stack (.prexg), followed by the rotation by the tilt
        axis angle in the .edf file (``Setup.ImageRotationA``), and the tilt angles are
        those of .rawtlt. If .prexg is not generated yet, the transformations to the
        previous views (.prexf) are accumulated and centered at their average, as
        ``xftoxg`` with ``NumberToFit 0``. Refine the alignment by
        :meth:`BackProjectionLoader.align_tilt_series`, for example.

        Parameters
        ----------
        path : str or Path
            The etomo directory.
        scale : float
            Pixel size of the raw tilt images in nm.
        local_alignment : {"none", "shift", "full"}, default is "none"
            How to use the local alignments of tiltalign, which are read as
            ``local_shifts_2d`` (:class:`LocalAlignment`) unless "none". "shift" uses
            them only for the shifts of the projected points, so the subtomogram
            around each point is reconstructed (and the template is projected) by
            the geometry of the whole tilt series. "full" also uses the local tilt
            angles, rotation and magnification around each point (see
            :meth:`local_detector2tomo_at`), which is usually not needed and slower.
            If the file of the local alignments is not found, a warning is issued
            and they are not used. As ``tilt`` of IMOD, the Z factors of the local
            alignments are used only if tilt.com has ``ZFACTORFILE``.
        local_alignment_file : str or Path, optional
            The file of the local alignments, relative to ``path``. By default,
            ``LOCALFILE`` of tilt.com (or ``OutputLocalFile`` of align.com).
        ctf : bool, str or Path, default is True
            Whether to read the CTF parameters as ``ctf``, so that the CTF is
            corrected by :class:`BackProjectionLoader`. The defocus of each view is
            read from the defocus file of ctfplotter (``DefocusFile`` of
            ctfplotter.com or ctfcorrection.com, or ``<dataset>.defocus``), and the
            voltage, spherical aberration and amplitude contrast from ctfplotter.com,
            with which the defocus was fitted, or from ctfcorrection.com if not found
            there. A path to the defocus file can also be given. If True and they are
            not found, a warning is issued and ``ctf`` is not set. If ``scale`` is
            different from the pixel size at which ctfplotter fitted the defocus
            (``PixelSize`` of ctfplotter.com, divided by ``BinByFactor`` of newst.com
            for the aligned stack), the defocus and the spherical aberration are
            scaled by the square and the fourth power of their ratio, so that the CTF
            at each frequency in pixels is the fitted one. The handedness of the defocus gradient is
            not read (see :meth:`ctf_correction`), and a warning is issued if
            ``InvertTiltAngles`` is set.
        mdoc : str or Path, optional
            The .mdoc file of SerialEM, relative to ``path``, from which
            ``cumulative_dose`` and ``acquisition_order`` are read. By default,
            ``X.mrc.mdoc`` is used for the tilt images ``X.mrc``, or the first .mdoc
            file in the directory if not found. The images are identified by the tilt
            angles, so their order can be different. ``PriorRecordDose``, or
            ``ExposureDose`` accumulated in the order of ``DateTime``, is used. They are
            0 if the dose is not calibrated in SerialEM. In this case,
            ``cumulative_dose`` is not set, but can be set by
            :meth:`with_dose_per_tilt`.
        """
        import etomofiles

        mode = _local_alignment_mode(local_alignment)
        path = Path(path)
        df_all = etomofiles.read(path)
        image_path = Path(df_all["image_path"][0].split("[")[0])
        if not image_path.is_absolute():
            image_path = path / image_path
        if df_all[list(_IMOD_XF_COLUMNS)].isna().to_numpy().all():
            df_all = _with_imod_coarse_alignment(df_all, path, image_path.stem)
        df = df_all.loc[~df_all["excluded"]].reset_index(drop=True)
        xf = etomofiles.df_to_xf(df, yx=True)  # (T, 2, 3) in (y, x)
        # IMOD transforms the images to the aligned ones, which is the inverse of
        # the projection model.
        inv = np.linalg.inv(xf[:, :, :2])
        translations = -np.einsum("nij,nj->ni", inv, xf[:, :, 2]) * scale
        # The closest rotation of each view is the tilt axis angle, and the rest
        # (such as the change of magnification) is an affine transformation about the
        # projected center of the tomogram.
        u, _, vt = np.linalg.svd(inv)
        rotations = u @ vt
        tilt_axis_angle = np.rad2deg(np.arctan2(rotations[:, 0, 1], rotations[:, 0, 0]))
        affine = inv @ rotations.transpose(0, 2, 1)
        offsets = -np.einsum("nij,nj->ni", affine - np.eye(2), translations)
        # The sign of IMOD's XAXISTILT is opposite.
        xaxistilt = -(df["xaxistilt"].iloc[0] or 0.0)
        x_tilts = xaxistilt + np.nan_to_num(df["xtilt"].to_numpy(), nan=0.0)
        tilt_com = _read_imod_com(path / "tilt.com")
        if "ZFACTORFILE" in tilt_com:
            warnings.warn(
                "Z factors of the global alignment (ZFACTORFILE in tilt.com) are not "
                "supported and ignored.",
                UserWarning,
                stacklevel=2,
            )
        local_shifts_2d = None
        if mode != "none":
            local_shifts_2d = _read_imod_local_alignment(
                path,
                local_alignment_file,
                tilt_com,
                mode=mode,
                image_path=image_path,
                scale=scale,
                indices=df["idx_tilt"].to_numpy(),
                nviews=len(df_all),
            )
        # the local alignments are increments to the aligned images, which are then
        # transformed by the inverse of .xf
        if not np.allclose(affine, np.eye(2), rtol=0, atol=1e-7):
            local_shifts_2d = AffineShifts2D(affine, offsets, base=local_shifts_2d)
        tilt_ctf = None
        if ctf is not False:
            tilt_ctf = _read_imod_ctf(
                path,
                ctf,
                image_path=image_path,
                indices=df["idx_tilt"].to_numpy(),
                tilt_axis_angle=tilt_axis_angle,
                scale=scale,
            )
        cumulative_dose, acquisition_order = read_mdoc_dose(
            image_path,
            [path, image_path.parent],
            mdoc=mdoc,
            tilt_angles=df["rawtlt"].to_numpy(),
            indices=df["idx_tilt"].to_numpy(),
        )
        return cls(
            tilt_angles=df["tlt"].to_numpy(),
            tilt_axis_angle=tilt_axis_angle,
            sample_translations=translations,
            x_tilts=x_tilts,
            local_shifts_2d=local_shifts_2d,
            image_path=image_path,
            image_indices=df["idx_tilt"].to_numpy(),
            scale=scale,
            ctf=tilt_ctf,
            cumulative_dose=cumulative_dose,
            acquisition_order=acquisition_order,
        )

    @classmethod
    def from_aretomo_output(
        cls,
        path: str | Path,
        scale: nm,
        image_path: str | Path | None = None,
        *,
        mdoc: str | Path | None = None,
    ) -> TiltSeries:
        """Read the alignment of an AreTomo .aln file.

        ``alnfile`` is required. The images are numbered differently in the .aln file
        (``SEC``) by the version of AreTomo (from 0 or 1, and with or without the dark
        images), which is determined from ``RawSize`` and ``DarkFrame`` in the file.

        Parameters
        ----------
        path : str or Path
            The .aln file.
        scale : float
            Pixel size of the raw tilt images in nm.
        image_path : str or Path, optional
            Path to the tilt images. By default, the .mrc file of the same name.
        mdoc : str or Path, optional
            The .mdoc file of SerialEM, relative to the directory of the .aln file, from
            which ``cumulative_dose`` and ``acquisition_order`` are read. By default,
            ``X.mrc.mdoc`` is used for the tilt images ``X.mrc``, or the first .mdoc
            file in the directory if not found. The images are identified by the tilt
            angles, so their order can be different. ``PriorRecordDose``, or
            ``ExposureDose`` accumulated in the order of ``DateTime``, is used. They are
            0 if the dose is not calibrated in SerialEM. In this case,
            ``cumulative_dose`` is not set, but can be set by
            :meth:`with_dose_per_tilt`.
        """
        import alnfile

        path = Path(path)
        df = alnfile.read(path)
        if image_path is None:
            image_path = path.with_suffix(".mrc")
        translations = df[["ty", "tx"]].to_numpy(dtype=np.float64) * scale
        image_indices, nimages = _aretomo_image_indices(path, df["sec"].to_numpy())
        cumulative_dose, acquisition_order = read_mdoc_dose(
            Path(image_path),
            [path.parent, Path(image_path).parent],
            mdoc=mdoc,
            tilt_angles=df["tilt"].to_numpy(),
            indices=image_indices,
            # the tilt angles may include the offset estimated by AreTomo
            nimages=nimages,
        )
        return cls(
            tilt_angles=df["tilt"].to_numpy(),
            tilt_axis_angle=df["rot"].to_numpy(),
            sample_translations=translations,
            image_path=image_path,
            image_indices=image_indices,
            scale=scale,
            cumulative_dose=cumulative_dose,
            acquisition_order=acquisition_order,
        )

    @classmethod
    def from_relion_tilt_series_star(
        cls,
        path: str | Path,
        tomo_name: str | None = None,
        *,
        project_dir: str | Path | None = None,
        scale: nm | None = None,
        ctf: bool = True,
    ) -> TiltSeries:
        """Read a tilt series of RELION 5.

        The alignment (``rlnTomoXTilt``, ``rlnTomoYTilt``, ``rlnTomoZRot``,
        ``rlnTomoXShiftAngst`` and ``rlnTomoYShiftAngst``) and the motion-corrected
        tilt images (``rlnMicrographName``) of each tilt are read. RELION projects a
        point by the rotations around the x, y and z axes in this order, followed by
        the shift, which is the same as this class. The tomogram space is centered,
        so the centered coordinates of RELION (such as
        ``rlnCenteredCoordinateXAngst``) are the coordinates of this class. Tilt
        series that are not aligned yet are read with the nominal tilt angles and
        tilt axis angle. ``rlnMicrographPreExposure`` is read as ``cumulative_dose``,
        unless it is not found or 0 for all the tilts (the dose was not given to
        RELION). ``starfile-rs`` is required.

        Parameters
        ----------
        path : str or Path
            STAR file of tilt series with the "global" data block that lists the tilt
            series (such as ``tilt_series.star`` or ``tomograms.star``), or the STAR
            file of a single tilt series (such as ``tilt_series/TS_01.star``).
        tomo_name : str, optional
            Name of the tilt series (``rlnTomoName``) to read. It is required if the
            STAR file lists more than one tilt series.
        project_dir : str or Path, optional
            The RELION project directory, to which the paths in the STAR files are
            relative. By default, the nearest parent directory of the STAR file where
            the paths are found.
        scale : float, optional
            Pixel size of the tilt images in nm. By default,
            ``rlnTomoTiltSeriesPixelSize`` of the global data block, or the pixel
            size in the header of the first tilt image.
        ctf : bool, default is True
            Whether to read the CTF parameters as ``ctf``, so that the CTF is
            corrected by :class:`BackProjectionLoader`. The defocus of each tilt
            (``rlnDefocusU``, ``rlnDefocusV`` and ``rlnDefocusAngle``) is read from
            the tilt series, and ``rlnVoltage``, ``rlnSphericalAberration`` and
            ``rlnAmplitudeContrast`` from the global data block. If they are not
            found, a warning is issued and ``ctf`` is not set. If ``scale`` is
            different from ``rlnTomoTiltSeriesPixelSize``, at which the defocus was
            estimated, the defocus is scaled by the square of their ratio, so that the
            zeros of the CTF are at the estimated frequencies in pixels. The
            handedness of the defocus gradient is not read (see
            :meth:`ctf_correction`), and a warning is issued if ``rlnTomoHand`` is 1.
        """
        from starfile_rs import read_star

        path = Path(path)
        star = read_star(path)
        series: dict[str, Any] | None = None
        if (block := star.get("global")) is not None and (
            "rlnTomoTiltSeriesStarFile" in block.columns
        ):
            series = _select_relion_tilt_series(block.to_polars(), tomo_name, path)
            ts_path = Path(series["rlnTomoTiltSeriesStarFile"])
            project_dir = _relion_project_dir(path, ts_path, project_dir)
            if not ts_path.is_absolute():
                ts_path = project_dir / ts_path
            if scale is None and series.get("rlnTomoTiltSeriesPixelSize") is not None:
                scale = float(series["rlnTomoTiltSeriesPixelSize"]) / _ANGSTROM_PER_NM
            tomo_name = str(series["rlnTomoName"])
            star = read_star(ts_path)
        df = _select_relion_tilt_block(star, tomo_name, path).to_polars()

        image_paths: list[Path] = []
        image_indices: list[int] = []
        for name in df["rlnMicrographName"].cast(str).to_list():
            if "@" in name:
                # "N@file" is the N-th (1-based) image in the file
                index, name = name.split("@", 1)
                image_indices.append(int(index) - 1)
            else:
                image_indices.append(0)
            image_paths.append(Path(name))
        project_dir = _relion_project_dir(path, image_paths[0], project_dir)
        image_paths = [p if p.is_absolute() else project_dir / p for p in image_paths]

        columns = df.columns
        if all(c in columns for c in _RELION_ALIGNMENT_COLUMNS):
            x_tilts = df["rlnTomoXTilt"].to_numpy()
            tilt_angles = df["rlnTomoYTilt"].to_numpy()
            tilt_axis_angle = df["rlnTomoZRot"].to_numpy()
            shifts_xy = df[["rlnTomoXShiftAngst", "rlnTomoYShiftAngst"]].to_numpy()
            # (y, x) in nm
            translations = shifts_xy[:, ::-1].astype(np.float64) / _ANGSTROM_PER_NM
        else:
            warnings.warn(
                f"The tilt series in {path} is not aligned. The nominal tilt angles "
                "and tilt axis angle are used.",
                UserWarning,
                stacklevel=2,
            )
            x_tilts = 0.0
            tilt_angles = df["rlnTomoNominalStageTiltAngle"].to_numpy()
            tilt_axis_angle = df["rlnTomoNominalTiltAxisAngle"].to_numpy()
            translations = np.zeros((len(df), 2))

        first_image = image_paths[0]
        if first_image.exists():
            from acryo.projection._io import MrcImageStack

            stack = MrcImageStack(first_image)
            if scale is None and stack.voxel_size > 0:
                scale = stack.voxel_size / _ANGSTROM_PER_NM
            if scale is not None:
                # The origin of the detector is at size / 2 (pixel) of the images in
                # RELION, but at size // 2 in this class.
                ny, nx = stack.shape[1:]
                translations = translations + np.array([ny % 2, nx % 2]) * scale / 2
        if scale is None:
            raise ValueError(
                f"The pixel size of the tilt images is not found in {path}. Give "
                "'scale' explicitly."
            )
        return cls(
            tilt_angles=tilt_angles,
            tilt_axis_angle=tilt_axis_angle,
            sample_translations=translations,
            x_tilts=x_tilts,
            image_path=tuple(image_paths),
            image_indices=None if not any(image_indices) else image_indices,
            scale=scale,
            ctf=_read_relion_ctf(df, series, path, scale) if ctf else None,
            cumulative_dose=_read_relion_dose(df),
        )

    @classmethod
    def from_json(cls, json_str: str) -> TiltSeries:
        data = json.loads(json_str)
        image_path = data["image_path"]
        if isinstance(image_path, list):
            image_path = tuple(image_path)
        image_indices = (
            np.array(data["image_indices"], dtype=np.int64)
            if data["image_indices"] is not None
            else None
        )
        # the geometry below may be missing in the json files of older versions
        sample2levelled = data.get("sample2levelled")
        levelled2tomo = data.get("levelled2tomo")
        local_shifts_2d = data.get("local_shifts_2d")
        ctf = data.get("ctf")
        cumulative_dose = data.get("cumulative_dose")
        acquisition_order = data.get("acquisition_order")
        return cls(
            tilt_angles=np.array(data["tilt_angles"], dtype=np.float64),
            tilt_axis_angle=np.array(data["tilt_axis_angle"], dtype=np.float64),
            sample_translations=np.array(data["sample_translations"], dtype=np.float64),
            x_tilts=np.array(data.get("x_tilts", 0.0), dtype=np.float64),
            sample2levelled=(
                np.array(sample2levelled, dtype=np.float64)
                if sample2levelled is not None
                else None
            ),
            levelled2tomo=(
                np.array(levelled2tomo, dtype=np.float64)
                if levelled2tomo is not None
                else None
            ),
            local_shifts_2d=(
                LocalShiftModel.from_dict(local_shifts_2d)
                if local_shifts_2d is not None
                else None
            ),
            image_path=image_path,
            image_indices=image_indices,
            scale=data["scale"],
            ctf=TiltSeriesCTF.from_dict(ctf) if ctf is not None else None,
            cumulative_dose=cumulative_dose,
            acquisition_order=acquisition_order,
        )

    def dump_json(self) -> str:
        if self.local_shifts is not None:
            raise TypeError(
                f"'local_shifts' {self.local_shifts!r} cannot be serialized."
            )
        if isinstance(self.image_path, tuple):
            image_path: str | list[str] | None = [str(p) for p in self.image_path]
        elif self.image_path is not None:
            image_path = str(self.image_path)
        else:
            image_path = None
        image_indices = (
            self.image_indices.tolist() if self.image_indices is not None else None
        )
        return json.dumps(
            {
                "tilt_angles": self.tilt_angles.tolist(),
                "tilt_axis_angle": self.tilt_axis_angle.tolist(),
                "sample_translations": self.sample_translations.tolist(),
                "x_tilts": self.x_tilts.tolist(),
                "sample2levelled": self.sample2levelled.tolist(),
                "levelled2tomo": self.levelled2tomo.tolist(),
                "local_shifts_2d": (
                    self.local_shifts_2d.to_dict()
                    if self.local_shifts_2d is not None
                    else None
                ),
                "image_path": image_path,
                "image_indices": image_indices,
                "scale": self.scale,
                "ctf": self.ctf.to_dict() if self.ctf is not None else None,
                "cumulative_dose": (
                    self.cumulative_dose.tolist()
                    if self.cumulative_dose is not None
                    else None
                ),
                "acquisition_order": (
                    self.acquisition_order.tolist()
                    if self.acquisition_order is not None
                    else None
                ),
            }
        )


_RELION_ALIGNMENT_COLUMNS = (
    "rlnTomoXTilt",
    "rlnTomoYTilt",
    "rlnTomoZRot",
    "rlnTomoXShiftAngst",
    "rlnTomoYShiftAngst",
)


def _normalize_image_path(
    image_path: str | Path | Sequence[str | Path], ntilts: int
) -> Path | tuple[Path, ...]:
    if isinstance(image_path, (str, Path)):
        return Path(image_path)
    paths = tuple(Path(p) for p in image_path)
    if len(paths) != ntilts:
        raise ValueError(
            f"'image_path' must be a path or {ntilts} paths of each tilt, got "
            f"{len(paths)} paths."
        )
    return paths


def _same_relion_name(value: Any, name: str) -> bool:
    """Whether the rlnTomoName value (possibly parsed as a number) is the name."""
    if str(value) == name:
        return True
    try:
        return float(value) == float(name)
    except (TypeError, ValueError):
        return False


def _select_relion_tilt_series(df, tomo_name: str | None, path: Path) -> dict:
    """Select the row of the tilt series from the global data block."""
    names = df["rlnTomoName"].to_list()
    if tomo_name is None:
        if len(names) != 1:
            raise ValueError(
                f"{path} has {len(names)} tilt series. Specify one by 'tomo_name' from "
                f"{[str(n) for n in names]}."
            )
        return df.row(0, named=True)
    for i, name in enumerate(names):
        if _same_relion_name(name, tomo_name):
            return df.row(i, named=True)
    raise ValueError(
        f"Tilt series {tomo_name!r} is not found in {path}. Tilt series are "
        f"{[str(n) for n in names]}."
    )


def _select_relion_tilt_block(star, tomo_name: str | None, path: Path):
    """Select the data block of a tilt series in its STAR file."""
    if tomo_name is not None:
        for name, block in star.items():
            if _same_relion_name(name, tomo_name):
                return block
    for block in star.values():
        if "rlnMicrographName" in block.columns:
            return block
    raise ValueError(f"No tilt images (rlnMicrographName) are found in {path}.")


def _relion_project_dir(
    star_path: Path, relative: Path, project_dir: str | Path | None
) -> Path:
    """The RELION project directory, to which the paths in the STAR files are relative.

    If not given, the nearest parent directory of the STAR file where ``relative``
    exists is used.
    """
    if project_dir is not None:
        return Path(project_dir)
    if relative.is_absolute():
        return star_path.parent
    for parent in star_path.resolve().parents:
        if (parent / relative).exists():
            return parent
    raise ValueError(
        f"{relative} referred in {star_path} is not found in the parent directories. "
        "Give 'project_dir' explicitly."
    )


def _read_imod_com(path: Path) -> dict[str, list[str]]:
    """Read the options (in upper case) and their values of an IMOD command file."""
    if not path.exists():
        return {}
    options: dict[str, list[str]] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith(("#", "$")):
            continue
        options[parts[0].upper()] = parts[1:]
    return options


_IMOD_XF_COLUMNS = ("xf_a11", "xf_a12", "xf_a21", "xf_a22", "xf_dx", "xf_dy")


def _with_imod_coarse_alignment(df, path: Path, name: str):
    """Fill the alignment of the etomofiles DataFrame by the coarse alignment.

    The transformations of the views are those of the coarse alignment followed by the
    rotation of the tilt axis to the vertical, and the tilt angles are the raw ones.
    """
    import etomofiles

    if (file := path / f"{name}.prexg").exists():
        xg = etomofiles.read_xf(file)
    elif (file := path / f"{name}.prexf").exists():
        xg = _imod_global_transforms(etomofiles.read_xf(file))
    else:
        raise FileNotFoundError(
            f"No alignment ({name}.xf, {name}.prexg or {name}.prexf) is found in "
            f"{path}. Run the coarse alignment in etomo first."
        )
    if len(xg) != len(df):
        raise ValueError(
            f"{file} has the transformations of {len(xg)} views, but the tilt series "
            f"has {len(df)} views."
        )
    angle = df["tilt_axis_angle"].iloc[0]
    if angle is None or np.isnan(angle):
        raise ValueError(
            f"The tilt axis angle (Setup.ImageRotationA) is not found in the .edf file "
            f"in {path}."
        )
    if df["rawtlt"].isna().any():
        raise ValueError(f"The tilt angles of {name}.rawtlt are not found in {path}.")
    warnings.warn(
        f"The fine alignment ({name}.xf) is not found in {path}. The coarse alignment "
        f"({file.name}), the tilt axis angle in the .edf file and the raw tilt angles "
        f"({name}.rawtlt) are used.",
        UserWarning,
        stacklevel=3,
    )
    # As the fine alignment, the coarse aligned images are rotated by -angle so that
    # the tilt axis is vertical.
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    rotation = np.array([[c, s], [-s, c]])
    matrices = rotation @ xg[:, :4].reshape(-1, 2, 2)
    shifts = xg[:, 4:] @ rotation.T
    df = df.copy()
    df[list(_IMOD_XF_COLUMNS)] = np.concatenate(
        [matrices.reshape(-1, 4), shifts], axis=1
    )
    df["tlt"] = df["rawtlt"]
    return df


def _imod_global_transforms(f: NDArray[np.float64]) -> NDArray[np.float64]:
    """Global transformations (.prexg) from the ones to the previous views (.prexf).

    As ``xftoxg`` with ``NumberToFit 0``, the transformations are accumulated and
    centered at their average.
    """
    matrices = f[:, :4].reshape(-1, 2, 2).copy()
    shifts = f[:, 4:].copy()
    for i in range(1, len(f)):
        # to the previous view, and then to the first view
        shifts[i] = matrices[i - 1] @ shifts[i] + shifts[i - 1]
        matrices[i] = matrices[i - 1] @ matrices[i]
    inv = np.linalg.inv(matrices.mean(axis=0))
    matrices = inv @ matrices
    shifts = (shifts - shifts.mean(axis=0)) @ inv.T
    return np.concatenate([matrices.reshape(-1, 4), shifts], axis=1)


_LOCAL_ALIGNMENT_MODES = ("none", "shift", "full")


def _local_alignment_mode(local_alignment) -> Literal["none", "shift", "full"]:
    """The mode of the local alignments, converted from the deprecated bool."""
    if isinstance(local_alignment, bool):
        mode = "shift" if local_alignment else "none"
        warnings.warn(
            f"'local_alignment={local_alignment}' is deprecated. Use "
            f"'local_alignment={mode!r}' instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        return mode
    if local_alignment not in _LOCAL_ALIGNMENT_MODES:
        raise ValueError(
            "'local_alignment' must be one of 'none', 'shift' or 'full', got "
            f"{local_alignment!r}. The file of the local alignments is given by "
            "'local_alignment_file'."
        )
    return local_alignment


def _read_imod_local_alignment(
    path: Path,
    local_alignment_file: str | Path | None,
    tilt_com: dict[str, list[str]],
    *,
    mode: Literal["shift", "full"],
    image_path: Path,
    scale: nm,
    indices: NDArray[np.integer],
    nviews: int,
) -> LocalAlignment | None:
    """Read the local alignments of an etomo directory for the selected views.

    None is returned with a warning if the file is not given and not found.
    """
    if local_alignment_file is None:
        names = tilt_com.get("LOCALFILE") or _read_imod_com(path / "align.com").get(
            "OUTPUTLOCALFILE"
        )
        file = path / names[0] if names else None
        if file is None or not file.exists():
            warnings.warn(
                f"The local alignments (LOCALFILE of tilt.com or OutputLocalFile of "
                f"align.com) are not found in {path}, so they are not used.",
                UserWarning,
                stacklevel=3,
            )
            return None
    else:
        file = path / local_alignment_file
        if not file.exists():
            raise FileNotFoundError(f"Local alignment file {file} is not found.")
    if fullimage := tilt_com.get("FULLIMAGE"):
        image_shape = (int(fullimage[1]), int(fullimage[0]))
    else:
        from acryo.projection._io import MrcImageStack

        image_shape = MrcImageStack(image_path).shape[1:]
    local = LocalAlignment.from_imod(
        file, image_shape, scale, z_factors="ZFACTORFILE" in tilt_com, mode=mode
    )
    if local.ntilts == nviews:
        return local.select_tilts(indices)
    elif local.ntilts == len(indices):
        return local
    raise ValueError(
        f"{file} has the local alignments of {local.ntilts} views, but the tilt series "
        f"has {nviews} views ({len(indices)} views are not excluded)."
    )


_IMOD_CTF_OPTIONS = ("VOLTAGE", "SPHERICALABERRATION", "AMPLITUDECONTRAST")


def _read_imod_ctf(
    path: Path,
    ctf: bool | str | Path,
    *,
    image_path: Path,
    indices: NDArray[np.integer],
    tilt_axis_angle: NDArray[np.float64],
    scale: nm,
) -> TiltSeriesCTF | None:
    """Read the CTF parameters of the selected views from an etomo directory.

    None is returned with a warning if ``ctf`` is True and they are not found.
    """
    explicit = ctf is not True
    plotter_com = _read_imod_com(path / "ctfplotter.com")
    correction_com = _read_imod_com(path / "ctfcorrection.com")
    # The defocus is valid only with the parameters with which ctfplotter fitted it,
    # which may differ from those of ctfcorrection.com (such as the default voltage
    # of etomo left unchanged).
    params = {**correction_com, **plotter_com}
    if explicit:
        file = Path(ctf)
    elif names := params.get("DEFOCUSFILE"):
        file = Path(names[0])
    else:
        file = Path(f"{image_path.stem}.defocus")
    if not file.is_absolute():
        file = path / file
    missing = [key for key in _IMOD_CTF_OPTIONS if not params.get(key)]
    if not file.exists() or missing:
        if not file.exists():
            msg = f"Defocus file {file} is not found"
        else:
            msg = (
                f"{', '.join(missing)} not found in ctfplotter.com or "
                f"ctfcorrection.com in {path}"
            )
        if explicit:
            raise (ValueError if file.exists() else FileNotFoundError)(f"{msg}.")
        warnings.warn(
            f"{msg}, so the CTF parameters are not read. Run ctfplotter in etomo, "
            "or give 'ctf=False' to suppress this warning.",
            UserWarning,
            stacklevel=3,
        )
        return None
    defocus = _ImodDefocus.read(file)
    if np.any(defocus.phase_shift != 0):
        _warn_ignored(f"Phase shifts in {file} are not supported and ignored.")
    defocus1, defocus2, angle = defocus.at_views(np.asarray(indices) + 1)
    stack = plotter_com.get("INPUTSTACK")
    if stack and _is_imod_aligned_stack(stack[0]):
        # astigmatism angles of the aligned stack, whose tilt axis is vertical
        angle = angle + tilt_axis_angle
        defocus_at = "tomogram_center"
    else:
        # As ctfphaseflip, the defocus measured on the raw images is at their center,
        # which is moved by the shifts of the alignment.
        defocus_at = "image_center"
    invert = params.get("INVERTTILTANGLES")
    if invert is not None and (not invert or invert[0] != "0"):
        _warn_ignored(_inverted_hand_message(f"InvertTiltAngles in {path}"))
    tilt_ctf = TiltSeriesCTF(
        defocus_u=-defocus1 / 1000,  # nm (underfocus positive) -> μm
        defocus_v=-defocus2 / 1000,
        astigmatism_angle=angle,
        voltage=float(params["VOLTAGE"][0]),
        spherical_aberration=float(params["SPHERICALABERRATION"][0]),
        amplitude_contrast=float(params["AMPLITUDECONTRAST"][0]),
        defocus_at=defocus_at,
    )
    fitted = _imod_ctf_pixel_size(path, plotter_com, correction_com)
    if fitted is None:
        return tilt_ctf
    return _ctf_for_pixel_size(tilt_ctf, fitted, scale, source=f"IMOD in {path}")


def _is_imod_aligned_stack(name: str) -> bool:
    """Whether the stack is the aligned stack of etomo (.ali or _ali.mrc)."""
    return name.endswith(".ali") or Path(name).stem.endswith("_ali")


def _imod_ctf_pixel_size(
    path: Path,
    plotter_com: dict[str, list[str]],
    correction_com: dict[str, list[str]],
) -> nm | None:
    """Pixel size (nm) of the raw images at which the defocus was fitted.

    ``PixelSize`` of ctfplotter.com, which fitted the defocus, is used (or that of
    ctfcorrection.com if not found). It is the pixel size of the input stack, so it is
    divided by ``BinByFactor`` of newst.com if the input is the aligned stack.
    """
    for com in [plotter_com, correction_com]:
        if not (pixel := com.get("PIXELSIZE")):
            continue
        binsize = 1.0
        stack = com.get("INPUTSTACK")
        if stack and _is_imod_aligned_stack(stack[0]):
            newst = _read_imod_com(path / "newst.com")
            binsize = float((newst.get("BINBYFACTOR") or ["1"])[0])
        return float(pixel[0]) / binsize
    return None


def _ctf_for_pixel_size(
    ctf: TiltSeriesCTF, fitted: nm, scale: nm, *, source: str
) -> TiltSeriesCTF:
    """CTF parameters fitted at the pixel size ``fitted`` for the images of ``scale``.

    The CTF is fitted to the power spectra at the frequencies in pixels, so if the
    pixel size of the tilt series is different (such as a calibrated one), the
    frequencies in nm⁻¹ are different by ``fitted / scale``. The phase of the CTF is
    proportional to ``defocus * k**2`` and ``spherical_aberration * k**4`` at the
    frequency ``k`` in nm⁻¹, so they are scaled by ``(scale / fitted) ** 2`` and
    ``(scale / fitted) ** 4``, respectively, so that the CTF at each frequency in
    pixels is the fitted one.
    """
    ratio = scale / fitted
    if abs(ratio - 1) < 1e-6:
        return ctf
    if not 0.9 < ratio < 1.1:
        warnings.warn(
            f"The pixel size of the CTF estimation by {source} ({fitted:.4f} nm) is "
            f"very different from that of the tilt series ({scale:.4f} nm). The "
            "defocus and the spherical aberration are scaled by the square and the "
            "fourth power of their ratio, but check the pixel sizes.",
            UserWarning,
            stacklevel=4,
        )
    return dataclasses.replace(
        ctf,
        defocus_u=ctf.defocus_u * ratio**2,
        defocus_v=ctf.defocus_v * ratio**2,
        spherical_aberration=ctf.spherical_aberration * ratio**4,
    )


_RELION_DEFOCUS_COLUMNS = ("rlnDefocusU", "rlnDefocusV", "rlnDefocusAngle")
_RELION_OPTICS_COLUMNS = (
    "rlnVoltage",
    "rlnSphericalAberration",
    "rlnAmplitudeContrast",
)


def _read_relion_ctf(
    df: pl.DataFrame,
    series: dict[str, Any] | None,
    path: Path,
    scale: nm,
) -> TiltSeriesCTF | None:
    """Read the CTF parameters from the tilt series and its row in the global block.

    None is returned with a warning if they are not found.
    """
    if not all(c in df.columns for c in _RELION_DEFOCUS_COLUMNS):
        msg = f"{', '.join(_RELION_DEFOCUS_COLUMNS)} are not found in {path}"
    elif series is None or any(series.get(c) is None for c in _RELION_OPTICS_COLUMNS):
        msg = (
            f"{', '.join(_RELION_OPTICS_COLUMNS)} are not found in the global data "
            f"block of {path}"
        )
    else:
        msg = None
    if msg is not None:
        warnings.warn(
            f"{msg}, so the CTF parameters are not read. Read the STAR file of the "
            "tilt series after CTF estimation (such as tilt_series.star of a "
            "CtfFind job), or give 'ctf=False' to suppress this warning.",
            UserWarning,
            stacklevel=3,
        )
        return None
    assert series is not None
    if "rlnPhaseShift" in df.columns and np.any(df["rlnPhaseShift"].to_numpy() != 0):
        _warn_ignored(f"Phase shifts in {path} are not supported and ignored.")
    if (hand := series.get("rlnTomoHand")) is not None and float(hand) > 0:
        _warn_ignored(_inverted_hand_message(f"rlnTomoHand = {hand} in {path}"))
    angst2um = 1e-4
    tilt_ctf = TiltSeriesCTF(
        defocus_u=-df["rlnDefocusU"].to_numpy().astype(np.float64) * angst2um,
        defocus_v=-df["rlnDefocusV"].to_numpy().astype(np.float64) * angst2um,
        astigmatism_angle=df["rlnDefocusAngle"].to_numpy().astype(np.float64),
        voltage=float(series["rlnVoltage"]),
        spherical_aberration=float(series["rlnSphericalAberration"]),
        amplitude_contrast=float(series["rlnAmplitudeContrast"]),
    )
    if (fitted := series.get("rlnTomoTiltSeriesPixelSize")) is None:
        return tilt_ctf
    return _ctf_for_pixel_size(
        tilt_ctf, float(fitted) / _ANGSTROM_PER_NM, scale, source=f"RELION in {path}"
    )


def _read_relion_dose(df: pl.DataFrame) -> NDArray[np.float64] | None:
    """Read the dose before each tilt, or None if not found."""
    if "rlnMicrographPreExposure" not in df.columns:
        return None
    dose = df["rlnMicrographPreExposure"].to_numpy().astype(np.float64)
    return dose if np.any(dose > 0) else None


def _aretomo_image_indices(
    path: Path, sec: NDArray[np.integer]
) -> tuple[NDArray[np.intp], int | None]:
    """Indices of the images in the raw stack and the number of the images in it.

    ``sec`` of the .aln file is one of the followings, depending on the version.

    - the image number in the raw stack from 1 (AreTomo3 >= 2.0.7)
    - the image number in the raw stack from 0 (AreTomo2 and early AreTomo3)
    - the position among the images that are not dark, from 0 (AreTomo3 1.0.10-2.0.6)

    The dark images (``DarkFrame``) are not in ``sec``, but listed in the header with
    their numbers in the raw stack, which start from the same number as ``sec``.
    """
    sec = np.asarray(sec, dtype=np.intp)
    nimages, dark = _read_aretomo_header(path)
    if np.isin(dark, sec).any():
        # A dark image cannot be aligned, so `sec` is the position without them.
        total = nimages if nimages is not None else len(sec) + len(dark)
        kept = np.setdiff1d(np.arange(total), dark)
        if sec.min() < 0 or sec.max() >= len(kept):
            raise ValueError(
                f"The image numbers (SEC) in {path} are not consistent with its header "
                f"({total} images, {len(dark)} of which are dark)."
            )
        return kept[sec], nimages
    numbers = np.concatenate([sec, dark])
    if numbers.min() == 0:
        return sec, nimages
    if nimages is not None and numbers.max() != nimages:
        warnings.warn(
            f"It is unknown whether the image numbers (SEC) in {path} start from 0 or "
            "1. They are assumed to start from 1. Check 'image_indices' of the tilt "
            "series.",
            UserWarning,
            stacklevel=3,
        )
    return sec - 1, nimages


def _read_aretomo_header(path: Path) -> tuple[int | None, NDArray[np.intp]]:
    """Read the number of the raw images and the image numbers of the dark ones."""
    nimages: int | None = None
    dark: list[int] = []
    if path.exists():
        with open(path) as f:
            for line in f:
                if not line.startswith("#"):
                    break
                key, _, value = line[1:].partition("=")
                if key.strip() == "RawSize":
                    # 0 if the detection of the dark images is disabled in AreTomo2
                    nimages = int(value.split()[2]) or None
                elif key.strip() == "DarkFrame":
                    # index after sorting by the tilt angles, image number, tilt angle
                    dark.append(int(value.split()[1]))
    return nimages, np.array(dark, dtype=np.intp)


def _inverted_hand_message(source: str) -> str:
    return (
        f"The defocus gradient is inverted by {source}, but the handedness is not "
        "read. Give the CTF correction with hand=1 to BackProjectionLoader, such as "
        "preprocess=TiltImagePreprocessor().with_filters(tilt_series.ctf_correction("
        "hand=1))."
    )


def _per_tilt(value, ntilts: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(ntilts, float(arr))
    if arr.shape != (ntilts,):
        raise ValueError(
            f"'{name}' must be a scalar or ({ntilts},) array, got {arr.shape}."
        )
    return _readonly(arr)


def _homogenize(points: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.concatenate([points, np.ones(points.shape[:-1] + (1,))], axis=-1)


def _rotation(angles: NDArray[np.float64], axis: str) -> NDArray[np.float64]:
    """(..., 4, 4) rotation matrices of (z, y, x, w) coordinates in degrees."""
    rad = np.deg2rad(angles)
    c, s = np.cos(rad), np.sin(rad)
    out = np.tile(np.eye(4), rad.shape + (1, 1))
    i, j = {"x": (0, 1), "y": (2, 0), "z": (1, 2)}[axis]
    out[..., i, i] = c
    out[..., i, j] = s
    out[..., j, i] = -s
    out[..., j, j] = c
    return out


def _translation(shifts: NDArray[np.float64]) -> NDArray[np.float64]:
    """(..., 4, 4) translation matrices of (z, y, x, w) coordinates."""
    out = np.tile(np.eye(4), shifts.shape[:-1] + (1, 1))
    out[..., :3, 3] = shifts
    return out
