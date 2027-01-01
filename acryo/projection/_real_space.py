"""Real-space processes of the raw tilt images, applied before filtering."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Callable, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from acryo._types import nm

if TYPE_CHECKING:
    from typing_extensions import Self
    from acryo.projection._tilt_series import TiltSeries

# Minimum number of the pixels used to estimate the background around a gold bead.
_MIN_RING_PIXELS = 16
# Number of the pixels of the windows around gold beads processed at once.
_BATCH_PIXELS = 2**18


class TiltImageProcess(Protocol):
    """Protocol of a real-space process applied to each raw tilt image.

    Processes are applied at the beginning of the preprocessing (see
    :class:`TiltImagePreprocessor`), before the image is binned, the background is
    subtracted and the Fourier filters are applied. They are used to modify the
    densities at specific positions, such as erasing gold beads (:class:`GoldEraser`)
    or subtracting the projections of particles.

    The tilt images are preprocessed in parallel threads, so the process must be
    thread-safe. If the process has the ``select_tilts(indices)`` method, it is used to
    create the process of the selected tilts (see
    :meth:`TiltImagePreprocessor.select_tilts`). Otherwise, the process is called with
    the indices of the tilts before the selection.
    """

    def __call__(
        self, image: NDArray[np.float32], index: int, scale: nm
    ) -> NDArray[np.floating]:
        """Process a tilt image.

        Parameters
        ----------
        image : (H, W) float32 array
            The raw tilt image (not binned), in which densities are dark. The array is
            read-only. Return a new array instead of modifying it.
        index : int
            Index of the tilt in the tilt series, which corresponds to the tilt
            angles (not the index in the image file).
        scale : float
            Pixel size of the image in nm. The pixel at ``(y, x)`` nm from the center
            of the detector, such as the results of :meth:`TiltSeries.project_points`,
            is ``(H // 2 + y / scale, W // 2 + x / scale)``.

        Returns
        -------
        (H, W) array
            The processed image of the same shape.
        """


@dataclass(frozen=True)
class _SelectedTiltsProcess:
    """A process of the selected tilts, called with the indices before the selection."""

    process: TiltImageProcess
    indices: tuple[int, ...]

    def __call__(
        self, image: NDArray[np.float32], index: int, scale: nm
    ) -> NDArray[np.floating]:
        return self.process(image, self.indices[index], scale)

    def select_tilts(self, indices: ArrayLike) -> _SelectedTiltsProcess:
        idx = np.asarray(indices, dtype=np.intp)
        return _SelectedTiltsProcess(self.process, tuple(self.indices[i] for i in idx))


def _select_process_tilts(
    process: TiltImageProcess, indices: NDArray[np.intp]
) -> TiltImageProcess:
    if (select_tilts := getattr(process, "select_tilts", None)) is not None:
        return select_tilts(indices)
    return _SelectedTiltsProcess(process, tuple(int(i) for i in indices))


def _get_inplace(
    process: TiltImageProcess,
) -> Callable[[NDArray[np.float32], int, nm], None] | None:
    """The function that applies the process in place, or None if not available."""
    if isinstance(process, _SelectedTiltsProcess):
        if (func := _get_inplace(process.process)) is None:
            return None
        return lambda image, index, scale: func(image, process.indices[index], scale)
    return getattr(process, "_process_inplace", None)


def _apply_processes(
    processes: tuple[TiltImageProcess, ...],
    image: NDArray[np.float32],
    index: int,
    scale: nm,
    overwrite: bool = False,
) -> NDArray[np.float32]:
    """Apply the processes in order.

    The input image is modified only if ``overwrite``. The image is copied only when it
    is needed, as the raw tilt images are large.
    """
    for process in processes:
        if (inplace := _get_inplace(process)) is None:
            image = _apply_process(process, image, index, scale)
            # the process may keep the returned array
            overwrite = False
        else:
            if not overwrite:
                image = image.copy()
                overwrite = True
            inplace(image, index, scale)
    return image


def _apply_process(
    process: TiltImageProcess, image: NDArray[np.float32], index: int, scale: nm
) -> NDArray[np.float32]:
    """Apply the process without letting it modify the input image."""
    view = image.view()
    view.setflags(write=False)
    out = np.asarray(process(view, index, scale), dtype=np.float32)
    if out.shape != image.shape:
        raise ValueError(
            f"The real-space process {process!r} changed the shape of the image from "
            f"{image.shape} to {out.shape}."
        )
    return out


@dataclass(frozen=True, eq=False)
class GoldEraser:
    """Erase gold beads at known positions from the raw tilt images.

    This is a real-space process of :class:`TiltImagePreprocessor`. The pixels in the
    disk of each bead are replaced with the plane fitted to the pixels in the ring
    around the disk. If ``noise`` is true, noise randomly sampled from the residuals of
    the fitting is added, so that the disk is not distinguishable from the background by
    its variance. Pixels of the other beads are not used for the fitting. The beads are
    not detected automatically.

    Parameters
    ----------
    positions : sequence of (N, 2) array
        (y, x) coordinates of the beads in each tilt image, in nm from the center of
        the image (``size // 2``). The number of the beads may differ between tilts.
        Beads outside the image are ignored.
    radius : float
        Radius of the disks in nm. It should be slightly larger than that of the beads
        to include the fringes around them.
    ring_width : float or None
        Width of the ring in nm. Half of ``radius`` (at least 1 nm) if None. It is at
        least two pixels, and is increased if most of the ring is out of the image or
        covered by other beads.
    noise : bool, default is False
        Whether to add the noise. If false, the disks are filled with smooth planes.
    seed : int, default is 0
        Seed of the noise. The result is always the same for the same seed and tilt.

    Examples
    --------
    >>> eraser = GoldEraser.from_points(tilt_series, gold_positions, radius=6.0)
    >>> preprocessor = TiltImagePreprocessor().with_real_space_processes(eraser)
    >>> loader = BackProjectionLoader(tilt_series, mole, preprocess=preprocessor)
    """

    positions: tuple[NDArray[np.float64], ...]
    radius: nm
    ring_width: nm
    noise: bool = False
    seed: int = 0

    def __post_init__(self):
        positions = []
        for i, pos in enumerate(self.positions):
            arr = np.array(pos, dtype=np.float64)
            if arr.size == 0:
                arr = arr.reshape(0, 2)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError(
                    f"Positions of each tilt must be an (N, 2) array, got shape "
                    f"{arr.shape} for the tilt {i}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Positions of the tilt {i} are not finite.")
            arr.setflags(write=False)
            positions.append(arr)
        object.__setattr__(self, "positions", tuple(positions))
        if not self.radius > 0:
            raise ValueError(f"'radius' must be positive, got {self.radius!r}.")
        if self.ring_width is None:
            object.__setattr__(self, "ring_width", max(1, self.radius / 2))
        elif self.ring_width <= 0:
            raise ValueError(f"'ring_width' must be positive, got {self.ring_width!r}.")

    def __repr__(self) -> str:
        nbeads = sum(len(pos) for pos in self.positions)
        return (
            f"{self.__class__.__name__}(<{nbeads} positions in {len(self.positions)} "
            f"tilts>, radius={self.radius}, ring_width={self.ring_width}, "
            f"noise={self.noise}, seed={self.seed})"
        )

    @classmethod
    def from_points(
        cls,
        tilt_series: TiltSeries,
        points: ArrayLike,
        radius: nm,
        ring_width: nm | None = None,
    ) -> Self:
        """Create from the 3D positions of the beads in the tomogram.

        The positions are projected to all the tilt images of the tilt series. They are
        not updated if the alignment of the tilt series is changed later.

        Parameters
        ----------
        tilt_series : TiltSeries
            Tilt series used to project the points.
        points : (N, 3) array
            (z, y, x) coordinates of the beads in nm relative to the center of the
            tomogram, same as :meth:`TiltSeries.project_points`. If the positions are in
            the coordinate system of the molecules of a :class:`BackProjectionLoader`,
            subtract ``tomogram_center`` from them (and invert z if ``tomo_hand`` is
            -1).
        radius, ring_width
            See :class:`GoldEraser`.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.size == 0:
            points = points.reshape(0, 3)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"'points' must be an (N, 3) array, got {points.shape}.")
        projected = tilt_series.project_points(points)  # (N, T, 2)
        return cls(
            tuple(projected.transpose(1, 0, 2)),
            radius=radius,
            ring_width=ring_width,
        )

    def with_noise_fill(self, seed: int) -> Self:
        """Fill the beads with noise using the given seed."""
        return replace(self, noise=True, seed=seed)

    # NOTE: `select_tilts` is not defined, so that the noise, which depends on the index
    # of the tilt, is not changed by selecting tilts.

    def __call__(
        self, image: NDArray[np.floating], index: int = 0, scale: nm = 1.0
    ) -> NDArray[np.float32]:
        """Return a new image in which the beads are erased."""
        out = np.array(image, dtype=np.float32)
        self._process_inplace(out, index, scale)
        return out

    def _process_inplace(
        self, image: NDArray[np.float32], index: int, scale: nm
    ) -> None:
        """Erase the beads in the image in place."""
        if not 0 <= index < len(self.positions):
            raise IndexError(
                f"No positions for the tilt {index} ({len(self.positions)} tilts)."
            )
        centers = self.positions[index] / scale + np.array(image.shape) // 2
        radius = self.radius / scale
        ring_width = max(self.ring_width / scale, 2.0)

        # the beads whose disks may overlap with the image
        margin = radius + 1
        inside = (centers > -margin) & (centers < np.array(image.shape) + margin)
        targets = centers[inside.all(axis=1)]
        rng = np.random.default_rng([self.seed, index]) if self.noise else None
        # The beads are processed in batches, because calling many numpy functions for
        # each bead is slow, especially in parallel threads.
        size = 2 * math.ceil(radius + ring_width) + 3
        batch_size = max(_BATCH_PIXELS // size**2, 1)
        fills = []
        for start in range(0, len(targets), batch_size):
            batch = targets[start : start + batch_size]
            fills += _fill_disks(image, centers, batch, radius, ring_width, rng)
        # the image is not modified until all the backgrounds are estimated
        for rows, cols, values in fills:
            image[rows, cols] = values


_Fill = tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]


def _fill_disks(
    image: NDArray[np.float32],
    centers: NDArray[np.float64],
    batch: NDArray[np.float64],
    radius: float,
    ring_width: float,
    rng: np.random.Generator | None,
) -> list[_Fill]:
    """Rows, columns and new values of the pixels in the disks of the beads.

    The plane ``a * dy + b * dx + c`` is fitted to the ring around each bead of
    ``batch``, excluding the disks of all the beads (``centers``). If a ring does not
    have enough pixels, it is widened. The residuals are added as noise if ``rng`` is
    given.
    """
    outer = radius + ring_width
    half = math.ceil(outer) + 1
    offsets = np.arange(-half, half + 1)
    origin = np.rint(batch).astype(np.intp)[:, :, np.newaxis] + offsets  # (N, 2, M)
    rows, cols = origin[:, 0], origin[:, 1]
    valid_y = (rows >= 0) & (rows < image.shape[0])
    valid_x = (cols >= 0) & (cols < image.shape[1])
    if len(batch) == 1:
        # the window may be much larger than the image if the ring is widened
        rows, cols = rows[valid_y][np.newaxis], cols[valid_x][np.newaxis]
        valid_y, valid_x = valid_y[valid_y][np.newaxis], valid_x[valid_x][np.newaxis]
    dy = rows - batch[:, :1]
    dx = cols - batch[:, 1:]
    dist2 = (dy**2)[:, :, np.newaxis] + (dx**2)[:, np.newaxis, :]
    disk = dist2 <= radius**2
    ring = (dist2 <= outer**2) & ~disk
    if not (valid_y.all() and valid_x.all()):
        valid = valid_y[:, :, np.newaxis] & valid_x[:, np.newaxis, :]
        disk &= valid
        ring &= valid
        rows = rows.clip(0, image.shape[0] - 1)
        cols = cols.clip(0, image.shape[1] - 1)
    # exclude the disks of the neighboring beads from the rings
    shifts = batch[:, np.newaxis] - centers
    distances2 = (shifts**2).sum(axis=2)
    for i, j in np.argwhere((distances2 > 0) & (distances2 <= (outer + radius) ** 2)):
        other_y, other_x = rows[i] - centers[j, 0], cols[i] - centers[j, 1]
        ring[i] &= np.add.outer(other_y**2, other_x**2) > radius**2

    counts = ring.sum(axis=(1, 2))
    fills = []
    enough = counts >= _MIN_RING_PIXELS
    if not enough.all():
        for i in np.flatnonzero(~enough & disk.any(axis=(1, 2))):
            if ring_width <= sum(image.shape):
                fills += _fill_disks(
                    image, centers, batch[i : i + 1], radius, ring_width * 2, rng
                )
            else:
                # almost all the pixels of the image are of the beads
                iy, ix = np.nonzero(disk[i])
                values = image[np.ix_(rows[i], cols[i])][ring[i]]
                mean = (values if values.size > 0 else image).mean(dtype=np.float64)
                fills.append((rows[i][iy], cols[i][ix], np.full(iy.size, mean)))
        disk, ring, counts = disk[enough], ring[enough], counts[enough]
        rows, cols, dy, dx = rows[enough], cols[enough], dy[enough], dx[enough]
    if len(counts) == 0:
        return fills

    # least-squares planes, by the normal equations of the normalized coordinates
    u, v = dy / outer, dx / outer
    pixels = image[rows[:, :, np.newaxis], cols[:, np.newaxis, :]]
    masked = np.where(ring, pixels, 0).astype(np.float64)
    sums_y, sums_x = masked.sum(axis=2), masked.sum(axis=1)
    counts_y, counts_x = ring.sum(axis=2), ring.sum(axis=1)
    gram = np.empty((len(counts), 3, 3))
    gram[:, 0, 0] = (counts_y * u**2).sum(axis=1)
    gram[:, 1, 1] = (counts_x * v**2).sum(axis=1)
    gram[:, 2, 2] = counts
    gram[:, 0, 1] = gram[:, 1, 0] = np.einsum("nij,ni,nj->n", ring, u, v, optimize=True)
    gram[:, 0, 2] = gram[:, 2, 0] = (counts_y * u).sum(axis=1)
    gram[:, 1, 2] = gram[:, 2, 1] = (counts_x * v).sum(axis=1)
    moments = np.stack(
        [(sums_y * u).sum(axis=1), (sums_x * v).sum(axis=1), sums_y.sum(axis=1)],
        axis=1,
    )
    # the equations are singular if the pixels are on a line
    inv = np.linalg.pinv(gram, rcond=1e-10, hermitian=True)
    coef = (inv @ moments[:, :, np.newaxis])[:, :, 0]

    def _plane(n: NDArray[np.intp], iy: NDArray[np.intp], ix: NDArray[np.intp]):
        return coef[n, 0] * u[n, iy] + coef[n, 1] * v[n, ix] + coef[n, 2]

    n, iy, ix = np.nonzero(disk)
    values = _plane(n, iy, ix)
    if rng is not None:
        residuals = pixels[ring] - _plane(*np.nonzero(ring))
        # random choice from the residuals of each bead
        first = np.cumsum(counts) - counts
        values += residuals[first[n] + rng.integers(0, counts[n])]
    fills.append((rows[n, iy], cols[n, ix], values))
    return fills
