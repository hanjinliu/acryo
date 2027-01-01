"""Cumulative dose and acquisition order of tilt series from the .mdoc files of SerialEM."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Iterable
import warnings

import numpy as np
from numpy.typing import NDArray

# Tolerance of the tilt angles (degree) to find the section of each view. The raw tilt
# angles are usually copied from the .mdoc file, but may be rounded.
_ANGLE_TOLERANCE = 0.3

_SECTION = re.compile(r"\[\s*(\w+)\s*=\s*(.*?)\s*\]")
_DATETIME = re.compile(r"(\d+)-([A-Za-z]{3})-(\d+)\s+(\d+):(\d+):(\d+)")
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


class MdocError(ValueError):
    """The dose or the acquisition order cannot be read from the .mdoc file."""


def read_mdoc_dose(
    stack_path: Path,
    directories: Iterable[Path],
    *,
    mdoc: str | Path | None,
    tilt_angles: NDArray[np.float64],
    indices: NDArray[np.integer],
    nimages: int | None = None,
) -> tuple[NDArray[np.float64] | None, NDArray[np.intp] | None]:
    """Read the cumulative dose and the acquisition order from the .mdoc file.

    The cumulative dose before each view and the 0-based acquisition order of each view
    are returned. Each of them is None if it is not recorded in the file. If ``mdoc`` is
    not given, both are None if the file is not found, or with a warning if the views
    are not found in the file.

    Parameters
    ----------
    stack_path : Path
        Path to the stack of the tilt images, whose name is used to find the file.
    directories : iterable of Path
        Directories to find the file.
    mdoc : str or Path, optional
        The .mdoc file, relative to the first directory.
    tilt_angles : (T,) array
        Tilt angles of the views.
    indices : (T,) array of int
        Indices of the views in the stack.
    nimages : int, optional
        Number of the images in the stack. If given, ``tilt_angles`` may differ from
        those of the file by a constant offset.
    """
    directories = list(directories)
    if mdoc is not None:
        file = directories[0] / mdoc
        if not file.exists():
            raise FileNotFoundError(f"{file} is not found.")
    elif (file := _find_mdoc(stack_path, directories)) is None:
        return None, None
    sections = _read_sections(file)
    order = _acquisition_order(sections)
    dose = _prior_dose(sections, file, order)
    if dose is None and order is None:
        if mdoc is not None:
            raise MdocError(
                f"Neither the dose nor the acquisition time is found in {file}."
            )
        return None, None
    try:
        matched = _match_sections(sections, file, tilt_angles, indices, nimages)
    except MdocError as e:
        if mdoc is not None:
            raise
        warnings.warn(
            f"{e} The cumulative dose and the acquisition order are not read.",
            UserWarning,
            stacklevel=3,
        )
        return None, None
    return (
        dose[matched] if dose is not None else None,
        order[matched] if order is not None else None,
    )


def _find_mdoc(stack_path: Path, directories: Iterable[Path]) -> Path | None:
    """Find the .mdoc file of the stack ("X.mrc.mdoc" for "X.mrc").

    If not found, the first .mdoc file in the directories is used.
    """
    directories = list(dict.fromkeys(directories))
    for directory in directories:
        if (file := directory / f"{stack_path.name}.mdoc").exists():
            return file
    for directory in directories:
        if files := sorted(directory.glob("*.mdoc")):
            return files[0]
    return None


def _read_sections(file: Path) -> dict[int, dict[str, str]]:
    """Read the sections of the images by their Z values."""
    sections: dict[int, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("["):
            current = None
            if (m := _SECTION.match(line)) and m.group(1) == "ZValue":
                current = sections.setdefault(int(m.group(2)), {})
        elif current is not None and "=" in line:
            key, value = line.split("=", 1)
            current[key.strip()] = value.strip()
    return sections


def _column(sections: dict[int, dict[str, str]], key: str) -> NDArray | None:
    """Values of all the sections, or None if any of them is missing."""
    try:
        return np.array([float(s[key]) for s in sections.values()])
    except (KeyError, ValueError):
        return None


def _acquisition_order(sections: dict[int, dict[str, str]]) -> NDArray[np.intp] | None:
    """0-based order of the acquisition of each section, or None if unknown."""
    times = [_parse_datetime(s.get("DateTime", "")) for s in sections.values()]
    if not times or any(t is None for t in times):
        return None
    order = np.empty(len(times), dtype=np.intp)
    order[sorted(range(len(times)), key=times.__getitem__)] = np.arange(len(times))  # type: ignore
    return order


def _prior_dose(
    sections: dict[int, dict[str, str]], file: Path, order: NDArray[np.intp] | None
) -> NDArray[np.float64] | None:
    """Cumulative dose before each section, or None if not recorded.

    The dose is 0 in the file if it is not calibrated in SerialEM.
    """
    prior = _column(sections, "PriorRecordDose")
    if prior is not None and np.any(prior > 0):
        return prior
    dose = _column(sections, "ExposureDose")
    if dose is None or not np.any(dose > 0):
        return None
    if order is None:
        warnings.warn(
            f"The cumulative dose is not read because the acquisition time (DateTime) "
            f"is unknown in {file}.",
            UserWarning,
            stacklevel=4,
        )
        return None
    before = np.cumsum(dose[np.argsort(order)])
    return before[order] - dose


def _parse_datetime(value: str) -> datetime | None:
    """Parse "dd-Mon-yy  hh:mm:ss" (or yyyy) independently of the locale."""
    if (m := _DATETIME.match(value)) is None or m.group(2).lower() not in _MONTHS:
        try:
            return datetime.strptime(value, "%d-%b-%y %H:%M:%S")
        except ValueError:
            return None
    day, year, hour, minute, second = (int(m.group(i)) for i in (1, 3, 4, 5, 6))
    month = _MONTHS.index(m.group(2).lower()) + 1
    try:
        return datetime(
            year + 2000 if year < 100 else year, month, day, hour, minute, second
        )
    except ValueError:
        return None


def _match_sections(
    sections: dict[int, dict[str, str]],
    file: Path,
    tilt_angles: NDArray[np.float64],
    indices: NDArray[np.integer],
    nimages: int | None,
) -> NDArray[np.intp]:
    """Find the section of each view by the tilt angles.

    The order of the sections may be different from that of the stack, which is often
    sorted again after motion correction, and some images may have been removed.
    """
    angles = _column(sections, "TiltAngle")
    if angles is None:
        raise MdocError(f"The tilt angles are not found in {file}.")
    tilt_angles = np.asarray(tilt_angles, dtype=np.float64)
    indices = np.asarray(indices)
    nsections = len(angles)
    if indices.max() < nsections:
        # the same order as the stack, which is also valid for duplicated angles
        order = np.argsort(list(sections))[indices]
        if np.all(np.abs(angles[order] - tilt_angles) < _ANGLE_TOLERANCE):
            return order
        if nimages == nsections:
            ascending = np.argsort(angles, kind="stable")
            for candidate in [order, ascending[indices], ascending[::-1][indices]]:
                diff = angles[candidate] - tilt_angles
                if np.all(np.abs(diff - np.median(diff)) < _ANGLE_TOLERANCE):
                    return candidate
    close = np.abs(angles - tilt_angles[:, np.newaxis]) < _ANGLE_TOLERANCE
    order = np.argmax(close, axis=1)
    if np.any(close.sum(axis=1) != 1) or len(np.unique(order)) != len(order):
        raise MdocError(
            f"The tilt angles in {file} do not match those of the tilt series uniquely."
        )
    return order
