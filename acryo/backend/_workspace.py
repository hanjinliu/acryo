from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import TYPE_CHECKING, Any, Generator

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ._api import AnyArray, Backend

# NOTE: Memory of large arrays (~1 MB) is returned to the OS every time they are deleted,
# so that every new array causes page faults. Page faults are handled one by one in a
# process, at least in Windows, which prevents the alignment tasks from running in
# parallel. Large temporary arrays should therefore be reused.


class _Workspace(threading.local):
    arrays: dict[str, NDArray[Any]] | None = None


_WORKSPACE = _Workspace()


@contextmanager
def reuse_arrays() -> Generator[None, None, None]:
    """Reuse the temporary arrays in this context.

    The arrays are not shared between threads, and are released at the end of the
    context.
    """
    if _WORKSPACE.arrays is not None:  # nested
        yield
        return
    _WORKSPACE.arrays = {}
    try:
        yield
    finally:
        _WORKSPACE.arrays = None


def temp_array(
    backend: Backend, name: str, shape: tuple[int, ...], dtype: Any
) -> NDArray[Any] | None:
    """Return an uninitialized array that can be used as the ``out`` argument.

    The content is overwritten when the array of the same name is requested next time in
    the ``reuse_arrays`` context, so it must not be returned to the user. None will be
    returned if arrays should be newly allocated, that is, out of the context or if the
    backend has its own memory pool.
    """
    arrays = _WORKSPACE.arrays
    if arrays is None or backend.name != "numpy":
        return None
    out = arrays.get(name)
    if out is None or out.shape != tuple(shape) or out.dtype != dtype:
        arrays[name] = out = np.empty(shape, dtype=dtype)
    return out


def temp_array_or_empty(
    backend: Backend, name: str, shape: tuple[int, ...], dtype: Any
) -> AnyArray[Any]:
    """Same as ``temp_array`` but always returns an array."""
    out = temp_array(backend, name, shape, dtype)
    if out is None:
        return backend.empty(shape, dtype)
    return out  # type: ignore
