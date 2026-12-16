import numpy as np
from numpy.testing import assert_allclose
import pytest
from acryo import pipe, _utils
from acryo.backend import Backend
import tempfile
from pathlib import Path


def test_rescale():
    @pipe.provider_function
    def fn(scale: float, value=1.0):
        n = int(10 * scale)
        img = np.full((n, n, n), value)
        return img

    out = fn(2.0)(1.0)
    assert out.shape == (10, 10, 10)
    out = fn(2.0)(2.0)
    assert out.shape == (20, 20, 20)


def test_basic_calculation():
    @pipe.provider_function
    def f0(scale: float, value=0):
        return np.full((2, 2, 2), value)

    assert np.all((f0(1) + f0(2))(0.1) == 3)
    assert np.all((f0(1) - f0(2))(0.1) == -1)
    assert np.all((f0(1) * f0(2))(0.1) == 2)
    assert np.all((f0(1) / f0(2))(0.1) == 0.5)


PDB_TEXT = """
HEADER    SOME HEADER
TITLE     SOME PROTEIN
ATOM      1  N   ASP A   3      -1.748   0.194   0.277  1.00100.00           N
ATOM      2  CA  ASP A   3      -0.438  -0.361   0.725  1.00100.00           C
ATOM      3  C   ASP A   3      -0.186  -0.101   2.209  1.00100.00           C
ATOM      4  O   ASP A   3       0.628  -0.783   2.826  1.00100.00           O
ATOM      5  CB  ASP A   3       0.713   0.233  -0.097  1.00100.00           C
ATOM      6  CG  ASP A   3       0.421   0.261  -1.589  1.00100.00           C
ATOM      7  OD1 ASP A   3      -0.036  -0.766  -2.138  1.00100.00           O
ATOM      8  OD2 ASP A   3       0.645   1.322  -2.211  1.00100.00           O
"""


def test_readers():
    import tifffile
    import mrcfile

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        tifffile.imwrite(tmpdir / "test.tif", np.ones((10, 10, 10), dtype=np.float32))
        mrcfile.new(tmpdir / "test.mrc", np.ones((10, 10, 10), dtype=np.float32))
        (tmpdir / "test.pdb").write_text(PDB_TEXT)
        pipe.from_file(tmpdir / "test.tif")(0.5)
        pipe.from_file(tmpdir / "test.mrc")(0.6)
        pipe.from_pdb(tmpdir / "test.pdb")(0.7)
        pipe.from_array(np.ones((10, 10, 10)), original_scale=0.6)(0.7)
        pipe.from_arrays(
            [np.ones((10, 10, 10)), np.ones((8, 8, 8))], original_scale=0.6
        )(0.7)
        pipe.from_atoms(np.array([[0, 0, 1], [1, 0, 0]]))(0.4)
        pipe.from_gaussian((9, 9, 9))(0.5)


def _gaussian_blob(
    shape, scale, sigma=(0.8, 0.8, 0.8), shift=(-0.9, 0.3, 1.2)
) -> np.ndarray:
    """A Gaussian blob, which can be sampled exactly at any scale."""
    profiles = []
    for size, sg, c in zip(shape, sigma, shift):
        x = (np.arange(size) - (size - 1) / 2) * scale
        profiles.append(np.exp(-0.5 * ((x - c) / sg) ** 2))
    return np.einsum("i,j,k->ijk", *profiles).astype(np.float32)


@pytest.mark.parametrize(
    "size, original_scale, scale, size_out",
    [
        (80, 0.1, 0.5, 16),  # shrink
        (83, 0.1, 0.5, 17),  # shrink, output size is rounded up
        (87, 0.1, 0.5, 17),  # shrink, output size is rounded down
        (24, 0.4, 0.25, 38),  # enlarge, output size is rounded down
    ],
)
def test_rescaled_image_has_correct_size(size, original_scale, scale, size_out):
    import mrcfile

    img = _gaussian_blob((size,) * 3, original_scale)
    expected = _gaussian_blob((size_out,) * 3, scale)

    out = pipe.from_array(img, original_scale=original_scale)(scale)
    assert out.dtype == np.float32
    assert_allclose(out, expected, atol=2e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.mrc"
        with mrcfile.new(path, img) as mrc:
            mrc.voxel_size = original_scale * 10
        assert_allclose(pipe.from_file(path)(scale), expected, atol=2e-3)


def test_from_gaussian():
    out = pipe.from_gaussian((9, 9, 9), sigma=1.0)(0.5)
    expected = _gaussian_blob((18, 18, 18), 0.5, sigma=(1, 1, 1), shift=(0, 0, 0))
    assert_allclose(out, expected, atol=1e-6)

    # anisotropic, off-center and the size in pixel is rounded
    sigma = (0.8, 1.2, 1.6)
    shift = (0.5, -1.0, 0.25)
    out = pipe.from_gaussian((6, 7.5, 9.2), sigma=sigma, shift=shift)(0.5)
    expected = _gaussian_blob((12, 15, 18), 0.5, sigma=sigma, shift=shift)
    assert_allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("shape", [(8, 8, 8), (9, 9, 9), (8, 10, 9), (9, 7, 8)])
def test_filters_keep_shape(shape):
    img = np.random.default_rng(0).normal(size=shape).astype(np.float32)

    low = np.fft.ifftn(_utils.lowpass_filter_ft(img, 0.2)).real
    assert_allclose(pipe.lowpass_filter(0.2)(img, 0.5), low, atol=1e-5)
    high = np.fft.ifftn(_utils.highpass_filter_ft(img, 0.2)).real
    assert_allclose(pipe.highpass_filter(0.2)(img, 0.5), high, atol=1e-5)

    backend = Backend()
    out = backend.asnumpy(backend.lowpass_filter(img, 0.2))
    assert_allclose(out, low, atol=1e-5)


@pytest.mark.parametrize("size", [20, 21])
def test_center_by_mass(size):
    img = _gaussian_blob((size,) * 3, 0.5, shift=(-0.9, 0.3, 1.2))
    expected = _gaussian_blob((size,) * 3, 0.5, shift=(0, 0, 0))
    assert_allclose(pipe.center_by_mass()(img, 0.5), expected, atol=5e-3)


def test_converters():
    cbm = pipe.center_by_mass()
    cbm(np.ones((10, 10, 10)), scale=0.5)
    cl = pipe.closing(1.0)
    cl(np.ones((10, 10, 10)), scale=0.5)

    cbm > cl
    cbm >= cl
    cbm > 0.5
    cbm >= 0.5
    cbm < cl
    cbm <= cl
    cbm < 0.5
    cbm <= 0.5
    cbm == cl
    cbm == 1
    cbm != cl
    cbm != 1
    cbm / 2
    cbm * 2
    cbm - cl
    -cbm

    pipe.dilation(1.0)(np.ones((10, 10, 10)), scale=0.5)
    pipe.gaussian_smooth(0.9)(np.ones((10, 10, 10)), scale=0.5)
    pipe.lowpass_filter(0.2)(np.ones((10, 10, 10)), scale=0.5)
    pipe.highpass_filter(0.2)(np.ones((10, 10, 10)), scale=0.5)
    pipe.gaussian_filter(sigma=1.0)(np.ones((10, 10, 10)), scale=0.5)
    pipe.soft_otsu()(np.ones((10, 10, 10)), scale=0.5)
