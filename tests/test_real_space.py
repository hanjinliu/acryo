import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from acryo import BackProjectionLoader, Molecules
from acryo.projection import GoldEraser, TiltImagePreprocessor, TiltSeries

SHAPE = (120, 141)
SCALE = 0.5


def _background(shape=SHAPE, seed=0, noise=1.0) -> np.ndarray:
    """A tilted plane with noise."""
    yy, xx = np.indices(shape)
    rng = np.random.default_rng(seed)
    image = 100 + 0.1 * yy - 0.05 * xx + rng.normal(scale=noise, size=shape)
    return image.astype(np.float32)


def _disk(center_nm, radius_nm, shape=SHAPE, scale=SCALE) -> np.ndarray:
    """Pixels within the radius from the position relative to the image center."""
    yy, xx = np.indices(shape)
    cy, cx = np.asarray(center_nm) / scale + np.array(shape) // 2
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= (radius_nm / scale) ** 2


def test_processes_are_applied_in_order_to_the_raw_image():
    calls = []

    def _add(image, index, scale):
        calls.append(("add", image.shape, index, scale))
        return image + np.arange(image.shape[1]) ** 2

    def _multiply(image, index, scale):
        calls.append(("multiply", image.shape, index, scale))
        return image * 3.0

    image = _background((64, 80))
    original = image.copy()
    base = TiltImagePreprocessor(normalize=False, padding=8)
    pre = base.with_real_space_processes(_add).with_real_space_processes(_multiply)
    assert base.real_space_processes == ()
    assert pre.real_space_processes == (_add, _multiply)
    expected = (image + np.arange(80) ** 2) * 3.0
    for binsize in [1, 2, 4]:  # binned in real space by 4
        calls.clear()
        out = pre(image, index=3, scale=SCALE, binsize=binsize)
        # called with the image and the pixel size before binning
        assert calls == [
            ("add", (64, 80), 3, SCALE),
            ("multiply", (64, 80), 3, SCALE),
        ]
        assert out.dtype == np.float32
        assert_allclose(out, base(expected, binsize=binsize), atol=2e-2)
    assert_array_equal(image, original)


def test_process_cannot_break_the_input():
    def _inplace(image, index, scale):
        image[:] = 0
        return image

    image = _background((32, 32))
    original = image.copy()
    with pytest.raises(ValueError, match="read-only"):
        TiltImagePreprocessor().with_real_space_processes(_inplace)(image)
    assert_array_equal(image, original)
    assert image.flags.writeable
    with pytest.raises(ValueError, match="changed the shape"):
        TiltImagePreprocessor().with_real_space_processes(lambda x, i, s: x[1:])(image)


def test_select_tilts_of_processes():
    calls = []

    def _process(image, index, scale):
        calls.append(index)
        return image

    class _Selectable:
        def __init__(self, values):
            self.values = values

        def __call__(self, image, index, scale):
            return image + self.values[index]

        def select_tilts(self, indices):
            return _Selectable([self.values[i] for i in indices])

    pre = TiltImagePreprocessor().with_real_space_processes(
        _process, _Selectable([0, 1, 2, 3])
    )
    selected = pre.select_tilts([3, 1])
    generic, selectable = selected.real_space_processes
    assert selectable.values == [3, 1]
    image = _background((32, 32))
    selected(image, index=0)
    selected(image, index=1)
    selected.select_tilts([1])(image, index=0)
    assert calls == [3, 1, 1]


def test_erase_gold():
    background = _background()
    beads = np.array([[0.0, 0.0], [-15.3, 20.1], [12.2, -18.7]])
    image = background.copy()
    for bead in beads:
        image[_disk(bead, 3.0)] -= 80.0
    original = image.copy()
    out = GoldEraser([beads], 4.0, None, noise=True)(image, 0, SCALE)
    assert out.dtype == np.float32
    assert_array_equal(image, original)
    erased = np.zeros(SHAPE, dtype=bool)
    plane = _background(noise=0.0)
    for bead in beads:
        disk = _disk(bead, 4.0)
        erased |= disk
        # same mean and variance as the background
        residual = (out - plane)[disk]
        assert abs(residual.mean()) < 0.4
        assert 0.8 < residual.std() < 1.2
    assert_array_equal(out[~erased], image[~erased])


def test_erase_gold_without_noise():
    plane = _background(noise=0.0)
    beads = np.array([[3.1, -4.2], [6.0, -2.0]])  # the disks overlap
    image = plane.copy()
    for bead in beads:
        image[_disk(bead, 2.0)] = 0.0
    eraser = GoldEraser([beads], radius=2.5, ring_width=1.5)
    # the other bead is not used to estimate the background
    assert_allclose(eraser(image, 0, SCALE), plane, atol=1e-3)


def _erase_one_by_one(image, beads, radius, ring_width) -> np.ndarray:
    """Erase gold by fitting a plane to the ring around each bead."""
    yy, xx = np.indices(image.shape)
    is_gold = np.any([_disk(b, radius, image.shape) for b in beads], axis=0)
    out = image.copy()
    for bead in beads:
        disk = _disk(bead, radius, image.shape)
        ring = _disk(bead, radius + ring_width, image.shape) & ~is_gold
        design = np.stack([yy, xx, np.ones(image.shape)], axis=-1)
        coef = np.linalg.lstsq(design[ring], image[ring].astype(float), rcond=None)[0]
        out[disk] = design[disk] @ coef
    return out


@pytest.mark.parametrize("batch_pixels", [1, 5000, 2**18])
def test_batches_same_as_one_by_one(monkeypatch, batch_pixels):
    from acryo.projection import _real_space

    monkeypatch.setattr(_real_space, "_BATCH_PIXELS", batch_pixels)
    image = _background()
    rng = np.random.default_rng(3)
    # some of the disks overlap with each other or with the edges of the image
    beads = rng.uniform(-0.5, 0.5, size=(25, 2)) * np.array(SHAPE) * SCALE
    eraser = GoldEraser([beads], radius=2.2, ring_width=2.0)
    expected = _erase_one_by_one(image, beads, 2.2, 2.0)
    out = eraser(image, 0, SCALE)
    assert_allclose(out, expected, rtol=1e-5)
    assert_array_equal(out == image, expected == image)
    # the noise does not depend on the batches
    noise = eraser.with_noise_fill(0)(image, 0, SCALE) - out
    assert np.all(noise[out == image] == 0)
    assert 0.8 < noise[out != image].std() < 1.2


def test_overwrite():
    image = _background((64, 80))
    original = image.copy()
    eraser = GoldEraser([np.zeros((1, 2))] * 2, radius=3.0, ring_width=None)
    pre = TiltImagePreprocessor(padding=8).with_real_space_processes(eraser)
    expected = pre(image, 1, SCALE)
    assert_array_equal(image, original)
    # read-only images are never overwritten
    image.setflags(write=False)
    assert_array_equal(pre(image, 1, SCALE, overwrite=True), expected)
    assert_array_equal(image, original)
    # also available after selecting tilts
    image = original.copy()
    out = pre.select_tilts([1])(image, 0, SCALE, overwrite=True)
    assert_array_equal(out, expected)
    assert_array_equal(image, eraser(original, 1, SCALE))

    # arrays returned by other processes may be kept by them
    kept = original + 1

    def _return_kept(image, index, scale):
        return kept

    pre = TiltImagePreprocessor(padding=8).with_real_space_processes(
        _return_kept, eraser
    )
    pre(original.copy(), 1, SCALE, overwrite=True)
    assert_array_equal(kept, original + 1)


def test_erase_gold_at_edges():
    plane = _background(noise=0.0)
    half = np.array(SHAPE) * SCALE / 2
    # at the corner, across the edge and outside of the image
    beads = np.array([-half, [half[0] + 1.0, 0.0], [0.0, half[1] + 50.0]])
    image = plane.copy()
    for bead in beads:
        image[_disk(bead, 3.0)] = 0.0
    eraser = GoldEraser([beads], radius=3.0, ring_width=None)
    assert_allclose(eraser(image, 0, SCALE), plane, atol=1e-3)


def test_erase_gold_in_cluster():
    # the ring of the bead at the center is filled with the other beads
    plane = _background(noise=0.0)
    coords = np.arange(-3, 4) * 2.5
    beads = np.stack(np.meshgrid(coords, coords), axis=-1).reshape(-1, 2)
    image = plane.copy()
    for bead in beads:
        image[_disk(bead, 2.0)] = 0.0
    eraser = GoldEraser([beads], radius=2.0, ring_width=None)
    assert_allclose(eraser(image, 0, SCALE), plane, atol=1e-2)
    # no background at all
    out = GoldEraser([[[0.0, 0.0]]], 1000.0, None)(image, 0, SCALE)
    assert_allclose(out, image.mean(), rtol=1e-4)


def test_noise_is_reproducible():
    image = _background()
    beads = [np.zeros((1, 2))] * 3
    eraser = GoldEraser(beads, 4.0, None).with_noise_fill(0)
    out = [eraser(image, t, SCALE) for t in range(3)]
    assert_array_equal(eraser(image, 1, SCALE), out[1])
    assert not np.allclose(out[0], out[1])
    assert not np.allclose(eraser.with_noise_fill(1)(image, 1, SCALE), out[1])
    # not changed by selecting tilts
    pre = TiltImagePreprocessor().with_real_space_processes(eraser)
    selected = pre.select_tilts([2, 1])
    assert_array_equal(selected(image, 1, SCALE), pre(image, 1, SCALE))


def test_invalid_gold_eraser():
    with pytest.raises(ValueError):
        GoldEraser([np.zeros((1, 2))], radius=0.0, ring_width=None)
    with pytest.raises(ValueError):
        GoldEraser([np.zeros((1, 2))], radius=1.0, ring_width=0.0)
    with pytest.raises(ValueError):
        GoldEraser([np.zeros((1, 3))], radius=1.0, ring_width=None)
    with pytest.raises(ValueError):
        GoldEraser([[[np.nan, 0.0]]], radius=1.0, ring_width=None)
    eraser = GoldEraser([[]], radius=1.0, ring_width=None)
    image = _background()
    assert_array_equal(eraser(image, 0, SCALE), image)
    for index in [1, -1]:
        with pytest.raises(IndexError):
            eraser(image, index, SCALE)


def _gold_tilt_series(path, points, gold) -> TiltSeries:
    mrcfile = pytest.importorskip("mrcfile")
    angles = np.arange(-40.0, 61.0, 5.0)
    rng = np.random.default_rng(0)
    ts = TiltSeries(
        tilt_angles=angles,
        tilt_axis_angle=85.0,
        sample_translations=rng.normal(scale=1.0, size=(angles.size, 2)),
        scale=SCALE,
        image_path=path,
    )
    images = np.zeros((angles.size, *SHAPE), dtype=np.float32)
    yy, xx = np.indices(SHAPE)
    for proj in ts.project_points(points) / SCALE + np.array(SHAPE) // 2:
        for t, (py, px) in enumerate(proj):
            images[t] -= np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / 4.5)
    for proj in ts.project_points(gold):
        for t, center in enumerate(proj):
            images[t][_disk(center, 2.0)] = -50.0
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(images)
    return ts


def test_erase_gold_in_loader(tmp_path):
    points = np.array([[0.0, 0.0, 0.0], [3.0, -12.0, 14.0]])
    gold = np.array([[-6.0, 9.0, 8.0], [5.0, -3.0, -16.0]])
    ts = _gold_tilt_series(tmp_path / "gold.mrc", points, gold)
    clean = _gold_tilt_series(tmp_path / "clean.mrc", points, np.zeros((0, 3)))
    eraser = GoldEraser.from_points(ts, gold, radius=2.5)
    assert len(eraser.positions) == ts.ntilts
    assert_allclose(eraser.positions[2], ts.project_points(gold)[:, 2])
    assert GoldEraser.from_points(ts, [], radius=2.5).positions[0].shape == (0, 2)
    plain = TiltImagePreprocessor(normalize=False)
    preprocess = plain.with_real_space_processes(eraser)
    mole = Molecules(points)
    kwargs = {"output_shape": (13, 13, 13)}

    def _average(ts, preprocess, excluded=()):
        loader = BackProjectionLoader(ts, mole, preprocess=preprocess, **kwargs)
        if len(excluded) > 0:
            loader = loader.exclude_tilts(excluded)
        return loader.average()

    for excluded in [(), [0, 5]]:
        expected = _average(clean, plain, excluded)
        err_raw = np.abs(_average(ts, plain, excluded) - expected).max()
        err_erased = np.abs(_average(ts, preprocess, excluded) - expected).max()
        assert err_erased < 0.1 * err_raw
