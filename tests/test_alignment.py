from typing import TYPE_CHECKING
from timeit import default_timer
from contextlib import contextmanager

import numpy as np
from numpy.testing import assert_allclose
import polars as pl
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
from acryo import BatchLoader, SubtomogramLoader, Molecules, pipe
from acryo.alignment import (
    PCCAlignment,
    NCCAlignment,
    ZNCCAlignment,
    BaseAlignmentModel,
    AlignmentResult,
)
from acryo._rotation import rotate, euler_to_quat
from acryo.testing import TomogramGenerator, spiral
from acryo._typed_scipy import shift as ndi_shift
import pytest

if TYPE_CHECKING:
    from acryo.alignment._base import TomographyInput


@contextmanager
def measure_time(desc):
    t0 = default_timer()
    yield
    print(f"{desc}: {default_timer() - t0:.3f} s")


@pytest.mark.parametrize("alignment_model", [ZNCCAlignment, NCCAlignment, PCCAlignment])
@pytest.mark.parametrize("rotations", [None, ((25, 25), (25, 25), (25, 25))])
def test_run(alignment_model: type[BaseAlignmentModel], rotations):
    scale = 0.32
    temp = spiral()
    gen = TomogramGenerator(
        temp, grid_shape=(3, 3), noise_sigma=0.1, rotations=rotations
    )
    tomo = gen.get_tomogram()
    mole = gen.sample_molecules(max_distance=1.0, scale=scale)
    loader = SubtomogramLoader(tomo, mole, order=0, scale=scale).copy()
    repr(loader)
    len(loader)
    with measure_time(alignment_model.__name__):
        out = loader.align(
            template=temp,
            max_shifts=1.2,
            alignment_model=alignment_model,
            rotations=rotations,
            tilt=(-60, 60),
        )
    ave = out.average()
    coef = np.corrcoef(ave.ravel(), temp.ravel())
    assert coef[0, 1] > 0.75  # check results are well aligned


scale = 0.32
temp = spiral()
temp_shape: tuple[int, int, int] = temp.shape  # type: ignore
gen = TomogramGenerator(temp, grid_shape=(3, 3), noise_sigma=0.5)
tomo = gen.get_tomogram()
mole = gen.sample_molecules(max_distance=0.1, scale=scale)


def test_fsc():
    loader = SubtomogramLoader(
        tomo, mole, order=0, scale=scale, output_shape=temp_shape
    )
    loader.fsc()
    loader.fsc(mask=(temp > np.mean(temp)).astype(np.float32))


@pytest.mark.parametrize("shift", [[1, 2, 2], [-4, 3, 2]])
@pytest.mark.parametrize("rot", [[15, 0, 15], [-15, 15, 15], [0, 0, -15]])
@pytest.mark.parametrize("alignment_model", [ZNCCAlignment, NCCAlignment, PCCAlignment])
def test_fit(shift, rot, alignment_model: "type[TomographyInput]"):
    rotations = ((15, 15), (15, 15), (15, 15))
    model = alignment_model(temp, rotations=rotations)
    temp_transformed = temp * 4 + np.mean(temp)  # linear transformation to input image
    img = ndi_shift(rotate(temp_transformed, rot, cval=np.min), shift=shift)
    with measure_time(alignment_model.__name__):
        imgout, result = model.fit(img, (5, 5, 5))
    assert_allclose(result.quat, euler_to_quat(rot))
    coef = np.corrcoef(imgout.ravel(), temp.ravel())
    assert coef[0, 1] > 0.95  # check results are well aligned
    assert_allclose(result.shift, shift)


@pytest.mark.parametrize("shift", [[1, 1, 2], [-4, 3, 2]])
@pytest.mark.parametrize("alignment_model", [ZNCCAlignment, NCCAlignment, PCCAlignment])
def test_fit_without_rotation(shift, alignment_model: "type[TomographyInput]"):
    model = alignment_model(temp, rotations=((0, 0), (0, 0), (0, 0)))
    temp_transformed = temp * 4 + np.mean(temp)  # linear transformation to input image
    img = ndi_shift(temp_transformed, shift=shift)
    with measure_time(alignment_model.__name__):
        imgout, result = model.fit(img, (5, 5, 5))
    assert_allclose(result.quat, np.array([0, 0, 0, 1]))
    coef = np.corrcoef(imgout.ravel(), temp.ravel())
    assert coef[0, 1] > 0.95  # check results are well aligned
    assert_allclose(result.shift, shift)


@pytest.mark.parametrize("shift", [[1, 2, 2], [-4, 3, 2]])
@pytest.mark.parametrize("alignment_model", [ZNCCAlignment, NCCAlignment, PCCAlignment])
@pytest.mark.parametrize("upsample", [1, 2])
def test_landscape(shift, alignment_model: "type[TomographyInput]", upsample):
    model = alignment_model(temp)
    temp_transformed = temp * 4 + np.mean(temp)  # linear transformation to input image
    img = ndi_shift(temp_transformed, shift=shift)
    with measure_time(alignment_model.__name__):
        lnd = model.landscape(img, (5, 5, 5), upsample=upsample)
    assert lnd.shape == (10 * upsample + 1,) * 3
    maxima = np.unravel_index(np.argmax(lnd), lnd.shape)
    assert_allclose((np.array(maxima) - 5 * upsample) / upsample, shift)


@pytest.mark.parametrize("shift", [[1.2, 2.4, 4.8], [-4.4, 3.4, 2.2], [0.2, -0.4, 0.6]])
@pytest.mark.parametrize("max_shift", [5.0, 5.3, 5.8])
def test_landscape_float_max_shift(shift, max_shift: float):
    model = ZNCCAlignment(temp)
    upsample = 5
    temp_transformed = temp * 4 + np.mean(temp)  # linear transformation to input image
    img = ndi_shift(temp_transformed, shift=shift)
    with measure_time(ZNCCAlignment.__name__):
        lnd = model.landscape(img, (max_shift, max_shift, max_shift), upsample=upsample)
    maxima = np.unravel_index(np.argmax(lnd), lnd.shape)
    center = (np.array(lnd.shape) - 1) / 2
    assert_allclose((np.array(maxima) - center) / upsample, shift)


def _two_blobs(shape, shift):
    zz, yy, xx = np.indices(shape)
    c = np.array(shape) / 2 + np.array(shift)
    img = np.exp(-((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) / 12)
    img += 0.5 * np.exp(
        -((zz - c[0] + 5) ** 2 + (yy - c[1] - 6) ** 2 + (xx - c[2] + 4) ** 2) / 6
    )
    return img.astype(np.float32)


@pytest.mark.parametrize(
    "shift, max_shifts, expected",
    [
        ((1.7, -1.7, 0.3), (2, 2, 2), (1.7, -1.7, 0.3)),
        ((-1.7, 1.7, -0.3), (2, 2, 2), (-1.7, 1.7, -0.3)),
        ((1.75, -1.25, 0.0), (1.8, 1.3, 1.0), (1.75, -1.25, 0.0)),
        ((-1.75, 1.25, 0.0), (1.8, 1.3, 1.0), (-1.75, 1.25, 0.0)),
        ((2.6, -2.6, 0.0), (2, 2, 2), (2.0, -2.0, 0.0)),
    ],
)
def test_subpixel_pcc_at_max_shifts(shift, max_shifts, expected):
    # sub-pixel shifts must be correct and within max_shifts on both sides
    from acryo.backend import NUMPY_BACKEND
    from acryo.backend._pcc import subpixel_pcc

    shape = (32, 33, 34)
    ref = _two_blobs(shape, (0, 0, 0))
    img = _two_blobs(shape, shift)
    out, _ = subpixel_pcc(
        np.fft.fftn(img), np.fft.fftn(ref), 20, max_shifts, NUMPY_BACKEND
    )
    assert_allclose(out, expected, atol=0.051)
    assert all(np.abs(out) <= np.asarray(max_shifts) + 1e-4)


def test_with_params():
    model = ZNCCAlignment.with_params(
        rotations=((15, 15), (15, 15), (15, 15)), cutoff=0.4
    )
    assert model.quaternions.shape == (27, 4)
    assert type(model(temp)) is ZNCCAlignment


@pytest.mark.parametrize("alignment_model", [ZNCCAlignment, NCCAlignment, PCCAlignment])
def test_score(alignment_model):
    loader = SubtomogramLoader(
        tomo, mole, order=0, scale=scale, output_shape=temp_shape
    )
    loader.score([temp], alignment_model=alignment_model)
    loader.binning(2).score([temp], alignment_model=alignment_model)


@pytest.mark.parametrize("upsample", [1, 2])
def test_landscape_in_loader(upsample):
    loader = SubtomogramLoader(
        tomo, mole, order=0, scale=scale, output_shape=temp_shape
    )
    mask = temp > np.mean(temp)
    arr: np.ndarray = loader.construct_landscape(
        temp,
        mask=mask.astype(np.float32),
        upsample=upsample,
        max_shifts=[1.0, 1.0, 1.0],
    ).compute()
    assert arr.shape == (
        len(mole),
        6 * upsample + 1,
        6 * upsample + 1,
        6 * upsample + 1,
    )


@pytest.mark.parametrize("upsample", [1, 2])
def test_landscape_in_loader_with_rotation(upsample):
    loader = SubtomogramLoader(
        tomo, mole, order=0, scale=scale, output_shape=temp_shape
    )
    mask = temp > np.mean(temp)
    arr: np.ndarray = loader.construct_landscape(
        temp,
        mask=mask.astype(np.float32),
        upsample=upsample,
        max_shifts=1.0,
        rotations=((15, 15), (15, 15), (15, 15)),
    ).compute()
    assert arr.shape == (
        len(mole),
        27,
        6 * upsample + 1,
        6 * upsample + 1,
        6 * upsample + 1,
    )


def test_em_classification():
    loader = SubtomogramLoader(
        tomo, mole, order=0, scale=scale, output_shape=temp_shape
    )
    mask = temp > np.mean(temp)
    avgs = loader.average_split(n_split=2)
    for result in loader.iter_classify_em(avgs, mask.astype(np.float32), max_niter=2):
        assert len(result.class_templates) == 2
        assert result.probs.shape == (len(mole), 2)


def test_load_functions():
    loader = SubtomogramLoader(tomo, mole, order=0, scale=scale, output_shape=(3, 3, 3))
    for subtomo in loader.load_iter():
        assert subtomo.shape == (3, 3, 3)
    assert loader.load(1).shape == (3, 3, 3)
    assert loader.load(slice(2, 4)).shape == (2, 3, 3, 3)
    assert loader.load([1, 4]).shape == (2, 3, 3, 3)


def test_multi_align():
    from acryo import TomogramSimulator, Molecules

    sim = TomogramSimulator(scale=1)
    img0 = np.zeros((9, 9, 9), dtype=np.float32)
    img0[3:5, 3:5, 3:5] = 1
    img1 = np.zeros((9, 9, 9), dtype=np.float32)
    for sl in [
        (4, 4, 4),
        (3, 4, 4),
        (4, 3, 4),
        (4, 4, 3),
        (5, 4, 4),
        (4, 5, 4),
        (4, 4, 5),
    ]:
        img1[sl] = 1

    sim.add_molecules(Molecules([[10, 15, 15], [10, 35, 15]]), img0)
    sim.add_molecules(Molecules([[10, 15, 35]]), img1)

    tomo = sim.simulate((20, 50, 50))
    mole = Molecules([[10, 15, 15], [10, 15, 35], [10, 35, 15]]).translate(
        [[0, 1, 0], [1, 1, 0], [0, 1, -1]]
    )
    loader = SubtomogramLoader(tomo, mole, order=3, scale=1)
    label_name = "labels"
    out = loader.align_multi_templates(
        [img0, img1], max_shifts=2, label_name=label_name
    )
    assert list(out.features[label_name]) == [0, 1, 0]


def test_multi_align_with_single_template():
    from acryo import TomogramSimulator, Molecules

    sim = TomogramSimulator(scale=1)
    img0 = np.zeros((9, 9, 9), dtype=np.float32)
    img0[3:5, 3:5, 3:5] = 1

    sim.add_molecules(Molecules([[10, 15, 15], [10, 35, 15]]), img0)

    tomo = sim.simulate((20, 50, 50))
    mole = Molecules([[10, 15, 15], [10, 15, 35], [10, 35, 15]]).translate(
        [[0, 1, 0], [1, 1, 0], [0, 1, -1]]
    )
    loader = SubtomogramLoader(tomo, mole, order=3, scale=1)
    label_name = "labels"
    out = loader.align_multi_templates([img0], max_shifts=2, label_name=label_name)
    assert list(out.features[label_name]) == [0, 0, 0]


def _smooth_tomogram(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = ndi.gaussian_filter(rng.normal(size=(64, 64, 64)), 1.5)
    return (img / img.std()).astype(np.float32)


# shifts (nm, in the molecule coordinates before rotation) and rotation vectors
_SHIFT_AND_ROTVEC = [
    ([0.0, 0.0, 1.5], [0.0, np.pi / 2, 0.0]),  # around the y axis
    ([1.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2]),  # around the x axis
    ([0.5, -1.0, 0.5], [np.pi / 6, 0.0, 0.0]),  # around the z axis
]


@pytest.mark.parametrize("shift, rotvec", _SHIFT_AND_ROTVEC)
def test_align_with_rotation(shift, rotvec):
    scale = 0.5
    shape = (25, 25, 25)
    img = _smooth_tomogram()
    mole = Molecules([[16, 16, 16]], Rotation.from_rotvec([[0.4, -0.9, 0.7]]))
    truth = mole.spatial_transform(shift, Rotation.from_rotvec(rotvec))
    kwargs = dict(order=3, scale=scale, output_shape=shape)
    template = SubtomogramLoader(img, truth, **kwargs).asnumpy()[0]
    deg = round(np.rad2deg(np.linalg.norm(rotvec)))
    rotations = [(deg, deg) if r != 0 else (0, 0) for r in rotvec]
    out = SubtomogramLoader(img, mole, **kwargs).align(
        template,
        max_shifts=2.0,
        rotations=rotations,
        alignment_model=ZNCCAlignment,
    )
    assert_allclose(out.molecules.pos, truth.pos, atol=0.2)
    assert_allclose(
        out.molecules.rotator.as_matrix(), truth.rotator.as_matrix(), atol=1e-4
    )
    # shifts in the features are those before rotation
    dr = out.features.select([f"align-d{c}" for c in "zyx"]).to_numpy()
    assert_allclose(dr[0], shift, atol=0.2)
    drot = out.features.select([f"align-d{c}rot" for c in "zyx"]).to_numpy()
    assert_allclose(drot[0], rotvec, atol=1e-4)


# 9 rotations around the z and y axes by -90, 0 and 90 degrees
_ROTATIONS_90 = [(90, 90), (90, 90), (0, 0)]
# shifts (nm, in the molecule coordinates before rotation) and rotation vectors, where
# the rotations are included in `_ROTATIONS_90`
_SHIFT_AND_ROTVEC_90 = [
    ([0.5, -1.0, 1.0], [0.0, np.pi / 2, 0.0]),  # around the y axis
    ([1.0, 0.5, 0.0], [np.pi / 2, 0.0, 0.0]),  # around the z axis
    ([0.0, 0.0, -1.0], [-np.pi / 2, 0.0, 0.0]),  # around the z axis
    ([0.0, 1.0, 0.0], [0.0, 0.0, 0.0]),  # no rotation
]


def _prep_multi_templates(shift, rotvec):
    """Return a loader, [wrong template, true template] and the true molecule."""
    scale = 0.5
    # use a cubic box so that the 90-degree rotations do not pad the template
    shape = (25, 25, 25)
    img = _smooth_tomogram()
    mole = Molecules(
        [[16, 16, 16]], Rotation.from_rotvec([[0.4, -0.9, 0.7]]), features={"id": [0]}
    )
    truth = mole.spatial_transform(shift, Rotation.from_rotvec(rotvec))
    kwargs = dict(order=3, scale=scale, output_shape=shape)
    true_template = SubtomogramLoader(img, truth, **kwargs).asnumpy()[0]
    # The mirror image cannot be superposed on the true template by any rotation. Note
    # that it has the same voxel values as the true template.
    wrong_template = np.ascontiguousarray(true_template[::-1])
    loader = SubtomogramLoader(img, mole, **kwargs)
    return loader, [wrong_template, true_template], truth


def _assert_aligned_to_truth(out: SubtomogramLoader, truth: Molecules, rotvec):
    assert list(out.features["labels"]) == [1]
    assert_allclose(out.molecules.pos, truth.pos, atol=0.2)
    assert_allclose(
        out.molecules.rotator.as_matrix(), truth.rotator.as_matrix(), atol=1e-4
    )
    drot = out.features.select([f"align-d{c}rot" for c in "zyx"]).to_numpy()
    assert_allclose(drot[0], rotvec, atol=1e-4)


@pytest.mark.parametrize("shift, rotvec", _SHIFT_AND_ROTVEC_90)
def test_align_multi_templates_with_rotation(shift, rotvec):
    loader, templates, truth = _prep_multi_templates(shift, rotvec)
    out = loader.align_multi_templates(
        templates,
        max_shifts=2.0,
        rotations=_ROTATIONS_90,
        alignment_model=ZNCCAlignment,
    )
    _assert_aligned_to_truth(out, truth, rotvec)
    dr = out.features.select([f"align-d{c}" for c in "zyx"]).to_numpy()
    assert_allclose(dr[0], shift, atol=0.2)

    # `fit` must give the same result
    model = ZNCCAlignment(templates, rotations=_ROTATIONS_90)
    _, result = model.fit(loader.asnumpy()[0], max_shifts=(4, 4, 4))
    assert result.label == 1
    assert_allclose(
        Rotation.from_quat(result.quat).as_matrix(),
        Rotation.from_rotvec(rotvec).as_matrix(),
        atol=1e-4,
    )
    assert_allclose(result.shift * loader.scale, shift, atol=0.2)


@pytest.mark.parametrize("kind", ["batch", "group"])
def test_align_multi_templates_with_rotation_in_batch_and_group(kind: str):
    shift, rotvec = _SHIFT_AND_ROTVEC_90[0]
    loader, templates, truth = _prep_multi_templates(shift, rotvec)
    kwargs = dict(max_shifts=2.0, rotations=_ROTATIONS_90)
    if kind == "batch":
        batch = BatchLoader.from_loaders(
            [loader], order=loader.order, scale=loader.scale, output_shape=(25,) * 3
        )
        out_batch = batch.align(templates, **kwargs)
        out = out_batch.loaders[0]
    else:
        ((_, out),) = loader.groupby("id").align_multi_templates(templates, **kwargs)
    _assert_aligned_to_truth(out, truth, rotvec)


@pytest.mark.parametrize("shift, rotvec", _SHIFT_AND_ROTVEC_90[:2])
def test_landscape_order_multi_templates_with_rotation(shift, rotvec):
    # The landscape of Nt templates and Nr rotations must be in the template-major
    # order, that is, the k-th landscape is of the (k // Nr)-th template rotated by
    # the (k % Nr)-th rotation.
    loader, templates, _ = _prep_multi_templates(shift, rotvec)
    max_shifts = (4, 4, 4)
    model = ZNCCAlignment(templates, rotations=_ROTATIONS_90)
    ntmps, nrots = len(templates), model.quaternions.shape[0]
    lnd = model.landscape(loader.asnumpy()[0], max_shifts)
    assert lnd.shape == (ntmps * nrots, 9, 9, 9)
    lnd = lnd.reshape(ntmps, nrots, 9, 9, 9)
    for i, template in enumerate(templates):
        # the padding value of rotated templates is the same as `model`, because
        # the templates have the same voxel values.
        model_i = ZNCCAlignment(template, rotations=_ROTATIONS_90)
        lnd_i = model_i.landscape(loader.asnumpy()[0], max_shifts)
        assert_allclose(lnd[i], lnd_i, rtol=1e-5, atol=1e-5)

    # decode the best template and rotation from the landscape of the loader
    lnd_loader = loader.construct_landscape(
        templates, max_shifts=2.0, rotations=_ROTATIONS_90
    ).compute()
    assert lnd_loader.shape == (1, ntmps * nrots, 9, 9, 9)
    kopt = np.argmax(lnd_loader[0].max(axis=(1, 2, 3)))
    assert kopt // nrots == 1
    assert_allclose(
        Rotation.from_quat(model.quaternions[kopt % nrots]).as_matrix(),
        Rotation.from_rotvec(rotvec).as_matrix(),
        atol=1e-4,
    )


@pytest.mark.parametrize("multi", [False, True])
def test_aligned_molecules_consistent_with_affine_matrix(multi: bool):
    # Subvolumes cropped at the aligned molecules must be the same as the subvolumes
    # transformed by `AlignmentResult.affine_matrix`, as is done in `fit`.
    scale = 0.5
    shape = (25, 25, 25)
    img = _smooth_tomogram()
    mole = Molecules(
        [[16, 16, 16], [15, 17, 16.5], [16.5, 15.5, 15]],
        Rotation.from_rotvec([[0.4, -0.9, 0.7], [-1.2, 0.3, 0.5], [0.0, 2.0, -0.6]]),
    )
    loader = SubtomogramLoader(img, mole, order=3, scale=scale, output_shape=shape)
    results = [
        AlignmentResult(
            label=i,
            shift=np.array(shift, dtype=np.float32) / scale,
            quat=Rotation.from_rotvec(rotvec).as_quat(),
            score=1.0,
        )
        for i, (shift, rotvec) in enumerate(_SHIFT_AND_ROTVEC)
    ]
    if multi:
        out = loader._post_align_multi_templates(results, shape)
        assert list(out.features["labels"]) == [0, 1, 2]
    else:
        out = loader._post_align(results, shape)
    expected = np.stack(
        [
            ndi.affine_transform(subvol, result.affine_matrix(shape), order=3)
            for subvol, result in zip(loader.asnumpy(), results)
        ]
    )
    sl = (slice(None),) + (slice(8, 17),) * 3  # where `expected` is not padded
    assert_allclose(out.asnumpy()[sl], expected[sl], atol=0.05)


@pytest.mark.parametrize("alignment_model", [ZNCCAlignment, NCCAlignment, PCCAlignment])
@pytest.mark.parametrize("lim", [1.2, 0.6, 0.3])
def test_max_shifts(alignment_model: "type[TomographyInput]", lim: float):
    rng = np.random.default_rng(48172)
    tomogram = rng.normal(size=(20, 20, 100))
    template = rng.normal(size=(6, 6, 6)).astype(np.float32)
    scale = 0.4
    pos = np.full((10, 3), 10)
    pos[:, 2] = np.linspace(10, 90, 10)
    mole = Molecules(pos * scale)
    loader = SubtomogramLoader(tomogram, mole, order=1, scale=scale)
    aligned = loader.align(template, max_shifts=lim, alignment_model=alignment_model)
    distances = np.abs(aligned.molecules.pos - mole.pos)
    assert np.all(distances <= lim + 1e-6)


FLOAT_DTYPES = (pl.Float32, pl.Float64)


def test_apply():
    loader = SubtomogramLoader(
        tomo, mole, order=0, scale=scale, output_shape=temp_shape
    )
    df = loader.apply(np.mean, np.std)
    assert df.dtypes[0] in FLOAT_DTYPES
    assert df.dtypes[1] in FLOAT_DTYPES

    assert df.shape == (len(mole), 2)

    df = loader.apply(np.mean, np.std, schema=["mu", "sigma"])
    assert df.dtypes[0] in FLOAT_DTYPES
    assert df.dtypes[1] in FLOAT_DTYPES

    assert df.shape == (len(mole), 2)
    assert df.columns == ["mu", "sigma"]

    df = loader.apply([np.mean, np.std], schema={"mu": pl.Float32, "sigma": pl.Float64})
    assert df.dtypes[0] == pl.Float32
    assert df.dtypes[1] == pl.Float64

    with pytest.raises(ValueError):
        loader.apply([np.mean, np.std], schema=["mu"])
    with pytest.raises(ValueError):
        loader.apply([np.mean, np.std], schema=["mu", "mu"])
    with pytest.raises(ValueError):
        loader.apply([np.mean, np.std], schema={"mu": pl.Float32})

    assert df.shape == (len(mole), 2)
    assert df.columns == ["mu", "sigma"]

    df = loader.apply(np.mean, schema=["mu"])
    assert df.dtypes[0] in FLOAT_DTYPES

    assert df.shape == (len(mole), 1)
    assert df.columns == ["mu"]


def test_reshape():
    loader = SubtomogramLoader(tomo, mole, scale=scale)
    _ones = np.ones((4, 4, 4))
    _atoms = pipe.from_atoms(np.array([[0, 0, 1], [1, 0, 0]]))
    _gaussian = pipe.from_gaussian((4, 4, 4))
    _otsu = pipe.soft_otsu()
    assert loader.reshape(_ones, None).output_shape == (4, 4, 4)
    assert loader.reshape(_ones, None, shape=(4, 4, 4)).output_shape == (4, 4, 4)
    assert loader.reshape(None, _ones).output_shape == (4, 4, 4)
    assert loader.reshape(_gaussian, None).output_shape == (12, 12, 12)
    assert loader.reshape(_gaussian, _otsu).output_shape == (12, 12, 12)

    with pytest.raises(ValueError):
        assert loader.reshape()
    assert loader.reshape(_ones, shape=(5, 5, 5))
    assert loader.reshape(None, _ones, shape=(5, 5, 5))
    assert loader.reshape(_atoms, _ones, shape=(5, 5, 5))


def test_normalize_input():
    loader = SubtomogramLoader(tomo, mole, scale=scale)
    _ones = np.ones((4, 4, 4), dtype=np.float32)
    _atoms = pipe.from_atoms(np.array([[0, 0, 1], [1, 0, 0]]))
    _otsu = pipe.soft_otsu()
    loader.normalize_input(_ones, _otsu)
    loader.normalize_input(None, _ones)
    loader.normalize_input(_atoms, None)
    with pytest.raises(TypeError):
        loader.normalize_input(mask=_otsu)

    # unmatched shape
    t, m = loader.normalize_input(_ones, np.ones((2, 2, 2), dtype=np.float32))
    assert t.shape == (4, 4, 4)
    assert m.shape == (4, 4, 4)
    mask_ans = np.zeros((4, 4, 4), dtype=np.float32)
    mask_ans[1:3, 1:3, 1:3] = 1
    assert_allclose(m, mask_ans)
    t, m = loader.normalize_input(_ones, np.ones((2, 3, 2), dtype=np.float32))
    assert t.shape == (4, 4, 4)
    assert m.shape == (4, 4, 4)
    assert m[0, :, :].sum() == 0
    assert m[-1, :, :].sum() == 0
    assert m[:, :, 0].sum() == 0
    assert m[:, :, -1].sum() == 0


@pytest.mark.parametrize("shape", [(9, 10, 11), (15, 14, 16)])
def test_fftconvolve_valid(shape):
    from scipy.signal import convolve
    from acryo.backend import NUMPY_BACKEND
    from acryo.backend._zncc import fftconvolve_valid

    rng = np.random.default_rng(0)
    img = rng.normal(size=(15, 16, 17)).astype(np.float32)
    kernel = rng.normal(size=shape).astype(np.float32)
    out = fftconvolve_valid(img, kernel, NUMPY_BACKEND)
    assert_allclose(
        out, convolve(img, kernel, mode="valid", method="direct"), rtol=1e-3, atol=1e-3
    )


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_fftconvolve_valid_scale(scale):
    from scipy.signal import convolve
    from acryo.backend import NUMPY_BACKEND
    from acryo.backend._zncc import fftconvolve_valid

    rng = np.random.default_rng(0)
    img = rng.normal(size=(15, 16, 17)).astype(np.float32)
    kernel = rng.normal(size=(10, 11, 12)).astype(np.float32)
    out = fftconvolve_valid(
        img,
        kernel * np.float32(scale),
        NUMPY_BACKEND,
        ssq1=np.sum(img**2),
        ssq2=np.sum(kernel**2) * scale**2,
    )
    ref = convolve(img, kernel, mode="valid", method="direct")
    assert_allclose(out / scale, ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("model", [ZNCCAlignment, NCCAlignment, PCCAlignment])
def test_reusing_temporary_arrays(model):
    from acryo.backend import _workspace

    rng = np.random.default_rng(0)
    imgs = rng.normal(size=(3, 12, 13, 14)).astype(np.float32)
    mdl = model(imgs[0], rotations=((10, 10), (0, 0), (0, 0)), cutoff=0.5)
    # the temporary arrays must not be a part of the outputs
    out = [mdl.landscape(img, (2, 2, 2)) for img in imgs]
    out_copy = [o.copy() for o in out]
    aligned = [mdl.align(img, (2, 2, 2)) for img in imgs]
    for o, ref, img, res in zip(out, out_copy, imgs, aligned):
        assert_allclose(o, ref, rtol=0, atol=0)
        assert_allclose(o, mdl.landscape(img, (2, 2, 2)), rtol=0, atol=0)
        assert mdl.align(img, (2, 2, 2)).score == res.score
    assert _workspace._WORKSPACE.arrays is None


@pytest.mark.parametrize("model", [ZNCCAlignment, NCCAlignment])
@pytest.mark.parametrize("cutoff", [None, 0.3])
@pytest.mark.parametrize("batch_size", [1, 4, 100])
def test_landscape_of_stacked_rotations(model, cutoff, batch_size, monkeypatch):
    from acryo.alignment import _concrete

    rng = np.random.default_rng(0)
    shape = (12, 13, 14)
    img = (rng.normal(size=shape) + 2).astype(np.float32)
    # templates of very different scales
    temps = [rng.normal(size=shape).astype(np.float32) * s for s in (1, 1000)]
    mask = rng.random(shape).astype(np.float32)
    quat = np.array([0.1, 0.2, 0.3, 0.9])
    kwargs = dict(cutoff=cutoff, tilt=(-60, 60), rotations=((10, 10), (5, 5), (0, 0)))
    ncalls = 0

    class CustomModel(model):
        """Images are not stacked because of this method."""

        def pre_transform(self, image, backend):
            nonlocal ncalls
            ncalls += 1
            assert image.ndim == 3
            return super().pre_transform(image, backend)

    monkeypatch.setattr(_concrete, "get_batch_size", lambda *_: batch_size)
    out = model(temps, mask, **kwargs).landscape(img, (2, 1.5, 2), quat, upsample=2)
    custom_model = CustomModel(temps, mask, **kwargs)
    ncalls = 0
    ref = custom_model.landscape(img, (2, 1.5, 2), quat, upsample=2)
    assert ncalls == out.shape[0] == 18  # 2 templates x 9 rotations
    assert_allclose(out, ref, atol=1e-5)


def test_batch_size():
    from acryo.backend._zncc import get_batch_size

    assert get_batch_size((200, 200, 200), (3, 3, 3)) == 1
    assert get_batch_size((20, 20, 20), (3, 3, 3)) > 1


def test_backend_is_shared_in_caches():
    from acryo.backend import Backend
    from acryo.backend._bandpass import nd_butterworth_weight

    assert Backend("numpy") == Backend("numpy")
    args = ((12, 13, 14), 0.3, 2, False)
    w0 = nd_butterworth_weight(*args, Backend("numpy"))
    assert nd_butterworth_weight(*args, Backend("numpy")) is w0


def test_missing_wedge_mask_cache(monkeypatch):
    import copy
    from acryo.tilt import SingleAxis, single_axis

    ncalls = 0
    create_mask = SingleAxis.create_mask

    def _create_mask(self, *args, **kwargs):
        nonlocal ncalls
        ncalls += 1
        return create_mask(self, *args, **kwargs)

    monkeypatch.setattr(SingleAxis, "create_mask", _create_mask)

    rng = np.random.default_rng(0)
    template, img = rng.normal(size=(2, 12, 12, 12)).astype(np.float32)
    kwargs = {"rotations": ((20, 10), (0, 0), (0, 0)), "tilt": (-60, 60)}
    model = ZNCCAlignment(template, **kwargs)
    quats = Rotation.random(2, random_state=0).as_quat()
    results = [model.landscape(img, (2, 2, 2), quaternion=q) for q in quats]
    assert results[0].shape[0] == 5
    assert ncalls == 2  # once for each subvolume

    # the mask must follow the orientation of the subvolume
    for quat, result in zip(quats, results):
        fresh = ZNCCAlignment(template, **kwargs)
        assert_allclose(fresh.landscape(img, (2, 2, 2), quaternion=quat), result)
    assert not np.allclose(results[0], results[1])

    # the returned mask is not the cached one
    mask = model.get_missing_wedge_mask(quats[1])
    mask[:] = 0
    assert_allclose(model.landscape(img, (2, 2, 2), quaternion=quats[1]), results[1])

    # the mask must follow the tilt model replaced in a shallow copy
    copied = copy.copy(model)
    copied._tilt_model = single_axis((-30, 30))
    fresh = ZNCCAlignment(template, rotations=kwargs["rotations"], tilt=(-30, 30))
    expected = fresh.landscape(img, (2, 2, 2), quaternion=quats[1])
    assert not np.allclose(expected, results[1])
    assert_allclose(copied.landscape(img, (2, 2, 2), quaternion=quats[1]), expected)
