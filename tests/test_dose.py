import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest

from acryo.projection import TiltSeries

# dose-symmetric acquisition
ANGLES = np.array([-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0])
ORDER = np.array([6, 3, 2, 0, 1, 4, 5])
DOSE = 2.5


def _write_mdoc(
    path: Path,
    views=range(7),
    exposure: float | None = DOSE,
    prior: bool = False,
    datetime: bool = True,
    year: str = "2024",
    angles=ANGLES,
):
    """Write an .mdoc file of the views, in the given order."""
    lines = ["PixelSpacing = 2.5", "Voltage = 300", ""]
    lines += ["[T = SerialEM: Acquired on Krios    15-Apr-24  07:18:59 ]", ""]
    for z, v in enumerate(views):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {angles[v] + 0.01:.4f}"]
        if exposure is not None:
            lines.append(f"ExposureDose = {exposure}")
        lines.append(f"PriorRecordDose = {ORDER[v] * 4.0 if prior else 0}")
        if datetime:
            # over midnight at the end of a month
            day, hour = ("30-Apr", 21 + ORDER[v]) if ORDER[v] < 3 else ("01-May", 1)
            lines.append(f"DateTime = {day}-{year}  {hour:02}:{ORDER[v]:02}:00")
        lines.append("")
    path.write_text("\n".join(lines))


def _read_etomo(
    tmp_path, monkeypatch, angles=ANGLES, excluded=(), name="TS_01.st", **kw
):
    etomofiles = pytest.importorskip("etomofiles")
    pd = pytest.importorskip("pandas")
    n = len(angles)
    df = pd.DataFrame(
        {
            "image_path": [f"{name}[{i}]" for i in range(n)],
            "idx_tilt": np.arange(n),
            "tilt_axis_angle": [85.0] * n,
            "rawtlt": angles,
            "tlt": np.asarray(angles) + 1.7,  # refined
            "xtilt": np.zeros(n),
            "xaxistilt": [0.0] * n,
            "xf_a11": np.ones(n),
            "xf_a12": np.zeros(n),
            "xf_a21": np.zeros(n),
            "xf_a22": np.ones(n),
            "xf_dx": np.zeros(n),
            "xf_dy": np.zeros(n),
            "excluded": np.isin(np.arange(n), excluded),
        }
    )
    monkeypatch.setattr(etomofiles, "read", lambda path: df.copy())
    return TiltSeries.from_etomo_directory(tmp_path, scale=0.25, ctf=False, **kw)


def test_select_and_json():
    ts = TiltSeries(ANGLES, 85.0, cumulative_dose=ORDER * DOSE, acquisition_order=ORDER)
    selected = ts.select_tilts([3, 0])
    assert_allclose(selected.cumulative_dose, [0.0, 6 * DOSE])
    assert_allclose(selected.acquisition_order, [0, 6])
    out = TiltSeries.from_json(ts.dump_json())
    assert_allclose(out.cumulative_dose, ORDER * DOSE)
    assert_allclose(out.acquisition_order, ORDER)
    with pytest.raises(ValueError):
        ts.cumulative_dose[0] = 1.0
    # json files of older versions, or no dose
    data = json.loads(ts.dump_json())
    data.pop("cumulative_dose")
    data.pop("acquisition_order")
    ts = ts.replace(cumulative_dose=None, acquisition_order=None)
    for out in [
        TiltSeries.from_json(json.dumps(data)),
        TiltSeries.from_json(ts.dump_json()),
        ts.select_tilts([0]),
    ]:
        assert out.cumulative_dose is None
        assert out.acquisition_order is None


def test_with_dose_per_tilt():
    ts = TiltSeries(ANGLES, 85.0, cumulative_dose=ORDER * DOSE, acquisition_order=ORDER)
    out = ts.with_dose_per_tilt(3.0)
    assert_allclose(out.cumulative_dose, ORDER * 3.0)
    assert_allclose(ts.cumulative_dose, ORDER * DOSE)  # not changed
    # the dose of the images not in the tilt series is included
    selected = ts.select_tilts([0, 1]).with_dose_per_tilt(3.0)
    assert_allclose(selected.cumulative_dose, ORDER[[0, 1]] * 3.0)
    for dose in [0.0, -1.0, np.nan, np.inf]:
        with pytest.raises(ValueError, match="positive"):
            ts.with_dose_per_tilt(dose)


def test_acquisition_order_from_dose():
    ts = TiltSeries(ANGLES, 85.0, cumulative_dose=ORDER * DOSE + 1.0)
    assert_allclose(ts.acquisition_order, ORDER)
    assert ts.acquisition_order.dtype == np.intp
    assert not ts.acquisition_order.flags.writeable
    # the order is that in the original tilt series
    selected = ts.select_tilts([0, 1])
    assert_allclose(selected.acquisition_order, ORDER[[0, 1]])
    out = TiltSeries.from_json(selected.dump_json())
    assert_allclose(out.acquisition_order, ORDER[[0, 1]])
    # the given order is prior to the dose
    ts = TiltSeries(
        ANGLES, 85.0, cumulative_dose=ORDER * DOSE, acquisition_order=ORDER * 2
    )
    assert_allclose(ts.acquisition_order, ORDER * 2)


def test_with_dose_per_tilt_order():
    ts = TiltSeries(ANGLES, 85.0)
    with pytest.raises(ValueError, match="acquisition order"):
        ts.with_dose_per_tilt(3.0)
    # the order is determined from the cumulative dose if unknown
    out = ts.replace(cumulative_dose=ORDER * DOSE + 1.0).with_dose_per_tilt(3.0)
    assert_allclose(out.cumulative_dose, ORDER * 3.0)
    # the given order is prior to that of the tilt series
    order = ORDER[::-1].tolist()
    for ts0 in [ts, ts.replace(cumulative_dose=ORDER * DOSE, acquisition_order=ORDER)]:
        out = ts0.with_dose_per_tilt(3.0, acquisition_order=order)
        assert_allclose(out.cumulative_dose, ORDER[::-1] * 3.0)
        assert_allclose(out.acquisition_order, order)
    with pytest.raises(ValueError, match="integers"):
        ts.with_dose_per_tilt(3.0, acquisition_order=ORDER * 1.0)


@pytest.mark.parametrize("year", ["24", "2024"])
@pytest.mark.parametrize(
    "views", [range(7), range(6, -1, -1), np.argsort(ORDER)], ids=["same", "rev", "acq"]
)
def test_etomo(tmp_path, monkeypatch, views, year):
    # the order of the .mdoc file may be different from that of the stack
    _write_mdoc(tmp_path / "TS_01.st.mdoc", views, year=year)
    ts = _read_etomo(tmp_path, monkeypatch, excluded=[1])
    # the dose of the excluded view is included
    assert_allclose(ts.cumulative_dose, np.delete(ORDER, 1) * DOSE)
    assert_allclose(ts.acquisition_order, np.delete(ORDER, 1))


def test_etomo_prior_dose(tmp_path, monkeypatch):
    _write_mdoc(tmp_path / "TS_01.mdoc", prior=True, datetime=False)
    ts = _read_etomo(tmp_path, monkeypatch)
    assert_allclose(ts.cumulative_dose, ORDER * 4.0)
    assert_allclose(ts.acquisition_order, ORDER)  # determined from the dose


@pytest.mark.parametrize("mdoc", [None, "TS_01.st.mdoc"])
def test_etomo_dose_not_calibrated(tmp_path, monkeypatch, mdoc):
    _write_mdoc(tmp_path / "TS_01.st.mdoc", exposure=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ts = _read_etomo(tmp_path, monkeypatch, excluded=[1], mdoc=mdoc)
    assert ts.cumulative_dose is None
    out = ts.with_dose_per_tilt(3.0)
    assert_allclose(out.cumulative_dose, np.delete(ORDER, 1) * 3.0)


def test_etomo_nothing_recorded(tmp_path, monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ts = _read_etomo(tmp_path, monkeypatch)  # no .mdoc file
        assert ts.cumulative_dose is None and ts.acquisition_order is None
        _write_mdoc(tmp_path / "TS_01.st.mdoc", exposure=0, datetime=False)
        ts = _read_etomo(tmp_path, monkeypatch)
        assert ts.cumulative_dose is None and ts.acquisition_order is None
    with pytest.raises(ValueError, match="Neither"):
        _read_etomo(tmp_path, monkeypatch, mdoc="TS_01.st.mdoc")


def test_etomo_removed_images(tmp_path, monkeypatch):
    # the images were removed from the stack before the alignment
    _write_mdoc(tmp_path / "TS_01.st.mdoc")
    ts = _read_etomo(tmp_path, monkeypatch, angles=ANGLES[[1, 2, 4, 5]])
    assert_allclose(ts.cumulative_dose, ORDER[[1, 2, 4, 5]] * DOSE)


def test_etomo_duplicated_angles(tmp_path, monkeypatch):
    angles = np.array([-9.0, -6.0, 0.0, 0.0, 3.0, 6.0, 9.0])
    _write_mdoc(tmp_path / "TS_01.st.mdoc", angles=angles)
    ts = _read_etomo(tmp_path, monkeypatch, angles=angles)
    assert_allclose(ts.cumulative_dose, ORDER * DOSE)
    # either of the images at 0 degree was removed
    with pytest.warns(UserWarning, match="uniquely"):
        ts = _read_etomo(tmp_path, monkeypatch, angles=np.delete(angles, 2))
    assert ts.cumulative_dose is None


def test_etomo_not_matched(tmp_path, monkeypatch):
    _write_mdoc(tmp_path / "TS_01.st.mdoc")
    with pytest.warns(UserWarning, match="do not match"):
        ts = _read_etomo(tmp_path, monkeypatch, angles=ANGLES + 1)
    assert ts.cumulative_dose is None and ts.acquisition_order is None
    with pytest.raises(ValueError, match="do not match"):
        _read_etomo(tmp_path, monkeypatch, angles=ANGLES + 1, mdoc="TS_01.st.mdoc")
    # the order of the acquisition is unknown
    _write_mdoc(tmp_path / "TS_01.st.mdoc", datetime=False)
    with pytest.warns(UserWarning, match="DateTime"):
        assert _read_etomo(tmp_path, monkeypatch).cumulative_dose is None


def test_find_mdoc(tmp_path, monkeypatch):
    # the first .mdoc file is used if that of the same name is not found
    _write_mdoc(tmp_path / "B.mdoc", exposure=20.0)
    _write_mdoc(tmp_path / "A.mrc.mdoc", exposure=10.0)
    ts = _read_etomo(tmp_path, monkeypatch, name="TS_01.mrc")
    assert_allclose(ts.cumulative_dose, ORDER * 10.0)
    _write_mdoc(tmp_path / "TS_01.mrc.mdoc")
    ts = _read_etomo(tmp_path, monkeypatch, name="TS_01.mrc")
    assert_allclose(ts.cumulative_dose, ORDER * DOSE)
    # explicit path
    ts = _read_etomo(tmp_path, monkeypatch, name="TS_01.mrc", mdoc="B.mdoc")
    assert_allclose(ts.cumulative_dose, ORDER * 20.0)
    with pytest.raises(FileNotFoundError):
        _read_etomo(tmp_path, monkeypatch, mdoc="TS_03.mdoc")


@pytest.mark.parametrize("acquisition_order", [True, False])
def test_aretomo(tmp_path, monkeypatch, acquisition_order):
    # AreTomo is not needed to be installed
    pd = pytest.importorskip("pandas")
    import sys
    import types

    def read(path):
        return pd.DataFrame(
            {
                "sec": [1, 2, 4, 5, 6, 7],  # the third image is dark
                "rot": 85.0,
                "tilt": np.delete(ANGLES, 2) + 3.0,  # offset same as the tilt step
                "tx": 0.0,
                "ty": 0.0,
            }
        )

    monkeypatch.setitem(sys.modules, "alnfile", types.SimpleNamespace(read=read))
    path = tmp_path / "TS_01.aln"
    views = np.argsort(ORDER) if acquisition_order else range(7)
    _write_mdoc(tmp_path / "TS_01.mrc.mdoc", views)
    path.write_text("# AreTomo Alignment / Priims bprmMn\n# RawSize = 100 90 7\n")
    ts = TiltSeries.from_aretomo_output(path, scale=0.25)
    assert_allclose(ts.cumulative_dose, np.delete(ORDER, 2) * DOSE)
    assert_allclose(ts.acquisition_order, np.delete(ORDER, 2))
    (tmp_path / "TS_01.mrc.mdoc").unlink()
    assert TiltSeries.from_aretomo_output(path, scale=0.25).cumulative_dose is None
