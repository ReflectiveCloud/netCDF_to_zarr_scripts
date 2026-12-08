"""End-to-end tests for scripts/geomip_store on small synthetic source files.

Run from the repo root:  python -m pytest tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from geomip_store import build, config  # noqa: E402
from geomip_store.regrid import MapFileRegridder  # noqa: E402
from geomip_store.sources import canonical_units  # noqa: E402

NLAT, NLON = 4, 6
CAL = "noleap"
# The real MIROC config, captured before fixtures replace MODELS.
MIROC_SCENARIOS = {k: dict(v) for k, v in config.MODELS["MIROC-ES2H"]["scenarios"].items()}
MIROC_ALIASES = dict(config.MODELS["MIROC-ES2H"].get("aliases", {}))


# ---------------------------------------------------------------------------
# Synthetic source writers
# ---------------------------------------------------------------------------


def _monthly_axis(year0: int, nyears: int, end_stamped: bool):
    """CESM stamps monthly means at the end of the interval; CMOR at the middle."""
    starts = [cftime.datetime(year0 + i // 12, i % 12 + 1, 1, calendar=CAL) for i in range(12 * nyears + 1)]
    lo, hi = np.array(starts[:-1]), np.array(starts[1:])
    t = hi if end_stamped else lo + (hi - lo) / 2
    return t, np.stack([lo, hi], axis=1)


def _daily_axis(d0, ndays):
    lo = np.array([d0 + __import__("datetime").timedelta(days=i) for i in range(ndays)])
    hi = lo + __import__("datetime").timedelta(days=1)
    return hi, np.stack([lo, hi], axis=1)


def _write(path: Path, var, data, time, bnds, units, spatial, extra_vars=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    dims = ("time", *spatial.keys())
    ds = xr.Dataset(
        {var: (dims, data.astype("f4"), {"units": units}),
         "time_bnds": (("time", "nbnd"), bnds)},
        coords={"time": ("time", time, {"bounds": "time_bnds"}), **spatial},
    )
    for k, v in (extra_vars or {}).items():
        ds[k] = v
    enc = {"time": {"units": "days since 2015-01-01", "calendar": CAL},
           "time_bnds": {"units": "days since 2015-01-01", "calendar": CAL}}
    ds.to_netcdf(path, encoding=enc)


CESM_MONTHLY = {
    # name: (units, base value)
    "TREFHT": ("K", 288.0), "TREFHTMX": ("K", 295.0), "TREFHTMN": ("K", 280.0), "TS": ("K", 289.0),
    "PRECT": ("m/s", 3e-8), "PRECC": ("m/s", 1e-8), "PRECSC": ("m/s", 1e-9), "PRECSL": ("m/s", 2e-9),
    "PS": ("Pa", 98000.0), "PSL": ("Pa", 101300.0), "U10": ("m/s", 5.0), "RHREFHT": ("fraction", 0.7),
    "QREFHT": ("kg/kg", 0.01), "CLDTOT": ("fraction", 0.6), "ICEFRAC": ("fraction", 0.1),
    "SOLIN": ("W/m2", 340.0), "FSUTOA": ("W/m2", 100.0), "FSDS": ("W/m2", 190.0), "FSNTOAC": ("W/m2", 290.0),
    "FSDSC": ("W/m2", 240.0), "FSNS": ("W/m2", 160.0), "FSNSC": ("W/m2", 210.0), "FLUT": ("W/m2", 240.0),
    "FLUTC": ("W/m2", 265.0), "FLDS": ("W/m2", 340.0), "FLNS": ("W/m2", 55.0), "FLDSC": ("W/m2", 310.0),
    "AODVISdn": ("", 0.12), "BURDENSO4dn": ("kg/m2", 2e-6),
    "PRECCDZM": ("m/s", 999.0),  # decoy: must not be matched by the PRECC glob
}

CASE = "b.e21.TEST"


def make_cesm(root: Path, members=("001", "002")):
    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t, b = _monthly_axis(2015, 2, end_stamped=True)
    for m in members:
        mdir = root / f"{CASE}.{m}/atm/proc/tseries"
        for name, (units, base) in CESM_MONTHLY.items():
            data = np.full((len(t), NLAT, NLON), base) + int(m) * 0.0  # same value all members
            _write(mdir / f"month_1/{CASE}.{m}.cam.h0.{name}.201501-201612.nc", name, data, t, b, units, lat)
        # daily: two files that overlap by one day (as in the HiLLA archive)
        d0 = cftime.datetime(2015, 1, 1, calendar=CAL)
        td, bd = _daily_axis(d0, 40)
        for name, units, base in (("TREFHT", "K", 288.0), ("PRECT", "m/s", 3e-8)):
            data = np.full((40, NLAT, NLON), base)
            _write(mdir / f"day_1/{CASE}.{m}.cam.h1.{name}.20150101-20150121.nc", name,
                   data[:21], td[:21], bd[:21], units, lat)
            _write(mdir / f"day_1/{CASE}.{m}.cam.h1.{name}.20150121-20150209.nc", name,
                   data[20:], td[20:], bd[20:], units, lat)


def make_cmor(root: Path, experiment: str, members=("r01",)):
    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t, b = _monthly_axis(2015, 1, end_stamped=False)
    for m in members:
        for name, units, base in (("tas", "K", 288.0), ("pr", "kg m-2 s-1", 3e-5), ("AOD550nm", "1", 0.1),
                                  ("clt", "%", 60.0)):
            data = np.full((len(t), NLAT, NLON), base)
            _write(root / f"Amon/{name}_{experiment}_{m}.nc", name, data, t, b, units, lat)


# --- E3SM: 2x4 lat/lon destination, each dst cell = mean of 4 source columns ---
E_NLAT, E_NLON = 2, 4
E_NCOL = E_NLAT * E_NLON * 4


def make_map(path: Path):
    rows, cols, S = [], [], []
    for dst in range(E_NLAT * E_NLON):
        for k in range(4):
            rows.append(dst + 1)
            cols.append(dst * 4 + k + 1)
            S.append(0.25)
    lat = np.array([-45.0, 45.0])
    lon = np.array([45.0, 135.0, 225.0, 315.0])
    yc, xc = np.meshgrid(lat, lon, indexing="ij")
    xr.Dataset({
        "S": ("n_s", np.array(S)), "row": ("n_s", np.array(rows, "i4")), "col": ("n_s", np.array(cols, "i4")),
        "xc_b": ("n_b", xc.ravel()), "yc_b": ("n_b", yc.ravel()),
        "dst_grid_dims": ("dst_grid_rank", np.array([E_NLON, E_NLAT], "i4")),
        "frac_a": ("n_a", np.ones(E_NCOL)),
    }).to_netcdf(path)


def make_e3sm(root: Path, member="0101"):
    t, b = _monthly_axis(2015, 1, end_stamped=True)
    src = np.arange(E_NCOL, dtype="f8")  # dst cell j expects mean(4j..4j+3) = 4j + 1.5
    for i in range(len(t)):
        ds = xr.Dataset(
            {
                "TREFHT": (("time", "ncol"), (280 + src)[None], {"units": "K"}),
                "TREFMXAV": (("time", "ncol"), (285 + src)[None], {"units": "K"}),
                "PRECC": (("time", "ncol"), np.full((1, E_NCOL), 1e-8), {"units": "m/s"}),
                "PRECL": (("time", "ncol"), np.full((1, E_NCOL), 2e-8), {"units": "m/s"}),
                "ICEFRAC": (("time", "ncol"), np.where(src == 0, np.nan, 0.5)[None], {"units": "fraction"}),
                "lat": ("ncol", np.linspace(-80, 80, E_NCOL)),
                "lon": ("ncol", np.linspace(0, 350, E_NCOL)),
                "time_bnds": (("time", "nbnd"), b[i:i + 1]),
            },
            coords={"time": ("time", t[i:i + 1], {"bounds": "time_bnds"})},
        )
        out = root / f"{member}/archive/atm/hist/v3.TEST.eam.h0.2015-{i + 1:02d}.nc"
        out.parent.mkdir(parents=True, exist_ok=True)
        enc = {"time": {"units": "days since 2015-01-01", "calendar": CAL},
               "time_bnds": {"units": "days since 2015-01-01", "calendar": CAL}}
        ds.to_netcdf(out, encoding=enc)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sources(tmp_path, monkeypatch):
    make_cesm(tmp_path / "cesm")
    make_cmor(tmp_path / "miroc", "baseline")
    make_e3sm(tmp_path / "e3sm")
    make_map(tmp_path / "map.nc")
    models = {
        "CESM2-WACCM": {
            "family": "cam",
            "freq": {"month": {"freq_dir": "month_1", "tape": "h0"}, "day": {"freq_dir": "day_1", "tape": "h1"}},
            "scenarios": {
                "G6-1.5K-SAI": {
                    "path": f"{tmp_path}/cesm/{CASE}.{{member}}/atm/proc/tseries/{{freq_dir}}/"
                            f"{CASE}.{{member}}.cam.{{tape}}.{{var}}.*.nc",
                    "members": ["001", "002", "003"],  # 003 has no files -> NaN-filled member
                },
                "G6-0.5K-SAI": {"path": None, "members": []},
            },
        },
        "MIROC-ES2H": {
            "family": "cmor",
            "freq": {"month": {"table": "Amon"}, "day": {"table": "day"}},
            "aliases": {"od550aer": ["AOD550nm"]},
            "scenarios": {"SSP2-4.5": {"path": f"{tmp_path}/miroc/{{table}}/{{var}}_baseline_{{member}}.nc",
                                       "members": ["r01"]}},
        },
        "E3SMv3": {
            "family": "cam",
            "regrid": {"map_file": str(tmp_path / "map.nc"), "src_dim": "ncol"},
            "freq": {"month": {"tape": "h0"}, "day": {"tape": "h1"}},
            "scenarios": {"G6-1.5K-HiLLA": {"path": f"{tmp_path}/e3sm/{{member}}/archive/atm/hist/*.eam.{{tape}}.*.nc",
                                            "members": ["0101"]}},
        },
    }
    monkeypatch.setattr(config, "MODELS", models)
    return tmp_path


def _run(store, *extra):
    return build.main(["--store", str(store), "--log-level", "WARNING", *extra])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_units_canonicalisation():
    assert canonical_units("W/m2") == "W m-2"
    assert canonical_units("kg m-2 s-1") == "kg m-2 s-1"
    assert canonical_units("fraction") == "1"
    assert canonical_units("m/s") == "m s-1"


def test_chunk_sizes_stay_under_target():
    c = build.chunk_sizes({"member": 3, "time": 1200, "lat": 192, "lon": 288}, "month")
    assert c == {"member": 1, "time": 120, "lat": 192, "lon": 288}
    c = build.chunk_sizes({"member": 3, "time": 36500, "lat": 192, "lon": 288}, "day")
    assert c["time"] == 365 and 4 * c["time"] * c["lat"] * c["lon"] <= config.TARGET_CHUNK_BYTES


def test_regridder_conservative_and_nan(sources):
    rg = MapFileRegridder(str(sources / "map.nc"))
    assert rg.lat.tolist() == [-45.0, 45.0] and rg.lon.tolist() == [45.0, 135.0, 225.0, 315.0]
    x = xr.DataArray(np.arange(E_NCOL, dtype="f4")[None], dims=("time", "ncol")).chunk()
    out = rg(x).compute()
    np.testing.assert_allclose(out.values.ravel(), 4 * np.arange(8) + 1.5)
    y = x.where(x != 0)  # one missing source cell in dst 0 -> mean of the other 3
    np.testing.assert_allclose(rg(y).compute().values.ravel()[0], 2.0)


def test_dry_run_writes_nothing(sources):
    store = sources / "out.zarr"
    assert _run(store, "--dry-run") == 0
    assert not store.exists()


def test_build_store_end_to_end(sources):
    store = sources / "out.zarr"
    report = sources / "report.json"
    assert _run(store, "--report", str(report)) == 0

    tree = xr.open_datatree(store, engine="zarr", consolidated=True)
    assert set(tree.children) == {"CESM2-WACCM", "MIROC-ES2H", "E3SMv3"}

    # --- CESM monthly ---
    mon = xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month")
    assert mon.sizes == {"member": 3, "time": 24, "lat": NLAT, "lon": NLON}
    assert list(mon.member.values) == ["001", "002", "003"]
    assert mon.time.values[0] == cftime.DatetimeNoLeap(2015, 1, 16, 12)  # bounds midpoint, not Feb 1
    np.testing.assert_allclose(mon.pr.sel(member="001").values, 3e-5, rtol=1e-6)  # m/s -> kg m-2 s-1
    np.testing.assert_allclose(mon.hurs.sel(member="001").values, 70.0, rtol=1e-6)  # fraction -> %
    np.testing.assert_allclose(mon.rsus.sel(member="001").values, 30.0)  # FSDS - FSNS
    np.testing.assert_allclose(mon.rsutcs.sel(member="001").values, 50.0)  # SOLIN - FSNTOAC
    np.testing.assert_allclose(mon.rlus.sel(member="001").values, 395.0)  # FLDS + FLNS
    np.testing.assert_allclose(mon.prc.sel(member="001").values, 1e-5, rtol=1e-6)  # PRECCDZM decoy ignored
    np.testing.assert_allclose(mon.prsn.sel(member="001").values, 3e-6, rtol=1e-6)
    assert mon.rsdt.attrs["source_variables"] == "SOLIN"
    assert np.isnan(mon.tas.sel(member="003").values).all()
    assert "uas" not in mon and "vas" not in mon  # no 10 m components in CAM output
    assert mon.tas.attrs["units"] == "K" and mon.tas.attrs["standard_name"] == "air_temperature"
    assert len(mon.data_vars) == 28

    # --- CESM daily: overlap removed, only tas + pr ---
    day = xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/day")
    assert set(day.data_vars) == {"tas", "pr"}
    assert day.sizes["time"] == 40 and day.indexes["time"].is_unique

    # --- CMOR model with alias ---
    miroc = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month")
    assert set(miroc.data_vars) == {"tas", "pr", "od550aer", "clt"}
    assert miroc.od550aer.attrs["source_variables"] == "AOD550nm"

    # --- E3SM regridded from history files ---
    e3 = xr.open_zarr(store, group="E3SMv3/G6-1.5K-HiLLA/atmos_2d/month")
    assert e3.sizes == {"member": 1, "time": 12, "lat": E_NLAT, "lon": E_NLON}
    np.testing.assert_allclose(e3.tas.isel(member=0, time=0).values.ravel(), 280 + 4 * np.arange(8) + 1.5)
    assert e3.tasmax.attrs["source_variables"] == "TREFMXAV"
    assert e3.pr.attrs["source_variables"] == "PRECC + PRECL"
    np.testing.assert_allclose(e3.pr.values, 3e-5, rtol=1e-6)
    np.testing.assert_allclose(e3.siconca.isel(member=0, time=0).values.ravel()[0], 50.0)  # NaN renormalised
    assert "regrid_method" in e3.tas.attrs

    # --- hierarchy metadata ---
    assert tree.attrs["structure"].startswith("<model>/<scenario>/atmos_2d")
    assert tree["E3SMv3"].attrs["grid"].startswith("regular")
    assert tree["E3SMv3/G6-1.5K-HiLLA/atmos_2d/month"].attrs["grid"].startswith("regridded")
    assert tree["CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month"].attrs["grid"] == "native"
    assert tree["CESM2-WACCM"].attrs["grid"] == "native"


def test_resume_skips_complete_variables(sources):
    store = sources / "out.zarr"
    assert _run(store, "--model", "MIROC-ES2H") == 0
    report = sources / "r2.json"
    assert _run(store, "--model", "MIROC-ES2H", "--report", str(report)) == 0
    import json

    statuses = {r["variable"]: r["status"] for r in json.loads(report.read_text()) if r["group"].endswith("/month")}
    assert set(statuses.values()) <= {"exists", "missing"}
    assert statuses["tas"] == "exists"


def test_fraction_label_with_percent_values_is_not_rescaled(sources):
    """CESM RHREFHT: units "fraction" but values already in percent (seen on the hub 2026-11-18)."""
    import json

    for p in (sources / "cesm").rglob("*.cam.h0.RHREFHT.*.nc"):
        ds = xr.load_dataset(p, decode_times=False)
        ds["RHREFHT"] = (ds["RHREFHT"] * 100).assign_attrs(units="fraction")  # 70, labelled fraction
        ds.to_netcdf(p)
    store, report = sources / "out.zarr", sources / "r.json"
    _run(store, "--model", "CESM2-WACCM", "--freq", "month", "--report", str(report))
    rows = {r["variable"]: r for r in json.loads(report.read_text()) if r["group"]}
    assert rows["hurs"]["status"] == "written"
    mon = xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month")
    np.testing.assert_allclose(mon.hurs.sel(member="001").values, 70.0, rtol=1e-6)
    assert "already percent" in mon.hurs.attrs["comment"]
    np.testing.assert_allclose(mon.clt.sel(member="001").values, 60.0, rtol=1e-6)  # true fraction still x100


def test_sanity_check_rejects_bad_units(sources):
    """TREFHT in degC but labelled K can't be detected from units -> range check rejects it."""
    import json

    p = next((sources / "cesm").rglob("*.002.cam.h0.TREFHT.*.nc"))  # not the first member
    ds = xr.load_dataset(p, decode_times=False)
    ds["TREFHT"] = (ds["TREFHT"] - 273.15).assign_attrs(units="K")
    ds.to_netcdf(p)
    store, report = sources / "out.zarr", sources / "r.json"
    _run(store, "--model", "CESM2-WACCM", "--freq", "month", "--report", str(report))
    rows = {r["variable"]: r for r in json.loads(report.read_text()) if r["group"]}
    assert rows["tas"]["status"] == "rejected"
    assert "tas" not in xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month")


def test_interrupted_variable_is_rebuilt(sources):
    import zarr

    store = sources / "out.zarr"
    assert _run(store, "--model", "MIROC-ES2H") == 0
    grp = zarr.open_group(str(store), path="MIROC-ES2H/SSP2-4.5/atmos_2d/month", mode="a")
    grp["tas"][0] = np.zeros(grp["tas"].shape[1:], "f4")  # corrupt, then mark incomplete
    grp.attrs["complete_variables"] = [v for v in grp.attrs["complete_variables"] if v != "tas"]
    assert _run(store, "--model", "MIROC-ES2H") == 0
    ds = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month")
    np.testing.assert_allclose(ds.tas.values, 288.0)
    assert "tas" in zarr.open_group(str(store), path="MIROC-ES2H/SSP2-4.5/atmos_2d/month").attrs["complete_variables"]


# ---------------------------------------------------------------------------
# Remote sources: CDF-5, per-variable zarr stores, already-regular E3SM data
# ---------------------------------------------------------------------------


@pytest.fixture()
def remote_hub(tmp_path, monkeypatch):
    """A fake remote bucket on fsspec's memory:// filesystem (same code path as s3://)."""
    import fsspec

    mem = fsspec.filesystem("memory")
    mem.store.clear()
    mem.pseudo_dirs.clear()
    mem.pseudo_dirs.append("")
    make_map(tmp_path / "map.nc")
    t, b = _monthly_axis(2015, 1, end_stamped=True)
    enc = {"time": {"units": "days since 2015-01-01", "calendar": CAL},
           "time_bnds": {"units": "days since 2015-01-01", "calendar": CAL}}
    src = np.arange(E_NCOL, dtype="f8")

    # E3SMv3 HiLLA: CDF-5 single-variable files on ncol, EAM names, version dirs.
    for m in ("0101", "0151"):
        for var, units, vals in (("TREFHT", "K", 280 + src), ("PRECC", "m/s", np.full(E_NCOL, 1e-8)),
                                 ("PRECL", "m/s", np.full(E_NCOL, 2e-8))):
            ds = xr.Dataset({var: (("time", "ncol"), np.tile(vals, (len(t), 1)), {"units": units}),
                             "time_bnds": (("time", "nbnd"), b)},
                            coords={"time": ("time", t, {"bounds": "time_bnds"})})
            local = tmp_path / f"{var}_{m}.nc"
            ds.to_netcdf(local, format="NETCDF3_64BIT_DATA", engine="netcdf4", encoding=enc)
            mem.put(str(local), f"/hub/E3SMv3/G6-1.5K-HiLLA/v3.LR.ssp245.g6_hilla.sai.{m}/Amon/{var}/gn/v20250601/"
                                f"{var}_201501-201512.nc")
    # E3SMv3 SSP2-4.5: already on a regular grid (NetCDF4) -> must not be regridded.
    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    local = tmp_path / "tref_regular.nc"
    _write(local, "TREFHT", np.full((len(t), NLAT, NLON), 290.0), t, b, "K", lat)
    mem.put(str(local), "/hub/E3SMv3/G6-1.5K-HiLLA/v3.LR.ssp245_0101/Amon/TREFHT/gn/v20250601/TREFHT_201501-201512.nc")
    # UKESM SAI: one zarr store per variable and member; data variable named differently.
    # r2 is zarr v2 (Blosc-compressed, like CESM2-CAM MCB): its codecs must not reach the v3 store.
    for m, fmt in (("r2i1p1f2", 2), ("r3i1p1f2", 3)):
        for var, units, val in (("tas", "K", 287.0), ("pr", "kg m-2 s-1", 2e-5)):
            ds = xr.Dataset({f"{var}_mean": (("time", "lat", "lon"), np.full((len(t), NLAT, NLON), val, "f4"),
                                             {"units": units}), "time_bnds": (("time", "nbnd"), b)},
                            coords={"time": ("time", t, {"bounds": "time_bnds"}), **lat})
            ds.to_zarr(f"memory://hub/UKESM1-1/G6-1.5K-SAI/{m}/Amon/{var}.zarr", mode="w", encoding=enc,
                       zarr_format=fmt, consolidated=False)

    models = {
        "E3SMv3": {
            "family": "cam",
            "regrid": {"map_file": str(tmp_path / "map.nc"), "src_dim": "ncol"},
            "freq": {},
            "scenarios": {
                "G6-1.5K-HiLLA": {"path": {"month": "memory://hub/E3SMv3/G6-1.5K-HiLLA/v3.LR.ssp245.g6_hilla.sai."
                                                    "{member}/Amon/{var}/gn/*/{var}_*.nc"},
                                  "members": {"month": ["0101", "0151"]}},
                "SSP2-4.5": {"path": {"month": "memory://hub/E3SMv3/G6-1.5K-HiLLA/v3.LR.ssp245_{member}/Amon/{var}/"
                                               "gn/*/{var}_*.nc"},
                             "members": {"month": ["0101"]}},
            },
        },
        "UKESM1-1": {
            "family": "cmor",
            "freq": {},
            "scenarios": {"G6-1.5K-SAI": {"path": {"month": "memory://hub/UKESM1-1/G6-1.5K-SAI/{member}/Amon/{var}.zarr"},
                                          "members": {"month": ["r2i1p1f2", "r3i1p1f2"]}}},
        },
    }
    monkeypatch.setattr(config, "MODELS", models)
    monkeypatch.setattr(config, "SOURCE_STORAGE_OPTIONS", {})
    downloads = tmp_path / "downloads"
    monkeypatch.setenv("GEOMIP_DOWNLOAD_DIR", str(downloads))
    yield downloads
    mem.store.clear()


def test_sniff_format(tmp_path):
    from geomip_store.sources import sniff_format

    for fmt, kw in (("cdf5", {"format": "NETCDF3_64BIT_DATA", "engine": "netcdf4"}),
                    ("cdf", {"format": "NETCDF3_64BIT", "engine": "scipy"}),
                    ("hdf5", {"format": "NETCDF4", "engine": "h5netcdf"})):
        p = tmp_path / f"{fmt}.nc"
        xr.Dataset({"a": ("x", np.arange(3.0))}).to_netcdf(p, **kw)
        assert sniff_format(str(p), {}) == fmt


def test_remote_cdf5_zarr_and_regular_e3sm(remote_hub, tmp_path):
    store = tmp_path / "out.zarr"
    report = tmp_path / "report.json"
    assert _run(store, "--report", str(report)) == 0

    # CDF-5 on ncol: downloaded, regridded, PRECC + PRECL summed; downloads cleaned up afterwards.
    e3 = xr.open_zarr(store, group="E3SMv3/G6-1.5K-HiLLA/atmos_2d/month")
    assert e3.sizes == {"member": 2, "time": 12, "lat": E_NLAT, "lon": E_NLON}
    np.testing.assert_allclose(e3.tas.isel(member=1, time=0).values.ravel(), 280 + 4 * np.arange(8) + 1.5)
    np.testing.assert_allclose(e3.pr.values, 3e-5, rtol=1e-6)
    assert "regrid_method" in e3.tas.attrs
    assert remote_hub.exists() and not any(remote_hub.rglob("*.nc"))

    # Already regular: written on its own grid, no regrid attrs.
    ref = xr.open_zarr(store, group="E3SMv3/SSP2-4.5/atmos_2d/month")
    assert ref.sizes == {"member": 1, "time": 12, "lat": NLAT, "lon": NLON}
    assert "regrid_method" not in ref.tas.attrs
    assert zarr_attrs(store, "E3SMv3/SSP2-4.5/atmos_2d/month")["grid"] == "native"
    assert zarr_attrs(store, "E3SMv3/G6-1.5K-HiLLA/atmos_2d/month")["grid"].startswith("regridded")

    # Per-variable zarr stores, renamed from tas_mean / pr_mean.
    uk = xr.open_zarr(store, group="UKESM1-1/G6-1.5K-SAI/atmos_2d/month")
    assert set(uk.data_vars) == {"tas", "pr"} and list(uk.member.values) == ["r2i1p1f2", "r3i1p1f2"]
    np.testing.assert_allclose(uk.tas.values, 287.0)
    assert uk.time.values[0] == cftime.DatetimeNoLeap(2015, 1, 16, 12)


def zarr_attrs(store, group):
    import zarr

    return dict(zarr.open_group(str(store), path=group, mode="r").attrs)


def test_builder_prefers_newest_version_folder(tmp_path):
    """Overlapping files in two DDMMYYYY version folders: values come from the newer one."""
    from geomip_store.sources import SourceReader, SourceSpec

    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t, b = _monthly_axis(2015, 1, end_stamped=False)
    for ver, val in (("10112025", 280.0), ("13112025", 290.0)):
        _write(tmp_path / f"run_0101/Amon/TREFHT/gn/{ver}/TREFHT_201501_201512.nc", "TREFHT",
               np.full((len(t), NLAT, NLON), val), t, b, "K", lat)
    spec = SourceSpec("E3SMv3", "SSP2-4.5", "month", f"{tmp_path}/run_{{member}}/Amon/{{var}}/gn/*/{{var}}_*.nc",
                      ["0101"])
    paths = spec.glob("0101", "TREFHT")
    assert "13112025" in paths[0]
    da = SourceReader(spec).open("0101", "TREFHT")
    assert da.sizes["time"] == 12
    np.testing.assert_allclose(da.values, 290.0)


def test_public_bucket_read_anonymously(monkeypatch):
    from geomip_store.sources import storage_options_for

    creds = {"anon": False, "key": "x"}
    assert storage_options_for("s3://ncar-cesm2-arise/CESM2-WACCM-SSP245/a/b.nc", creds) == {"anon": True}
    assert storage_options_for("s3://reflective-persistent-prod-large/x.nc", creds) is creds
    assert storage_options_for("/glade/campaign/x.nc", creds) is creds


def test_members_may_mix_equivalent_sources_only(sources, tmp_path):
    """Member 002 has PRECC + PRECL instead of PRECT: pr is still built (same quantity),
    but tasmax from TREFHTMX on one member and TREFMXAV on another is not."""
    import json

    cesm = sources / "cesm"
    for f in cesm.rglob(f"{CASE}.002.cam.h0.PRECT.*.nc"):
        f.unlink()
    for f in cesm.rglob(f"{CASE}.002.cam.h0.TREFHTMX.*.nc"):
        ds = xr.load_dataset(f, decode_times=False)
        ds.rename({"TREFHTMX": "TREFMXAV"}).to_netcdf(str(f).replace("TREFHTMX", "TREFMXAV"))
        f.unlink()
    p = next(cesm.rglob(f"{CASE}.002.cam.h0.PRECC.*.nc"))
    ds = xr.load_dataset(p, decode_times=False).rename({"PRECC": "PRECL"})
    ds["PRECL"] = (ds["PRECL"] * 2).assign_attrs(units="m/s")
    ds.to_netcdf(str(p).replace(".PRECC.", ".PRECL."))

    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    _run(store, "--model", "CESM2-WACCM", "--freq", "month", "--report", str(report))
    rows = {r["variable"]: r for r in json.loads(report.read_text()) if r["group"]}
    assert rows["pr"]["status"] == "written"
    assert rows["tasmax"]["status"] == "skipped" and "non-equivalent" in rows["tasmax"]["detail"]

    mon = xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month")
    np.testing.assert_allclose(mon.pr.sel(member="001").values, 3e-5, rtol=1e-6)  # PRECT
    np.testing.assert_allclose(mon.pr.sel(member="002").values, 3e-5, rtol=1e-6)  # PRECC + PRECL
    assert mon.pr.attrs["source_variables"] == "001: PRECT; 002: PRECC + PRECL"


def test_output_storage_options(monkeypatch):
    hub = config.output_storage_options("s3://reflective-persistent-prod-large/geomip.zarr")
    assert "endpoint_url" not in hub and "key" not in hub  # default AWS credential chain
    assert config.output_storage_options("/tmp/x.zarr") == {}
    monkeypatch.delenv("R2_ACCOUNT_ID", raising=False)
    with pytest.raises(RuntimeError, match="R2"):
        config.output_storage_options("s3://reflective-data-store/geomip.zarr")
    monkeypatch.setenv("R2_ACCOUNT_ID", "abc")
    r2 = config.output_storage_options("s3://reflective-data-store/geomip.zarr")
    assert r2["endpoint_url"] == "https://abc.r2.cloudflarestorage.com"
    assert config.OUTPUT_STORE.startswith("s3://reflective-persistent-prod-large/") or "GEOMIP_STORE_URL" in __import__("os").environ


def test_unusable_download_dir_stops_before_any_group(sources, tmp_path, monkeypatch):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")  # a file where a directory is expected
    monkeypatch.setenv("GEOMIP_DOWNLOAD_DIR", str(blocker / "sub"))
    store = tmp_path / "out.zarr"
    assert _run(store, "--model", "MIROC-ES2H") == 1
    assert not store.exists()


def test_streamable_remote_files_do_not_touch_download_dir(tmp_path, monkeypatch):
    """Remote NetCDF4/NetCDF3 files stream from S3; only CDF-5 needs the scratch dir."""
    import fsspec

    from geomip_store.sources import SourceReader, SourceSpec

    mem = fsspec.filesystem("memory")
    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t, b = _monthly_axis(2015, 1, end_stamped=False)
    local = tmp_path / "tas.nc"
    _write(local, "tas", np.full((len(t), NLAT, NLON), 288.0), t, b, "K", lat)
    mem.put(str(local), "/stream/r01/tas_x_r01.nc")
    monkeypatch.setenv("GEOMIP_DOWNLOAD_DIR", "/nonexistent-root/should-not-be-created")
    reader = SourceReader(SourceSpec("M", "S", "month", "memory://stream/{member}/{var}_x_{member}.nc", ["r01"]))
    np.testing.assert_allclose(reader.open("r01", "tas").values, 288.0)
    assert reader._download_dir is None
    reader.close()
    mem.rm("/stream", recursive=True)


def test_sources_are_read_in_time_slices(sources, monkeypatch):
    """Each file is split into time blocks (not one block per file), bounding worker memory."""
    from geomip_store.sources import SourceReader, SourceSpec

    monkeypatch.setitem(config.PREFERRED_TIME_CHUNK, "month", 5)
    spec = SourceSpec("CESM2-WACCM", "G6-1.5K-SAI", "month",
                      f"{sources}/cesm/{CASE}.{{member}}/atm/proc/tseries/month_1/{CASE}.{{member}}.cam.h0.{{var}}.*.nc",
                      ["001"])
    da = SourceReader(spec).open("001", "TREFHT")
    assert da.sizes["time"] == 24
    assert max(da.chunks[da.get_axis_num("time")]) <= 5


def test_iris_file_with_grid_mapping_variable_is_renamed(tmp_path):
    """UKESM iris output: 'air_temperature' plus a scalar 'latitude_longitude' grid-mapping variable."""
    from geomip_store.sources import SourceReader, SourceSpec

    t, b = _monthly_axis(2035, 1, end_stamped=False)
    ds = xr.Dataset(
        {"air_temperature": (("time", "latitude", "longitude"), np.full((12, NLAT, NLON), 287.0, "f4"),
                             {"units": "K", "grid_mapping": "latitude_longitude"}),
         "latitude_longitude": ((), np.int32(-2147483647)),
         "time_bnds": (("time", "nbnd"), b),
         "latitude_bnds": (("latitude", "nbnd"), np.zeros((NLAT, 2)))},
        coords={"time": ("time", t, {"bounds": "time_bnds"}), "latitude": np.linspace(-60, 60, NLAT),
                "longitude": np.linspace(0, 300, NLON)})
    p = tmp_path / "r2i1p1f2/mon/tas/tas_mon_UKESM1-1-LL_G6-1p5K-SAI_r2i1p1f2_203501-203512.nc"
    p.parent.mkdir(parents=True)
    ds.to_netcdf(p, encoding={"time": {"units": "days since 2035-01-01", "calendar": CAL},
                              "time_bnds": {"units": "days since 2035-01-01", "calendar": CAL}})
    spec = SourceSpec("UKESM1-1", "G6-1.5K-SAI", "month", f"{tmp_path}/{{member}}/mon/{{var}}/{{var}}_mon_*.nc",
                      ["r2i1p1f2"])
    da = SourceReader(spec).open("r2i1p1f2", "tas")
    assert da.name == "tas" and set(da.dims) == {"time", "lat", "lon"}
    np.testing.assert_allclose(da.values, 287.0)


def test_worker_settings_fit_the_machine(monkeypatch):
    monkeypatch.setattr(build, "machine_memory", lambda: 15 * 10**9)
    s = build.worker_settings(3)
    assert s["n_workers"] == 3 and s["threads_per_worker"] == 2
    assert s["memory_limit"] * 3 <= 0.6 * 15 * 10**9 + 1  # workers leave 40% for main, Jupyter, OS
    assert build.worker_settings(3, "2GB")["memory_limit"] == 2 * 10**9


def test_check_reports_groups_without_writing(sources, tmp_path, capsys):
    import json

    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    assert build.main(["--store", str(store), "--check", "--report", str(report), "--log-level", "ERROR"]) == 0
    assert not store.exists()
    out = capsys.readouterr().out
    assert "| CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month | 3 | 24; 24-24 | 2015-01 to 2016-12 | noleap |" in out
    assert "Memory: machine" in out
    rows = [r for r in json.loads(report.read_text()) if r["variable"] == "*" and r["status"].startswith("check")]
    assert {r["status"] for r in rows} <= {"check-ok", "check-warn"}
    e3 = next(r for r in rows if r["group"].startswith("E3SMv3"))
    assert e3["status"] == "check-ok"


# ---------------------------------------------------------------------------
# A remote filesystem as strict as s3fs: unknown filesystem options are an error
# (s3fs passes them to aiobotocore's AioSession, which raises TypeError).
# ---------------------------------------------------------------------------


@pytest.fixture()
def strict_fs():
    import fsspec
    from fsspec.implementations.memory import MemoryFileSystem

    class StrictFS(MemoryFileSystem):
        protocol = ("strict",)
        opened_block_sizes: list = []

        def __init__(self, *args, **kwargs):
            unknown = set(kwargs) - {"anon", "key", "secret", "config_kwargs", "skip_instance_cache"}
            if unknown:
                raise TypeError(f"AioSession.__init__() got an unexpected keyword argument {sorted(unknown)[0]!r}")
            super().__init__()

        @classmethod
        def _strip_protocol(cls, path):
            return MemoryFileSystem._strip_protocol(path.replace("strict://", "memory://", 1))

        def _open(self, path, mode="rb", block_size=None, **kwargs):
            StrictFS.opened_block_sizes.append(block_size)
            return super()._open(path, mode, block_size=block_size, **kwargs)

    fsspec.register_implementation("strict", StrictFS, clobber=True)
    StrictFS.opened_block_sizes.clear()
    yield StrictFS
    MemoryFileSystem.store.clear()


def test_remote_open_passes_buffer_size_to_files_not_filesystem(strict_fs, tmp_path):
    from geomip_store.sources import SourceReader, SourceSpec

    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t, b = _monthly_axis(2015, 1, end_stamped=False)
    for m in ("001", "002"):
        local = tmp_path / f"tas_{m}.nc"
        _write(local, "tas", np.full((len(t), NLAT, NLON), 288.0), t, b, "K", lat)
        strict_fs().put(str(local), f"/strictbucket/{m}/tas_x_{m}.nc")
    spec = SourceSpec("M", "S", "month", "strict://strictbucket/{member}/{var}_x_{member}.nc", ["001", "002"],
                      storage_options={"anon": False})
    strict_fs.opened_block_sizes.clear()  # ignore the uploads above
    reader = SourceReader(spec)
    for m in ("001", "002"):
        np.testing.assert_allclose(reader.open(m, "tas").values, 288.0)
    reader.close()
    # format sniff reads 64 KB; data files keep a 4 MB buffer (not s3fs's 50 MB default)
    assert 2**16 in strict_fs.opened_block_sizes and 4 * 2**20 in strict_fs.opened_block_sizes
    assert all(bs in (2**16, 4 * 2**20) for bs in strict_fs.opened_block_sizes), strict_fs.opened_block_sizes


def test_end_stamped_monthly_and_daily_without_bounds_are_recentred(tmp_path):
    """CESM2-CAM MCB zarr copies have no time bounds and January stamped 1 Feb 00:00."""
    from geomip_store.sources import SourceReader, SourceSpec

    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    tm, _ = _monthly_axis(2035, 1, end_stamped=True)
    xr.Dataset({"TREFHT": (("time", "lat", "lon"), np.zeros((12, NLAT, NLON), "f4"), {"units": "K"})},
               coords={"time": tm, **lat}).to_zarr(tmp_path / "001" / "TREFHT.zarr", zarr_format=3, consolidated=False)
    spec = SourceSpec("CESM2-CAM", "G6-1.5K-MCB", "month", f"{tmp_path}/{{member}}/{{var}}.zarr", ["001"],
                      end_stamped=True)
    t = SourceReader(spec).open("001", "TREFHT")["time"].values
    assert t[0] == cftime.DatetimeNoLeap(2035, 1, 16, 12) and t[-1] == cftime.DatetimeNoLeap(2035, 12, 16, 12)
    # CMOR-style sources (end_stamped False) are left alone
    spec2 = SourceSpec("X", "S", "month", spec.path, ["001"], end_stamped=False)
    assert SourceReader(spec2).open("001", "TREFHT")["time"].values[0] == cftime.DatetimeNoLeap(2035, 2, 1)


def test_check_flags_groups_whose_sources_fail_to_open(sources, tmp_path, monkeypatch, capsys):
    import json

    from geomip_store import sources as src_mod

    real_open = src_mod.SourceReader.open

    def broken(self, member, var):
        if self.spec.model == "MIROC-ES2H":
            raise TypeError("AioSession.__init__() got an unexpected keyword argument 'block_size'")
        return real_open(self, member, var)

    monkeypatch.setattr(src_mod.SourceReader, "open", broken)
    report = tmp_path / "r.json"
    assert build.main(["--store", str(tmp_path / "o.zarr"), "--check", "--model", "MIROC-ES2H",
                       "--report", str(report), "--log-level", "ERROR"]) == 2
    out = capsys.readouterr().out
    assert "failed to open" in out and "| ok |" not in out
    rows = [r for r in json.loads(report.read_text()) if r["variable"] == "*"]
    assert any(r["status"] == "check-fail" for r in rows)


def test_shorter_members_are_nan_padded_with_metadata(sources, tmp_path):
    """Member 002's TREFHT stops a year early: nothing is cut, 002 is NaN for 2016,
    and the variable says so. Member 003 has no files at all."""
    p = next((sources / "cesm").rglob(f"{CASE}.002.cam.h0.TREFHT.*.nc"))
    ds = xr.load_dataset(p, decode_times=False).isel(time=slice(0, 12))
    ds.to_netcdf(p)
    store = tmp_path / "out.zarr"
    assert _run(store, "--model", "CESM2-WACCM", "--freq", "month") == 0
    mon = xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month")
    assert mon.sizes["time"] == 24  # union, not the 12-step intersection
    tas = mon.tas
    np.testing.assert_allclose(tas.sel(member="001").values, 288.0)
    assert np.isfinite(tas.sel(member="002").isel(time=slice(0, 12)).values).all()
    assert np.isnan(tas.sel(member="002").isel(time=slice(12, None)).values).all()
    note = tas.attrs["missing_data"]
    assert "member 002: 2016-01 to 2016-12 (12 months)" in note
    assert "member 003: no data" in note and "member 001" not in note
    # other variables: 002 complete, only 003 missing
    assert "member 002" not in mon.ps.attrs["missing_data"]
    root = xr.open_datatree(store, engine="zarr")
    assert "missing_data" in root.attrs["description"]


def test_member_starting_late_passes_range_check(sources, tmp_path):
    """Range check samples each member's first real time step, not time 0 (NaN for late starters)."""
    import json

    p = next((sources / "cesm").rglob(f"{CASE}.002.cam.h0.TREFHT.*.nc"))
    xr.load_dataset(p, decode_times=False).isel(time=slice(6, None)).to_netcdf(p)
    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    _run(store, "--model", "CESM2-WACCM", "--freq", "month", "--report", str(report))
    rows = {r["variable"]: r for r in json.loads(report.read_text()) if r["group"]}
    assert rows["tas"]["status"] == "written"
    tas = xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month").tas
    assert "member 002: 2015-01 to 2015-06 (6 months)" in tas.attrs["missing_data"]


def test_first_member_starting_late_keeps_variable_name(sources, tmp_path):
    """Padding the start of the first member put an unnamed NaN block first in the
    concat, so the variable lost its name and to_zarr failed with KeyError('tas')
    (CESM2-CAM G6-1.5K-MCB: members start in 2033 and 2035)."""
    import json

    for p in (sources / "cesm").rglob(f"{CASE}.001.cam.h0.*.nc"):
        xr.load_dataset(p, decode_times=False).isel(time=slice(6, None)).to_netcdf(p)
    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    _run(store, "--model", "CESM2-WACCM", "--freq", "month", "--report", str(report))
    rows = {r["variable"]: r for r in json.loads(report.read_text()) if r["group"]}
    assert rows["tas"]["status"] == "written", rows["tas"]
    mon = xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month")
    assert "tas" in mon and not any(v.startswith(("full_like", "__xarray")) for v in mon.data_vars)
    assert np.isnan(mon.tas.sel(member="001").isel(time=slice(0, 6)).values).all()
    assert "member 001: 2015-01 to 2015-06 (6 months)" in mon.tas.attrs["missing_data"]


def test_misaligned_time_stamps_are_refused(sources, tmp_path):
    """A CMOR-style variable stamped at 00:00 on the 1st (start or end of the month?
    can't tell) next to mid-month variables would interleave in a union: refuse the
    group rather than guess, or shift it by a month."""
    import json

    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t, _ = _monthly_axis(2015, 1, end_stamped=True)  # 1 Feb 00:00 ... 1 Jan 00:00
    xr.Dataset({"clt": (("time", "lat", "lon"), np.full((12, NLAT, NLON), 60.0, "f4"), {"units": "%"})},
               coords={"time": t, **lat}).to_netcdf(sources / "miroc/Amon/clt_baseline_r01.nc",
                                                     encoding={"time": {"units": "days since 2015-01-01",
                                                                        "calendar": CAL}})
    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    _run(store, "--model", "MIROC-ES2H", "--freq", "month", "--report", str(report))
    rows = [r for r in json.loads(report.read_text()) if r["group"].endswith("SSP2-4.5/atmos_2d/month")]
    assert any(r["status"] == "failed" and "don't line up" in r["detail"] for r in rows)
    assert not (store / "MIROC-ES2H/SSP2-4.5/atmos_2d/month/tas").exists()

def test_zero_length_initial_record_is_dropped(tmp_path):
    """CESM/E3SM daily output starts with the run's initial state: bounds [start, start]
    (or, without bounds, an end stamp at 00:00 on the run's first day). It is not a mean."""
    import datetime

    from geomip_store.sources import SourceReader, SourceSpec

    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    d0 = cftime.datetime(2035, 1, 1, calendar=CAL)
    t, b = _daily_axis(d0, 10)
    t = np.concatenate([[d0], t])
    b = np.concatenate([[[d0, d0]], b])
    _write(tmp_path / "bnds" / "001" / "TREFHT.nc", "TREFHT", np.full((11, NLAT, NLON), 288.0), t, b, "K", lat)
    spec = SourceSpec("CESM2-WACCM", "S", "day", f"{tmp_path}/bnds/{{member}}/{{var}}.nc", ["001"], end_stamped=True)
    times = SourceReader(spec).open("001", "TREFHT")["time"].values
    assert len(times) == 10 and times[0] == cftime.DatetimeNoLeap(2035, 1, 1, 12)

    xr.Dataset({"TREFHT": (("time", "lat", "lon"), np.zeros((11, NLAT, NLON), "f4"), {"units": "K"})},
               coords={"time": t, **lat}).to_zarr(tmp_path / "nob" / "001" / "TREFHT.zarr", zarr_format=3,
                                                  consolidated=False)
    spec = SourceSpec("CESM2-CAM", "S", "day", f"{tmp_path}/nob/{{member}}/{{var}}.zarr", ["001"], end_stamped=True)
    times = SourceReader(spec).open("001", "TREFHT")["time"].values
    assert len(times) == 10 and times[0] == cftime.DatetimeNoLeap(2035, 1, 1, 12)
    assert times[-1] == cftime.DatetimeNoLeap(2035, 1, 10, 12) and (times[1] - times[0]) == datetime.timedelta(days=1)


def test_unreadable_member_is_left_empty_not_the_whole_variable(sources, tmp_path):
    """Member 002's daily TREFHT files hold other fields only: tas is still written for
    001, with 002 NaN and named in missing_data / missing_members."""
    import json

    for p in (sources / "cesm").rglob(f"{CASE}.002.cam.h1.TREFHT.*.nc"):
        ds = xr.load_dataset(p, decode_times=False)
        ds = ds.rename({"TREFHT": "FOO"})
        ds["BAR"] = ds["FOO"]
        ds.to_netcdf(p)
    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    assert _run(store, "--model", "CESM2-WACCM", "--freq", "day", "--report", str(report)) == 0
    tas = xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/day").tas
    assert np.isfinite(tas.sel(member="001").values).all()
    assert np.isnan(tas.sel(member="002").values).all()
    assert "member 002: no data" in tas.attrs["missing_data"]
    assert "002" in tas.attrs["missing_members"]
    rows = [r for r in json.loads(report.read_text()) if r["variable"] == "tas"]
    assert any(r["status"] == "warning" and "FOO" in r["detail"] for r in rows)
    assert any(r["status"] == "written" for r in rows)


def _write_staggered_winds(root: Path, member="r01"):
    """UKESM-style Arakawa C-grid: uas on longitudes shifted half a cell, vas on
    cell-edge latitudes (one more, including the ends)."""
    t, b = _monthly_axis(2015, 1, end_stamped=False)
    lat, lon = np.linspace(-60, 60, NLAT), np.linspace(0, 300, NLON)
    u_grid = {"lat": lat, "lon": lon + 30.0}
    v_lat = np.linspace(-80, 80, NLAT + 1)
    v_grid = {"lat": v_lat, "lon": lon}
    _write(root / f"Amon/uas_baseline_{member}.nc", "uas", np.full((len(t), NLAT, NLON), 5.0), t, b, "m s-1", u_grid)
    vas = np.broadcast_to(v_lat[None, :, None], (len(t), NLAT + 1, NLON)) / 10.0
    _write(root / f"Amon/vas_baseline_{member}.nc", "vas", vas, t, b, "m s-1", v_grid)


def test_staggered_winds_are_put_on_the_group_grid(sources, tmp_path):
    """Writing a variable with its own lat/lon in append mode would silently relabel every
    variable in the group; staggered winds are interpolated to the group's grid instead."""
    _write_staggered_winds(sources / "miroc")
    store = tmp_path / "out.zarr"
    assert _run(store, "--model", "MIROC-ES2H") == 0
    ds = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month")
    np.testing.assert_allclose(ds.lon.values, np.linspace(0, 300, NLON))
    np.testing.assert_allclose(ds.lat.values, np.linspace(-60, 60, NLAT))
    np.testing.assert_allclose(ds.uas.values, 5.0, rtol=1e-6)
    # vas = lat / 10 on the edges -> exactly lat / 10 at the centres
    np.testing.assert_allclose(ds.vas.isel(member=0, time=0, lon=0).values, np.linspace(-6, 6, NLAT), rtol=1e-5)
    assert "staggered" in ds.uas.attrs["grid_note"] and "grid_note" not in ds.tas.attrs


def test_resume_never_overwrites_group_coordinates(sources, tmp_path):
    """A variable whose grid can't be matched to the one already written is refused."""
    import json

    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    assert _run(store, "--model", "MIROC-ES2H") == 0
    lat = {"lat": np.linspace(-60, 60, NLAT * 2), "lon": np.linspace(0, 300, NLON)}  # finer grid
    t, b = _monthly_axis(2015, 1, end_stamped=False)
    _write(sources / "miroc/Amon/uas_baseline_r01.nc", "uas", np.full((len(t), NLAT * 2, NLON), 5.0), t, b,
           "m s-1", lat)
    _run(store, "--model", "MIROC-ES2H", "--report", str(report))
    rows = {r["variable"]: r for r in json.loads(report.read_text()) if r["group"]}
    assert rows["uas"]["status"] == "failed" and "grid differs" in rows["uas"]["detail"]
    ds = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month")
    assert ds.sizes["lat"] == NLAT and "uas" not in ds


def test_check_reports_staggered_grids(sources, tmp_path, capsys):
    _write_staggered_winds(sources / "miroc")
    build.main(["--store", str(tmp_path / "o.zarr"), "--check", "--model", "MIROC-ES2H", "--log-level", "ERROR"])
    assert "interpolated from staggered grid: ['uas', 'vas']" in capsys.readouterr().out


def test_resume_refuses_group_whose_coordinates_were_relabelled(sources, tmp_path):
    """A group whose lon was shifted by an older version (UKESM uas) must not be resumed
    on the wrong grid: it is reported for --overwrite and nothing is added."""
    import json

    import zarr

    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    assert _run(store, "--model", "MIROC-ES2H") == 0
    group = "MIROC-ES2H/SSP2-4.5/atmos_2d/month"
    zarr.open_group(store, path=group, mode="a")["lon"][:] = np.linspace(0, 300, NLON) + 30.0
    _write_staggered_winds(sources / "miroc")  # something left to do
    assert _run(store, "--model", "MIROC-ES2H", "--report", str(report)) == 2
    rows = [r for r in json.loads(report.read_text()) if r["variable"] == "*"]
    assert rows and "--overwrite" in rows[0]["detail"]
    assert "uas" not in xr.open_zarr(store, group=group)
    # --overwrite rebuilds it on the right grid
    assert _run(store, "--model", "MIROC-ES2H", "--overwrite") == 0
    np.testing.assert_allclose(xr.open_zarr(store, group=group).lon.values, np.linspace(0, 300, NLON))


def test_status_lists_completed_variables(sources, tmp_path, capsys):
    store = tmp_path / "out.zarr"
    _run(store, "--model", "MIROC-ES2H")
    capsys.readouterr()
    assert build.main(["--store", str(store), "--status", "--model", "MIROC-ES2H", "--model", "CESM2-WACCM",
                       "--log-level", "ERROR"]) == 0
    out = capsys.readouterr().out
    assert "MIROC-ES2H/SSP2-4.5/atmos_2d/month" in out and "complete, 12 steps" in out
    assert "CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month" in out and "not started" in out


def test_regrid_in_slices_matches_whole_block(sources):
    """_apply works through time steps in slices (bounded memory); a block that isn't a
    multiple of the slice size, with NaNs, gives the same answer as one matrix product."""
    r = MapFileRegridder(str(sources / "map.nc"))
    rng = np.random.default_rng(1)
    x = rng.normal(288, 5, (MapFileRegridder.ROWS_PER_SLICE * 2 + 5, r.n_a)).astype("f4")
    x[3, :5] = np.nan
    got = r._apply(x)
    valid = np.isfinite(x).astype("f8")
    num = (r.weights @ np.where(valid > 0, x, 0).astype("f8").T).T
    den = (r.weights @ valid.T).T
    want = np.where(den > 0, num / den * r.weight_sum, np.nan).reshape(len(x), r.nlat, r.nlon)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_downloads_left_by_killed_runs_are_removed(tmp_path):
    import os
    import subprocess

    from geomip_store.sources import remove_stale_downloads

    dead = subprocess.Popen(["true"])
    dead.wait()
    dirs = {}
    for name, pid in (("dead", dead.pid), ("alive", os.getpid()), ("old", None), ("fresh", None)):
        d = tmp_path / f"geomip_src_{name}"
        d.mkdir()
        (d / "f.nc").write_bytes(b"x" * 1000)
        if pid is not None:
            (d / "owner.pid").write_text(str(pid))
        dirs[name] = d
    os.utime(dirs["old"], (0, 0))
    (tmp_path / "unrelated").mkdir()
    remove_stale_downloads(str(tmp_path))
    assert not dirs["dead"].exists() and not dirs["old"].exists()
    assert dirs["alive"].exists() and dirs["fresh"].exists() and (tmp_path / "unrelated").exists()


def test_large_remote_netcdf3_is_downloaded_not_streamed(remote_hub, tmp_path, monkeypatch):
    """scipy loads a streamed netCDF3 file whole on every open (E3SMv2 daily: 1.5 GB per
    file per worker); above the threshold the file is downloaded and read lazily."""
    import fsspec

    from geomip_store import sources as src_mod
    from geomip_store.sources import SourceReader, SourceSpec

    t, b = _daily_axis(cftime.datetime(2036, 1, 1, calendar=CAL), 30)
    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    local = tmp_path / "tref3.nc"
    _write(local, "TREFHT", np.full((30, NLAT, NLON), 288.0), t, b, "K", lat)
    xr.load_dataset(local, decode_times=False).to_netcdf(tmp_path / "tref3_64.nc", format="NETCDF3_64BIT")
    fsspec.filesystem("memory").put(str(tmp_path / "tref3_64.nc"), "/hub/E3SMv2/001/TREFHT_day.nc")
    spec = SourceSpec("E3SMv2", "G6-1.5K-MCB", "day", "memory://hub/E3SMv2/{member}/{var}_day.nc", ["001"],
                      storage_options={})

    r = SourceReader(spec)
    np.testing.assert_allclose(r.open("001", "TREFHT").values, 288.0)
    assert r._download_dir is None  # small: streamed
    r.close()

    monkeypatch.setattr(src_mod, "CDF3_STREAM_MAX_BYTES", 1000)
    r = SourceReader(spec)
    da = r.open("001", "TREFHT")
    assert any(Path(r.download_dir).glob("*TREFHT_day.nc"))
    np.testing.assert_allclose(da.values, 288.0)
    assert da.sizes["time"] == 30
    r.close()


def test_out_of_order_duplicated_days_keep_whole_time_blocks(tmp_path):
    """Overlapping restart segments (E3SMv2): sorting and de-duplicating by slices keeps
    365-day blocks instead of dask fancy-indexing a long daily axis into tiny pieces."""
    import datetime

    from geomip_store.sources import SourceReader, SourceSpec, conform_time

    n = 2000
    d0 = cftime.datetime(2036, 1, 1, calendar=CAL)
    lo = np.array([d0 + datetime.timedelta(days=i) for i in range(n)])
    idx = np.concatenate([np.arange(900, n), np.arange(0, 1000)])  # second half first, 100 days repeated
    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    data = np.broadcast_to(idx[:, None, None].astype("f8"), (len(idx), NLAT, NLON))
    _write(tmp_path / "001" / "TREFHT.nc", "TREFHT", data, lo[idx] + datetime.timedelta(days=1),
           np.stack([lo[idx], lo[idx] + datetime.timedelta(days=1)], 1), "K", lat)
    spec = SourceSpec("E3SMv2", "S", "day", f"{tmp_path}/{{member}}/{{var}}.nc", ["001"], end_stamped=True)
    da = SourceReader(spec).open("001", "TREFHT")
    np.testing.assert_array_equal(da.isel(lat=0, lon=0).values, np.arange(n))
    graph = dict(da.data.__dask_graph__())
    assert not any("shuffle" in str(k) or "take" in str(k) for k in graph)
    assert max(da.chunks[0]) >= 300 and len(graph) < 100

    # padding a member to a longer axis uses NaN blocks, not reindex
    longer = xr.CFTimeIndex(np.concatenate([da.indexes["time"].values,
                                            [t + datetime.timedelta(days=n) for t in da.indexes["time"].values[:500]]]))
    padded = conform_time(da, longer, 365)
    assert padded.sizes["time"] == n + 500 and np.isnan(padded.isel(time=slice(n, None)).values).all()
    np.testing.assert_array_equal(padded.isel(time=slice(0, n), lat=0, lon=0).values, np.arange(n))
    assert not any("shuffle" in str(k) for k in dict(padded.data.__dask_graph__()))


def _write_gregorian(path: Path, var, value, units, extra=None, fill_cells=False):
    """CMOR-style monthly file on the proleptic_gregorian calendar (MIROC)."""
    starts = [cftime.datetime(2035 + i // 12, i % 12 + 1, 1, calendar="proleptic_gregorian") for i in range(13)]
    lo, hi = np.array(starts[:-1]), np.array(starts[1:])
    data = np.full((12, NLAT, NLON), value, "f4")
    if fill_cells:
        data[:, 0, :] = 9.969209968386869e36  # netCDF default fill, no _FillValue attribute
    ds = xr.Dataset({var: (("time", "lat", "lon"), data, {"units": units}),
                     "time_bnds": (("time", "nbnd"), np.stack([lo, hi], 1))},
                    coords={"time": ("time", lo + (hi - lo) / 2, {"bounds": "time_bnds"}),
                            "lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)})
    for k, v in (extra or {}).items():
        ds[k] = v
    enc = {"time": {"units": "days since 2035-01-01", "calendar": "proleptic_gregorian"},
           "time_bnds": {"units": "days since 2035-01-01", "calendar": "proleptic_gregorian"},
           var: {"_FillValue": None}}
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, encoding=enc)


def test_resume_on_gregorian_calendar_matches_written_axis(sources, tmp_path):
    """The store's time axis must be re-read as cftime: a proleptic_gregorian axis decoded
    as numpy datetimes crashed (MIROC: 'timedelta64' has no total_seconds) and matched nothing."""
    for f in (sources / "miroc" / "Amon").glob("*.nc"):
        f.unlink()
    _write_gregorian(sources / "miroc/Amon/tas_baseline_r01.nc", "tas", 288.0, "K")
    store = tmp_path / "out.zarr"
    assert _run(store, "--model", "MIROC-ES2H") == 0
    _write_gregorian(sources / "miroc/Amon/pr_baseline_r01.nc", "pr", 3e-5, "kg m-2 s-1")
    assert _run(store, "--model", "MIROC-ES2H") == 0
    ds = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month")
    assert ds.sizes["time"] == 12
    np.testing.assert_allclose(ds.pr.values, 3e-5, rtol=1e-6)


def test_default_fill_values_are_masked(sources, tmp_path):
    """UKESM siconca: land cells hold 9.969e36 with no _FillValue; they become NaN, not a rejection."""
    import json

    _write_gregorian(sources / "miroc/Amon/clt_baseline_r01.nc", "clt", 60.0, "%", fill_cells=True)
    for f in (sources / "miroc" / "Amon").glob("*.nc"):
        if not f.name.startswith("clt"):
            f.unlink()
    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    assert _run(store, "--model", "MIROC-ES2H", "--report", str(report)) == 0
    rows = {r["variable"]: r["status"] for r in json.loads(report.read_text()) if r["group"]}
    assert rows["clt"] == "written"
    clt = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month").clt
    assert np.isnan(clt.isel(lat=0).values).all()
    np.testing.assert_allclose(clt.isel(lat=slice(1, None)).values, 60.0)


def test_file_with_mean_max_min_versions_uses_the_mean(tmp_path):
    """UKESM r12 daily tas: air_temperature (mean), _0 (max), _1 (min) in one file."""
    from geomip_store.sources import SourceReader, SourceSpec

    dims = ("time", "lat", "lon")
    extra = {"air_temperature_0": (dims, np.full((12, NLAT, NLON), 300.0, "f4"), {"cell_methods": "time: maximum"}),
             "air_temperature_1": (dims, np.full((12, NLAT, NLON), 270.0, "f4"), {"cell_methods": "time: minimum"})}
    _write_gregorian(tmp_path / "r12/tas.nc", "air_temperature", 288.0, "K", extra=extra)
    ds = xr.load_dataset(tmp_path / "r12/tas.nc")
    ds["air_temperature"].attrs["cell_methods"] = "time: mean"
    ds.to_netcdf(tmp_path / "r12/tas_day.nc")
    spec = SourceSpec("UKESM1-1", "G6-1.5K-SAI", "month", f"{tmp_path}/{{member}}/{{var}}_day.nc", ["r12"])
    np.testing.assert_allclose(SourceReader(spec).open("r12", "tas").values, 288.0)


def test_miroc_net_shortwave_files_are_converted(sources, tmp_path):
    """Four MIROC uploads' rsdt/rsutcs/rsdscs files hold net shortwave, positive up (all
    values <= 0). rsdt and rsutcs are recovered with rsut; rsdscs can't be and is reported,
    not written. The MCB upload (used for SSP2-4.5) is correct and must be read as-is."""
    import json

    net = {s for s, c in MIROC_SCENARIOS.items() if "recipes" in c}
    assert net == {"G6-1.5K-SAI", "G6-1.5K-HiLLA", "G6-1.5K-SAI-End", "G6-0.5K-SAI"}
    assert "G6-1.5K-MCB/Amon" in MIROC_SCENARIOS["SSP2-4.5"]["path"]["month"]
    config.MODELS["MIROC-ES2H"]["scenarios"]["SSP2-4.5"]["recipes"] = MIROC_SCENARIOS["G6-1.5K-SAI"]["recipes"]
    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t, b = _monthly_axis(2015, 1, end_stamped=False)
    rsdt, rsut, rsutcs, rsdscs, rsuscs = 340.0, 100.0, 50.0, 250.0, 50.0
    for name, val in (("rsut", rsut), ("rsdt", rsut - rsdt), ("rsutcs", rsutcs - rsdt),
                      ("rsdscs", rsuscs - rsdscs)):
        _write(tmp_path / f"miroc/Amon/{name}_baseline_r01.nc", name, np.full((len(t), NLAT, NLON), val),
               t, b, "W/m**2", lat)
    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    _run(store, "--model", "MIROC-ES2H", "--report", str(report))
    ds = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month")
    np.testing.assert_allclose(ds.rsdt.values, rsdt)
    np.testing.assert_allclose(ds.rsutcs.values, rsutcs)
    np.testing.assert_allclose(ds.rsut.values, rsut)
    assert ds.rsdt.attrs["source_variables"] == "rsut - rsdt" and "net TOA shortwave" in ds.rsdt.attrs["comment"]
    assert "rsdscs" not in ds
    rows = {r["variable"]: r for r in json.loads(report.read_text()) if r["group"]}
    assert rows["rsdscs"]["status"] == "missing" and "rsuscs" in rows["rsdscs"]["detail"]


def test_miroc_scenarios_without_override_read_shortwave_as_is(sources, tmp_path):
    """Correctly labelled files (MIROC's MCB upload) are used directly, rsdscs included."""
    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t, b = _monthly_axis(2015, 1, end_stamped=False)
    for name, val in (("rsut", 100.0), ("rsdt", 340.0), ("rsutcs", 50.0), ("rsdscs", 250.0)):
        _write(tmp_path / f"miroc/Amon/{name}_baseline_r01.nc", name, np.full((len(t), NLAT, NLON), val),
               t, b, "W/m**2", lat)
    store = tmp_path / "out.zarr"
    _run(store, "--model", "MIROC-ES2H")
    ds = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month")
    for name, val in (("rsdt", 340.0), ("rsutcs", 50.0), ("rsdscs", 250.0)):
        np.testing.assert_allclose(ds[name].values, val)
        assert ds[name].attrs["source_variables"] == name


def test_variable_comes_from_first_template_that_has_it(tmp_path):
    """Overlapping uploads (MIROC's baseline is in five folders) are never mixed:
    a variable comes from the first template with files for it."""
    from geomip_store.sources import SourceSpec

    for up, names in (("good", ("rsdt", "tas")), ("other", ("rsdt", "hurs"))):
        (tmp_path / up).mkdir()
        for n in names:
            (tmp_path / up / f"{n}_baseline_r01.nc").touch()
    spec = SourceSpec("MIROC-ES2H", "SSP2-4.5", "month",
                      [f"{tmp_path}/good/{{var}}_baseline_{{member}}.nc", f"{tmp_path}/other/{{var}}_baseline_{{member}}.nc"],
                      ["r01"])
    assert [p.split("/")[-2] for p in spec.glob("r01", "rsdt")] == ["good"]
    assert [p.split("/")[-2] for p in spec.glob("r01", "hurs")] == ["other"]
    assert spec.glob("r01", "ps") == []


def test_locator_keeps_templates_that_add_variables():
    """A folder overlapping an earlier one is still used if it adds variables
    (UKESM HiLLA's psl/uas/vas live in ap5/Amon beside apm/Amon)."""
    from geomip_store import locate

    def entry(stream, var, member="r2"):
        return locate.Entry("UKESM1-1", "G6-1.5K-HiLLA", member, "month", var,
                            f"s3://b/UKESM1-1/HiLLA/{member}/{stream}/Amon/{var}/{var}_Amon_x_{member}_gn_2035.nc",
                            1, "nc")

    entries = ([entry("apm", v) for v in ("tas", "pr", "ps", "hurs")] + [entry("ap5", v) for v in ("tas", "psl", "uas")]
               + [entry("ap4", "tas")])
    cov = locate.coverage(entries)
    node = locate.suggest(entries, cov)["UKESM1-1"]["G6-1.5K-HiLLA"]
    paths = node["path"]["month"]
    assert isinstance(paths, list) and len(paths) == 2
    assert "/apm/" in paths[0] and "/ap5/" in paths[1]  # most files first: priority
    assert [a["template"] for a in node["alternative_paths"]["month"]] == [paths[0].replace("/apm/", "/ap4/")]


def test_monthly_pr_from_daily_when_monthly_sources_lack_it(sources, tmp_path):
    """E3SMv2's monthly upload has PRECC but no PRECL/PRECT: monthly pr is the monthly
    mean of the store's daily pr. Months with any missing day stay empty."""
    import json

    for p in (sources / "cesm").rglob(f"{CASE}.*.cam.h0.PRECT.*.nc"):
        p.unlink()  # monthly: PRECC only, like E3SMv2
    config.MODELS["CESM2-WACCM"]["monthly_from_daily"] = ["pr"]
    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    _run(store, "--model", "CESM2-WACCM", "--report", str(report))
    rows = {(r["group"].rsplit("/", 1)[-1], r["variable"]): r for r in json.loads(report.read_text()) if r["group"]}
    assert rows[("month", "pr")]["status"] == "written", rows[("month", "pr")]
    mon = xr.open_zarr(store, group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month")
    pr = mon.pr
    # daily covers 2015-01-01 .. 2015-02-09: January complete, February partial
    np.testing.assert_allclose(pr.sel(member=["001", "002"]).isel(time=0).values, 3e-5, rtol=1e-6)
    assert np.isnan(pr.isel(time=slice(1, None)).values).all()
    assert pr.time.values[0] == cftime.DatetimeNoLeap(2015, 1, 16, 12)
    assert "monthly mean of daily pr" in pr.attrs["source_variables"] and pr.attrs["cell_methods"] == "time: mean"
    note = pr.attrs["missing_data"]
    assert "member 003: no data" in note and "member 001: 2015-02 to 2016-12 (23 months)" in note


def test_monthly_pr_from_daily_added_on_resume(sources, tmp_path):
    """The Hub case: the month group is already complete without pr; a resume adds it."""
    for p in (sources / "cesm").rglob(f"{CASE}.*.cam.h0.PRECT.*.nc"):
        p.unlink()
    store = tmp_path / "out.zarr"
    _run(store, "--model", "CESM2-WACCM")
    group = "CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month"
    before = xr.open_zarr(store, group=group)
    assert "pr" not in before and "tas" in before
    config.MODELS["CESM2-WACCM"]["monthly_from_daily"] = ["pr"]
    _run(store, "--model", "CESM2-WACCM")
    after = xr.open_zarr(store, group=group)
    np.testing.assert_allclose(after.pr.sel(member="001").isel(time=0).values, 3e-5, rtol=1e-6)
    np.testing.assert_array_equal(after.time.values, before.time.values)
    np.testing.assert_allclose(after.tas.values, before.tas.values)
    assert "pr" in zarr_attrs(store, group)["complete_variables"]


def _miroc_continuation(sources, recipes):
    """Main baseline 2015 (fixture) plus a 2016 continuation upload in the TRM style."""
    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t, b = _monthly_axis(2015, 1, end_stamped=False)
    for name, val in (("rsut", 100.0), ("rsdt", 340.0), ("rsutcs", 50.0), ("rsdscs", 250.0)):
        _write(sources / f"miroc/Amon/{name}_baseline_r01.nc", name, np.full((len(t), NLAT, NLON), val),
               t, b, "W/m**2", lat)
    t2, b2 = _monthly_axis(2016, 1, end_stamped=False)
    for name, units, val in (("tas", "K", 290.0), ("pr", "kg m-2 s-1", 3e-5), ("rsut", "W/m**2", 100.0),
                             ("rsdt", "W/m**2", 100.0 - 340.0), ("rsutcs", "W/m**2", 50.0 - 340.0),
                             ("rsdscs", "W/m**2", 50.0 - 250.0)):
        _write(sources / f"trm/Amon/{name}_baseline_r01.nc", name, np.full((len(t2), NLAT, NLON), val),
               t2, b2, units, lat)
    config.MODELS["MIROC-ES2H"]["scenarios"]["SSP2-4.5"]["continue_from"] = {
        "path": {"month": f"{sources}/trm/Amon/{{var}}_baseline_{{member}}.nc"}, "recipes": recipes,
        "label": "the TRM upload"}


def test_continuation_appends_later_years_with_its_own_recipes(sources, tmp_path):
    """MIROC SSP2-4.5: 2020-2084 from the main uploads, 2085-2099 from the SAI-TRM upload,
    whose shortwave files hold net fluxes. Variables it lacks end with the main source."""
    real = MIROC_SCENARIOS["SSP2-4.5"]["continue_from"]
    assert "G6-1.5K-SAI-TRM/Amon" in real["path"]["month"] and "rsdscs" in real["recipes"]
    _miroc_continuation(sources, real["recipes"])
    store = tmp_path / "out.zarr"
    _run(store, "--model", "MIROC-ES2H", "--freq", "month")
    ds = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month")
    assert ds.sizes["time"] == 24
    np.testing.assert_allclose(ds.tas.isel(time=slice(0, 12)).values, 288.0)
    np.testing.assert_allclose(ds.tas.isel(time=slice(12, None)).values, 290.0)
    np.testing.assert_allclose(ds.rsdt.values, 340.0)  # 2016 derived: rsut - net
    np.testing.assert_allclose(ds.rsutcs.values, 50.0)
    assert "2016-01 onwards from the TRM upload (rsut - rsdt" in ds.rsdt.attrs["comment"]
    assert "continued with rsut - rsdt" in ds.rsdt.attrs["source_variables"]
    np.testing.assert_allclose(ds.rsdscs.isel(time=slice(0, 12)).values, 250.0)
    assert np.isnan(ds.rsdscs.isel(time=slice(12, None)).values).all()  # not recoverable
    assert "2016-01 to 2016-12 (12 months)" in ds.rsdscs.attrs["missing_data"]
    assert np.isnan(ds.clt.isel(time=slice(12, None)).values).all()  # not in the continuation upload
    assert "2016-01 to 2016-12" in ds.clt.attrs["missing_data"]


def test_implausible_continuation_is_not_used(sources, tmp_path):
    """Without the net-shortwave recipe the continuation's rsdt is all negative: it is
    refused with a warning and rsdt ends where the main source ends."""
    import json

    _miroc_continuation(sources, {})
    store, report = tmp_path / "out.zarr", tmp_path / "r.json"
    _run(store, "--model", "MIROC-ES2H", "--freq", "month", "--report", str(report))
    ds = xr.open_zarr(store, group="MIROC-ES2H/SSP2-4.5/atmos_2d/month")
    np.testing.assert_allclose(ds.rsdt.isel(time=slice(0, 12)).values, 340.0)
    assert np.isnan(ds.rsdt.isel(time=slice(12, None)).values).all()
    np.testing.assert_allclose(ds.tas.isel(time=slice(12, None)).values, 290.0)
    rows = [r for r in json.loads(report.read_text()) if r["variable"] == "rsdt" and r["status"] == "warning"]
    assert rows and "continuation from the TRM upload not used" in rows[0]["detail"]



def test_monthly_stamps_are_put_mid_month(tmp_path):
    """Monthly means stamped by other conventions (MIROC's Mon table, float rounding)
    are moved to mid-month so they line up with sources that have bounds; 00:00 on
    the 1st is ambiguous (start or end of a month) and left for the alignment check."""
    from geomip_store.sources import SourceReader, SourceSpec

    lat = {"lat": np.linspace(-60, 60, NLAT), "lon": np.linspace(0, 300, NLON)}
    t = [cftime.DatetimeProlepticGregorian(2020, 6, 15, 22, 32, 30), cftime.DatetimeProlepticGregorian(2020, 7, 15)]
    xr.Dataset({"tas": (("time", "lat", "lon"), np.zeros((2, NLAT, NLON), "f4"), {"units": "K"})},
               coords={"time": t, **lat}).to_netcdf(tmp_path / "tas_r01.nc")
    got = SourceReader(SourceSpec("X", "S", "month", f"{tmp_path}/{{var}}_{{member}}.nc", ["r01"])
                       ).open("r01", "tas")["time"].values
    assert list(got) == [cftime.DatetimeProlepticGregorian(2020, 6, 16), cftime.DatetimeProlepticGregorian(2020, 7, 16, 12)]


def test_resume_matches_monthly_data_to_stored_stamps():
    """A group written before stamps were normalised keeps its own stamps; new
    variables are matched to them by calendar month."""
    from geomip_store.build import _on_stored_months

    P = cftime.DatetimeProlepticGregorian
    stored = xr.CFTimeIndex([P(2020, 5, 16, 11, 59), P(2020, 6, 15, 22, 33), P(2020, 7, 16, 12)])
    new = xr.CFTimeIndex([P(2020, 6, 16), P(2020, 7, 16, 12), P(2020, 8, 16, 12)])
    assert list(_on_stored_months(new, stored)) == [P(2020, 6, 15, 22, 33), P(2020, 7, 16, 12), P(2020, 8, 16, 12)]



def test_miroc_aod550nm_is_not_used_as_od550aer():
    """MIROC's Mon-table AOD550nm is the injected (stratospheric) aerosol only, not total AOD."""
    assert "od550aer" not in MIROC_ALIASES
