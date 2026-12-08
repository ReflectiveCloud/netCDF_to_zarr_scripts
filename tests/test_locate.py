"""Tests for geomip_store.locate against a fake hub that mirrors the real layouts
(taken from reflective-data-catalog's data-catalog.yaml and the
"GeoMIP data on Reflective Cloud Hub" sheet)."""

from __future__ import annotations

import csv
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from geomip_store import build, locate  # noqa: E402
from geomip_store.variables import CAM_RECIPES, OUTPUT_VARIABLES  # noqa: E402

CAM_MONTHLY = sorted({s for alts in CAM_RECIPES.values() for s in alts[0].sources} - {"UAS", "VAS"})
CMOR_MONTHLY = sorted(set(OUTPUT_VARIABLES) - {"uas", "vas"})


def touch(root: Path, rel: str, real: bool = False, var: str = "tas", dims=("time", "lat", "lon")):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if real:
        shape = {"time": 2, "lat": 3, "lon": 4, "ncol": 12}
        xr.Dataset({var: (dims, np.zeros([shape[d] for d in dims], "f4"), {"units": "K"})}).to_netcdf(p)
    else:
        p.write_bytes(b"x" * 10)
    return p


CESM_SAI = "b.e21.BW.f09_g17.SSP245-G6-1p5K-SAI"
CESM_SSP = "b.e21.BWSSP245cmip6.f09_g17.CMIP6-SSP2-4.5-WACCM"


@pytest.fixture()
def hub(tmp_path, monkeypatch):
    b = tmp_path / "bucket"
    # CESM2-WACCM: tseries layout under scenario folders (note lowercase "k").
    for m in ("001", "002"):
        for v in CAM_MONTHLY + ["ABSORB"]:  # ABSORB: not needed
            touch(b, f"CESM2-WACCM/G6-1.5k-SAI/{CESM_SAI}.{m}/atm/proc/tseries/month_1/"
                     f"{CESM_SAI}.{m}.cam.h0.{v}.203501-206912.nc")
        for v in ("TREFHT", "PRECT"):
            touch(b, f"CESM2-WACCM/G6-1.5k-SAI/{CESM_SAI}.{m}/atm/proc/tseries/day_1/"
                     f"{CESM_SAI}.{m}.cam.h1.{v}.20350101-20691231.nc")
        touch(b, f"CESM2-WACCM/G6-1.5k-SAI/{CESM_SAI}.{m}/ocn/proc/tseries/month_1/x.pop.h.SST.203501-206912.nc")
        touch(b, f"CESM2-WACCM/G6-1.5k-SAI/{CESM_SAI}.{m}/atm/proc/tseries/hour_3/x.cam.h3.TREFHT.2035.nc")
    # member 003 is missing FSNS -> rsus unavailable for it
    for v in CAM_MONTHLY:
        if v != "FSNS":
            touch(b, f"CESM2-WACCM/G6-1.5k-SAI/{CESM_SAI}.003/atm/proc/tseries/month_1/"
                     f"{CESM_SAI}.003.cam.h0.{v}.203501-206912.nc")
    touch(b, "CESM2-WACCM/Historical/r1/OMON/b.e21.BWHIST.f09_g17.CMIP6-historical-WACCM.001.pop.h.TEMP.185001-201412.nc")

    # UKESM1-1 HiLLA: <member>/<stream>/<table>/<var>/<cmor file>, with the 2084 overlap file.
    for m in ("r12i1p1f2", "r2i1p1f2", "r3i1p1f2"):
        for v in CMOR_MONTHLY:
            stream, table = ("ap4", "AERmon") if v in ("od550aer", "loadso4") else ("apm", "Amon")
            for per in ("203401-208312", "208401-208412"):
                touch(b, f"UKESM1-1/G6-1p5K-HiLLA/{m}/{stream}/{table}/{v}/"
                         f"{v}_{table}_UKESM1-1-LL_g6-1p5-hilla_{m}_gn_{per}.nc")
        for v in ("tas", "pr", "tasmax"):
            touch(b, f"UKESM1-1/G6-1p5K-HiLLA/{m}/apd/day/{v}/{v}_day_UKESM1-1-LL_g6-1p5-hilla_{m}_gn_20340101-20841230.nc")
    # UKESM SSP245 reference: only tas/pr uploaded
    for m in ("r12i1p1f1", "r2i1p1f1"):
        for v in ("tas", "pr"):
            touch(b, f"UKESM1-1/SSP245/{m}/apm/Amon/{v}/{v}_Amon_UKESM1-0-LL_ssp245_{m}_gn_201501-210012.nc")
    # UKESM SAI: per-variable zarr stores (chunk objects must not be descended into)
    touch(b, "UKESM1-1/G6-1.5K-SAI/r2i1p1f2/Amon/tas.zarr/zarr.json")
    touch(b, "UKESM1-1/G6-1.5K-SAI/r2i1p1f2/Amon/tas.zarr/tas/c/0/0/0")

    # E3SMv3: EAM names, run dirs (SSP245 refs inside the HiLLA folder), two version dirs.
    for run, m in (("v3.LR.ssp245.g6_hilla.sai", "0101"), ("v3.LR.ssp245_", "0101")):
        rd = f"{run}.{m}" if run.endswith("sai") else f"{run}{m}"
        for v in ("TREFHT", "PRECC", "PRECL", "FSDS"):
            for ver in ("v20250101", "v20250601"):
                touch(b, f"E3SMv3/G6-1.5K-HiLLA/{rd}/Amon/{v}/gn/{ver}/{v}_201501-210012.nc",
                      real=(v == "TREFHT" and ver == "v20250601"), var=v, dims=("time", "ncol"))
        touch(b, f"E3SMv3/G6-1.5K-HiLLA/{rd}/3hr_avg/TREFHT/gn/v20250101/TREFHT_2015.nc")
    touch(b, "E3SMv3/G6-1.5K-HiLLA/maps/map_ne30pg2_to_cmip6_180x360_traave.20231201.nc")

    # MIROC: flat files, "baseline" = SSP2-4.5, inside each experiment folder.
    for exp_dir, label in (("G6-1.5K-HiLLA", "G6-1.5K-HiLLA"), ("G6-1.5K-HiLLA", "baseline"),
                           ("G6-1.5K-SAI", "G6-1.5K-SAI")):
        for m in ("r01", "r02", "r03"):
            for v in ("tas", "pr", "psl", "clt"):
                touch(b, f"MIROC-ES2H/{exp_dir}/Amon/{v}_{label}_{m}.nc", real=(v == "tas" and m == "r01"))
            touch(b, f"MIROC-ES2H/{exp_dir}/day/tas_{label}_{m}.nc")
    touch(b, "MIROC-ES2H/G6-1.5K-SAI/Mon/AOD550nm_G6-1.5K-SAI_r01.nc")

    touch(b, "SomethingElse/readme.nc")
    monkeypatch.setattr(locate, "EXTRA_ROOTS", [])
    return b


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_classify_examples():
    O = locate.Obj
    e, _ = locate.classify(O("s3://b/CESM2-WACCM/", f"G6-1.5k-SAI/{CESM_SAI}.002/atm/proc/tseries/month_1/"
                                                  f"{CESM_SAI}.002.cam.h0.PRECC.203501-206912.nc", 1, "nc", "CESM2-WACCM"))
    assert (e.scenario, e.member, e.freq, e.variable, e.period) == ("G6-1.5K-SAI", "002", "month", "PRECC",
                                                                    "203501-206912")
    e, _ = locate.classify(O("s3://b/CESM2-WACCM/", f"x/{CESM_SSP}.004/atm/proc/tseries/day_1/"
                                                  f"{CESM_SSP}.004.cam.h1.TREFHT.20150101-20641231.nc", 1, "nc", "CESM2-WACCM"))
    assert (e.scenario, e.member, e.freq, e.variable) == ("SSP2-4.5", "004", "day", "TREFHT")
    e, why = locate.classify(O("s3://b/", "ARISE-SAI-1.5/b.e21.BW.f09_g17.SSP245-TSMLT-GAUSS-DEFAULT.001/atm/proc/"
                                          "tseries/month_1/b.e21.BW.f09_g17.SSP245-TSMLT-GAUSS-DEFAULT.001.cam.h0.TREFHT."
                                          "203501-206912.nc", 1, "nc", "CESM2-WACCM"))
    assert e is None and "ignored" in why
    e, _ = locate.classify(O("/x/", "G6-1p5K-termination_002/atm/hist/G6-1p5K-termination_002.cam.h0.2085-01.nc",
                             1, "nc", "CESM2-WACCM"))
    assert (e.scenario, e.member, e.variable) == ("G6-1.5K-SAI-End", "002", "*")
    e, _ = locate.classify(O("/x/", "G6-1.5K-SAI/tas_TRM_r02.nc", 1, "nc", "MIROC-ES2H"))
    assert e is None  # no frequency token in this path
    e, _ = locate.classify(O("/x/", "G6-1.5K-SAI/Amon/tas_TRM_r02.nc", 1, "nc", "MIROC-ES2H"))
    assert (e.scenario, e.member) == ("G6-1.5K-SAI-End", "r02")


def test_locate_end_to_end(hub, tmp_path):
    out = tmp_path / "inv"
    assert locate.main(["--bucket", str(hub), "--out", str(out), "--inspect", "--log-level", "WARNING"]) == 0

    inv = _read(out / "inventory.csv")
    urls = {r["url"] for r in inv}
    assert not any("ABSORB" in u or "/ocn/" in u or "hour_3" in u or "3hr_avg" in u or "Historical" in u for u in urls)
    assert not any("/tas.zarr/" in u for u in urls) and any(u.endswith("tas.zarr") for u in urls)
    assert not any("v20250101" in u for u in urls)  # only the newest E3SM version kept

    cov = _read(out / "coverage.csv")

    def status(model, scen, member, freq, var):
        rows = [r for r in cov if (r["model"], r["scenario"], r["member"], r["freq"], r["variable"]) ==
                (model, scen, member, freq, var)]
        return rows[0]["status"] if rows else None

    assert status("CESM2-WACCM", "G6-1.5K-SAI", "001", "month", "rsus") == "found"
    assert status("CESM2-WACCM", "G6-1.5K-SAI", "003", "month", "rsus") == "missing"
    assert status("CESM2-WACCM", "G6-1.5K-SAI", "001", "month", "uas") == "missing"
    assert status("CESM2-WACCM", "G6-1.5K-SAI", "002", "day", "pr") == "found"
    assert status("UKESM1-1", "G6-1.5K-HiLLA", "r2i1p1f2", "month", "od550aer") == "found"  # from ap4/AERmon
    assert status("UKESM1-1", "G6-1.5K-HiLLA", "r2i1p1f2", "day", "tas") == "found"
    assert status("UKESM1-1", "SSP2-4.5", "r12i1p1f1", "month", "tas") == "found"
    assert status("UKESM1-1", "G6-1.5K-SAI", "r2i1p1f2", "month", "tas") == "found"  # zarr store
    assert status("E3SMv3", "G6-1.5K-HiLLA", "0101", "month", "pr") == "found"  # PRECC + PRECL
    assert status("E3SMv3", "SSP2-4.5", "0101", "month", "tas") == "found"  # ssp245 run inside HiLLA folder
    assert status("MIROC-ES2H", "SSP2-4.5", "r02", "month", "psl") == "found"  # "baseline" files
    # AOD550nm (Mon table) is the injected aerosol only, not total AOD: not used for od550aer
    assert status("MIROC-ES2H", "G6-1.5K-SAI", "r01", "month", "od550aer") == "missing"
    pr = [r for r in cov if r["model"] == "CESM2-WACCM" and r["variable"] == "pr" and r["freq"] == "month"]
    assert pr[0]["source"] == "PRECT" and pr[0]["period"] == "203501-206912"

    sugg = json.loads((out / "suggested_sources.json").read_text())
    cesm = sugg["CESM2-WACCM"]["G6-1.5K-SAI"]
    assert cesm["path"]["month"] == (f"{hub}/CESM2-WACCM/G6-1.5k-SAI/{CESM_SAI}.{{member}}/atm/proc/tseries/month_1/"
                                     f"{CESM_SAI}.{{member}}.cam.h0.{{var}}.*.nc")
    assert cesm["members"]["month"][:2] == ["001", "002"] and cesm["recommended_members"] == ["001", "002"]
    uk = sugg["UKESM1-1"]["G6-1.5K-HiLLA"]["path"]["month"]  # variables split over two folders -> both kept
    assert isinstance(uk, list) and len(uk) == 2
    assert uk[0].endswith("UKESM1-1/G6-1p5K-HiLLA/{member}/apm/Amon/{var}/{var}_Amon_UKESM1-1-LL_g6-1p5-hilla_{member}_gn_*.nc")
    assert "/{member}/ap4/AERmon/{var}/" in uk[1]
    assert "alternative_paths" not in sugg["UKESM1-1"]["G6-1.5K-HiLLA"]
    e3 = sugg["E3SMv3"]["G6-1.5K-HiLLA"]["path"]["month"]
    assert e3.endswith("E3SMv3/G6-1.5K-HiLLA/v3.LR.ssp245.g6_hilla.sai.{member}/Amon/{var}/gn/*/{var}_*.nc")
    assert sugg["MIROC-ES2H"]["SSP2-4.5"]["path"]["month"].endswith("MIROC-ES2H/G6-1.5K-HiLLA/Amon/{var}_baseline_{member}.nc")

    insp = {(r["model"], r["scenario"], r["freq"]): r for r in _read(out / "inspection.csv")}
    assert insp[("E3SMv3", "G6-1.5K-HiLLA", "month")]["needs_regrid"] == "True"
    assert insp[("MIROC-ES2H", "G6-1.5K-HiLLA", "month")]["needs_regrid"] == "False"

    summary = (out / "summary.md").read_text()
    assert "| CESM2-WACCM | G6-1.5K-SAI | 3 (001, 002, 003) | 28/30 | 2/2 | uas, vas |" in summary
    assert "| CESM2-WACCM | G6-0.5K-SAI | 0 | **not found** |" in summary


def test_suggested_paths_feed_build_config(hub, tmp_path, monkeypatch):
    """A suggested_sources.json entry drops straight into config.MODELS."""
    out = tmp_path / "inv"
    locate.main(["--bucket", str(hub), "--out", str(out), "--model", "MIROC-ES2H", "--log-level", "WARNING"])
    node = json.loads((out / "suggested_sources.json").read_text())["MIROC-ES2H"]["SSP2-4.5"]
    models = {"MIROC-ES2H": {"family": "cmor", "freq": {},
                             "scenarios": {"SSP2-4.5": {"path": node["path"], "members": node["members"]}}}}
    monkeypatch.setattr(build.cfg, "MODELS", models)
    jobs = build.plan()
    assert {j.freq for j in jobs} == {"month", "day"}
    month = next(j for j in jobs if j.freq == "month")
    assert month.spec.glob("r01", "tas")[0].endswith("Amon/tas_baseline_r01.nc")


def test_from_listing(tmp_path):
    listing = tmp_path / "ls.txt"
    listing.write_text(
        "2026-02-10 14:19:02   1000000 MIROC-ES2H/G6-1.5K-HiLLA/Amon/tas_baseline_r01.nc\n"
        "2026-02-10 14:19:02   2000000 MIROC-ES2H/G6-1.5K-HiLLA/Amon/tas_G6-1.5K-HiLLA_r01.nc\n"
        "2026-02-10 14:19:02       100 UKESM1-1/G6-1.5K-SAI/r2i1p1f2/Amon/pr.zarr/zarr.json\n"
        "2026-02-10 14:19:02       100 UKESM1-1/G6-1.5K-SAI/r2i1p1f2/Amon/pr.zarr/pr/c/0/0/0\n"
        "2026-02-10 14:19:02       100 CESM2-WACCM/G6-1.5k-SAI/x.001/ocn/proc/tseries/month_1/x.001.pop.h.SST.2035-2069.nc\n"
    )
    out = tmp_path / "inv"
    assert locate.main(["--from-listing", str(listing), "--bucket", "s3://reflective-persistent-prod-large",
                        "--out", str(out), "--log-level", "WARNING"]) == 0
    inv = _read(out / "inventory.csv")
    assert {(r["model"], r["scenario"], r["variable"]) for r in inv} == {
        ("MIROC-ES2H", "SSP2-4.5", "tas"), ("MIROC-ES2H", "G6-1.5K-HiLLA", "tas"), ("UKESM1-1", "G6-1.5K-SAI", "pr")}
    assert any(r["url"] == "s3://reflective-persistent-prod-large/UKESM1-1/G6-1.5K-SAI/r2i1p1f2/Amon/pr.zarr"
               for r in inv)


def test_listing_failure_is_an_error_not_an_empty_table(tmp_path, monkeypatch, capsys):
    """If nothing can be listed (e.g. a botocore/aiobotocore mismatch), exit non-zero with the reason."""

    def broken_ls(self, path, detail=True, **kw):
        raise TypeError("ClientArgsCreator.compute_endpoint_resolver_builtin_defaults() missing 3 required "
                        "positional arguments: 'credentials', 'account_id_endpoint_mode', and "
                        "'s3_disable_express_session_auth'")

    import fsspec.implementations.local as local_fs

    monkeypatch.setattr(local_fs.LocalFileSystem, "ls", broken_ls)
    monkeypatch.setattr(locate, "EXTRA_ROOTS", [])
    out = tmp_path / "inv"
    assert locate.main(["--bucket", str(tmp_path), "--out", str(out)]) == 2
    assert not (out / "summary.md").exists()
    assert (out / "listing_errors.csv").exists()
    assert "pip check" in locate.listing_error_hint([{"error": "TypeError(ClientArgsCreator...)"}])


def test_layouts_seen_on_the_real_hub(tmp_path, monkeypatch):
    """Paths copied from the first real Cloud Hub run (2026-11-18)."""
    O = locate.Obj
    H = "s3://reflective-persistent-prod-large/"

    # CESM ocean / sea ice in upper-case table folders: expected skips, not "unclassified".
    for rel in ("G6-1.5k-HiLLA/r1/OMON/b.e21.BW.f09_g17.SSP245-G6-1p5K-HiLLA.001.pop.h.ADVS.203501-203912.nc",
                "G6-1.5k-HiLLA/r1/SIMON/b.e21.BW.f09_g17.SSP245-G6-1p5K-HiLLA.001.cice.h.aice.203501-203912.nc",
                "G6-1.5k-HiLLA/r1/ODAY/b.e21.BW.f09_g17.SSP245-G6-1p5K-HiLLA.001.pop.h.ecosys.nday1.DpCO2_2."
                "20350101-20391231.nc"):
        e, why = locate.classify(O(H + "CESM2-WACCM/", rel, 1, "nc", "CESM2-WACCM"))
        assert e is None and why == "other frequency/realm", rel
    e, why = locate.classify(O(H + "MIROC-ES2H/", "G6-1.5K-SAI/MAM3/SAD_AERO_G6-1.5K-SAI_r01.nc", 1, "nc",
                               "MIROC-ES2H"))
    assert e is None and why == "other frequency/realm"

    # UKESM SSP245: folder r3i1p1f1 (u-dp903, per the hub sheet) holds files labelled r3i1p1f2.
    uk = O(H + "UKESM1-1/", "SSP245/r3i1p1f1/apm/Amon/tas/tas_Amon_UKESM1-0-LL_ssp245_r3i1p1f2_gn_201501-204912.nc",
           1, "nc", "UKESM1-1")
    e, _ = locate.classify(uk)
    assert (e.scenario, e.member, e.freq, e.variable) == ("SSP2-4.5", "r3i1p1f1", "month", "tas")
    assert locate._template(e) == (H + "UKESM1-1/SSP245/{member}/apm/Amon/{var}/"
                                   "{var}_Amon_UKESM1-0-LL_ssp245_*_gn_*.nc")

    # UKESM G6-1.5K-SAI: each member's files carry its own run ID (r12 u-dp691,
    # r2 u-dp583, r3 u-dp690), so the run ID must be a wildcard or the template
    # only matches the member it was built from.
    rel = "G6-1.5K-SAI/{m}/mon/tas/tas_mon_UKESM1-1-LL_G6-1p5K-SAI_{u}_203401-208512.nc"
    e, _ = locate.classify(O(H + "UKESM1-1/", rel.format(m="r12i1p1f2", u="u-dp691"), 1, "nc", "UKESM1-1"))
    assert (e.scenario, e.member, e.freq, e.variable) == ("G6-1.5K-SAI", "r12i1p1f2", "month", "tas")
    t = locate._template(e)
    assert "u-dp691" not in t
    for m, u in (("r12i1p1f2", "u-dp691"), ("r2i1p1f2", "u-dp583"), ("r3i1p1f2", "u-dp690")):
        url = H + "UKESM1-1/" + rel.format(m=m, u=u)
        assert fnmatch.fnmatchcase(url, t.format(member=m, var="tas")), (m, t)

    # CESM on the hub: member folders r1/r2 hold ...001/...002 files.
    cesm = O(H + "CESM2-WACCM/", "G6-1.5k-HiLLA/r2/AMON/b.e21.BW.f09_g17.SSP245-G6-1p5K-HiLLA.002.cam.h0.TREFHT."
                                 "203501-208412.nc", 1, "nc", "CESM2-WACCM")
    e, _ = locate.classify(cesm)
    assert (e.scenario, e.member, e.freq, e.variable) == ("G6-1.5K-HiLLA", "002", "month", "TREFHT")
    assert locate._template(e) == (H + "CESM2-WACCM/G6-1.5k-HiLLA/*/AMON/"
                                   "b.e21.BW.f09_g17.SSP245-G6-1p5K-HiLLA.{member}.cam.h0.{var}.*.nc")

    # WACCM-MA GAUSS-DEFAULT (ARISE-style) runs inside the SSP245 folder are ignored.
    e, why = locate.classify(O(H + "CESM2-WACCM-MA/", "SSP245/003/b.e21.BWSSP245.f09_g17.release-cesm2.1.3."
                                                      "WACCM-MA-1deg.SSP245-MA-GAUSS-DEFAULT.003.cam.h0.ICEFRAC."
                                                      "203501-206912.nc", 1, "nc", "CESM2-WACCM-MA"))
    assert e is None and "ignored" in why


def test_alias_maps_extra_folder(tmp_path, monkeypatch):
    b = tmp_path / "bucket"
    touch(b, "WACCM-MA/G6-1.5K-MCB/001/b.e21.BWSSP245.G6-1.5K-MCB.massbal.001.cam.h0.TREFHT.203501-206912.nc")
    monkeypatch.setattr(locate, "EXTRA_ROOTS", [])
    monkeypatch.setattr(locate, "MODEL_DIR_ALIASES", dict(locate.MODEL_DIR_ALIASES))
    out = tmp_path / "inv"
    assert locate.main(["--bucket", str(b), "--out", str(out), "--alias", "WACCM-MA=CESM2-WACCM-MA",
                        "--log-level", "ERROR"]) == 0
    inv = _read(out / "inventory.csv")
    assert [(r["model"], r["scenario"], r["member"], r["variable"]) for r in inv] == [
        ("CESM2-WACCM-MA", "G6-1.5K-MCB", "001", "TREFHT")]
    with pytest.raises(SystemExit):
        locate.main(["--bucket", str(b), "--out", str(out), "--alias", "WACCM-MA=NotAModel"])


def test_show_names(hub, tmp_path, capsys):
    touch(hub, "UKESM1-1/G6-1.5K-MCB/r2i1p1f2/apm/air_temperature_mon_u-xx123_203501-206912.nc")
    out = tmp_path / "inv"
    assert locate.main(["--bucket", str(hub), "--out", str(out), "--show-names", r"UKESM1-1/G6-1\.5K-MCB",
                        "--log-level", "ERROR"]) == 0
    printed = capsys.readouterr().out
    assert f"{hub}/UKESM1-1/G6-1.5K-MCB/*/apm" in printed
    assert "air_temperature_mon_*" in printed and "variable not needed" in printed
    assert not (out / "summary.md").exists()
    # Matched files show how they were classified, members folded into *.
    assert locate.main(["--bucket", str(hub), "--out", str(out), "--show-names", r"MIROC-ES2H/G6-1\.5K-HiLLA/day",
                        "--log-level", "ERROR"]) == 0
    printed = capsys.readouterr().out
    assert "tas" in printed and "-> G6-1.5K-HiLLA day tas" in printed and "-> SSP2-4.5 day tas" in printed


def test_second_hub_run_layouts():
    """Paths from the --show-names runs on the real hub (2026-11-18)."""
    O = locate.Obj
    H = "s3://reflective-persistent-prod-large/"

    # UKESM SAI upload: own names under <member>/mon/<name>/; olr_cs must not be read as olr.
    for name, var in (("olr", "olr"), ("olr_cs", "olr_cs"), ("sw_dn_surf_allsky", "sw_dn_surf_allsky"),
                      ("sw_dnnet_surf", "sw_dnnet_surf"), ("tas", "tas")):
        e, why = locate.classify(O(H + "UKESM1-1/", f"G6-1.5K-SAI/r2i1p1f2/mon/{name}/"
                                                   f"{name}_mon_UKESM1-1-LL_G6-1p5K-SAI_r2i1p1f2_203501-208412.nc",
                                   1, "nc", "UKESM1-1"))
        assert e and (e.scenario, e.freq, e.variable) == ("G6-1.5K-SAI", "month", var), (name, why)
    e, why = locate.classify(O(H + "UKESM1-1/", "G6-1.5K-SAI/r2i1p1f2/mon/sw_toa/sw_toa_mon_UKESM1-1-LL_G6-1p5K-SAI_"
                                               "r2i1p1f2_203501-208412.nc", 1, "nc", "UKESM1-1"))
    assert e is None  # ambiguous (net or incoming?) -> deliberately not mapped

    # Coverage: the aliases turn those names into CMOR outputs, incl. derived rsus.
    entries = [locate.Entry("UKESM1-1", "G6-1.5K-SAI", "r2i1p1f2", "month", v, f"x/{v}", 1, "nc")
               for v in ("olr", "olr_cs", "sw_up_toa", "sw_dn_surf_allsky", "sw_dnnet_surf", "tas")]
    cov = {r["variable"]: r for r in locate.coverage(entries)}
    assert cov["rlut"]["source"] == "olr" and cov["rlutcs"]["source"] == "olr_cs"
    assert cov["rsus"]["source"] == "sw_dn_surf_allsky - sw_dnnet_surf"
    assert cov["rsdt"]["status"] == "missing"

    # E3SMv3: DDMMYYYY version folders; the newer (13 Nov) wins over 10 Nov.
    rel = "G6-1.5K-HiLLA/v3.LR.ssp245_0151/Amon/FSDS/gn/{v}/FSDS_201501_201912.nc"
    es = [locate.classify(O(H + "E3SMv3/", rel.format(v=v), 1, "nc", "E3SMv3"))[0] for v in ("10112025", "13112025")]
    assert [e.version for e in locate.latest_versions(es)] == ["13112025"]
    # Dates joined by "_" (FSDS_201501_201912.nc) must be wildcarded, or the template pins one file.
    assert locate._template(es[1]).endswith("v3.LR.ssp245_{member}/Amon/{var}/gn/*/{var}_*.nc")
    assert es[1].period == "201501-201912"

    # E3SMv2 has no SOLIN/FSUTOAC: rsutcs from FSNTOA + FSUTOA - FSNTOAC.
    entries = [locate.Entry("E3SMv2", "SSP2-4.5", "001", "month", v, f"x/{v}", 1, "nc")
               for v in ("FSNTOA", "FSUTOA", "FSNTOAC")]
    cov = {r["variable"]: r for r in locate.coverage(entries)}
    assert cov["rsutcs"]["status"] == "found" and cov["rsutcs"]["source"] == "FSNTOA + FSUTOA - FSNTOAC"


def test_version_key():
    from geomip_store.sources import version_key

    assert version_key("v20250601") == (2025, 6, 1)
    assert version_key("13112025") == (2025, 11, 13)
    assert version_key("10112025") < version_key("13112025") < version_key("v20260101")
    assert version_key("gn") == (0, 0, 0)


def test_locate_then_build_with_sources(tmp_path, monkeypatch):
    """locate -> suggested_sources.json -> build --sources, with UKESM variables split over 3 folders."""
    import cftime

    b = tmp_path / "bucket"
    t = np.array([cftime.Datetime360Day(2035, m, 16) for m in range(1, 13)])
    for m in ("r2i1p1f2", "r3i1p1f2"):
        for stream, table, var, units, val in (("apm", "Amon", "tas", "K", 288.0),
                                               ("apm", "SImon", "siconca", "%", 20.0),
                                               ("ap4", "AERmon", "od550aer", "1", 0.1)):
            p = b / f"UKESM1-1/G6-1p5K-HiLLA/{m}/{stream}/{table}/{var}/" \
                    f"{var}_{table}_UKESM1-1-LL_g6-1p5-hilla_{m}_gn_203501-203512.nc"
            p.parent.mkdir(parents=True, exist_ok=True)
            xr.Dataset({var: (("time", "lat", "lon"), np.full((12, 3, 4), val, "f4"), {"units": units})},
                       coords={"time": t, "lat": [-30.0, 0.0, 30.0], "lon": [0.0, 90.0, 180.0, 270.0]}
                       ).to_netcdf(p)
    monkeypatch.setattr(locate, "EXTRA_ROOTS", [])
    inv = tmp_path / "inv"
    assert locate.main(["--bucket", str(b), "--out", str(inv), "--log-level", "ERROR"]) == 0
    node = json.loads((inv / "suggested_sources.json").read_text())["UKESM1-1"]["G6-1.5K-HiLLA"]
    assert len(node["path"]["month"]) == 3 and node["recommended_members"] == ["r2i1p1f2", "r3i1p1f2"]

    monkeypatch.setattr(build.cfg, "MODELS", {k: dict(v, scenarios=dict(v["scenarios"]))
                                              for k, v in build.cfg.MODELS.items()})
    monkeypatch.setattr(build.cfg, "SOURCE_STORAGE_OPTIONS", {})
    store = tmp_path / "out.zarr"
    assert build.main(["--store", str(store), "--sources", str(inv / "suggested_sources.json"),
                       "--model", "UKESM1-1", "--log-level", "WARNING"]) == 0
    ds = xr.open_zarr(store, group="UKESM1-1/G6-1.5K-HiLLA/atmos_2d/month")
    assert set(ds.data_vars) == {"tas", "siconca", "od550aer"}
    assert list(ds.member.values) == ["r2i1p1f2", "r3i1p1f2"]
    np.testing.assert_allclose(ds.siconca.values, 20.0)
    import zarr

    note = zarr.open_group(str(store), path="UKESM1-1/G6-1.5K-HiLLA", mode="r").attrs["note"]
    assert "u-ds275" in note


def test_output_store_and_non_model_folders_are_skipped(hub, tmp_path):
    import logging

    touch(hub, "geomip.zarr/CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month/tas/zarr.json")
    touch(hub, "esgf-cache/x/tas_Amon_x_r1i1p1f1_gn_201501-210012.nc")
    messages = []

    class Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    handler = Collect(level=logging.WARNING)
    locate.log.addHandler(handler)
    try:
        dirs = locate.model_dirs(str(hub), [])
    finally:
        locate.log.removeHandler(handler)
    assert "geomip.zarr" not in dirs and "esgf-cache" not in dirs
    assert not any("geomip.zarr" in m or "esgf-cache" in m for m in messages)
