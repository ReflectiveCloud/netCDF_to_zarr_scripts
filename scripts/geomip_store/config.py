"""Store layout and source locations for the comprehensive GeoMIP zarr store.

Layout (from "SourceCoop comprehensive geoMIP store"):

    <store>/<model>/<scenario>/atmos_2d/<month|day>/<cmor variable>

Every variable array has dims (member, time, lat, lon). All models stay on
their native grid except E3SM, which is regridded from ne30pg2 to a regular
1x1 degree (180x360) lat/lon grid.

Source paths
------------
Each scenario has a ``path`` glob template. It is expanded with
``{member}``, ``{var}`` and any keys from the model's ``freq`` block (plus the
scenario's ``freq`` overrides). Paths can be local (e.g. /glade on Derecho) or
remote (s3://...). A template *without* ``{var}`` is treated as history-file
mode: the same files hold every variable.

``path=None`` means the location is not known yet; that model/scenario is
skipped with a warning. Entries marked VERIFY were inferred, not checked: run
``python -m geomip_store --dry-run`` before writing to confirm files resolve.
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

# Written to the Cloud Hub's AWS bucket (default AWS credential chain, as on the
# Hub), next to the source data. Override with GEOMIP_STORE_URL or --store.
OUTPUT_STORE = os.environ.get("GEOMIP_STORE_URL", "s3://reflective-persistent-prod-large/geomip.zarr")

# Retry/timeout settings for writing many chunks to S3.
_S3_CONFIG = {"connect_timeout": 60, "read_timeout": 300, "retries": {"max_attempts": 10, "mode": "adaptive"}}

# Cloudflare R2 buckets (region MUST be "auto"); only used if the output URL
# points at one of these, with credentials from R2_ACCOUNT_ID / R2_ACCESS_KEY /
# R2_SECRET_ACCESS_KEY.
R2_BUCKETS = {"reflective-data-store"}


def output_storage_options(url: str) -> dict:
    """Credentials for the output store: R2 for R2 buckets, else the default AWS chain."""
    bucket = url.split("://", 1)[1].split("/", 1)[0] if url.startswith("s3://") else None
    if bucket is None:
        return {}  # local path
    if bucket in R2_BUCKETS:
        account = os.environ.get("R2_ACCOUNT_ID")
        if not account:
            raise RuntimeError(f"{url} is an R2 bucket: set R2_ACCOUNT_ID, R2_ACCESS_KEY and R2_SECRET_ACCESS_KEY")
        return {
            "key": os.environ.get("R2_ACCESS_KEY"),
            "secret": os.environ.get("R2_SECRET_ACCESS_KEY"),
            "endpoint_url": f"https://{account}.r2.cloudflarestorage.com",
            "client_kwargs": {"region_name": "auto"},
            "config_kwargs": _S3_CONFIG,
        }
    return {"config_kwargs": _S3_CONFIG}

# Credentials for reading s3:// sources (Reflective AWS bucket).
SOURCE_STORAGE_OPTIONS: dict = {"anon": False}

# Public buckets must be read anonymously: they refuse signed requests from
# other accounts (Access Denied with the Cloud Hub's credentials).
PUBLIC_BUCKETS = {"ncar-cesm2-arise", "met-office-ukesm1-arise"}

# Uncompressed bytes per chunk. Kept under s3fs's 50 MB multipart threshold so
# every chunk is a single PUT (avoids the R2 InvalidPart retry failure seen in
# the CESM2 notebook) and stays a sensible HTTP range for readers.
TARGET_CHUNK_BYTES = 32 * 1024**2
PREFERRED_TIME_CHUNK = {"month": 120, "day": 365}

STORE_ATTRS = {
    "title": "GeoMIP comprehensive zarr store",
    "description": (
        "Essential atmospheric 2D outputs (30 monthly variables; daily tas and pr) from all "
        "GeoMIP G6 scenarios and models on the Reflective archive. Hierarchy: "
        "<model>/<scenario>/atmos_2d/<month|day>/<variable>. Variables use CMOR names and "
        "units. All models are on their native grid except E3SM, which is conservatively "
        "regridded to a regular 1x1 degree grid. Within a group, the time axis covers every period "
        "any member or variable has; where a member has no data for part of it, values are missing "
        "(NaN) and the variable's 'missing_data' attribute lists the affected members and periods."
    ),
    "structure": "<model>/<scenario>/atmos_2d/<month|day>/<variable>(member, time, lat, lon)",
    "missing_values": "NaN; see each variable's 'missing_data' attribute for periods without source data",
    "variable_list_source": "DRAFT GeoMIP priority variables (Essential, Atmosphere - Monthly 2D)",
    "Conventions": "CF-1.8",
    "institution": "Reflective",
}

# ---------------------------------------------------------------------------
# E3SM regridding
# ---------------------------------------------------------------------------

# TempestRemap area-average (traave) map, ne30pg2 -> CMIP6 1x1 deg (180x360).
# This is the map E3SM's own post-processing (zppy / e3sm_diags) uses for v3;
# it also applies to v2, which shares the ne30pg2 atmosphere grid.
E3SM_NE30PG2_MAP = (
    "https://web.lcrc.anl.gov/public/e3sm/diagnostics/maps/"
    "map_ne30pg2_to_cmip6_180x360_traave.20231201.nc"
)
E3SM_REGRID = {"map_file": E3SM_NE30PG2_MAP, "src_dim": "ncol"}

# ---------------------------------------------------------------------------
# Models and scenarios
# ---------------------------------------------------------------------------

SCENARIOS = [
    "G6-1.5K-SAI",
    "G6-1.5K-HiLLA",
    "G6-1.5K-MCB",
    "G6-1.5K-SAI-End",
    "G6-0.5K-SAI",
    "SSP2-4.5",
]

_CESM_FREQ = {
    "month": {"freq_dir": "month_1", "tape": "h0"},
    "day": {"freq_dir": "day_1", "tape": "h1"},
}

_MIROC_S3 = "s3://reflective-persistent-prod-large/MIROC-ES2H"
_MIROC_FREQ = {"month": {"table": "Amon"}, "day": {"table": "day"}}
_MIROC_MEMBERS = ["r01", "r02", "r03"]

_TODO = None  # path not known yet -> skipped

# MIROC's SAI, HiLLA, SAI-TRM and 0.5K-SAI uploads (and the baselines inside them)
# hold NET shortwave in their rsdt, rsutcs and rsdscs files, positive upward: every
# value <= 0, and rsut - "rsdt" has a 340.3 W m-2 global mean, peaks at 549 and is
# uniform along latitude circles (spread 0.7 vs 85 for the file itself), i.e. it is
# the incoming flux. The G6-1.5K-MCB upload's files are correctly labelled (SSP2-4.5,
# built from its baseline files, has positive rsdt matching rsut - "rsdt" above).
# Checked on the SAI and HiLLA-baseline r01 files, 2026-11-23. rsdscs would need
# rsuscs, which these uploads don't have.
_MIROC_NET_SW_RECIPES = {
    "rsdt": [["rsut - rsdt", "this MIROC upload's 'rsdt' file holds net TOA shortwave, positive up; "
                             "rsdt = rsut - (that field)"]],
    "rsutcs": [["rsutcs + rsut - rsdt", "this MIROC upload's 'rsutcs' and 'rsdt' files hold net TOA "
                                        "shortwave (clear-sky, all-sky), positive up; rsutcs = clear-sky "
                                        "net + rsut - all-sky net"]],
    "rsdscs": "this MIROC upload's 'rsdscs' file holds net clear-sky surface shortwave; the clear-sky "
              "upward part (rsuscs) needed to recover rsdscs is not in it",
}


def _cesm(root: str, case: str, members: list[str]) -> dict:
    """CESM post-processed single-variable time series (proc/tseries) layout."""
    path = f"{root}/{case}.{{member}}/atm/proc/tseries/{{freq_dir}}/{case}.{{member}}.cam.{{tape}}.{{var}}.*.nc"
    return {"path": path, "members": members}


MODELS: dict[str, dict] = {
    "CESM2-WACCM": {
        "family": "cam",
        "freq": _CESM_FREQ,
        "scenarios": {
            "G6-1.5K-SAI": _cesm("/glade/campaign/cesm/collections/ARISE-SAI-1.5",
                                 "b.e21.BW.f09_g17.SSP245-G6-1p5K-SAI", ["001", "002", "003"]),
            "G6-1.5K-HiLLA": _cesm("/glade/campaign/cgd/amp/walkerl/GeoMIP/HiLLA",
                                   "b.e21.BW.f09_g17.SSP245-G6-1p5K-HiLLA", ["001", "002", "003"]),
            "SSP2-4.5": _cesm("/glade/campaign/cesm/collections/CESM2-WACCM-SSP245",
                              "b.e21.BWSSP245cmip6.f09_g17.CMIP6-SSP2-4.5-WACCM", ["001", "002", "003"]),
            # VERIFY: short-term archive layout (atm/hist history files) under
            # /glade/derecho/scratch/czarakas/archive/G6-1p5K-termination_002/.
            # Only one member (002) is listed in the doc comment.
            "G6-1.5K-SAI-End": {
                "path": "/glade/derecho/scratch/czarakas/archive/G6-1p5K-termination_{member}"
                        "/atm/hist/*.cam.{tape}.*.nc",
                "members": ["002"],
            },
            "G6-0.5K-SAI": {"path": _TODO, "members": ["001", "002", "003"]},
        },
    },
    "UKESM1-1": {
        "family": "cmor",
        "freq": {"month": {"table": "Amon"}, "day": {"table": "day"}},
        # Non-CMOR names used by the G6-1.5K-SAI upload (<member>/mon/<name>/).
        # No rsdt in this upload: sw_toa / sw_toa_cs are toa_outgoing_shortwave_flux
        # (the same field as sw_up_toa; checked 2026-11-24), not the incoming flux.
        "aliases": {
            "rlut": ["olr"],
            "rlutcs": ["olr_cs"],
            "rsut": ["sw_up_toa"],
            "rsutcs": ["sw_up_toa_cs"],
            "rsds": ["sw_dn_surf_allsky"],
            "rsdscs": ["sw_dn_surf_cs"],
            "rsuscs": ["sw_up_surf_cs"],
            "rsus": ["sw_dn_surf_allsky - sw_dnnet_surf"],
        },
        # Paths come from locate.py (build with --sources suggested_sources.json).
        # Run IDs read from the hub files' metadata on 2026-11-18; all four use
        # stratospheric heterogeneous chemistry ON, so they compare like-for-like.
        "scenarios": {
            "G6-1.5K-SAI": {"path": _TODO, "members": [],
                            "note": "UKESM1.1, strat. het. chemistry ON: u-dp583 (r2), u-dp690 (r3), u-dp691 (r12)"},
            "G6-1.5K-HiLLA": {"path": _TODO, "members": [],
                              "note": "UKESM1.1: u-ds275 (r2), u-ds286 (r3), u-ds287 (r12)"},
            "G6-1.5K-MCB": {"path": _TODO, "members": [],
                            "note": "UKESM1.1: u-dn878 (r2); r3/r12 run IDs not in file metadata"},
            "SSP2-4.5": {"path": _TODO, "members": [],
                         "note": "UKESM1.1, strat. het. chemistry ON: u-dp902 (r2), u-dp903 (r3), u-dp904 (r12)"},
        },
    },
    "MIROC-ES2H": {
        "family": "cmor",
        "freq": _MIROC_FREQ,
        # Names used in some MIROC files that differ from CMOR. Not od550aer <- AOD550nm:
        # the Mon table's AOD550nm is ~-0.0003 in the baseline and grows to ~0.07 under
        # SAI (the injected aerosol), while total od550aer is ~0.12 (checked 2026-11-24).
        "aliases": {"psl": ["SLP"]},
        "scenarios": {
            # VERIFY: the original SAI transfer only had a reduced "Mon" table;
            # this assumes the completed transfer has a CMOR Amon/day table.
            # "recipes" here applies whatever path --sources sets, so it follows the
            # scenario, not the directory: repointing a scenario to another upload
            # needs this checked again.
            "G6-1.5K-SAI": {"path": f"{_MIROC_S3}/G6-1.5K-SAI/{{table}}/{{var}}_G6-1.5K-SAI_{{member}}.nc",
                            "members": _MIROC_MEMBERS, "recipes": _MIROC_NET_SW_RECIPES},
            "G6-1.5K-HiLLA": {"path": f"{_MIROC_S3}/G6-1.5K-HiLLA/{{table}}/{{var}}_G6-1.5K-HiLLA_{{member}}.nc",
                              "members": _MIROC_MEMBERS, "recipes": _MIROC_NET_SW_RECIPES},
            "G6-1.5K-MCB": {"path": _TODO, "members": _MIROC_MEMBERS},
            # Labelled "TRM" in the MIROC archive.
            "G6-1.5K-SAI-End": {"path": _TODO, "members": _MIROC_MEMBERS, "recipes": _MIROC_NET_SW_RECIPES},
            "G6-0.5K-SAI": {"path": _TODO, "members": _MIROC_MEMBERS, "recipes": _MIROC_NET_SW_RECIPES},
            # Labelled "baseline" in the MIROC archive. Monthly from the MCB upload, whose
            # shortwave files are correctly labelled (the HiLLA upload's baseline isn't).
            "SSP2-4.5": {"path": {"month": f"{_MIROC_S3}/G6-1.5K-MCB/Amon/{{var}}_baseline_{{member}}.nc",
                                  "day": f"{_MIROC_S3}/G6-0.5K-SAI/day/{{var}}_baseline_{{member}}.nc"},
                         "members": _MIROC_MEMBERS,
                         # The baseline in the other uploads ends in 2084 (identical in all of them,
                         # checked 2026-11-24); the SAI-TRM upload's baseline files continue it
                         # 2085-2099, with the same net-shortwave labelling as its G6 files.
                         "continue_from": {
                             "path": {"month": f"{_MIROC_S3}/G6-1.5K-SAI-TRM/Amon/{{var}}_baseline_{{member}}.nc",
                                      "day": f"{_MIROC_S3}/G6-1.5K-SAI-TRM/day/{{var}}_baseline_{{member}}.nc"},
                             "recipes": _MIROC_NET_SW_RECIPES,
                             "label": "the SAI-TRM upload's baseline files",
                         }},
        },
    },
    "E3SMv3": {
        "family": "cam",
        "regrid": E3SM_REGRID,
        "freq": {"month": {"tape": "h0"}, "day": {"tape": "h1"}},
        "scenarios": {
            "G6-1.5K-SAI": {"path": _TODO, "members": [], "note": "partial"},
            "G6-1.5K-HiLLA": {"path": _TODO, "members": []},
            "SSP2-4.5": {"path": _TODO, "members": []},
        },
    },
    "CESM2-CAM": {
        "family": "cam",
        "freq": _CESM_FREQ,
        "scenarios": {
            "G6-1.5K-MCB": {"path": _TODO, "members": []},
            # VERIFY: member directory names under this case root.
            "SSP2-4.5": _cesm("/glade/campaign/cesm/development/cvcwg/cvwg",
                              "b.e21.BSSP245smbb.f09_g17", ["001"]),
        },
    },
    "CESM2-WACCM-MA": {
        "family": "cam",
        "freq": _CESM_FREQ,
        "scenarios": {
            "G6-1.5K-MCB": {"path": _TODO, "members": []},
            "SSP2-4.5": {"path": _TODO, "members": []},
        },
    },
    "E3SMv2": {
        "family": "cam",
        "regrid": E3SM_REGRID,
        # The monthly upload has PRECC and snow rates but no PRECL/PRECT (checked
        # 2026-11-24); monthly pr is the monthly mean of the store's daily pr.
        "monthly_from_daily": ["pr"],
        "freq": {"month": {"tape": "h0"}, "day": {"tape": "h1"}},
        "scenarios": {
            "G6-1.5K-MCB": {"path": _TODO, "members": []},
            "SSP2-4.5": {"path": _TODO, "members": []},
        },
    },
}
