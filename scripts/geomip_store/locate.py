"""Locate every file the GeoMIP store needs on the Reflective Cloud Hub bucket.

Run on the Cloud Hub (where the bucket credentials live):

    cd scripts
    python -m geomip_store.locate --out hub_inventory            # crawl the bucket
    python -m geomip_store.locate --inspect --out hub_inventory  # + read one header per group
    python -m geomip_store.locate --from-listing ls.txt          # classify an `aws s3 ls --recursive` dump

It only *lists* objects (no data is read unless --inspect is given, which reads
one file header per model/scenario/frequency). Each NetCDF file or zarr store
is classified by model, scenario, ensemble member, frequency and source
variable, then checked against the store's variable recipes.

Outputs in --out:
    inventory.csv          every matched file (model, scenario, member, freq, variable, path, size, period)
    coverage.csv           per model/scenario/member/freq/output variable: which source satisfies it, or missing
    unclassified.csv       directories holding .nc/.zarr files that could not be classified (with a reason)
    suggested_sources.json path templates + members per model/scenario/freq, ready for config.py
    summary.md             the coverage matrix printed at the end
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import fsspec

from . import config as cfg
from .sources import VERSION_DIR, version_key
from .variables import (CAM_RECIPES, CMOR_RECIPES, DAILY_VARIABLES, DAY, MONTH, OUTPUT_VARIABLES,
                        override_expressions, recipes_for)

log = logging.getLogger("geomip_store.locate")

# ---------------------------------------------------------------------------
# Where to look
# ---------------------------------------------------------------------------

HUB_BUCKET = "s3://reflective-persistent-prod-large"

# Hub folders whose names don't normalise to a model name.
MODEL_DIR_ALIASES: dict[str, str] = {"CESM2-CAM6": "CESM2-CAM", "WACCM-MA": "CESM2-WACCM-MA"}

# Top-level hub folders that hold no model output for the store.
IGNORED_TOP_LEVEL = {"esgf-cache", "fafrifa"}

# Additional roots outside <HUB_BUCKET>/<model>/ (from "GeoMIP data on Reflective Cloud Hub").
EXTRA_ROOTS = [
    # s3://reflective-persistent-prod/alistairduffey/UKESM1-1/G6-1.5K-SAI/ (monthly T/P + some daily) is
    # superseded by the full upload under UKESM1-1/G6-1.5K-SAI/ on the hub bucket, so it isn't crawled.
    # NCAR's public copies (anonymous). G6 cases are classified by name; ARISE
    # (TSMLT-GAUSS) runs are ignored by the scenario rules.
    {"model": "CESM2-WACCM", "url": "s3://ncar-cesm2-arise/CESM2-WACCM-SSP245/", "anon": True},
    {"model": "CESM2-WACCM", "url": "s3://ncar-cesm2-arise/ARISE-SAI-1.5/", "anon": True},
]

# Directory names never descended into (other realms / frequencies we don't need).
PRUNE_DIRS = {
    "ocn", "lnd", "ice", "glc", "rof", "cpl", "esp", "wav", "rest", "logs", "controller", "controller_data",
    "hour_1", "hour_3", "hour_6", "day_5", "3hr", "3hr_avg", "3hr_inst", "6hrPlev", "6hrPlevPt", "6hrLev",
    "Omon", "Oday", "Oyr", "Ofx", "Lmon", "Lday", "LImon", "SIday", "onm", "ond", "CFday", "CFmon",
    "Emon", "Eday", "EdayZ", "AERmonZ", "AERday", "AERhr", "maps",
}

# Scenario rules, applied to path components from the deepest (file name)
# upwards; within a component the first matching rule wins. None = ignore.
SCENARIO_RULES: list[tuple[re.Pattern, str | None]] = [
    (re.compile(r"(?i)historical|picontrol|1pctco2|abrupt|amip"), None),
    (re.compile(r"(?i)tsmlt|gauss|injann|injmam|injson|single-pt"), None),  # ARISE / single-point injections
    (re.compile(r"(?i)termination|sai[-_.]?end|(^|[_.-])TRM([_.-]|$)"), "G6-1.5K-SAI-End"),
    (re.compile(r"(?i)hilla"), "G6-1.5K-HiLLA"),
    (re.compile(r"(?i)mcb"), "G6-1.5K-MCB"),
    (re.compile(r"(?i)g6[-_.]?0[.p]5k?[-_.]?sai|0[.p]5k[-_.]sai"), "G6-0.5K-SAI"),
    (re.compile(r"(?i)g6[-_.]?1[.p]5k?[-_.]?sai|g6[-_.]?sai|g6sulfur"), "G6-1.5K-SAI"),
    (re.compile(r"(?i)ssp2?[-_.]?4[.p]?5|baseline"), "SSP2-4.5"),
]

# Frequency tokens. "Strong" tokens (CMOR tables, CESM freq dirs) beat "weak"
# ones (history tapes, UKESM streams). Anything else is not monthly/daily.
FREQ_STRONG = {
    "month_1": MONTH, "Amon": MONTH, "AERmon": MONTH, "SImon": MONTH, "Mon": MONTH, "monthly": MONTH,
    "day_1": DAY, "day": DAY, "daily": DAY,
}
FREQ_WEAK = {"h0": MONTH, "apm": MONTH, "mon": MONTH, "h1": DAY, "apd": DAY}
FREQ_OTHER = {"day_5", "hour_1", "hour_3", "hour_6", "3hr", "6hr", "3hr_avg", "3hr_inst", "Omon", "Lmon",
              "Oyr", "Eday", "CFday", "fx", "Ofx", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9"}
# (UKESM streams ap4/ap5/... are not listed: monthly AERmon fields live there, so
# UKESM files are classified by their CMOR table token instead.)

# Token matching is case-insensitive: the hub mixes "Omon"/"OMON", "SImon"/"SIMON".
_PRUNE = {d.lower() for d in PRUNE_DIRS} | {"mam3"}  # MIROC MAM3: zonal-mean aerosol tables
_STRONG = {k.lower(): v for k, v in FREQ_STRONG.items()}
_WEAK = {k.lower(): v for k, v in FREQ_WEAK.items()}
_OTHER = {k.lower() for k in FREQ_OTHER}
# CESM component names in file names: ocean, sea ice, land, land ice, river.
OTHER_REALM_TOKENS = {"pop", "cice", "clm2", "cism", "mosart", "rtm", "ww3"}
_VARIANT = re.compile(r"^r\d+i\d+p\d+f\d+$")

MEMBER_PATTERNS = [
    re.compile(r"^r\d+i\d+p\d+f\d+$"),  # CMIP variant label (UKESM)
    re.compile(r"^r\d{1,2}$"),  # MIROC
    re.compile(r"^\d{4}$"),  # E3SM run suffix (0101)
    re.compile(r"^\d{3}$"),  # CESM member (001)
]
_TAPE = re.compile(r"^h\d$")
_PERIOD = re.compile(r"(?<!\d)(\d{4,8})[-_](\d{4,8})(?!\d)")  # 203501-206912 (CESM), 201501_201912 (E3SMv3)
_VERSION = VERSION_DIR  # v20250601 (ESGF) or 13112025 (DDMMYYYY, E3SMv3 on the hub)
_SPLIT = re.compile(r"[._]")

# Every source name any recipe could use.
SOURCE_NAMES: set[str] = set()
for _rec in (CAM_RECIPES, CMOR_RECIPES):
    for _alts in _rec.values():
        for _a in _alts:
            SOURCE_NAMES.update(_a.sources)
for _m in cfg.MODELS.values():
    _overrides = [_m.get("recipes"), *(_s.get("recipes") for _s in _m.get("scenarios", {}).values())]
    for _e in [*(e for es in _m.get("aliases", {}).values() for e in es),
               *(e for o in _overrides for e in override_expressions(o))]:
        SOURCE_NAMES.update(t for t in re.split(r"[\s+\-]+", _e) if t)


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------


@dataclass
class Obj:
    root: str  # crawl root (URL)
    rel: str  # path relative to root
    size: int | None
    kind: str  # "nc" | "zarr"
    model: str
    forced_scenario: str | None = None


def _fs_for(url: str, anon: bool = False):
    opts = {"anon": True} if anon else (cfg.SOURCE_STORAGE_OPTIONS if url.startswith("s3://") else {})
    fs, _, _ = fsspec.core.get_fs_token_paths(url, storage_options=opts)
    return fs


def _strip(url: str) -> str:
    return re.sub(r"^[a-z0-9]+://", "", url).rstrip("/")


def crawl(root_url: str, model: str, forced: str | None = None, anon: bool = False, workers: int = 32,
          errors: list | None = None) -> list[Obj]:
    """Breadth-first listing that stops at .zarr stores and pruned directories."""
    fs = _fs_for(root_url, anon)
    root = _strip(root_url)
    found: list[Obj] = []

    def ls(path):
        try:
            return path, fs.ls(path, detail=True)
        except Exception as exc:  # permissions, missing prefixes
            if errors is not None:
                errors.append({"path": path, "error": repr(exc)})
            return path, []

    frontier = [root]
    with ThreadPoolExecutor(workers) as pool:
        while frontier:
            nxt = []
            for _, entries in pool.map(ls, frontier):
                for e in entries:
                    name = e["name"].rstrip("/")
                    base = name.rsplit("/", 1)[-1]
                    rel = name[len(root):].lstrip("/")
                    if e.get("type") == "directory":
                        if base.endswith(".zarr"):
                            found.append(Obj(root_url, rel, None, "zarr", model, forced))
                        elif base.lower() not in _PRUNE:
                            nxt.append(name)
                    elif base.endswith((".nc", ".nc4")):
                        found.append(Obj(root_url, rel, e.get("size"), "nc", model, forced))
            frontier = nxt
            log.debug("%s: %d objects so far, %d dirs queued", root_url, len(found), len(frontier))
    return found


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def model_dirs(bucket: str, errors: list) -> dict[str, str]:
    """Map top-level bucket folders to configured model names."""
    fs = _fs_for(bucket)
    try:
        tops = [e["name"].rstrip("/").rsplit("/", 1)[-1] for e in fs.ls(_strip(bucket), detail=True)
                if e.get("type") == "directory"]
    except Exception as exc:
        errors.append({"path": bucket, "error": repr(exc)})
        return {}
    by_norm = {_normalise(m): m for m in cfg.MODELS}
    out = {}
    for d in tops:
        if d in IGNORED_TOP_LEVEL or d.endswith(".zarr"):  # non-model folders, the output store itself
            log.debug("skipping top-level folder %r", d)
            continue
        model = MODEL_DIR_ALIASES.get(d) or by_norm.get(_normalise(d))
        if model:
            out[d] = model
        else:
            log.warning("top-level folder %r not matched to a model (add to MODEL_DIR_ALIASES if needed)", d)
    for m in cfg.MODELS:
        if m not in out.values():
            log.warning("no folder for model %s under %s", m, bucket)
    return out


def objects_from_listing(path: str, bucket: str) -> list[Obj]:
    """Parse `aws s3 ls --recursive s3://bucket/` output (or plain keys, one per line)."""
    by_norm = {_normalise(m): m for m in cfg.MODELS}
    seen_zarr: set[str] = set()
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if len(parts) >= 4 and re.match(r"\d{4}-\d{2}-\d{2}", parts[0]):
                size, key = int(parts[2]), " ".join(parts[3:])
            else:
                size, key = None, line.strip()
            key = key.removeprefix(_strip(bucket) + "/")
            top, _, rest = key.partition("/")
            model = MODEL_DIR_ALIASES.get(top) or by_norm.get(_normalise(top))
            if not model or not rest:
                continue
            if any(p.lower() in _PRUNE for p in rest.split("/")[:-1]):
                continue
            if ".zarr/" in rest:
                store = rest[: rest.index(".zarr/") + 5]
                if store not in seen_zarr:
                    seen_zarr.add(store)
                    out.append(Obj(f"{bucket}/{top}", store, None, "zarr", model))
            elif rest.endswith((".nc", ".nc4")):
                out.append(Obj(f"{bucket}/{top}", rest, size, "nc", model))
    return out


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


@dataclass
class Entry:
    model: str
    scenario: str
    member: str
    freq: str
    variable: str  # source variable name, or "*" for multi-variable history files
    url: str
    size: int | None
    kind: str
    period: str = ""
    version: str = ""


def _tokens(component: str) -> list[str]:
    return [t for t in _SPLIT.split(component) if t]


def classify(o: Obj) -> tuple[Entry | None, str]:
    parts = o.rel.split("/")
    fname = parts[-1].removesuffix(".zarr").removesuffix(".nc4").removesuffix(".nc")
    dirs = parts[:-1]
    ftoks = _tokens(fname)

    # Scenario: deepest component first.
    scenario = None
    ignored = False
    for comp in [parts[-1], *reversed(dirs)]:
        for rx, scen in SCENARIO_RULES:
            if rx.search(comp):
                scenario, ignored = scen, scen is None
                break
        if scenario or ignored:
            break
    if ignored:
        return None, "ignored scenario (historical / ARISE / single-point)"
    scenario = scenario or o.forced_scenario
    if scenario is None:
        return None, "no scenario token in path"

    # Frequency: strong tokens anywhere, else weak ones.
    all_toks = [t.lower() for d in dirs for t in [d, *_tokens(d)]] + [t.lower() for t in ftoks]
    if (any(d.lower() in _OTHER | _PRUNE for d in dirs) or any(t in OTHER_REALM_TOKENS for t in ftoks)
            or (any(t.lower() in _OTHER for t in ftoks) and not any(t in _STRONG for t in all_toks))):
        return None, "other frequency/realm"
    freq = next((_STRONG[t] for t in reversed(all_toks) if t in _STRONG), None)
    freq = freq or next((_WEAK[t] for t in reversed(all_toks) if t in _WEAK), None)
    if freq is None:
        return None, "no frequency token"

    # Variable: after the history tape in CESM/E3SM names, else first known name
    # in the file name, else the deepest known directory name.
    variable = None
    for i, t in enumerate(ftoks[:-1]):
        if _TAPE.match(t):
            nxt = ftoks[i + 1]
            variable = nxt if nxt in SOURCE_NAMES else ("*" if re.match(r"^\d{4}", nxt) else None)
            if variable is None:
                return None, f"variable {nxt!r} not needed"
            break
    if variable is None:
        # A folder named after a known variable whose files start with that name
        # (E3SM Amon/FSDS/.../FSDS_*.nc, UKESM mon/olr_cs/olr_cs_mon_*.nc). Checked
        # before file-name tokens so "olr_cs_mon" isn't read as "olr".
        variable = next((d for d in reversed(dirs) if d in SOURCE_NAMES
                         and (fname == d or fname.startswith((d + "_", d + ".")))), None)
    if variable is None:
        variable = next((t for t in ftoks if t in SOURCE_NAMES), None)
    if variable is None:
        variable = next((d for d in reversed(dirs) if d in SOURCE_NAMES), None)
    if variable is None:
        return None, "variable not needed"
    if freq == DAY and variable != "*" and variable not in _daily_sources():
        return None, "daily variable not needed"

    # Member: a folder named with a CMIP variant label wins (UKESM SSP245 files in
    # r3i1p1f1/ carry a stale "r3i1p1f2" in their names); otherwise the deepest
    # member-like token.
    member = next((d for d in reversed(dirs) if _VARIANT.match(d)), None)
    for comp in ([] if member else [fname, *reversed(dirs)]):
        for tok in reversed(_tokens(comp)):
            if any(p.match(tok) for p in MEMBER_PATTERNS):
                member = tok
                break
        if member:
            break
    if member is None:
        return None, "no ensemble member token"

    m = _PERIOD.search(parts[-1])
    version = next((d for d in reversed(dirs) if _VERSION.match(d)), "")
    url = f"{o.root.rstrip('/')}/{o.rel}"
    return Entry(o.model, scenario, member, freq, variable, url, o.size, o.kind,
                 f"{m.group(1)}-{m.group(2)}" if m else "", version), ""


_DAILY_CACHE: set[str] | None = None


def _daily_sources() -> set[str]:
    global _DAILY_CACHE
    if _DAILY_CACHE is None:
        names = set()
        for fam in ("cam", "cmor"):
            for r in recipes_for(fam, DAY).values():
                for a in r.alternatives:
                    names.update(a.sources)
        _DAILY_CACHE = names
    return _DAILY_CACHE


def latest_versions(entries: list[Entry]) -> list[Entry]:
    """Where a variable exists under several version directories, keep the newest."""
    newest: dict[tuple, str] = {}
    for e in entries:
        k = (e.model, e.scenario, e.member, e.freq, e.variable)
        if k not in newest or version_key(e.version) > version_key(newest[k]):
            newest[k] = e.version
    return [e for e in entries if e.version == newest[(e.model, e.scenario, e.member, e.freq, e.variable)]]


# ---------------------------------------------------------------------------
# Coverage and suggestions
# ---------------------------------------------------------------------------


def coverage(entries: list[Entry]) -> list[dict]:
    have: dict[tuple, dict[str, list[Entry]]] = defaultdict(lambda: defaultdict(list))
    for e in entries:
        have[(e.model, e.scenario, e.member, e.freq)][e.variable].append(e)
    rows = []
    for (model, scen, member, freq), vars_ in sorted(have.items()):
        mcfg = cfg.MODELS.get(model, {})
        family = mcfg.get("family", "cmor")
        other = "cmor" if family == "cam" else "cam"
        scen_recipes = mcfg.get("scenarios", {}).get(scen, {}).get("recipes", {})
        primary = recipes_for(family, freq, mcfg.get("aliases"), {**mcfg.get("recipes", {}), **scen_recipes})
        fallback = recipes_for(other, freq)
        history = "*" in vars_
        for name, recipe in primary.items():
            status, source, period = "missing", "", ""
            for alt in [*recipe.alternatives, *fallback[name].alternatives]:
                if all(s in vars_ for s in alt.sources):
                    status, source = "found", alt.describe()
                    periods = sorted(p.period for p in vars_[alt.sources[0]] if p.period)
                    if periods:
                        period = f"{periods[0].split('-')[0]}-{periods[-1].split('-')[1]}"
                    break
            if status == "missing" and history:
                status, source = "history-files", "multi-variable history files (variables not listed)"
            rows.append({"model": model, "scenario": scen, "member": member, "freq": freq, "variable": name,
                         "status": status, "source": source, "period": period})
    return rows


def _template(e: Entry) -> str:
    """Generalise one file URL into a glob template with {member} and {var}."""
    url = e.url
    head, _, tail = url.rpartition("/")
    tail = _PERIOD.sub("*", tail)
    url = f"{head}/{tail}"
    url = re.sub(r"/v?\d{8}(?=/)", "/*", url)  # version folders; the builder prefers the newest
    sep = r"[/._-]"
    url = re.sub(rf"(?<={sep}){re.escape(e.member)}(?={sep})", "{member}", url)
    # Other member labels that don't equal the chosen one (CESM hub folders r1/
    # holding ...001... files; UKESM r3i1p1f1/ holding ..._r3i1p1f2_... files)
    # become wildcards, so one template fits every member.
    head, _, tail = url.rpartition("/")
    head = "/".join("*" if any(p.match(c) for p in MEMBER_PATTERNS) else c for c in head.split("/"))
    tail = re.sub(r"(?<=[._-])r\d+i\d+p\d+f\d+(?=[._-])", "*", tail)
    # UKESM run/suite IDs (u-dp691) differ per member, so they are wildcards too.
    tail = re.sub(r"(?<![A-Za-z0-9])u-[a-z]{2}\d{3}(?![A-Za-z0-9])", "*", tail)
    url = f"{head}/{tail}"
    if e.variable != "*":
        url = re.sub(rf"(?<={sep}){re.escape(e.variable)}(?={sep})", "{var}", url)
        url = re.sub(rf"(?<=/){re.escape(e.variable)}(?={sep})", "{var}", url)
    return re.sub(r"\*(\*)+", "*", url)


def suggest(entries: list[Entry], cov: list[dict]) -> dict:
    complete = defaultdict(Counter)  # (model, scen, freq) -> member -> n found
    for r in cov:
        if r["status"] in ("found", "history-files"):
            complete[(r["model"], r["scenario"], r["freq"])][r["member"]] += 1
    templates = defaultdict(Counter)
    covers: dict[tuple, set] = defaultdict(set)  # (model, scen, freq, template) -> {(member, var)}
    for e in entries:
        t = _template(e)
        templates[(e.model, e.scenario, e.freq)][t] += 1
        covers[(e.model, e.scenario, e.freq, t)].add((e.member, e.variable))
    out: dict = {}
    for (model, scen, freq), counts in sorted(templates.items()):
        members = sorted(complete[(model, scen, freq)], key=lambda m: (-complete[(model, scen, freq)][m], m))
        # Keep every template that adds (member, variable) pairs not covered yet
        # (UKESM splits variables across apm/Amon, ap5/Amon, apj/day...; MIROC's
        # uploads each hold part of the baseline). Order is priority: the builder
        # takes a variable from the first template that has it, so the template
        # with the most files leads. Templates adding nothing are alternative copies.
        selected, alternatives, covered = [], [], set()
        for t, n in counts.most_common():
            c = covers[(model, scen, freq, t)]
            if c - covered:
                selected.append(t)
                covered |= c
            else:
                alternatives.append({"template": t, "files": n})
        out.setdefault(model, {}).setdefault(scen, {"path": {}, "members": {}, "alternative_paths": {}})
        node = out[model][scen]
        node["path"][freq] = selected[0] if len(selected) == 1 else selected
        node["members"][freq] = members
        if alternatives:
            node["alternative_paths"][freq] = alternatives
    for scen_nodes in out.values():
        for node in scen_nodes.values():
            # Recommend the first 3 members present at every frequency, best covered first.
            per_freq = list(node["members"].values())
            common = [m for m in per_freq[0] if all(m in f for f in per_freq[1:])]
            node["recommended_members"] = common[:3]
            if not node["alternative_paths"]:
                del node["alternative_paths"]
    return out


# ---------------------------------------------------------------------------
# Optional header inspection
# ---------------------------------------------------------------------------


def _open_header(url: str, anon: bool):
    import xarray as xr

    if url.endswith(".zarr"):
        return xr.open_zarr(url, storage_options={"anon": anon} if url.startswith("s3://") else None,
                            consolidated=None)
    fs = _fs_for(url, anon)
    for engine in ("h5netcdf", "scipy"):
        try:
            return xr.open_dataset(fs.open(url), engine=engine, decode_times=False, chunks={})
        except Exception:
            continue
    # CDF-5 (E3SM) can only be read by netCDF4, which needs a local file.
    tmp = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
    fs.get(url, tmp.name)
    ds = xr.open_dataset(tmp.name, engine="netcdf4", decode_times=False, chunks={})
    ds.attrs["_local_copy_required"] = True
    return ds


def inspect(entries: list[Entry], anon_roots: set[str], per_member: bool = False) -> list[dict]:
    rows = []
    groups: dict[tuple, Entry] = {}
    for e in sorted(entries, key=lambda e: (e.variable != "*", e.variable not in ("TREFHT", "tas"), e.url)):
        groups.setdefault((e.model, e.scenario, e.freq, e.member if per_member else ""), e)
    for (model, scen, freq, _), e in sorted(groups.items()):
        anon = any(e.url.startswith(r) for r in anon_roots)
        row = {"model": model, "scenario": scen, "freq": freq, "member": e.member, "sample": e.url}
        try:
            ds = _open_header(e.url, anon)
            var = e.variable if e.variable in ds else next(iter(ds.data_vars))
            row.update(variable=var, dims=dict(ds[var].sizes), units=ds[var].attrs.get("units", ""),
                       calendar=ds["time"].attrs.get("calendar", "") if "time" in ds else "",
                       needs_regrid="ncol" in ds[var].dims,
                       needs_local_copy=bool(ds.attrs.get("_local_copy_required")))
            if e.variable == "*":
                row["variables_in_file"] = sorted(v for v in ds.data_vars if v in SOURCE_NAMES)
            # Run/suite IDs (UKESM u-xx123) identify which ensemble a file belongs to.
            texts = [str(v) for v in ds.attrs.values()] + [e.url]
            run_ids = sorted({m for t in texts for m in re.findall(r"\bu-[a-z]{2}\d{3}\b", t)})
            if run_ids:
                row["run_ids"] = " ".join(run_ids)
        except Exception as exc:
            row["error"] = repr(exc)
        rows.append(row)
        log.info("inspected %s/%s/%s: %s", model, scen, freq, {k: v for k, v in row.items() if k != "sample"})
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summary_table(cov: list[dict], entries: list[Entry], models: list[str] | None = None) -> str:
    n_month = len(OUTPUT_VARIABLES)
    n_day = len(DAILY_VARIABLES)
    size = Counter()
    for e in entries:
        size[(e.model, e.scenario)] += e.size or 0
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    members = defaultdict(set)
    for r in cov:
        members[(r["model"], r["scenario"])].add(r["member"])
        if r["status"] != "missing":
            cells[(r["model"], r["scenario"])][r["freq"]][r["member"]].add(r["variable"])
    lines = ["| model | scenario | members | monthly vars (best member) | daily vars | missing monthly | size (GB) |",
             "|---|---|---|---|---|---|---|"]
    for model in cfg.MODELS:
        if models and model not in models:
            continue
        for scen in cfg.SCENARIOS:
            key = (model, scen)
            if key not in members:
                if scen in cfg.MODELS[model]["scenarios"]:
                    lines.append(f"| {model} | {scen} | 0 | **not found** | | | |")
                continue
            mon = cells[key][MONTH]
            best = max(mon.values(), key=len, default=set())
            day = max(cells[key][DAY].values(), key=len, default=set())
            missing = sorted(set(OUTPUT_VARIABLES) - best)
            lines.append(
                f"| {model} | {scen} | {len(members[key])} ({', '.join(sorted(members[key])[:6])}"
                f"{'…' if len(members[key]) > 6 else ''}) | {len(best)}/{n_month} | {len(day)}/{n_day} | "
                f"{', '.join(missing) if missing else '—'} | {size[key] / 1e9:.1f} |"
            )
    return "\n".join(lines)


def _name_token(fname: str) -> str:
    """The variable-like part of a file name: the token after a history tape
    (CESM/E3SM), else the whole stem with dates, members and run ids as *."""
    stem = fname.removesuffix(".zarr").removesuffix(".nc4").removesuffix(".nc")
    toks = _tokens(stem)
    for i, t in enumerate(toks[:-1]):
        if _TAPE.match(t):
            return toks[i + 1]
    stem = _PERIOD.sub("*", stem)
    stem = re.sub(r"(?<![A-Za-z0-9])(u-[a-z]{2}\d{3}|\d{6,8})(?![A-Za-z0-9])", "*", stem)
    return re.sub(r"(?<=[._-])(r\d+i\d+p\d+f\d+|r\d{1,2}|\d{3,4})(?=[._-]|$)", "*", stem)


def show_names(objs: list[Obj], pattern: str) -> str:
    """Every variable name under matching paths, grouped by folder (members folded to *)."""
    rx = re.compile(pattern)
    groups: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for o in objs:
        url = f"{o.root.rstrip('/')}/{o.rel}"
        if not rx.search(url):
            continue
        rel_head, _, fname = o.rel.rpartition("/")
        name = _name_token(fname)
        var_dir = fname.split("_", 1)[0].removesuffix(".zarr").removesuffix(".nc")
        rel_head = "/".join(
            "*" if any(p.match(c) for p in MEMBER_PATTERNS) or _VERSION.match(c)
            else "{var}" if c in (name, var_dir)
            else re.sub(r"(?<=[._-])(r\d+i\d+p\d+f\d+|r\d{1,2}|\d{3,4})(?=[._-]|$)", "*", c)  # run.0101 -> run.*
            for c in rel_head.split("/")
        )
        head = f"{o.root.rstrip('/')}/{rel_head}".rstrip("/")
        e, reason = classify(o)
        status = f"-> {e.scenario} {e.freq} {e.variable}" if e else reason
        groups[head][name][status] += 1
    if not groups:
        return f"nothing listed matches {pattern!r}"
    lines = []
    for head in sorted(groups):
        lines.append(head)
        for name in sorted(groups[head], key=str.lower):
            for status, n in groups[head][name].most_common():
                lines.append(f"    {name:<28} {n:>5} files  {status}")
    return "\n".join(lines)


def listing_error_hint(errors: list[dict]) -> str | None:
    text = " ".join(e["error"] for e in errors)
    if "compute_endpoint_resolver_builtin_defaults" in text or "ClientArgsCreator" in text:
        return ("botocore is newer than this environment's aiobotocore supports (s3fs uses aiobotocore). "
                "Run `python -m pip check` to see the conflict, then install a matching set, e.g. "
                "`python -m pip install -U s3fs aiobotocore boto3`.")
    if "AccessDenied" in text or "Forbidden" in text or "403" in text:
        return "Access denied: run this on the Cloud Hub, or with credentials that can list the bucket."
    if "NoCredentials" in text or "Unable to locate credentials" in text:
        return "No AWS credentials found for the bucket."
    return None


def _write_csv(path: str, rows: list[dict]):
    if not rows:
        open(path, "w").close()
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="geomip_store.locate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bucket", default=HUB_BUCKET, help="hub bucket root (default: %(default)s)")
    p.add_argument("--from-listing", help="classify an `aws s3 ls --recursive <bucket>` dump instead of crawling")
    p.add_argument("--no-extra-roots", action="store_true", help="only crawl <bucket>/<model>/ folders")
    p.add_argument("--show-names", metavar="REGEX",
                   help="list every variable name under paths matching REGEX (e.g. 'UKESM1-1/.*MCB') and how "
                        "each was classified, then stop")
    p.add_argument("--alias", action="append", default=[], metavar="FOLDER=MODEL",
                   help="treat a top-level bucket folder as a model, e.g. WACCM-MA=CESM2-WACCM-MA; repeatable")
    p.add_argument("--model", action="append", help="limit to model(s); repeatable")
    p.add_argument("--inspect", action="store_true", help="read one file header per model/scenario/freq")
    p.add_argument("--inspect-all-members", action="store_true",
                   help="with --inspect: one header per member (shows each member's run ID)")
    p.add_argument("--workers", type=int, default=32, help="parallel listing requests")
    p.add_argument("--out", default="hub_inventory", help="output directory (default: %(default)s)")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s")
    for a in args.alias:
        folder, _, model = a.partition("=")
        if model not in cfg.MODELS:
            p.error(f"--alias {a}: unknown model {model!r} (choose from {', '.join(cfg.MODELS)})")
        MODEL_DIR_ALIASES[folder] = model
    os.makedirs(args.out, exist_ok=True)

    errors: list[dict] = []
    anon_roots: set[str] = set()
    if args.from_listing:
        objs = objects_from_listing(args.from_listing, args.bucket)
    else:
        objs = []
        for folder, model in model_dirs(args.bucket, errors).items():
            if args.model and model not in args.model:
                continue
            url = f"{args.bucket.rstrip('/')}/{folder}/"
            log.info("crawling %s", url)
            objs += crawl(url, model, workers=args.workers, errors=errors)
        if not args.no_extra_roots:
            for r in EXTRA_ROOTS:
                if args.model and r["model"] not in args.model:
                    continue
                log.info("crawling %s", r["url"])
                if r.get("anon"):
                    anon_roots.add(r["url"])
                objs += crawl(r["url"], r["model"], r.get("scenario"), r.get("anon", False), args.workers, errors)
    if args.model:
        objs = [o for o in objs if o.model in args.model]
    log.info("listed %d NetCDF files / zarr stores", len(objs))
    if errors:
        _write_csv(os.path.join(args.out, "listing_errors.csv"), errors)
    if not objs and errors:
        # Nothing could be listed: report why instead of a table of "not found".
        log.error("could not list any source data (%d listing errors, see %s/listing_errors.csv). First error: "
                  "%s: %s", len(errors), args.out, errors[0]["path"], errors[0]["error"])
        hint = listing_error_hint(errors)
        if hint:
            log.error(hint)
        return 2

    if args.show_names:
        print(show_names(objs, args.show_names))
        return 0

    entries = []
    skipped: dict[tuple, dict] = {}  # (model, dir, reason) -> {"files": n, "examples": [...]}
    not_needed: dict[tuple, dict] = {}
    for o in objs:
        e, reason = classify(o)
        if e:
            entries.append(e)
            continue
        expected = "not needed" in reason or reason.startswith(("other frequency", "ignored"))
        reason = re.sub(r"variable '.*' not needed", "variable not needed", reason)
        bucket_ = not_needed if expected else skipped
        rec = bucket_.setdefault((o.model, f"{o.root.rstrip('/')}/{o.rel.rsplit('/', 1)[0]}", reason),
                                 {"files": 0, "examples": []})
        rec["files"] += 1
        if len(rec["examples"]) < 4:
            rec["examples"].append(o.rel.rsplit("/", 1)[-1])
    entries = latest_versions(entries)
    cov = coverage(entries)
    sugg = suggest(entries, cov)

    _write_csv(os.path.join(args.out, "inventory.csv"), [asdict(e) for e in entries])
    _write_csv(os.path.join(args.out, "coverage.csv"), cov)
    def _rows(d):
        return [{"model": m, "directory": dr, "reason": r, "files": v["files"], "examples": " | ".join(v["examples"])}
                for (m, dr, r), v in sorted(d.items(), key=lambda kv: -kv[1]["files"])]

    _write_csv(os.path.join(args.out, "unclassified.csv"), _rows(skipped))
    # Skipped on purpose (unneeded variables/frequencies/runs); check here if something looks absent.
    _write_csv(os.path.join(args.out, "not_needed.csv"), _rows(not_needed))
    with open(os.path.join(args.out, "suggested_sources.json"), "w") as f:
        json.dump(sugg, f, indent=2)
    if errors:
        log.warning("%d listing errors (see listing_errors.csv); coverage below may be incomplete. e.g. %s",
                    len(errors), errors[0])
        hint = listing_error_hint(errors)
        if hint:
            log.warning(hint)
    if args.inspect:
        _write_csv(os.path.join(args.out, "inspection.csv"), inspect(entries, anon_roots, args.inspect_all_members))

    table = summary_table(cov, entries, args.model)
    note = ("\nCESM/E3SM write no 10 m wind components (U10 is a speed), so uas/vas are expected to be "
            "missing for those models.\n")
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("# GeoMIP sources on the Cloud Hub\n\n" + table + "\n" + note)
    print(table + "\n" + note)
    n_skipped = sum(v["files"] for v in skipped.values())
    if skipped:
        print("Largest unclassified directories (all in unclassified.csv):")
        for r in _rows(skipped)[:25]:
            print(f"  {r['files']:>6}  {r['reason']:<28} {r['directory']}\n          e.g. {r['examples']}")
        print()
    print(f"{len(entries)} files matched, {sum(v['files'] for v in not_needed.values())} not needed "
          f"(not_needed.csv), {n_skipped} unclassified (unclassified.csv); outputs in {args.out}/")
    return 0 if entries else 1


if __name__ == "__main__":
    sys.exit(main())
