"""Build the comprehensive GeoMIP zarr store.

    python -m geomip_store --dry-run                       # check every source resolves
    python -m geomip_store --model CESM2-WACCM --freq month
    python -m geomip_store                                 # everything configured

Run from the ``scripts/`` directory (or put it on PYTHONPATH).
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
import itertools
import math
import sys
import tempfile
from dataclasses import dataclass, field

import numpy as np
import xarray as xr
import zarr

from . import config as cfg
from .regrid import get_regridder
from .sources import (MissingSource, SourceReader, SourceSpec, build_variable, check_download_dir,
                      choose_alternative, conform_time, take_time)
from .variables import FREQUENCIES, MIXABLE_ACROSS_MEMBERS, OUTPUT_VARIABLES, Recipe, recipes_for

log = logging.getLogger("geomip_store")

GROUP_REALM = "atmos_2d"
TIME_UNITS = "days since 1850-01-01 00:00:00"


@dataclass
class GroupJob:
    model: str
    scenario: str
    freq: str
    spec: SourceSpec
    recipes: dict[str, Recipe]
    regrid: dict | None = None
    # Later years from another upload, read with their own recipes (config "continue_from").
    cont_spec: SourceSpec | None = None
    cont_recipes: dict[str, Recipe] | None = None
    cont_label: str = ""

    @property
    def group(self) -> str:
        return f"{self.model}/{self.scenario}/{GROUP_REALM}/{self.freq}"


@dataclass
class Report:
    rows: list[dict] = field(default_factory=list)

    def add(self, job: GroupJob | None, var: str, status: str, detail: str = "", **extra):
        row = {"group": job.group if job else "", "variable": var, "status": status, "detail": detail, **extra}
        self.rows.append(row)
        level = logging.INFO if status in ("written", "ok", "exists") else logging.WARNING
        log.log(level, "%-45s %-9s %-10s %s", row["group"], var, status, detail)

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for r in self.rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        return ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def apply_suggested_sources(path: str) -> list[str]:
    """Use locate.py's suggested_sources.json for paths and members (overrides config.py).

    Each scenario gets its per-frequency path template(s) and the locator's
    recommended members (up to 3 present at every frequency). Notes and other
    config keys are kept. Returns the "model/scenario" entries applied.
    """
    with open(path) as f:
        data = json.load(f)
    applied = []
    for model, scenarios in data.items():
        if model not in cfg.MODELS:
            log.warning("%s: model %r is not in config.MODELS; skipped", path, model)
            continue
        for scen, node in scenarios.items():
            if scen not in cfg.SCENARIOS:
                log.warning("%s: %s scenario %r is not a store scenario; skipped", path, model, scen)
                continue
            members = node.get("recommended_members") or []
            if not members:
                log.warning("%s: %s/%s has no member present at every frequency; skipped", path, model, scen)
                continue
            existing = cfg.MODELS[model]["scenarios"].get(scen, {})
            cfg.MODELS[model]["scenarios"][scen] = {
                **existing,
                "path": node["path"],
                "members": {freq: members for freq in node["path"]},
            }
            applied.append(f"{model}/{scen}")
    return applied


def plan(models=None, scenarios=None, freqs=FREQUENCIES, report: Report | None = None) -> list[GroupJob]:
    jobs = []
    for model, mcfg in cfg.MODELS.items():
        if models and model not in models:
            continue
        for scenario, scfg in mcfg["scenarios"].items():
            if scenarios and scenario not in scenarios:
                continue
            if scenario not in cfg.SCENARIOS:
                raise ValueError(f"{model}: unknown scenario {scenario!r}")
            # Monthly variables derived from daily ones need the day group first.
            for freq in (sorted(freqs, key=lambda f: f != "day") if mcfg.get("monthly_from_daily") else freqs):
                # "path" is one template for all frequencies, or {freq: template}
                # (the form locate.py's suggested_sources.json produces).
                path = scfg.get("path")
                if isinstance(path, dict):
                    path = path.get(freq)
                members = scfg.get("members")
                if isinstance(members, dict):
                    members = members.get(freq)
                if not path or not members:
                    if report is not None:
                        report.add(None, "*", "no-source", f"{model}/{scenario}/{freq}: path or members not configured")
                    continue
                fields = dict(mcfg.get("freq", {}).get(freq, {}))
                fields.update(scfg.get("freq", {}).get(freq, {}))
                spec = SourceSpec(
                    model=model, scenario=scenario, freq=freq, path=path, members=list(members),
                    fields=fields, storage_options=cfg.SOURCE_STORAGE_OPTIONS,
                    end_stamped=mcfg["family"] == "cam",
                )
                recipes = recipes_for(mcfg["family"], freq, mcfg.get("aliases"),
                                      {**mcfg.get("recipes", {}), **scfg.get("recipes", {})})
                job = GroupJob(model, scenario, freq, spec, recipes, mcfg.get("regrid"))
                cont = scfg.get("continue_from")
                cont_path = cont and (cont["path"].get(freq) if isinstance(cont["path"], dict) else cont["path"])
                if cont_path:
                    job.cont_spec = SourceSpec(model=model, scenario=scenario, freq=freq, path=cont_path,
                                               members=list(members), fields=fields,
                                               storage_options=cfg.SOURCE_STORAGE_OPTIONS,
                                               end_stamped=spec.end_stamped)
                    job.cont_recipes = recipes_for(mcfg["family"], freq, mcfg.get("aliases"),
                                                   {**mcfg.get("recipes", {}), **cont.get("recipes", {})})
                    job.cont_label = cont.get("label", cont_path)
                jobs.append(job)
    return jobs


# ---------------------------------------------------------------------------
# Store helpers
# ---------------------------------------------------------------------------


def open_store(url: str, storage_options: dict | None = None):
    if "://" in url and not url.startswith("file://"):
        return zarr.storage.FsspecStore.from_url(url, storage_options=storage_options or {}, read_only=False)
    return zarr.storage.LocalStore(url.removeprefix("file://"))


def _group_or_none(store, path: str):
    try:
        return zarr.open_group(store, path=path, mode="r")
    except (FileNotFoundError, zarr.errors.GroupNotFoundError, KeyError):
        return None


def chunk_sizes(sizes: dict[str, int], freq: str, itemsize: int = 4,
                target: int = cfg.TARGET_CHUNK_BYTES) -> dict[str, int]:
    """member=1, a long time chunk, and lat/lon halved until under ``target`` bytes."""
    chunks = {"member": 1, "time": min(cfg.PREFERRED_TIME_CHUNK[freq], sizes["time"]),
              "lat": sizes["lat"], "lon": sizes["lon"]}

    def nbytes():
        return math.prod(chunks.values()) * itemsize

    while nbytes() > target and (chunks["lat"] > 1 or chunks["lon"] > 1):
        k = "lon" if chunks["lon"] >= chunks["lat"] else "lat"
        chunks[k] = math.ceil(chunks[k] / 2)
    while nbytes() > target and chunks["time"] > 1:
        chunks["time"] = math.ceil(chunks["time"] / 2)
    return chunks


# ---------------------------------------------------------------------------
# Building one group
# ---------------------------------------------------------------------------


def resolve(job: GroupJob, report: Report, store=None) -> tuple[SourceReader, dict[str, dict]]:
    """Pick a recipe alternative per output variable and member.

    One alternative available to every member is preferred. Otherwise members
    may use different alternatives only for recipes in MIXABLE_ACROSS_MEMBERS
    (same physical quantity); for the rest the variable is skipped.
    """
    reader = SourceReader(job.spec)
    cont_reader = SourceReader(job.cont_spec) if job.cont_spec else None
    resolved: dict[str, dict] = {}
    for name, recipe in job.recipes.items():
        if recipe.unavailable:
            report.add(job, name, "missing", f"not available from {job.model}: {recipe.unavailable}")
            continue
        available: dict[str, list] = {}
        missing: dict[str, str] = {}
        for m in job.spec.members:
            alts = [a for a in recipe.alternatives if all(reader.has(m, s) for s in a.sources)]
            if alts:
                available[m] = alts
            else:
                try:
                    choose_alternative(reader, m, recipe)  # for its error message
                except MissingSource as exc:
                    missing[m] = str(exc)
        if not available:
            derived, why = _from_daily(job, name, store)
            if derived:
                resolved[name] = derived
                continue
            report.add(job, name, "missing", why or next(iter(missing.values()), f"{name}: no recipe"))
            continue
        common = next((a for a in recipe.alternatives if all(a in alts for alts in available.values())), None)
        if common is not None:
            per_member = {m: common for m in available}
        elif name in MIXABLE_ACROSS_MEMBERS:
            per_member = {m: alts[0] for m, alts in available.items()}
        else:
            chosen = sorted({alts[0].describe() for alts in available.values()})
            report.add(job, name, "skipped", f"members resolve to different, non-equivalent sources: {chosen}")
            continue
        cont = _resolve_continuation(job, name, per_member, cont_reader) if job.cont_spec else {}
        described = {a.describe() for a in per_member.values()}
        resolved[name] = {
            "per_member": per_member,
            "members": list(per_member),
            "missing_members": missing,
            "describe": described.pop() if len(described) == 1
            else "; ".join(f"{m}: {a.describe()}" for m, a in per_member.items()),
            "continuation": cont,
            "cont_reader": cont_reader,
        }
        if cont:
            resolved[name]["describe"] += (f"; continued with {sorted({a.describe() for a in cont.values()})[0]}"
                                           f" from {job.cont_label}")
    return reader, resolved


def _resolve_continuation(job: GroupJob, name: str, per_member: dict, cont_reader) -> dict:
    """Alternative per member for the continuation source (members it lacks, or
    variables it can't provide, simply end where the main source ends)."""
    recipe = job.cont_recipes[name]
    if recipe.unavailable:
        return {}
    out = {}
    for m in per_member:
        alt = next((a for a in recipe.alternatives if all(cont_reader.has(m, s) for s in a.sources)), None)
        if alt is not None:
            out[m] = alt
    return out


def _close_continuation(resolved: dict) -> None:
    for r in {id(r["cont_reader"]): r for r in resolved.values() if r.get("cont_reader")}.values():
        r["cont_reader"].close()


def _from_daily(job: GroupJob, name: str, store) -> tuple[dict | None, str | None]:
    """Monthly variables a model lacks but whose daily version is in the store
    (config ``monthly_from_daily``; E3SMv2's monthly output has no PRECL/PRECT,
    its daily output has PRECT). Returns (resolved entry, None), or (None, reason)."""
    if store is None or job.freq != "month" or name not in cfg.MODELS.get(job.model, {}).get("monthly_from_daily", []):
        return None, None
    day_group = job.group.rsplit("/", 1)[0] + "/day"
    grp = _group_or_none(store, day_group)
    if grp is None or name not in grp.attrs.get("complete_variables", []):
        return None, (f"derived from the daily {name} in {day_group}, which isn't written yet; "
                      "rerun once it is")
    members = [str(m) for m in xr.open_zarr(store, group=day_group, consolidated=False)["member"].values]
    return {"per_member": {}, "members": members, "missing_members": {}, "from_daily": day_group,
            "describe": f"monthly mean of daily {name} ({day_group})"}, None


def monthly_from_daily(store, day_group: str, name: str) -> list[xr.DataArray]:
    """Monthly means of a daily variable already in the store, one array per member.
    A month with any missing day (start/end of the record, a short member) is left
    empty rather than averaged over part of the month."""
    ds = xr.open_zarr(store, group=day_group, consolidated=False,
                      decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    da = ds[name]
    out = da.resample(time="MS").mean(skipna=False)
    n_days = da["time"].resample(time="MS").count().values
    starts = list(out.indexes["time"])
    ends = [d.replace(year=d.year + d.month // 12, month=d.month % 12 + 1) for d in starts]
    full = n_days == np.array([(e - s).days for s, e in zip(starts, ends)])
    out = out.where(xr.DataArray(full, dims="time", coords={"time": out["time"]}))
    out = out.assign_coords(time=[s + (e - s) / 2 for s, e in zip(starts, ends)])  # mid-month, like the sources
    attrs = {k: v for k, v in da.attrs.items() if k not in ("missing_data", "missing_members", "comment")}
    attrs["cell_methods"] = "time: mean"
    attrs["comment"] = (f"monthly mean of the daily {name} in {day_group} (the model's monthly output can't "
                        "provide it); months with any missing day are left empty")
    out.attrs = attrs
    return [out.isel(member=[i]) for i in range(out.sizes["member"])]


# Share of the machine's memory given to dask workers; the rest is for the main
# process (open files, task graph), Jupyter and the OS.
WORKER_MEMORY_FRACTION = 0.6
THREADS_PER_WORKER = 2


def machine_memory() -> int:
    """Memory available to this container in bytes (cgroup limit if set, else physical RAM)."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                value = f.read().strip()
            if value != "max" and int(value) < 2**60:
                return int(value)
        except (OSError, ValueError):
            continue
    import psutil

    return psutil.virtual_memory().total


def worker_settings(n_workers: int, worker_memory: str | None = None) -> dict:
    """Explicit per-worker memory limits that add up to WORKER_MEMORY_FRACTION of the machine.

    dask's default ("auto") gives each worker up to the whole machine's share of
    cores, so 4 workers on a 4-core 15 GB server get 7.5 GB each (30 GB total):
    dask never pauses or spills before the kernel kills the build.
    """
    from dask.utils import parse_bytes

    limit = parse_bytes(worker_memory) if worker_memory else int(machine_memory() * WORKER_MEMORY_FRACTION / n_workers)
    return {
        "n_workers": n_workers,
        "threads_per_worker": THREADS_PER_WORKER,
        "memory_limit": limit,
        "local_directory": tempfile.gettempdir(),  # spill to local disk, not the NFS home directory
    }


# What the build is doing, for the memory sampler.
_CURRENT = {"what": "starting"}


def start_memory_sampler(interval: float = 60.0) -> None:
    """Log memory use every ``interval`` seconds from a background thread, so a
    run killed for memory leaves a trail up to the moment it died."""
    import threading
    import time

    last = {"transitions": None}

    def loop():
        while True:
            time.sleep(interval)
            note = memory_note()
            if note:
                log.info("memory: %s%s%s", _CURRENT["what"], note, _dask_progress(last))

    threading.Thread(target=loop, name="memory-sampler", daemon=True).start()


def _scheduler_state(dask_scheduler=None):
    from collections import Counter

    states = Counter(ts.state for ts in dask_scheduler.tasks.values())
    paused = sum(1 for ws in dask_scheduler.workers.values() if str(ws.status).endswith("paused"))
    return {"transitions": dask_scheduler.transition_counter, "states": dict(states), "paused": paused,
            "workers": len(dask_scheduler.workers)}


def _dask_progress(last: dict) -> str:
    """Tasks done since the last sample and their states, so a stalled run shows
    as "0 task transitions" rather than an unchanged log line."""
    try:
        from distributed import default_client

        st = default_client().run_on_scheduler(_scheduler_state)
    except Exception:  # noqa: BLE001 - no cluster (local run) or scheduler busy
        return ""
    moved = None if last["transitions"] is None else st["transitions"] - last["transitions"]
    last["transitions"] = st["transitions"]
    s = st["states"]
    text = (f" | dask: {s.get('processing', 0)} running, {s.get('waiting', 0) + s.get('queued', 0)} waiting, "
            f"{s.get('memory', 0)} in memory")
    if moved is not None:
        text += f", {moved} task transitions in the last minute"
    if st["paused"]:
        text += f", {st['paused']}/{st['workers']} workers PAUSED at memory limit"
    return text


def memory_note() -> str:
    """Main-process RSS and container memory use (Linux), for spotting growth in the log."""
    parts = []
    try:
        with open("/proc/self/status") as f:
            rss_kb = next(int(line.split()[1]) for line in f if line.startswith("VmRSS:"))
        parts.append(f"main {rss_kb / 2**20:.1f} GB")
    except (OSError, StopIteration, ValueError):
        return ""
    try:
        with open("/sys/fs/cgroup/memory.current") as f:
            used = int(f.read()) / 2**30
        with open("/sys/fs/cgroup/memory.max") as f:
            limit = f.read().strip()
        parts.append(f"container {used:.1f}/{int(limit) / 2**30:.0f} GB" if limit != "max"
                     else f"container {used:.1f} GB")
    except (OSError, ValueError):
        pass
    return " [" + "; ".join(parts) + "]"


def _sanity_check(da: xr.DataArray, valid_range, first_index: dict[str, int] | None = None) -> str | None:
    """Range-check each member's first time step that has data (members may start
    late now that shorter members are padded with NaN)."""
    if valid_range is None:
        return None
    first_index = first_index or {}
    samples = []
    for i, m in enumerate(da["member"].values):
        if m in first_index:  # members with no data at all are skipped
            samples.append(da.isel(member=i, time=first_index[m]).values)
    if not samples and not first_index:
        samples = [da.isel(time=0).values]
    finite = np.concatenate([s[np.isfinite(s)].ravel() for s in samples]) if samples else np.array([])
    if finite.size == 0:
        return "first time step with data is entirely missing"
    lo, hi = float(finite.min()), float(finite.max())
    if lo < valid_range[0] or hi > valid_range[1]:
        return f"first time step range [{lo:.4g}, {hi:.4g}] outside plausible {list(valid_range)}"
    return None


def _fmt_time(t, freq: str) -> str:
    return str(t)[:7] if freq == "month" else str(t)[:10]


def missing_data_note(coverage: dict[str, object], members: list[str], time_index, freq: str) -> str | None:
    """Describe, per member, which periods of the group's time axis have no source
    data and were filled with NaN. ``coverage`` maps member -> its time index."""
    parts = []
    for m in members:
        present = coverage.get(m)
        if present is None:
            parts.append(f"member {m}: no data")
            continue
        missing = ~np.asarray(time_index.isin(present))
        if not missing.any():
            continue
        runs, start = [], None
        for i, flag in enumerate(list(missing) + [False]):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                runs.append((start, i - 1))
                start = None
        unit = "months" if freq == "month" else "days"
        spans = ", ".join(f"{_fmt_time(time_index[a], freq)} to {_fmt_time(time_index[b], freq)} ({b - a + 1} {unit})"
                          for a, b in runs)
        parts.append(f"member {m}: {spans}")
    if not parts:
        return None
    return ("Filled with missing values (NaN) where no source data exists, because members/variables in this "
            "group cover different periods: " + "; ".join(parts))


def _on_stored_months(idx, time_index):
    """``idx`` with each stamp replaced by the stored stamp of the same calendar month."""
    stored = {(t.year, t.month): t for t in time_index}
    return xr.CFTimeIndex([stored.get((t.year, t.month), t) for t in idx])


# Closest two stamps may be in a frequency's axis (monthly: February is 28 days).
_MIN_STEP_DAYS = {"month": 20.0, "day": 0.5}


def _misaligned(time_index, freq: str | None = None) -> str | None:
    """Time stamps from different members/variables that don't line up (e.g. one
    stamped mid-month, another at month end) would interleave in a union."""
    if len(time_index) < 3:
        return None
    vals = time_index.values
    def seconds(d):
        return d.total_seconds() if hasattr(d, "total_seconds") else d / np.timedelta64(1, "s")

    gaps = np.array([seconds(b - a) for a, b in zip(vals[:-1], vals[1:])]) / 86400
    median = float(np.median(gaps))
    # An even interleave halves every gap (and the median), so compare with the
    # frequency's shortest real step where it is known.
    if gaps.min() < _MIN_STEP_DAYS.get(freq, 0.5 * median):
        i = int(gaps.argmin())
        return (f"time stamps from different members/variables don't line up (e.g. {vals[i]} and {vals[i + 1]}, "
                f"{gaps[i]:.2f} days apart; typical step {median:.1f} days)")
    return None


def _read_unit_bytes(da: xr.DataArray) -> int:
    """Largest amount one task must read for this array: the bigger of its dask
    block and the source's native chunk (a zarr chunk is read whole)."""
    itemsize = da.dtype.itemsize
    block = max((math.prod(c) for c in itertools.product(*da.chunks)), default=0) if da.chunks else 0
    native = da.encoding.get("chunks") or da.encoding.get("chunksizes") or da.encoding.get("preferred_chunks")
    if isinstance(native, dict):
        native = [native.get(d, s) for d, s in da.sizes.items()]
    native_n = math.prod(native) if native else 0
    return max(block, native_n) * itemsize


def check_group(job: GroupJob, report: Report, worker_bytes_per_thread: int) -> dict:
    """Open source metadata for a group (no data) and estimate memory, time
    coverage and calendars. Returns a summary row; problems go to the report."""
    from .sources import _is_remote, needs_download, storage_options_for

    reader, resolved = resolve(job, report)
    row = {"group": job.group, "variables": len(resolved), "members": job.spec.members}
    try:
        if not resolved:
            return row
        first = next(iter(resolved))
        cdf5_note = ""
        peak, opened, calendars, indexes = 0, 0, {}, {}
        failures: list[str] = []
        grids: dict[str, xr.DataArray] = {}

        def open_source(member, src):
            paths = reader.paths(member, src)
            if _is_remote(paths[0]) and not paths[0].endswith(".zarr"):
                fmt, download = needs_download(paths, storage_options_for(paths[0], job.spec.storage_options))
                if download and (src != resolved[first]["per_member"][member].sources[0]
                                 or job.freq != "month"):
                    return None, (f"not checked: {fmt} files must be downloaded, so --check reads them only "
                                  "for the first monthly variable")
            return reader.open(member, src), ""

        for name, r in resolved.items():
            members = r["members"] if name == first else r["members"][:1]
            for m in members:
                alt = r["per_member"][m]
                task = 0
                for src in alt.sources:
                    try:
                        da, note = open_source(m, src)
                    except Exception as exc:  # noqa: BLE001 - report every kind of open failure
                        report.add(job, name, "check-warn", f"member {m} source {src}: {exc!r} "
                                   "(the build leaves this member empty if the others can be read)")
                        failures.append(f"{src}[{m}]: {exc!r}"[:200])
                        continue
                    if da is None:
                        cdf5_note = note
                        continue
                    opened += 1
                    task += _read_unit_bytes(da)
                    calendars.setdefault(getattr(da["time"].values[0], "calendar", "?"), []).append(name)
                    if name == first or m == r["members"][0]:
                        indexes[(name, m)] = da.indexes["time"]
                    if "lat" in da.dims and "lon" in da.dims:
                        grids.setdefault(name, da)
                # read + float32 copy + unit conversion/derivation + rechunk ~ 3x the inputs
                peak = max(peak, 3 * task)

        lengths = {k: len(v) for k, v in indexes.items()}
        common = None
        for idx in indexes.values():
            common = idx if common is None else common.union(idx)  # the build pads to the union
        n_common = len(common) if common is not None else 0
        row.update({
            "files_opened": opened,
            "time_steps_common": n_common,
            "time_steps_min": min(lengths.values(), default=0),
            "time_steps_max": max(lengths.values(), default=0),
            "first_time": str(common[0]) if n_common else "",
            "last_time": str(common[-1]) if n_common else "",
            "calendars": sorted(calendars),
            "est_task_mb": round(peak / 1e6),
            "budget_per_thread_mb": round(worker_bytes_per_thread / 1e6),
            "note": cdf5_note,
        })
        problems = []
        if failures:
            problems.append(f"{len(failures)} source(s) failed to open, {opened} opened; first: {failures[0]}")
        if len(calendars) > 1:
            problems.append(f"calendars differ between variables: { {k: v[:3] for k, v in calendars.items()} }")
        misaligned = _misaligned(common, job.freq) if common is not None else None
        if misaligned:
            problems.append(misaligned)
        if lengths and min(lengths.values()) < n_common:
            short = sorted(f"{v}[{m}]" for (v, m), n in lengths.items() if n < n_common)[:5]
            row["note"] = "; ".join(x for x in [row.get("note", ""), f"NaN-padded to {n_common} steps: {short}"] if x)
        ref = _reference_grid(list(grids.values()))
        if ref is not None:
            relation = {n: grid_relation(g["lat"].values, g["lon"].values, *ref) for n, g in grids.items()}
            stag = sorted(n for n, (k, _) in relation.items() if k == "staggered")
            if stag:
                row["note"] = "; ".join(x for x in [row.get("note", ""), f"interpolated from staggered grid: {stag}"] if x)
            problems += [f"{n} not written: {why}" for n, (k, why) in relation.items() if k == "different"]
        if peak > 0.6 * worker_bytes_per_thread:
            problems.append(f"estimated {peak / 1e9:.1f} GB per task vs {worker_bytes_per_thread / 1e9:.1f} GB "
                            "per worker thread: use fewer workers or --worker-memory")
        row["problems"] = problems
        report.add(job, "*", ("check-fail" if failures and not opened else "check-warn") if problems
                   else "check-ok",
                   "; ".join(problems) or f"{n_common} time steps, {row['est_task_mb']} MB/task, "
                                         f"{', '.join(sorted(calendars))}")
        return row
    finally:
        reader.close()
        _close_continuation(resolved)


def build_group(job: GroupJob, store, report: Report, overwrite=False, dry_run=False, check=True) -> None:
    log.info("=== %s%s", job.group, memory_note())
    _CURRENT["what"] = f"opening {job.group}"
    reader, resolved = resolve(job, report, store)
    try:
        if not resolved:
            return
        if dry_run:
            for name, r in resolved.items():
                if r.get("from_daily"):
                    report.add(job, name, "ok", f"{r['describe']} | members {r['members']}")
                    continue
                m0 = r["members"][0]
                n_files = len(reader.paths(m0, r["per_member"][m0].sources[0]))
                report.add(job, name, "ok",
                           f"{r['describe']} | members {r['members']} | {n_files} files",
                           missing_members=sorted(r["missing_members"]))
            return
        _write_group(job, store, report, reader, resolved, overwrite, check)
    finally:
        reader.close()  # removes any downloaded (CDF-5) files once the group is written
        _close_continuation(resolved)


def _spacing(x) -> float:
    return float(np.median(np.abs(np.diff(x)))) if len(x) > 1 else 0.0


def grid_relation(src_lat, src_lon, lat, lon) -> tuple[str, str]:
    """How a variable's lat/lon compare with the group's: "same", "staggered"
    (same grid spacing, points offset by part of a cell, e.g. UKESM's Arakawa
    C-grid winds with 145 latitudes or half-shifted longitudes) or "different"."""
    def same(a, b):
        return len(a) == len(b) and np.allclose(np.sort(a), np.sort(b), atol=1e-4)

    if same(src_lat, lat) and same(src_lon, lon):
        return "same", ""
    for s, t, n in ((src_lat, lat, "lat"), (src_lon, lon, "lon")):
        if same(s, t):
            continue
        ds, dt = _spacing(s), _spacing(t)
        if abs(len(s) - len(t)) > 1 or not np.isclose(ds, dt, rtol=0.01):
            return "different", (f"{n} has {len(s)} points at {ds:.4g} spacing, the group's grid "
                                 f"{len(t)} at {dt:.4g}")
        lo, hi = (np.min(s), np.max(s)) if n == "lat" else (np.min(s) - ds, np.max(s) + ds)  # lon wraps
        if np.min(t) < lo - 1e-6 or np.max(t) > hi + 1e-6:
            return "different", f"{n} {np.min(s):.4g}..{np.max(s):.4g} doesn't cover the group's {np.min(t):.4g}..{np.max(t):.4g}"
    return "staggered", ""


def to_group_grid(da: xr.DataArray, lat: np.ndarray, lon: np.ndarray) -> xr.DataArray:
    """Put ``da`` on the group's lat/lon. Matching points get the group's exact
    coordinate values (and order); staggered ones are linearly interpolated
    (longitude periodically); anything else raises ValueError so it is never
    written under the wrong coordinates."""
    if "lat" not in da.dims or "lon" not in da.dims:
        return da
    src_lat, src_lon = da["lat"].values, da["lon"].values
    kind, why = grid_relation(src_lat, src_lon, lat, lon)
    if kind == "different":
        raise ValueError(f"grid differs from the group's: {why}")
    attrs, out = dict(da.attrs), da
    for dim, ref in (("lat", lat), ("lon", lon)):
        src = out[dim].values
        if np.array_equal(src, ref):
            continue
        if len(src) == len(ref) and np.allclose(np.sort(src), np.sort(ref), atol=1e-4):
            pos = np.empty(len(ref), dtype=int)
            pos[np.argsort(ref)] = np.argsort(src)  # source position for each group position
            out = out.isel({dim: pos}).assign_coords({dim: ref})
            continue
        out = out.sortby(dim)
        if dim == "lon":
            sl = out["lon"].values
            out = xr.concat([out.isel(lon=[-1]).assign_coords(lon=sl[-1:] - 360.0), out,
                             out.isel(lon=[0]).assign_coords(lon=sl[:1] + 360.0)], dim="lon")
        out = out.interp({dim: ref})
    out.attrs = attrs
    if kind == "staggered":
        out.attrs["grid_note"] = (f"linearly interpolated from the model's staggered grid points ({len(src_lat)} "
                                  f"lat x {len(src_lon)} lon, offset from the cell centres) to the group's "
                                  f"{len(lat)} x {len(lon)} grid")
    return out.astype("float32")


def _written_grid_problem(job: GroupJob, reader: SourceReader, resolved: dict, done: set, ref) -> str | None:
    """Return a message if a group's stored lat/lon differ from the grid its
    already-written variables were read on (i.e. the coordinates were relabelled)."""
    for name in (n for n in resolved if n in done and not resolved[n].get("from_daily")):
        r = resolved[name]
        m = r["members"][0]
        try:
            src = reader.open(m, r["per_member"][m].sources[0])
        except Exception:  # noqa: BLE001 - try the next written variable
            continue
        if "lat" not in src.dims or "lon" not in src.dims:
            return None  # unstructured source (E3SM ncol): grid comes from the regridder
        kind, why = grid_relation(src["lat"].values, src["lon"].values, *ref)
        if kind == "same":
            return None
        return (f"the group's stored lat/lon don't match the grid {name} was read on "
                f"({why or 'offset by part of a cell'}); an older version relabelled them. "
                "Rebuild this group with --overwrite")
    return None


def _reference_grid(candidates: list[xr.DataArray]):
    """The lat/lon most variables use (so one staggered variable can't set the grid)."""
    from collections import Counter

    keys = {}
    for da in candidates:
        if "lat" in da.dims and "lon" in da.dims:
            k = (tuple(np.round(da["lat"].values, 4)), tuple(np.round(da["lon"].values, 4)))
            keys.setdefault(k, (da["lat"].values, da["lon"].values))
    if not keys:
        return None
    counts = Counter((tuple(np.round(d["lat"].values, 4)), tuple(np.round(d["lon"].values, 4)))
                     for d in candidates if "lat" in d.dims and "lon" in d.dims)
    return keys[counts.most_common(1)[0][0]]


def _append_continuation(job: GroupJob, name: str, r: dict, m: str, main: xr.DataArray, regridder,
                         report: Report, check: bool) -> xr.DataArray:
    """Append the continuation source's later time steps to one member. Anything
    doubtful (unreadable, overlapping, another grid, implausible values) leaves the
    member ending where the main source ends, with a warning."""
    label = f"member {m}: continuation from {job.cont_label} not used"
    try:
        ext = build_variable(r["cont_reader"], m, job.cont_recipes[name], r["continuation"][m], regridder
                             ).expand_dims(member=[m])
    except (MissingSource, ValueError) as exc:
        report.add(job, name, "warning", f"{label}: {exc}")
        return main
    later = np.flatnonzero(~ext.indexes["time"].isin(main.indexes["time"]))
    if not len(later):
        return main
    ext = take_time(ext, later)
    if ext.indexes["time"][0] <= main.indexes["time"][-1]:
        report.add(job, name, "warning", f"{label}: its time steps interleave with the main source's")
        return main
    if "lat" in main.dims and "lon" in main.dims:
        kind, why = grid_relation(ext["lat"].values, ext["lon"].values, main["lat"].values, main["lon"].values)
        if kind != "same":
            report.add(job, name, "warning", f"{label}: grid differs ({why or 'staggered'})")
            return main
        ext = to_group_grid(ext, main["lat"].values, main["lon"].values)
    if check:
        problem = _sanity_check(ext, OUTPUT_VARIABLES[name].valid_range)
        if problem:
            report.add(job, name, "warning", f"{label}: {problem}")
            return main
    out = xr.concat([main, ext], dim="time", coords="minimal", compat="override", join="override",
                    combine_attrs="override")
    out.attrs = dict(main.attrs)
    note = (f"{_fmt_time(ext.indexes['time'][0], job.freq)} onwards from {job.cont_label} "
            f"({ext.attrs.get('source_variables', '')}" + (f": {ext.attrs['comment']}" if ext.attrs.get("comment") else "")
            + ")")
    out.attrs["comment"] = "; ".join(x for x in (main.attrs.get("comment"), note) if x)
    return out


def _write_group(job: GroupJob, store, report: Report, reader: SourceReader, resolved: dict,
                 overwrite: bool, check: bool) -> None:
    regridder = get_regridder(job.regrid["map_file"], job.regrid.get("src_dim", "ncol")) if job.regrid else None

    existing = _group_or_none(store, job.group)
    done = set(existing.attrs.get("complete_variables", [])) if existing is not None and not overwrite else set()
    todo = [n for n in resolved if n not in done]
    for n in resolved:
        if n in done:
            report.add(job, n, "exists", "already complete (use --overwrite to rebuild)")
    if not todo:
        return

    # Lazily build every variable, then align on a common grid and time axis so
    # all arrays in the group share coordinates.
    members = list(job.spec.members)
    arrays: dict[str, xr.DataArray] = {}
    coverage: dict[str, dict] = {}  # variable -> member -> time index with data
    built_vars: dict[str, tuple[list, list]] = {}
    for name in todo:
        r = resolved[name]
        try:
            # A member whose files can't be read is left out (NaN, listed in
            # missing_members) rather than losing the variable for every member.
            per_member, built = [], []
            if r.get("from_daily"):
                per_member, built = monthly_from_daily(store, r["from_daily"], name), list(r["members"])
                # Padding blanks whole fields, so one grid cell shows which months have data.
                r["coverage"] = {}
                for m, p in zip(built, per_member):
                    cell = p.isel({d: p.sizes[d] // 2 for d in ("lat", "lon") if d in p.dims})
                    valid = np.asarray(cell.notnull().compute()).ravel()
                    if valid.any():
                        r["coverage"][m] = p.indexes["time"][valid]
            for m in ([] if r.get("from_daily") else r["members"]):
                try:
                    da = build_variable(reader, m, job.recipes[name], r["per_member"][m], regridder
                                        ).expand_dims(member=[m])
                    if m in r.get("continuation", {}):
                        da = _append_continuation(job, name, r, m, da, regridder, report, check)
                    per_member.append(da)
                    built.append(m)
                except (MissingSource, ValueError) as exc:
                    if len(r["members"]) == 1:
                        raise
                    r["missing_members"][m] = str(exc)
                    report.add(job, name, "warning", f"member {m} left empty: {exc}")
            if not per_member:
                raise MissingSource(f"no member could be read: {next(iter(r['missing_members'].values()))}")
            built_vars[name] = (per_member, built)
        except (MissingSource, ValueError) as exc:
            report.add(job, name, "failed", str(exc))
    if not built_vars:
        return

    # Group grid: the one already written, else the one most variables use.
    # Writing in append mode would silently replace the group's lat/lon with a
    # variable's own, so every variable is put on this grid first.
    if existing is not None and not overwrite and done and "lat" in existing and "lon" in existing:
        ref = (np.asarray(existing["lat"][:]), np.asarray(existing["lon"][:]))
        # Before 2026-11-20 a staggered variable (UKESM uas) could relabel a group's
        # lat/lon in place. Compare with the source grid of a variable already written.
        problem = _written_grid_problem(job, reader, resolved, done, ref)
        if problem:
            report.add(job, "*", "failed", problem)
            return
    else:
        ref = _reference_grid([pm[0] for pm, _ in built_vars.values()])

    for name, (per_member, built) in built_vars.items():
        r = resolved[name]
        try:
            if ref is not None:
                per_member = [to_group_grid(p, *ref) for p in per_member]
            coverage[name] = r["coverage"] if "coverage" in r else {m: p.indexes["time"] for m, p in zip(built, per_member)}
            # Keep every time step; shorter members are NaN-padded (by block, not reindex).
            var_index = per_member[0].indexes["time"]
            for p in per_member[1:]:
                var_index = var_index.union(p.indexes["time"])
            tc = cfg.PREFERRED_TIME_CHUNK.get(job.freq)
            per_member = [conform_time(p, var_index, tc) for p in per_member]
            da = xr.concat(per_member, dim="member", join="override", combine_attrs="override")
            # Attributes come from the first member; describe every member's source.
            da.attrs["source_variables"] = r["describe"]
            comments = list(dict.fromkeys(c for p in per_member if (c := p.attrs.get("comment"))))
            if comments:
                da.attrs["comment"] = "; ".join(comments)
            if "grid_note" in per_member[0].attrs:
                da.attrs["grid_note"] = per_member[0].attrs["grid_note"]
            da = da.reindex(member=members)
            # Variable-length UTF-8 ("string") is a registered zarr v3 dtype;
            # numpy "<U" would be written as the unspecified FixedLengthUTF32.
            arrays[name] = da.assign_coords(member=("member", np.array(members, dtype=object)))
        except (MissingSource, ValueError) as exc:
            report.add(job, name, "failed", str(exc))
    if not arrays:
        return

    # Group time axis: the union of every variable and member (shorter ones are
    # NaN-padded). When resuming, the axis already written is kept.
    resuming = existing is not None and not overwrite and "time" in existing and done
    if resuming:
        # Decode as cftime like the sources; a standard/proleptic_gregorian axis would
        # otherwise come back as numpy datetimes and never match the source stamps.
        time_index = xr.open_zarr(store, group=job.group, consolidated=False,
                                  decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)).indexes["time"]
        if job.freq == "month":
            # Sources are now stamped mid-month; a group written earlier may carry its
            # files' own stamps. Match by calendar month so nothing misses the axis.
            arrays = {n: da.assign_coords(time=_on_stored_months(da.indexes["time"], time_index))
                      for n, da in arrays.items()}
            coverage = {n: {m: _on_stored_months(idx, time_index) for m, idx in c.items()}
                        for n, c in coverage.items()}
    else:
        time_index = None
        for da in arrays.values():
            idx = da.indexes["time"]
            time_index = idx if time_index is None else time_index.union(idx)
    problem = _misaligned(time_index, job.freq)
    if problem:
        report.add(job, "*", "failed", problem)
        return
    lengths = {n: da.sizes["time"] for n, da in arrays.items()}
    if any(n != len(time_index) for n in lengths.values()):
        log.info("%s: time axis has %d steps; shorter variables/members are NaN-padded (lengths %s)",
                 job.group, len(time_index), lengths)

    first_write = existing is None or overwrite or not done
    complete = set(done)
    for name, da in arrays.items():
        if resuming:
            outside = int((~da.indexes["time"].isin(time_index)).sum())
            if outside:
                report.add(job, name, "warning", f"{outside} time steps fall outside the time axis already "
                                                 "written for this group and were dropped; use --overwrite to rebuild")
        da = conform_time(da, time_index, cfg.PREFERRED_TIME_CHUNK.get(job.freq))  # NaN where no data
        note = missing_data_note(coverage[name], members, time_index, job.freq)
        if note:
            da.attrs["missing_data"] = note
        first_index = {m: int(np.argmax(time_index.isin(idx))) for m, idx in coverage[name].items()
                       if time_index.isin(idx).any()}
        out = OUTPUT_VARIABLES[name]
        if check:
            problem = _sanity_check(da, out.valid_range, first_index)
            if problem:
                report.add(job, name, "rejected", problem)
                continue
        if resolved[name]["missing_members"]:
            da.attrs["missing_members"] = ", ".join(sorted(resolved[name]["missing_members"]))
        chunks = chunk_sizes(dict(da.sizes), job.freq)
        da = da.chunk(chunks)
        n_tasks = len(da.data.__dask_graph__()) if da.chunks is not None else 0
        _CURRENT["what"] = f"writing {job.group} {name} ({n_tasks} tasks)"
        log.info("%s %s: writing %s, %d dask tasks", job.group, name, dict(da.sizes), n_tasks)
        # Drop encodings carried from the sources (a zarr v2 source's Blosc compressor
        # on lat/lon/time can't be written to zarr v3); only the encoding below applies.
        ds = da.to_dataset(name=name).drop_encoding()
        # to_zarr replaces the group's attributes, so carry them on every write.
        ds.attrs = {"complete_variables": sorted(complete),
                    "grid": "regridded to regular lat/lon (from ne30pg2)" if "regrid_method" in da.attrs else "native"}
        calendar = getattr(ds["time"].values[0], "calendar", "standard")
        encoding = {
            name: {"chunks": tuple(chunks[d] for d in da.dims), "dtype": "float32", "_FillValue": np.float32(np.nan)},
        }
        if first_write:  # coordinate encodings can only be set when the group is created
            encoding["time"] = {"units": TIME_UNITS, "calendar": calendar, "dtype": "float64"}
        else:
            # A partially written array from an interrupted run: remove it so it
            # is recreated with the encoding above.
            grp = zarr.open_group(store, path=job.group, mode="a")
            if name in grp:
                del grp[name]
            # Last line of defence: append mode would overwrite coordinates in place.
            clash = next((c for c in ("lat", "lon", "time") if c in grp and c in ds.coords and (
                grp[c].shape != ds[c].shape or (c != "time" and not np.allclose(
                    np.asarray(grp[c][:]), ds[c].values, atol=1e-4)))), None)
            if clash:
                report.add(job, name, "failed", f"{clash} differs from the coordinate already in the group; "
                                                "not written (rebuild the group with --overwrite)")
                continue
        try:
            ds.to_zarr(store, group=job.group, mode="w" if first_write else "a", consolidated=False,
                       encoding=encoding, zarr_format=3)
        except ValueError as exc:
            report.add(job, name, "failed", str(exc))
            continue
        first_write = False
        complete.add(name)
        zarr.open_group(store, path=job.group, mode="a").attrs["complete_variables"] = sorted(complete)
        report.add(job, name, "written", resolved[name]["describe"] + memory_note(),
                   shape=dict(da.sizes), chunks=chunks)


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def write_hierarchy_attrs(store, jobs: list[GroupJob]) -> None:
    root = zarr.open_group(store, mode="a")
    variables = {
        name: {"long_name": v.long_name, "units": v.units, "standard_name": v.standard_name,
               "frequencies": list(v.frequencies)}
        for name, v in OUTPUT_VARIABLES.items()
    }
    root.attrs.update({**cfg.STORE_ATTRS, "variables": variables})
    for job in jobs:
        if _group_or_none(store, job.group) is None:
            continue
        mcfg = cfg.MODELS[job.model]
        model_grp = zarr.open_group(store, path=job.model, mode="a")
        model_grp.attrs.update({
            "model": job.model,
            "grid": ("regular 1x1 degree lat/lon (ne30pg2 output regridded; see each group's 'grid')"
                     if job.regrid else "native"),
            **({"regrid_map_file": job.regrid["map_file"]} if job.regrid else {}),
        })
        scen_grp = zarr.open_group(store, path=f"{job.model}/{job.scenario}", mode="a")
        scen_grp.attrs.update({
            "model": job.model,
            "scenario": job.scenario,
            "members": job.spec.members,
            **({"note": mcfg["scenarios"][job.scenario]["note"]} if "note" in mcfg["scenarios"][job.scenario] else {}),
        })
        freq_grp = zarr.open_group(store, path=job.group, mode="a")
        freq_grp.attrs.update({"model": job.model, "scenario": job.scenario, "frequency": job.freq,
                               "realm": "atmos"})


def print_status(jobs: list[GroupJob], url: str) -> int:
    """Print what the output store already holds for each planned group."""
    store = open_store(url, cfg.output_storage_options(url))
    for job in jobs:
        grp = _group_or_none(store, job.group)
        if grp is None:
            print(f"{job.group:<48} not started")
            continue
        done = list(grp.attrs.get("complete_variables", []))
        arrays = sorted(k for k in grp.array_keys() if k not in ("time", "lat", "lon", "member"))
        partial = sorted(set(arrays) - set(done))
        steps = grp["time"].shape[0] if "time" in grp else 0
        print(f"{job.group:<48} {len(done):>2} complete, {steps} steps"
              + (f"; partial: {partial}" if partial else "") + (f"; done: {', '.join(done)}" if done else ""))
    return 0


def run_check(jobs: list[GroupJob], report: Report, args) -> int:
    n_workers = args.workers or 3
    settings = worker_settings(n_workers, args.worker_memory)
    per_thread = settings["memory_limit"] // settings["threads_per_worker"]
    machine = machine_memory()
    rows = []
    for job in jobs:
        log.info("checking %s", job.group)
        try:
            rows.append(check_group(job, report, per_thread))
        except Exception as exc:  # noqa: BLE001
            log.exception("%s check failed", job.group)
            report.add(job, "*", "check-fail", repr(exc))
            rows.append({"group": job.group, "problems": [repr(exc)]})

    lines = ["| group | members | time steps (axis; min-max) | period | calendar | est. MB/task | problems / notes |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        if "time_steps_common" not in r:
            lines.append(f"| {r['group']} | | | | | | {'; '.join(r.get('problems', [])) or 'no variables'} |")
            continue
        lines.append(
            f"| {r['group']} | {len(r['members'])} | {r['time_steps_common']}; {r['time_steps_min']}-"
            f"{r['time_steps_max']} | {r['first_time'][:7]} to {r['last_time'][:7]} | {', '.join(r['calendars'])} | "
            f"{r['est_task_mb']} | {'; '.join(r['problems']) or r['note'] or 'ok'} |")
    total_workers = settings["memory_limit"] * n_workers
    print("\n".join(lines))
    print(f"\nMemory: machine {machine / 1e9:.1f} GB; {n_workers} workers x {settings['memory_limit'] / 1e9:.1f} GB "
          f"= {total_workers / 1e9:.1f} GB for dask ({THREADS_PER_WORKER} threads each, "
          f"{per_thread / 1e9:.1f} GB per task), {(machine - total_workers) / 1e9:.1f} GB left for the main "
          "process, Jupyter and the OS.")
    print(f"Largest estimated task: {max((r.get('est_task_mb', 0) for r in rows), default=0)} MB.")
    print(f"Summary: {report.summary()}")
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report.rows, f, indent=2, default=str)
    return 2 if any(r["status"] in ("check-fail",) for r in report.rows) else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="geomip_store", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", default=cfg.OUTPUT_STORE, help="output zarr URL or local path (default: %(default)s)")
    p.add_argument("--model", action="append", help="limit to model(s); repeatable")
    p.add_argument("--scenario", action="append", help="limit to scenario(s); repeatable")
    p.add_argument("--freq", action="append", choices=FREQUENCIES, help="limit to frequency; repeatable")
    p.add_argument("--sources", metavar="JSON",
                   help="suggested_sources.json from `python -m geomip_store.locate`; overrides config.py paths "
                        "and members for every model/scenario it lists")
    p.add_argument("--dry-run", action="store_true", help="resolve sources and report, write nothing")
    p.add_argument("--overwrite", action="store_true", help="rebuild groups even if variables are complete")
    p.add_argument("--no-check", action="store_true", help="skip the plausible-range sanity check")
    p.add_argument("--workers", type=int, default=0, help="start a dask LocalCluster with N workers")
    p.add_argument("--worker-memory", metavar="SIZE",
                   help=f"memory limit per dask worker, e.g. 3GB (default: {int(WORKER_MEMORY_FRACTION * 100)}%% of the "
                        "machine split across workers)")
    p.add_argument("--check", action="store_true",
                   help="preflight: open every group's source metadata (no data) and report time coverage, "
                        "calendars and estimated memory per task against --workers; writes nothing")
    p.add_argument("--status", action="store_true",
                   help="list each group's completed variables in the output store; reads no sources")
    p.add_argument("--report", help="write a JSON report of every variable's status here")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s")
    report = Report()
    problem = check_download_dir()
    if problem:
        log.error(problem)
        return 1
    if args.sources:
        applied = apply_suggested_sources(args.sources)
        log.info("using %d model/scenario sources from %s", len(applied), args.sources)
    jobs = plan(args.model, args.scenario, tuple(args.freq or FREQUENCIES), report)
    if not jobs:
        log.error("nothing to do: no configured sources match the filters")
        return 1

    if args.check:
        return run_check(jobs, report, args)
    if args.status:
        return print_status(jobs, args.store)

    client = None
    if args.workers and not args.dry_run and not args.check:
        import dask
        from dask.distributed import Client, LocalCluster

        # A worker over 80% of its limit is paused until memory frees up, but memory
        # held outside dask (file caches) never does, so the run hung for hours.
        # Without pausing, the nanny restarts a worker at 95% instead, and a task
        # that keeps doing that fails with KilledWorker and is reported.
        dask.config.set({"distributed.worker.memory.pause": False})

        # dask's own INFO lines (nanny/worker start-up, purged scratch dirs) drown the progress log.
        logging.getLogger("distributed").setLevel(logging.WARNING)
        settings = worker_settings(args.workers, args.worker_memory)
        cluster = LocalCluster(**settings)
        client = Client(cluster)
        log.info("dask: %d workers x %d threads, %.1f GB memory limit each (machine %.1f GB); dashboard %s",
                 args.workers, settings["threads_per_worker"], settings["memory_limit"] / 1e9,
                 machine_memory() / 1e9, client.dashboard_link)

    store = None
    if not args.dry_run:
        start_memory_sampler()
        store = open_store(args.store, cfg.output_storage_options(args.store))
        log.info("writing to %s", args.store)

    for job in jobs:
        try:
            build_group(job, store, report, overwrite=args.overwrite, dry_run=args.dry_run, check=not args.no_check)
        except Exception as exc:  # keep going; one broken source shouldn't stop the run
            log.exception("%s failed", job.group)
            report.add(job, "*", "failed", repr(exc))
        if args.report:  # after every group, so a killed run still leaves its report
            with open(args.report, "w") as f:
                json.dump(report.rows, f, indent=2, default=str)

    if store is not None:
        write_hierarchy_attrs(store, jobs)
        with warnings.catch_warnings():  # "consolidated metadata is not part of the v3 spec" - known
            warnings.simplefilter("ignore", UserWarning)
            zarr.consolidate_metadata(store, zarr_format=3)
        log.info("consolidated metadata at %s", args.store)

    log.info("summary: %s", report.summary())
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report.rows, f, indent=2, default=str)
    if client is not None:
        # Close the client before the cluster, explicitly, so workers aren't torn down
        # mid-message at interpreter exit; the remaining close races are harmless noise.
        logging.getLogger("distributed").setLevel(logging.CRITICAL)
        client.close()
        cluster.close()
    return 0 if not any(r["status"] == "failed" for r in report.rows) else 2


if __name__ == "__main__":
    sys.exit(main())
