"""Locating, opening and harmonising source NetCDF files."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import os
import re
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field

import fsspec
import numpy as np
import xarray as xr

from . import config as cfg
from .variables import Alternative, OutputVariable, Recipe

log = logging.getLogger(__name__)

# CESM files store some small auxiliary variables (time_bnds, date...) in chunks
# that don't divide our time slices; the data variables use (1, lat, lon).
warnings.filterwarnings("ignore", message="The specified chunks separate the stored chunks")

TIME_BOUNDS = ("time_bnds", "time_bounds", "time_bnd", "time_bound")
_LAT_NAMES = ("lat", "latitude", "nav_lat")
_LON_NAMES = ("lon", "longitude", "nav_lon")


class MissingSource(Exception):
    """No alternative of a recipe could be satisfied."""


def storage_options_for(url: str, default: dict) -> dict:
    """Anonymous access for public buckets, otherwise the configured credentials."""
    m = re.match(r"s3://([^/]+)", url)
    if m and m.group(1) in cfg.PUBLIC_BUCKETS:
        return {"anon": True}
    return default


# Version folders: ESGF-style v20250601, or bare dates such as E3SMv3's 13112025 (DDMMYYYY).
VERSION_DIR = re.compile(r"^v?\d{8}$")


def version_key(component: str) -> tuple[int, int, int]:
    """Sortable (year, month, day) for a version folder name; (0, 0, 0) if it isn't one."""
    if not component or not VERSION_DIR.match(component):
        return (0, 0, 0)
    d = component.lstrip("v")
    y, m, dd = int(d[:4]), int(d[4:6]), int(d[6:])
    if 1900 <= y <= 2200 and 1 <= m <= 12 and 1 <= dd <= 31:
        return (y, m, dd)  # YYYYMMDD
    dd, m, y = int(d[:2]), int(d[2:4]), int(d[4:])
    if 1900 <= y <= 2200 and 1 <= m <= 12 and 1 <= dd <= 31:
        return (y, m, dd)  # DDMMYYYY
    return (0, 0, 0)


def _path_version(path: str) -> tuple[int, int, int]:
    return max((version_key(c) for c in path.split("/")), default=(0, 0, 0))


# ---------------------------------------------------------------------------
# File resolution
# ---------------------------------------------------------------------------


@dataclass
class SourceSpec:
    """One model/scenario/frequency source definition (from config)."""

    model: str
    scenario: str
    freq: str
    path: str | list[str]  # one glob template, or several when variables are split across folders
    members: list[str]
    fields: dict = field(default_factory=dict)  # extra template keys (tape, freq_dir, table...)
    storage_options: dict = field(default_factory=dict)
    end_stamped: bool = False  # CESM/E3SM: means stamped at the end of their interval

    @property
    def templates(self) -> list[str]:
        return [self.path] if isinstance(self.path, str) else list(self.path)

    @property
    def history_mode(self) -> bool:
        return all("{var}" not in t for t in self.templates)

    def patterns(self, member: str, var: str | None) -> list[str]:
        keys = dict(self.fields, member=member, var=var or "")
        return [t.format(**keys) for t in self.templates]

    def pattern(self, member: str, var: str | None) -> str:
        return " | ".join(self.patterns(member, var))

    def glob(self, member: str, var: str | None) -> list[str]:
        """Files for one member and variable. With several templates, a variable
        comes from the first template that has it: uploads overlap (MIROC's
        baseline is in five folders, with a mislabelled rsdt in four), so files
        are never mixed across templates. History files (no {var}) are combined."""
        rx = re.compile(rf"(^|[._-]){re.escape(var)}[._-]") if var and not self.history_mode else None
        paths: list[str] = []
        for pattern in self.patterns(member, var):
            fs, _, _ = fsspec.core.get_fs_token_paths(
                pattern, storage_options=storage_options_for(pattern, self.storage_options))
            found = sorted(fs.glob(pattern))
            proto = fs.protocol if isinstance(fs.protocol, str) else fs.protocol[0]
            if proto not in ("file", "local"):
                found = [f"{proto}://{p}" for p in found]
            if rx is not None:
                # Guard against globs like "*.PRECC.*" also catching "*.PRECCDZM.*".
                found = [p for p in found if rx.search(p.rsplit("/", 1)[-1])]
                if found:
                    paths = found
                    break
                continue
            paths += [p for p in found if p not in paths]
        # Newest version folder first: where versions overlap in time, the
        # first occurrence is the one kept when duplicate time steps are dropped.
        # (sorted() is stable, so files within a version stay in name order.)
        return sorted(paths, key=lambda p: tuple(-x for x in _path_version(p)))


_DECODE = dict(decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
_MF_KWARGS = dict(combine="nested", concat_dim="time", data_vars="minimal", coords="minimal",
                  compat="override", chunks={}, **_DECODE)


# s3fs reads 50 MB ahead by default on each file's first read. Every file in a
# group is opened up front for its metadata (~130 for one CESM monthly group),
# which held several GB in the main process and got it killed on the Hub. Large
# data reads still fetch their whole range in one request.
_REMOTE_FILE_OPTS = {"block_size": 4 * 2**20, "cache_type": "readahead"}


def _is_remote(path: str) -> bool:
    return "://" in path and not path.startswith("file://")


def sniff_format(path: str, storage_options: dict) -> str:
    """'hdf5' (NetCDF4), 'cdf' (classic / 64-bit offset), 'cdf5' (64-bit data) or 'unknown'."""
    fs, _, _ = fsspec.core.get_fs_token_paths(path, storage_options=storage_options if _is_remote(path) else {})
    with fs.open(path, "rb", block_size=2**16) as f:  # 4 bytes needed, not s3fs's default 50 MB
        magic = f.read(4)
    if magic.startswith(b"\x89HDF"):
        return "hdf5"
    if magic == b"CDF\x05":
        return "cdf5"
    if magic[:3] == b"CDF":
        return "cdf"
    return "unknown"


# netCDF3 files streamed from S3 are read by scipy, which (without a local file
# to memory-map) loads every variable in full when the file is opened: ~2x the
# file size per open, on every worker. E3SMv2 daily files are 1.5-2.7 GB each,
# which left workers paused at their memory limit indefinitely. Bigger files
# are downloaded and read lazily with the netCDF4 library instead.
CDF3_STREAM_MAX_BYTES = 256 * 2**20


def needs_download(paths: list[str], storage_options: dict) -> tuple[str, bool]:
    """(format, whether these remote files must be read from a local copy)."""
    fmt = sniff_format(paths[0], storage_options)
    if fmt == "cdf5":
        return fmt, True
    if fmt == "cdf":
        fs, _, _ = fsspec.core.get_fs_token_paths(paths[0], storage_options=storage_options)
        biggest = max((fs.size(p) or 0) for p in paths)
        return fmt, biggest > CDF3_STREAM_MAX_BYTES
    return fmt, False


def _open_zarr_stores(paths: list[str], storage_options: dict) -> xr.Dataset:
    """Per-variable zarr stores (e.g. UKESM / E3SM G6-1.5K-SAI on the hub)."""
    opts = storage_options if _is_remote(paths[0]) else None
    parts = [xr.open_zarr(p, storage_options=opts, consolidated=None, **_DECODE) for p in paths]
    return parts[0] if len(parts) == 1 else xr.concat(parts, dim="time", data_vars="minimal", coords="minimal",
                                                       compat="override")


def _open_many(paths: list[str], storage_options: dict, download_dir=None, time_chunk: int | None = None
               ) -> xr.Dataset:
    """Open source files. ``download_dir`` is a callable returning a scratch
    directory; it is only called for files that must be read locally (CDF-5)."""
    if paths[0].rstrip("/").endswith(".zarr"):
        return _open_zarr_stores(paths, storage_options)
    # Read in time slices matching the output chunks. chunks={} would make each
    # file's whole variable one dask block (~0.5 GB monthly, ~3 GB daily for CESM),
    # which ran the Hub out of memory.
    kwargs = dict(_MF_KWARGS, chunks={"time": time_chunk} if time_chunk else {})
    if not _is_remote(paths[0]):
        return xr.open_mfdataset(paths, **kwargs)  # netCDF4 library reads every format locally

    fmt, download = needs_download(paths, storage_options)
    if not download:
        # Buffer settings go to each file's open(); passed to fsspec.open_files they
        # become filesystem options and s3fs rejects them (AioSession: block_size).
        fs, _, _ = fsspec.core.get_fs_token_paths(paths[0], storage_options=storage_options)
        files = [fs.open(p, "rb", **_REMOTE_FILE_OPTS) for p in paths]
        return xr.open_mfdataset(files, engine="h5netcdf" if fmt == "hdf5" else "scipy", **kwargs)

    # CDF-5 (E3SM) can only be read by the netCDF4 library, which needs a local
    # file, and large netCDF3 files can't be streamed without loading them whole:
    # download into the reader's scratch directory (removed after the group).
    if download_dir is None:
        raise ValueError(f"{paths[0]}: {fmt} file needs a local copy but no download directory was given")
    target = download_dir()
    fs, _, _ = fsspec.core.get_fs_token_paths(paths[0], storage_options=storage_options)
    local = []
    for p in paths:
        dest = os.path.join(target, hashlib.sha1(p.encode()).hexdigest()[:16] + "_" + p.rsplit("/", 1)[-1])
        if not os.path.exists(dest):
            log.info("downloading %s (%s) to read locally", p, fmt)
            fs.get(p, dest + ".part")
            os.replace(dest + ".part", dest)
        local.append(dest)
    return xr.open_mfdataset(local, engine="netcdf4", **kwargs)


_OWNER_FILE = "owner.pid"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def remove_stale_downloads(root: str, min_age_s: float = 600) -> float:
    """Delete geomip_src_* download folders left by runs that were killed before
    they could clean up (out of memory, Hub restart). A folder is kept while the
    process that created it is alive; folders from older versions without an
    owner file are removed once untouched for ``min_age_s``. Returns GB freed."""
    import time

    freed = 0
    for d in Path(root).glob("geomip_src_*"):
        if not d.is_dir():
            continue
        owner = d / _OWNER_FILE
        try:
            if owner.exists():
                if _pid_alive(int(owner.read_text().strip())):
                    continue
            elif time.time() - d.stat().st_mtime < min_age_s:
                continue
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        except (OSError, ValueError):
            continue
        shutil.rmtree(d, ignore_errors=True)
        freed += size
        log.info("removed %s (%.1f GB) left by an interrupted run", d, size / 1e9)
    return freed / 1e9


def check_download_dir() -> str | None:
    """Return an error message if GEOMIP_DOWNLOAD_DIR is set but unusable, else None."""
    root = os.environ.get("GEOMIP_DOWNLOAD_DIR")
    if not root:
        return None
    try:
        os.makedirs(root, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root):
            pass
    except OSError as exc:
        return f"GEOMIP_DOWNLOAD_DIR={root!r} is not a writable directory ({exc})"
    remove_stale_downloads(root)
    free_gb = shutil.disk_usage(root).free / 1e9
    if free_gb < 20:
        log.warning("GEOMIP_DOWNLOAD_DIR=%s has %.0f GB free; E3SMv3 groups can need ~16 GB", root, free_gb)
    return None


def _pick_mean_field(names: list[str], ds: xr.Dataset) -> list[str]:
    """Several versions of one field in a file (UKESM iris output: air_temperature,
    air_temperature_0, air_temperature_1 = mean, max, min): keep the time mean."""
    def methods(v):
        return str(ds[v].attrs.get("cell_methods", "")).lower()

    means = [v for v in names if "mean" in methods(v) and not any(w in methods(v) for w in ("maximum", "minimum"))]
    if len(means) == 1:
        log.info("using %s (cell_methods %r) of %s", means[0], ds[means[0]].attrs.get("cell_methods"), names)
        return means
    if not any(methods(v) for v in names):  # no cell_methods: the unsuffixed name, if the rest are name_N
        base = [v for v in names if not re.search(r"_\d+$", v)]
        if len(base) == 1 and all(re.fullmatch(re.escape(base[0]) + r"_\d+", v) for v in names if v != base[0]):
            log.info("using %s of %s (no cell_methods)", base[0], names)
            return base
    return names


class SourceReader:
    """Opens source variables for one SourceSpec, caching per (member, var).

    Call close() once everything read through it has been written: it removes
    any files downloaded for formats that can't be streamed (CDF-5).
    """

    def __init__(self, spec: SourceSpec, download_root: str | None = None):
        self.spec = spec
        self._paths: dict[tuple[str, str | None], list[str]] = {}
        self._history: dict[str, xr.Dataset] = {}
        self._download_root = download_root or os.environ.get("GEOMIP_DOWNLOAD_DIR")
        self._download_dir: str | None = None
        self._opened: list[xr.Dataset] = []

    @property
    def download_dir(self) -> str:
        if self._download_dir is None:
            if self._download_root:
                os.makedirs(self._download_root, exist_ok=True)
            self._download_dir = tempfile.mkdtemp(prefix="geomip_src_", dir=self._download_root)
            # Lets a later run tell this folder from one left by a killed run.
            Path(self._download_dir, _OWNER_FILE).write_text(str(os.getpid()))
        return self._download_dir

    def _open(self, paths: list[str]) -> xr.Dataset:
        # Passed as a callable so the scratch directory is only created when a
        # file actually has to be downloaded (CDF-5), not for streamable files.
        ds = _open_many(paths, storage_options_for(paths[0], self.spec.storage_options),
                        time_chunk=cfg.PREFERRED_TIME_CHUNK.get(self.spec.freq),
                        download_dir=(lambda: self.download_dir) if _is_remote(paths[0]) else None)
        self._opened.append(ds)
        return ds

    def close(self) -> None:
        for ds in self._opened:
            ds.close()
        self._opened.clear()
        self._history.clear()
        if self._download_dir is not None:
            shutil.rmtree(self._download_dir, ignore_errors=True)
            self._download_dir = None

    def paths(self, member: str, var: str) -> list[str]:
        key = (member, None if self.spec.history_mode else var)
        if key not in self._paths:
            self._paths[key] = self.spec.glob(member, key[1])
        return self._paths[key]

    def has(self, member: str, var: str) -> bool:
        if self.spec.history_mode:
            paths = self.paths(member, var)
            if not paths:
                return False
            return var in self._open_history(member)
        return bool(self.paths(member, var))

    def _open_history(self, member: str) -> xr.Dataset:
        if member not in self._history:
            self._history[member] = self._open(self.paths(member, None))
        return self._history[member]

    def open(self, member: str, var: str) -> xr.DataArray:
        if self.spec.history_mode:
            ds = self._open_history(member)
        else:
            paths = self.paths(member, var)
            if not paths:
                raise MissingSource(f"no files for {var} ({self.spec.pattern(member, var)})")
            ds = self._open(paths)
            if var not in ds:
                # Single-variable files/stores whose variable is named differently
                # (UKESM iris output: "air_temperature"). Only fields with a time
                # dimension count, so iris's scalar grid-mapping variable
                # ("latitude_longitude") and bounds don't hide the real one.
                data_vars = [v for v in ds.data_vars
                             if not v.endswith(("_bnds", "_bounds")) and v not in TIME_BOUNDS
                             and "time" in ds[v].dims and ds[v].ndim >= 2]
                if len(data_vars) > 1:
                    data_vars = _pick_mean_field(data_vars, ds)
                if len(data_vars) == 1:
                    ds = ds.rename({data_vars[0]: var})
        if var not in ds:
            fields = [v for v in ds.data_vars if "time" in ds[v].dims and ds[v].ndim >= 2]
            first = self.paths(member, None if self.spec.history_mode else var)[0]
            raise MissingSource(f"{var} not in files for member {member}: time-varying fields found {fields[:8]} "
                                f"in {len(self.paths(member, None if self.spec.history_mode else var))} file(s), "
                                f"first {first}")
        da = _harmonise(ds, var, self.spec.freq, self.spec.end_stamped)
        if np.issubdtype(da.dtype, np.floating):
            # netCDF's default float fill (9.969e36) where a file sets no _FillValue
            # (UKESM siconca over land): treat as missing.
            da = da.where(abs(da) < 1e30)
        # Safety net: if anything above left time in small pieces, restore the
        # output-sized blocks before the array is regridded and stacked.
        tc = cfg.PREFERRED_TIME_CHUNK.get(self.spec.freq)
        if tc and da.chunks is not None:
            n_blocks = len(da.chunks[da.get_axis_num("time")])
            if n_blocks > 2 * -(-da.sizes["time"] // tc) + 2:
                log.info("%s: %d time blocks; rechunking to %d steps", var, n_blocks, tc)
                da = da.chunk({"time": tc})
        return da


# ---------------------------------------------------------------------------
# Harmonisation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Time reordering without dask fancy indexing
# ---------------------------------------------------------------------------
# isel/sortby/reindex with an integer array on a dask array goes through dask's
# "take", which for a long daily axis (E3SMv2: 17,885 days, out of order with
# duplicate restart days) cut time into blocks of a few days and built a graph
# of 200,000+ tasks per variable. Slices and concatenation keep the blocks.

_MAX_RUNS = 64


def take_time(da: xr.DataArray, idx) -> xr.DataArray:
    """``da.isel(time=idx)`` as slices of contiguous runs of ``idx``."""
    idx = np.asarray(idx, dtype=int)
    n = da.sizes["time"]
    if len(idx) == n and np.array_equal(idx, np.arange(n)):
        return da
    if len(idx) == 0:
        return da.isel(time=slice(0, 0))
    runs = np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)
    if len(runs) > _MAX_RUNS or da.chunks is None:
        log.info("%s: reordering %d time steps in %d pieces", da.name, len(idx), len(runs))
        return da.isel(time=idx)
    parts = [da.isel(time=slice(int(r[0]), int(r[-1]) + 1)) for r in runs]
    if len(parts) == 1:
        return parts[0]
    return xr.concat(parts, dim="time", coords="minimal", compat="override", join="override",
                     combine_attrs="override")


def conform_time(da: xr.DataArray, time_index, chunk: int | None = None) -> xr.DataArray:
    """Put ``da`` on ``time_index``: steps outside it are dropped and missing
    steps are NaN. A contiguous run is padded with NaN blocks before/after
    rather than reindexed (see take_time); gaps in the middle fall back to reindex."""
    import pandas as pd

    src = da.indexes["time"]
    if src.equals(time_index):
        return da
    pos = time_index.get_indexer(src)
    inside = pos >= 0
    if not inside.all():
        da, pos = take_time(da, np.flatnonzero(inside)), pos[inside]
    if da.chunks is None or len(pos) == 0 or not np.all(np.diff(pos) == 1):
        return da.reindex(time=time_index)
    import dask.array as dsa

    axis = da.get_axis_num("time")
    chunk = chunk or max(da.chunks[axis])

    def nan_block(times):
        shape = list(da.shape)
        shape[axis] = len(times)
        chunks = list(da.chunks)
        chunks[axis] = min(chunk, len(times))
        block = dsa.full(shape, np.nan, dtype=da.dtype, chunks=tuple(chunks))
        coords = {d: da[d] for d in da.dims if d != "time" and d in da.coords}
        return xr.DataArray(block, dims=da.dims, coords=coords).assign_coords(time=times)

    parts = []
    if pos[0] > 0:
        parts.append(nan_block(time_index[:pos[0]]))
    parts.append(da)
    if pos[-1] < len(time_index) - 1:
        parts.append(nan_block(time_index[pos[-1] + 1:]))
    out = xr.concat(parts, dim="time", coords="minimal", compat="override", join="override",
                    combine_attrs="override") if len(parts) > 1 else da
    out.attrs = da.attrs
    # Concat takes the first piece's name; a leading NaN block has none.
    return out.rename(da.name).assign_coords(time=pd.Index(time_index, name="time"))


def _recentre_end_stamps(times: np.ndarray, freq: str | None):
    """CESM/E3SM stamp a mean at the END of its interval (January -> 1 Feb 00:00).
    Without bounds, move each stamp to the middle of the interval it closes.
    Returns None when the stamps don't look end-of-interval."""
    import datetime

    if len(times) == 0 or not hasattr(times[0], "calendar"):
        return None
    if freq == "month" and all(t.day == 1 and t.hour == 0 and t.minute == 0 for t in times):
        def start(t):
            return t.replace(year=t.year - 1, month=12) if t.month == 1 else t.replace(month=t.month - 1)
        return np.array([start(t) + (t - start(t)) / 2 for t in times])
    if freq == "day" and all(t.hour == 0 and t.minute == 0 for t in times):
        return np.array([t - datetime.timedelta(hours=12) for t in times])
    return None


def month_midpoint(t):
    """Middle of the calendar month containing cftime ``t``."""
    start = t.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end = start.replace(year=start.year + start.month // 12, month=start.month % 12 + 1)
    return start + (end - start) / 2


def _mid_month(da: xr.DataArray, var: str) -> xr.DataArray:
    """Stamp monthly means at the middle of their calendar month. Bounds midpoints
    already are; other conventions (MIROC's Mon table, stamps stored with float
    rounding) would otherwise miss the group's axis by minutes to days."""
    times = da["time"].values
    if not len(times) or not hasattr(times[0], "calendar"):
        return da
    # 00:00 on the 1st could be a month's start or its end (CESM without bounds):
    # left as it is, so a clash with mid-month stamps is refused, not shifted a month.
    mid = np.array([t if (t.day, t.hour, t.minute, t.second) == (1, 0, 0, 0) else month_midpoint(t)
                    for t in times])
    moved = np.array([abs((m - t).total_seconds()) for m, t in zip(mid, times)])
    if moved.max() > 1:
        log.info("%s: %d monthly stamps moved to mid-month (by up to %.1f hours)", var,
                 int((moved > 1).sum()), moved.max() / 3600)
        attrs, enc = dict(da["time"].attrs), dict(da["time"].encoding)
        da = da.assign_coords(time=("time", mid, attrs))
        da["time"].encoding.update(enc)
    return da


def _harmonise(ds: xr.Dataset, var: str, freq: str | None = None, end_stamped: bool = False) -> xr.DataArray:
    """Standard time axis (bounds midpoint, sorted, unique) and lat/lon names."""
    bnds = next((b for b in TIME_BOUNDS if b in ds.variables), None)
    if bnds is None and "bounds" in ds["time"].attrs and ds["time"].attrs["bounds"] in ds.variables:
        bnds = ds["time"].attrs["bounds"]
    da = ds[var]
    keep = None
    if bnds is not None and ds[bnds].ndim == 2:
        b = ds[bnds].values
        if b.dtype == object or np.issubdtype(b.dtype, np.datetime64):
            mid = b[:, 0] + (b[:, 1] - b[:, 0]) / 2
            da = da.assign_coords(time=("time", mid, ds["time"].attrs))
            da["time"].encoding.update(ds["time"].encoding)
            # CESM/E3SM write the run's initial state as a first record with a
            # zero-length averaging interval (bounds [start, start]); it is not a mean.
            keep = b[:, 1] != b[:, 0]
    elif end_stamped:
        times = da["time"].values
        mid = _recentre_end_stamps(times, freq)
        if mid is not None:
            da = da.assign_coords(time=("time", mid, ds["time"].attrs))
            # Without bounds the initial record shows up as a daily stamp at
            # 00:00 on the first of a month, i.e. at the run's start date.
            if freq == "day" and len(times) > 1 and times.min().day == 1:
                keep = times != times.min()
    if keep is not None and not keep.all():
        log.info("%s: dropping %d zero-length initial record(s) at %s", var, int((~keep).sum()),
                 [str(t) for t in ds["time"].values[~keep]][:3])
        da = take_time(da, np.flatnonzero(keep))
    if freq == "month":
        da = _mid_month(da, var)
    # Sort and drop repeated stamps (overlapping files/restarts; first one wins).
    order = np.argsort(da["time"].values, kind="stable")
    _, first = np.unique(da["time"].values[order], return_index=True)
    da = take_time(da, order[first])

    rename = {}
    for names, std in ((_LAT_NAMES, "lat"), (_LON_NAMES, "lon")):
        for n in names:
            if n in da.dims and n != std:
                rename[n] = std
    if rename:
        da = da.rename(rename)
    # Drop non-index coordinates (e.g. CMOR "height", CESM "lev" scalars).
    keep = set(da.dims)
    da = da.drop_vars([c for c in da.coords if c not in keep])
    return da


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

_UNIT_ALIASES = {
    "k": "K", "kelvin": "K", "degk": "K", "deg_k": "K",
    "degc": "degC", "c": "degC", "celsius": "degC", "deg_c": "degC",
    "pa": "Pa", "hpa": "hPa", "mb": "hPa", "mbar": "hPa", "millibars": "hPa",
    "m/s": "m s-1", "ms-1": "m s-1", "m.s-1": "m s-1", "meters/second": "m s-1", "m/sec": "m s-1",
    "mm/s": "mm s-1", "mms-1": "mm s-1",
    "kg/m2/s": "kg m-2 s-1", "kgm-2s-1": "kg m-2 s-1", "kg/(m2s)": "kg m-2 s-1", "kg/m^2/s": "kg m-2 s-1",
    "w/m2": "W m-2", "wm-2": "W m-2", "w/m^2": "W m-2", "watt/m2": "W m-2",
    "kg/m2": "kg m-2", "kgm-2": "kg m-2", "kg/m^2": "kg m-2",
    "%": "%", "percent": "%",
    "1": "1", "fraction": "1", "frac": "1", "unitless": "1", "dimensionless": "1", "none": "1", "": "1",
    "kg/kg": "1", "kgkg-1": "1", "kg kg-1": "1",
}

# (source canonical, target) -> (scale, offset): out = in * scale + offset
_CONVERSIONS = {
    ("degC", "K"): (1.0, 273.15),
    ("hPa", "Pa"): (100.0, 0.0),
    ("m s-1", "kg m-2 s-1"): (1000.0, 0.0),  # liquid water equivalent precipitation
    ("mm s-1", "kg m-2 s-1"): (1.0, 0.0),
    ("1", "%"): (100.0, 0.0),
}


def canonical_units(u: str | None) -> str | None:
    if u is None:
        return None
    key = re.sub(r"\s+", "", str(u)).lower().replace("**", "").replace("^", "")
    if key in _UNIT_ALIASES:
        return _UNIT_ALIASES[key]
    spaced = str(u).strip()
    return _UNIT_ALIASES.get(spaced.lower(), spaced)


def convert_units(da: xr.DataArray, target: str, label: str) -> tuple[xr.DataArray, str | None]:
    """Convert ``da`` to ``target`` units. Returns (data, note)."""
    src = canonical_units(da.attrs.get("units"))
    if src is None:
        return da, f"source units missing; assumed {target}"
    if src == target:
        return da, None
    if (src, target) == ("1", "%"):
        # CESM labels RHREFHT "fraction" but stores percent (0-100+). Check the
        # first time step (one small read) before scaling by 100.
        sample = da.isel(time=0).values if "time" in da.dims else da.values
        finite = sample[np.isfinite(sample)]
        if finite.size and float(finite.max()) > 1.5:
            return da, (f"units attribute is {da.attrs.get('units')!r} but values are already percent "
                        f"(max {float(finite.max()):.3g}); not rescaled")
    if (src, target) in _CONVERSIONS:
        scale, offset = _CONVERSIONS[(src, target)]
        out = da * scale + offset if offset else da * scale
        return out, f"converted from {da.attrs.get('units')!r}"
    raise ValueError(f"{label}: cannot convert units {da.attrs.get('units')!r} -> {target!r}")


# ---------------------------------------------------------------------------
# Recipe evaluation
# ---------------------------------------------------------------------------


def choose_alternative(reader: SourceReader, member: str, recipe: Recipe) -> Alternative:
    for a in recipe.alternatives:
        if all(reader.has(member, s) for s in a.sources):
            return a
    tried = "; ".join(a.describe() for a in recipe.alternatives) or "(no recipe)"
    raise MissingSource(f"{recipe.output.name}: none of [{tried}] available for member {member}")


def build_variable(reader: SourceReader, member: str, recipe: Recipe, alternative: Alternative,
                   regridder=None) -> xr.DataArray:
    """Evaluate one recipe alternative for one member, in output units."""
    out_var: OutputVariable = recipe.output
    label = f"{reader.spec.model}/{reader.spec.scenario}/{reader.spec.freq}/{out_var.name}[{member}]"
    result = None
    notes = []
    for sign, src in alternative.terms:
        da = reader.open(member, src)
        da, note = convert_units(da, out_var.units, f"{label} <- {src}")
        if note:
            notes.append(f"{src}: {note}")
        da = da.astype("float32")
        if result is None:
            result = da if sign == "+" else -da
        else:
            result, da = xr.align(result, da, join="inner")
            result = result + da if sign == "+" else result - da
    assert result is not None
    # Regrid only data still on the unstructured grid; some hub copies are
    # already on a regular lat/lon grid.
    if regridder is not None and regridder.src_dim not in result.dims:
        if not {"lat", "lon"} <= set(result.dims):
            raise ValueError(f"{label}: neither {regridder.src_dim} nor lat/lon dims: {result.dims}")
        regridder = None
    if regridder is not None:
        result = regridder(result)

    attrs = {
        "standard_name": out_var.standard_name,
        "long_name": out_var.long_name,
        "units": out_var.units,
        "cell_methods": out_var.cell_methods,
        "source_variables": alternative.describe(),
    }
    comment = "; ".join(x for x in [alternative.comment, *notes] if x)
    if comment:
        attrs["comment"] = comment
    if regridder is not None:
        attrs["regrid_method"] = regridder.description
    result = result.rename(out_var.name)
    result.attrs = attrs
    return result
