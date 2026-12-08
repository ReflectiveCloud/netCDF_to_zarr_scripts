"""Conservative regridding of E3SM unstructured (ne30pg2) output to lat/lon.

Applies a precomputed ESMF/TempestRemap-format map file (the same ones E3SM's
ncremap / zppy use) as a sparse matrix, so no ESMF install is needed. The map
file holds ``S`` (weights), ``row``/``col`` (1-based destination/source
indices), ``n_a``/``n_b`` and destination cell centres ``xc_b``/``yc_b``.

Missing source values (NaN) are handled by renormalising with the weights of
the valid source cells, which matches ncremap's default renormalisation.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import fsspec
import numpy as np
import xarray as xr
from scipy import sparse

log = logging.getLogger(__name__)

DEFAULT_CACHE = os.environ.get("GEOMIP_MAP_CACHE", os.path.expanduser("~/.cache/geomip_store/maps"))


def _local_copy(url: str, cache_dir: str = DEFAULT_CACHE) -> str:
    """Return a local path for a map file, downloading remote ones once."""
    if "://" not in url or url.startswith("file://"):
        return url.removeprefix("file://")
    os.makedirs(cache_dir, exist_ok=True)
    dest = os.path.join(cache_dir, os.path.basename(url))
    if not os.path.exists(dest):
        log.info("Downloading regrid map %s -> %s", url, dest)
        tmp = dest + ".part"
        with fsspec.open(url, "rb") as src, open(tmp, "wb") as out:
            while chunk := src.read(16 * 1024**2):
                out.write(chunk)
        os.replace(tmp, dest)
    return dest


class MapFileRegridder:
    def __init__(self, map_file: str, src_dim: str = "ncol"):
        self.map_file = map_file
        self.src_dim = src_dim
        path = _local_copy(map_file)
        with xr.open_dataset(path, decode_times=False) as m:
            n_a, n_b = m.sizes["n_a"], m.sizes["n_b"]
            S = m["S"].values.astype("f8")
            row = m["row"].values.astype("i8") - 1
            col = m["col"].values.astype("i8") - 1
            xc = m["xc_b"].values
            yc = m["yc_b"].values
            dims = m["dst_grid_dims"].values if "dst_grid_dims" in m else None
            self.method = m.attrs.get("map_method", m.attrs.get("normalization", ""))

        self.n_a, self.n_b = n_a, n_b
        self.weights = sparse.csr_matrix((S, (row, col)), shape=(n_b, n_a))

        # ESMF/SCRIP grid dims are Fortran-ordered: (nlon, nlat), lon fastest.
        if dims is not None and len(dims) == 2:
            nlon, nlat = int(dims[0]), int(dims[1])
        else:
            nlon, nlat = len(np.unique(xc)), len(np.unique(yc))
        if nlon * nlat != n_b:
            raise ValueError(f"{map_file}: destination is not a rectilinear lat/lon grid ({nlon}x{nlat} != {n_b})")
        xc2, yc2 = xc.reshape(nlat, nlon), yc.reshape(nlat, nlon)
        if not (np.allclose(xc2, xc2[:1]) and np.allclose(yc2, yc2[:, :1])):
            raise ValueError(f"{map_file}: destination cell centres are not rectilinear")
        self.lat = yc2[:, 0].astype("f8")
        self.lon = xc2[0, :].astype("f8")
        self.nlat, self.nlon = nlat, nlon
        self.weight_sum = np.asarray(self.weights.sum(axis=1)).ravel()

    @property
    def description(self) -> str:
        return (
            f"Regridded from E3SM native ne30pg2 ({self.n_a} columns) to a regular "
            f"{self.nlat}x{self.nlon} lat/lon grid with conservative (area-average) map "
            f"{os.path.basename(self.map_file)}; missing source values renormalised."
        )

    # Rows (time steps) regridded at once. The float64 temporaries for a whole
    # daily block (365 x 64800 destination cells, several copies) came to ~1 GB
    # per thread; in slices they stay ~20 MB and the result is written in place.
    ROWS_PER_SLICE = 16

    def _apply(self, x: np.ndarray) -> np.ndarray:
        lead = x.shape[:-1]
        flat = x.reshape(-1, self.n_a)
        out = np.empty((flat.shape[0], self.nlat * self.nlon), dtype=x.dtype)
        for i in range(0, flat.shape[0], self.ROWS_PER_SLICE):
            part = flat[i:i + self.ROWS_PER_SLICE].astype("f8")
            valid = np.isfinite(part)
            if valid.all():
                out[i:i + len(part)] = (self.weights @ part.T).T
            else:
                num = (self.weights @ np.where(valid, part, 0.0).T).T
                den = (self.weights @ valid.T.astype("f8")).T
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[i:i + len(part)] = np.where(den > 0, num / den * self.weight_sum, np.nan)
        return out.reshape(*lead, self.nlat, self.nlon)

    def __call__(self, da: xr.DataArray) -> xr.DataArray:
        dim = self.src_dim
        if da.sizes.get(dim) != self.n_a:
            raise ValueError(f"{da.name}: {dim} has size {da.sizes.get(dim)}, map expects {self.n_a}")
        # Drop anything else on the unstructured dim (lat(ncol), lon(ncol), area...).
        da = da.drop_vars([c for c in da.coords if dim in da[c].dims])
        if da.chunks is not None:
            da = da.chunk({dim: -1})
        out = xr.apply_ufunc(
            self._apply,
            da,
            input_core_dims=[[dim]],
            output_core_dims=[["lat", "lon"]],
            dask="parallelized",
            output_dtypes=[da.dtype],
            dask_gufunc_kwargs={"output_sizes": {"lat": self.nlat, "lon": self.nlon}},
            keep_attrs=True,
        )
        out = out.assign_coords(
            lat=("lat", self.lat, {"units": "degrees_north", "standard_name": "latitude", "axis": "Y"}),
            lon=("lon", self.lon, {"units": "degrees_east", "standard_name": "longitude", "axis": "X"}),
        )
        out.attrs["regrid_method"] = self.description
        return out


@lru_cache(maxsize=4)
def get_regridder(map_file: str, src_dim: str = "ncol") -> MapFileRegridder:
    return MapFileRegridder(map_file, src_dim)
