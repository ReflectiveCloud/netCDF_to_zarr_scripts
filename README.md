# NetCDF to Zarr Scripts

> [!WARNING]
> This project is under active development, there is no guarantee that it will operate as expected.

Scripts that we have used to create Zarr stores from existing NetCDF data.

- `scripts/*.ipynb`: the original per-model notebooks (CESM2-WACCM, MIROC-ES2H).
- `scripts/geomip_store/`: builds the single comprehensive GeoMIP store described below.

## Comprehensive GeoMIP store

One zarr (v3) store covering every model and scenario on the archive, with a limited
set of essential atmospheric outputs:

```
geomip.zarr/
  <model>/                      CESM2-WACCM, UKESM1-1, MIROC-ES2H, E3SMv3, CESM2-CAM, CESM2-WACCM-MA, E3SMv2
    <scenario>/                 G6-1.5K-SAI, G6-1.5K-HiLLA, G6-1.5K-MCB, G6-1.5K-SAI-End, G6-0.5K-SAI, SSP2-4.5
      atmos_2d/
        month/<var>(member, time, lat, lon)   30 essential monthly 2D variables
        day/<var>(member, time, lat, lon)     tas, pr
```

- **Variables** use CMOR names and units (the "Essential / Atmosphere — Monthly 2D" rows of
  the GeoMIP priority variables sheet). Each array records its `source_variables`, any
  derivation (e.g. `rsus = FSDS - FSNS`) and unit conversion in its attributes.
  `uas`/`vas` are only present where a model writes 10 m wind components (CESM/E3SM `U10`
  is a speed, so it is stored as `sfcWind`).
- **Grids**: native for every model except E3SM, which is conservatively regridded from
  ne30pg2 to a regular 1x1 degree (180x360) grid with E3SM's own map file
  (`map_ne30pg2_to_cmip6_180x360_traave.20231201.nc`, downloaded once and cached).
  Within a group all variables share one grid: UKESM's staggered (Arakawa C-grid) winds are
  linearly interpolated to the cell centres the other variables use (noted in `grid_note`), and a
  variable on any other grid is reported and not written.
- **Time**: monthly/daily means are stamped at the middle of their averaging interval
  (CESM/E3SM stamp the end), in the model's own calendar. CESM/E3SM daily output starts with the
  run's initial state (a zero-length "mean"); that record is dropped. Within a group the time axis covers
  every period any member or variable has. Where a member has no data for part of it the
  values are NaN, and the variable's `missing_data` attribute lists the affected members and
  periods, e.g. `member 002: 2085-01 to 2099-12 (180 months)`. Members whose time stamps don't
  line up are reported and not written, rather than interleaved.
  A member whose files can't be read for a variable is left empty (NaN, listed in `missing_members`)
  instead of the variable being dropped for every member.

Reading it:

```python
import xarray as xr

tree = xr.open_datatree("s3://.../geomip.zarr", engine="zarr")         # whole hierarchy
ds = xr.open_zarr("s3://.../geomip.zarr", group="CESM2-WACCM/G6-1.5K-SAI/atmos_2d/month")
```

### Finding the source data on the Cloud Hub

`geomip_store.locate` lists the hub bucket (`s3://reflective-persistent-prod-large/<model>/`, plus
the UKESM SAI prefix and NCAR's public CESM2-WACCM copies) without reading any data. It classifies every
NetCDF file / zarr store by model, scenario, member, frequency and variable, and checks it against the
variable recipes. Run it on the Cloud Hub, where the bucket credentials are:

```bash
cd scripts && python -m geomip_store.locate --out hub_inventory
```

Add `--inspect` to also read one file header per model/scenario/frequency (grid dims, units,
calendar, whether E3SM needs regridding or a local copy for CDF-5, and UKESM run IDs such as `u-dp583`);
`--inspect-all-members` does this once per member. To classify an existing listing
instead of crawling, pass `--from-listing` with the output of
`aws s3 ls --recursive s3://reflective-persistent-prod-large/`.

It writes `summary.md` (coverage matrix), `coverage.csv`, `inventory.csv`, `unclassified.csv` (files
that look relevant but couldn't be placed — check these) and `suggested_sources.json`. Each entry in
that JSON (`path` per frequency, `members` / `recommended_members`) can be copied into
`config.MODELS[model]["scenarios"][scenario]`. Scenario labels are recognised from path names (e.g.
MIROC `baseline` and E3SM `v3.LR.ssp245_*` → SSP2-4.5, `TRM`/`termination` → G6-1.5K-SAI-End); adjust
`SCENARIO_RULES`, `MODEL_DIR_ALIASES` or `EXTRA_ROOTS` in `locate.py` if the hub gains new layouts.
A bucket folder that isn't recognised as a model (it is logged as a warning) can be included with
`--alias FOLDER=MODEL`, e.g. `--alias WACCM-MA=CESM2-WACCM-MA`. Files deliberately skipped (unneeded
variables, other realms/frequencies, historical/ARISE runs) are listed in `not_needed.csv`.
To see why a model/scenario is missing variables, `--show-names REGEX` lists every variable name under
matching paths (members, dates and version folders folded to `*`) and how each was classified, e.g.
`python -m geomip_store.locate --show-names 'UKESM1-1/.*MCB'`.

### Building it

Requires `xarray`, `zarr>=3`, `dask`, `fsspec`, `s3fs`, `h5netcdf`, `netCDF4`, `cftime`, `scipy`.

1. Source paths and members come from the locator: pass `--sources hub_inventory/suggested_sources.json`
   to the builder (it overrides [`config.py`](scripts/geomip_store/config.py) for every model/scenario the
   locator found, using its recommended members). Without it, paths come from `config.py`, where `path` is
   one glob template, `{freq: template}`, or `{freq: [templates]}` when variables are split across folders.
   Model/scenario pairs with `path=None` are skipped; entries marked `VERIFY` are inferred.
   Sources can be NetCDF4, NetCDF3 or CDF-5 files, or one zarr store per variable (`.../{var}.zarr`).
   NetCDF3 files over 256 MB (E3SMv2 daily) are downloaded too, because streamed netCDF3 is loaded whole.
   Remote CDF-5 files (E3SM on the hub) can't be streamed, so they are downloaded to a temporary
   directory (`GEOMIP_DOWNLOAD_DIR`, default the system temp dir) and deleted once their group is written;
   budget roughly one model/scenario/frequency's worth of files of local disk. E3SM data is regridded
   only when it is still on the `ncol` grid; already-regular copies are written as they are, and each
   group's `grid` attribute records which happened.
2. Check every source resolves before writing anything:

   ```bash
   cd scripts && python -m geomip_store --sources hub_inventory/suggested_sources.json --dry-run --report dry_run.json
   ```

3. Build. The store is written to `s3://reflective-persistent-prod-large/geomip.zarr` with the default AWS
   credentials (as on the Cloud Hub); override with `GEOMIP_STORE_URL` or `--store` (a local path works too).
   An R2 bucket (`reflective-data-store`) is still supported and uses `R2_ACCOUNT_ID`, `R2_ACCESS_KEY` and
   `R2_SECRET_ACCESS_KEY`. The locator skips `*.zarr` folders, so the store never shows up as source data.

   ```bash
   cd scripts && python -m geomip_store --sources hub_inventory/suggested_sources.json --workers 4 --report build.json
   ```

   Before a long run, `--check` opens every group's source metadata (no data, nothing written) and
   prints time coverage, calendars and estimated memory per task against the worker budget.
   Each dask worker gets an explicit memory limit: 60% of the machine (cgroup limit on the Hub) split
   across `--workers`, or `--worker-memory 3GB`; the rest is left for the main process and Jupyter.
   On a 15 GB Hub server use `--workers 3`.

   `--status` lists what the output store already holds per group (completed and partial variables)
   without reading any sources. Each group's start is logged with current memory use, and `--report`
   is rewritten after every group, so a killed run still shows where it got to.

   Filter with `--model`, `--scenario`, `--freq` (repeatable). Runs are resumable:
   finished variables are listed in each group's `complete_variables` attribute and skipped
   next time (`--overwrite` rebuilds). Each variable's first time step is range-checked
   per member to catch unit mistakes; failures are reported as `rejected` and not written.

Tests (synthetic CESM-, E3SM- and CMOR-style inputs):

```bash
python -m pytest tests -q
```

## License

This project is released under the Apache 2.0 License - see the [LICENSE](./LICENSE) file for details.
