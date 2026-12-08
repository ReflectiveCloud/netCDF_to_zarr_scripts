Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

[VERSION]

Fixed

- `geomip_store.locate`: UKESM run IDs (e.g. `u-dp691`) in file names are now wildcards in path
  templates. Each member has its own run ID, so templates matched only the member they were built
  from, and UKESM1-1 G6-1.5K-SAI r2/r3 (and two SSP2-4.5 r2 variables) were written as all-NaN

Added

- Jupyter Notebook for GeoMIP conversions
- `scripts/geomip_store`: builds the comprehensive GeoMIP zarr store
  (`<model>/<scenario>/atmos_2d/<month|day>/<variable>`) with CMOR-named essential
  variables, and E3SM regridding from ne30pg2 to 1x1 degree
- `geomip_store.locate`: crawls the Cloud Hub bucket and reports which models/scenarios/members/
  variables the store needs are present, with path templates for `config.py`
- Builder reads remote CDF-5 files (via a temporary local copy) and per-variable zarr stores,
  and regrids E3SM only when data is on the unstructured `ncol` grid
- Shorter members/variables are NaN-padded to the group's full time axis, with a `missing_data`
  attribute; CESM/E3SM daily initial-state records are dropped; a member that can't be read
  is left empty instead of dropping the variable
- Staggered-grid variables (UKESM winds) are interpolated to the group's grid, and no write can
  replace a group's existing lat/lon
- `--status` lists what the store holds; memory is logged every minute and the report is saved after
  each group; E3SM regridding works through time steps in slices (~130 MB instead of ~850 MB per task)
- Remote netCDF3 files over 256 MB are downloaded instead of streamed (scipy loads streamed files
  whole); dask workers are restarted at their memory limit instead of pausing indefinitely; the
  minute-by-minute log shows dask task progress
- Sorting, de-duplicating and padding the time axis use slices and NaN blocks instead of dask fancy
  indexing, which split long daily axes into tiny pieces (200k+ tasks per variable); task counts are logged
- Resuming reads the stored time axis as cftime (proleptic_gregorian groups failed to resume); netCDF
  default fill values (9.97e36) are masked; files holding mean/max/min versions of a field use the mean
- Groups whose first member starts late keep the variable name when NaN-padded (CESM2-CAM
  G6-1.5K-MCB failed with `KeyError('tas')`); encodings carried from zarr v2 sources (Blosc) are
  dropped before writing to zarr v3
- Per-model and per-scenario `recipes` override in `config.py` (replaces the family recipe, or marks
  a variable unavailable with a reason). MIROC's SAI, HiLLA, SAI-End and 0.5K-SAI uploads hold net
  shortwave, positive up, in their `rsdt`/`rsutcs`/`rsdscs` files: `rsdt` and `rsutcs` are derived with
  `rsut`, `rsdscs` is reported missing (needs `rsuscs`). The MCB upload is correct; MIROC SSP2-4.5's
  default monthly path now points at its baseline files
- With several path templates, each variable comes from the first template that has it (overlapping
  uploads are never mixed); the locator keeps every template that adds variables (UKESM HiLLA's
  `ap5`/`apj` streams, MIROC's baseline split across uploads) instead of only non-overlapping ones
- `monthly_from_daily` model option: E3SMv2 monthly `pr` (no PRECL/PRECT in its monthly upload) is the
  monthly mean of the store's daily `pr`; months with any missing day are left empty
- `continue_from` scenario option: later years from another upload, read with their own recipes and
  range-checked separately. MIROC SSP2-4.5 now runs to 2099 (2085-2099 from the SAI-TRM upload's
  baseline files; `rsdscs` and variables that upload lacks end in 2084, noted in `missing_data`)
- Monthly stamps are put at mid-month when read (MIROC's Mon table and float-rounded stamps missed the
  axis by seconds to days); resumed groups match new data to their stored stamps by calendar month;
  the alignment check compares with the frequency's real step (an even interleave slipped past it)
- Aliases are tried after the CMOR name, so a correctly named file wins (MIROC psl/od550aer came from
  the Mon table's SLP/AOD550nm once that folder was found). MIROC's `od550aer` <- `AOD550nm` alias is
  removed: that field is the SAI-injected aerosol only, not total aerosol optical depth
- `scripts/GeoMIP_store_explore.ipynb`: prints the store's metadata, lists every group (members, time
  span, grid, variables) with a variable-availability matrix, and computes a global-mean annual `tas`
  for SAI against SSP2-4.5
- Synthetic end-to-end tests in `tests/`

Removed

- 
- 