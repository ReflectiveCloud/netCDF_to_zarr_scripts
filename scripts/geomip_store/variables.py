"""Output variable catalog and per-model-family source recipes.

Output variables use CMOR names and units, taken from the "Essential" rows of the
"DRAFT GeoMIP priority variables" sheet (Atmosphere — Monthly 2D, plus daily tas
and pr per the "atmos/2D/essential + daily T and P" size option).

A *recipe* is an ordered list of alternatives. Each alternative is a list of
(sign, source_variable) terms that are summed. The first alternative whose
source variables all exist for a given model/scenario/member wins, so a single
CAM-family table covers both CESM2 and E3SM naming.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MONTH = "month"
DAY = "day"
FREQUENCIES = (MONTH, DAY)


@dataclass(frozen=True)
class OutputVariable:
    name: str
    long_name: str
    standard_name: str
    units: str
    frequencies: tuple[str, ...]
    cell_methods: str = "time: mean"
    # Plausible physical range in the *output* units. Used as a cheap sanity
    # check on one time step so unit mistakes (fraction vs %) get caught.
    valid_range: tuple[float, float] | None = None


_M = (MONTH,)
_MD = (MONTH, DAY)
_RAD = (-5.0, 1600.0)

OUTPUT_VARIABLES: dict[str, OutputVariable] = {
    v.name: v
    for v in [
        OutputVariable("tas", "Near-surface air temperature", "air_temperature", "K", _MD, valid_range=(150, 350)),
        OutputVariable("tasmax", "Daily maximum near-surface air temperature", "air_temperature", "K", _M,
                       "time: maximum within days time: mean over days", (150, 360)),
        OutputVariable("tasmin", "Daily minimum near-surface air temperature", "air_temperature", "K", _M,
                       "time: minimum within days time: mean over days", (140, 350)),
        OutputVariable("ts", "Surface (skin) temperature", "surface_temperature", "K", _M, valid_range=(150, 360)),
        OutputVariable("pr", "Precipitation", "precipitation_flux", "kg m-2 s-1", _MD, valid_range=(-1e-6, 0.1)),
        OutputVariable("prc", "Convective precipitation", "convective_precipitation_flux", "kg m-2 s-1", _M,
                       valid_range=(-1e-6, 0.1)),
        OutputVariable("prsn", "Snowfall flux", "snowfall_flux", "kg m-2 s-1", _M, valid_range=(-1e-6, 0.1)),
        OutputVariable("ps", "Surface air pressure", "surface_air_pressure", "Pa", _M, valid_range=(3e4, 1.2e5)),
        OutputVariable("psl", "Sea level pressure", "air_pressure_at_mean_sea_level", "Pa", _M,
                       valid_range=(8e4, 1.2e5)),
        OutputVariable("uas", "Eastward near-surface wind", "eastward_wind", "m s-1", _M, valid_range=(-80, 80)),
        OutputVariable("vas", "Northward near-surface wind", "northward_wind", "m s-1", _M, valid_range=(-80, 80)),
        OutputVariable("sfcWind", "Near-surface wind speed", "wind_speed", "m s-1", _M, valid_range=(0, 80)),
        OutputVariable("hurs", "Near-surface relative humidity", "relative_humidity", "%", _M, valid_range=(0, 150)),
        OutputVariable("huss", "Near-surface specific humidity", "specific_humidity", "1", _M, valid_range=(0, 0.1)),
        OutputVariable("clt", "Total cloud cover percentage", "cloud_area_fraction", "%", _M, valid_range=(0, 100.5)),
        OutputVariable("siconca", "Sea-ice area percentage (atmospheric grid)", "sea_ice_area_fraction", "%", _M,
                       valid_range=(0, 100.5)),
        OutputVariable("rsdt", "TOA incident shortwave radiation", "toa_incoming_shortwave_flux", "W m-2", _M,
                       valid_range=_RAD),
        OutputVariable("rsut", "TOA outgoing shortwave radiation", "toa_outgoing_shortwave_flux", "W m-2", _M,
                       valid_range=_RAD),
        OutputVariable("rsds", "Surface downwelling shortwave radiation",
                       "surface_downwelling_shortwave_flux_in_air", "W m-2", _M, valid_range=_RAD),
        OutputVariable("rsutcs", "TOA outgoing clear-sky shortwave radiation",
                       "toa_outgoing_shortwave_flux_assuming_clear_sky", "W m-2", _M, valid_range=_RAD),
        OutputVariable("rsdscs", "Surface downwelling clear-sky shortwave radiation",
                       "surface_downwelling_shortwave_flux_in_air_assuming_clear_sky", "W m-2", _M, valid_range=_RAD),
        OutputVariable("rsus", "Surface upwelling shortwave radiation",
                       "surface_upwelling_shortwave_flux_in_air", "W m-2", _M, valid_range=_RAD),
        OutputVariable("rsuscs", "Surface upwelling clear-sky shortwave radiation",
                       "surface_upwelling_shortwave_flux_in_air_assuming_clear_sky", "W m-2", _M, valid_range=_RAD),
        OutputVariable("rlut", "TOA outgoing longwave radiation", "toa_outgoing_longwave_flux", "W m-2", _M,
                       valid_range=_RAD),
        OutputVariable("rlutcs", "TOA outgoing clear-sky longwave radiation",
                       "toa_outgoing_longwave_flux_assuming_clear_sky", "W m-2", _M, valid_range=_RAD),
        OutputVariable("rlds", "Surface downwelling longwave radiation",
                       "surface_downwelling_longwave_flux_in_air", "W m-2", _M, valid_range=_RAD),
        OutputVariable("rlus", "Surface upwelling longwave radiation",
                       "surface_upwelling_longwave_flux_in_air", "W m-2", _M, valid_range=_RAD),
        OutputVariable("rldscs", "Surface downwelling clear-sky longwave radiation",
                       "surface_downwelling_longwave_flux_in_air_assuming_clear_sky", "W m-2", _M, valid_range=_RAD),
        OutputVariable("od550aer", "Ambient aerosol optical thickness at 550 nm",
                       "atmosphere_optical_thickness_due_to_ambient_aerosol_particles", "1", _M,
                       valid_range=(0, 60)),
        OutputVariable("loadso4", "Load of sulfate aerosol",
                       "atmosphere_mass_content_of_sulfate_dry_aerosol_particles", "kg m-2", _M,
                       valid_range=(0, 0.05)),
    ]
}

# ---------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------

Term = tuple[str, str]  # ("+" | "-", source variable name)


@dataclass(frozen=True)
class Alternative:
    terms: tuple[Term, ...]
    comment: str = ""

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(name for _, name in self.terms)

    def describe(self) -> str:
        out = ""
        for i, (sign, name) in enumerate(self.terms):
            out += (name if i == 0 and sign == "+" else f" {sign} {name}")
        return out


def alt(expr: str, comment: str = "") -> Alternative:
    """Parse "A + B - C" into an Alternative."""
    tokens = expr.replace("+", " + ").replace("-", " - ").split()
    terms: list[Term] = []
    sign = "+"
    for tok in tokens:
        if tok in "+-":
            sign = tok
        else:
            terms.append((sign, tok))
            sign = "+"
    return Alternative(tuple(terms), comment)


# CAM-family names: CESM2 (CAM6 / WACCM6) and E3SM (EAM). Ordered by preference.
CAM_RECIPES: dict[str, list[Alternative]] = {
    "tas": [alt("TREFHT")],
    "tasmax": [
        alt("TREFMXAV", "EAM: monthly mean of daily maximum"),
        alt("TREFHTMX", "CESM TREFHTMX on a monthly tape is the maximum over the output period, "
                        "not the monthly mean of daily maxima"),
    ],
    "tasmin": [
        alt("TREFMNAV", "EAM: monthly mean of daily minimum"),
        alt("TREFHTMN", "CESM TREFHTMN on a monthly tape is the minimum over the output period, "
                        "not the monthly mean of daily minima"),
    ],
    "ts": [alt("TS")],
    "pr": [alt("PRECT"), alt("PRECC + PRECL", "pr = PRECC + PRECL")],
    "prc": [alt("PRECC")],
    "prsn": [alt("PRECSC + PRECSL", "prsn = PRECSC + PRECSL (liquid water equivalent)")],
    "ps": [alt("PS")],
    "psl": [alt("PSL")],
    # CAM/EAM U10 is a scalar speed: there is no standard 10 m wind component
    # output, so uas/vas are only filled where a model provides UAS/VAS.
    "uas": [alt("UAS")],
    "vas": [alt("VAS")],
    "sfcWind": [alt("U10")],
    "hurs": [alt("RHREFHT")],
    "huss": [alt("QREFHT")],
    "clt": [alt("CLDTOT")],
    "siconca": [alt("ICEFRAC")],
    "rsdt": [alt("SOLIN"), alt("FSNTOA + FSUTOA", "rsdt = FSNTOA + FSUTOA")],
    "rsut": [alt("FSUTOA"), alt("SOLIN - FSNTOA", "rsut = SOLIN - FSNTOA")],
    "rsds": [alt("FSDS")],
    "rsutcs": [
        alt("FSUTOAC"),
        alt("SOLIN - FSNTOAC", "rsutcs = SOLIN - FSNTOAC"),
        alt("FSNTOA + FSUTOA - FSNTOAC", "rsutcs = (FSNTOA + FSUTOA) - FSNTOAC, using SOLIN = FSNTOA + FSUTOA"),
    ],
    "rsdscs": [alt("FSDSC")],
    "rsus": [alt("FSDS - FSNS", "rsus = FSDS - FSNS")],
    "rsuscs": [alt("FSDSC - FSNSC", "rsuscs = FSDSC - FSNSC")],
    "rlut": [alt("FLUT")],
    "rlutcs": [alt("FLUTC")],
    "rlds": [alt("FLDS")],
    "rlus": [alt("FLDS + FLNS", "rlus = FLDS + FLNS")],
    "rldscs": [alt("FLDSC")],
    "od550aer": [
        alt("AODVISdn", "CESM AODVISdn: day+night aerosol optical depth at 550 nm"),
        alt("AODVIS", "Aerosol optical depth at 550 nm (AODVIS)"),
    ],
    "loadso4": [alt("BURDENSO4dn"), alt("BURDENSO4")],
}

# Daily recipes differ only where a daily tape uses other names (none so far).
CAM_DAILY_RECIPES: dict[str, list[Alternative]] = {
    "tas": CAM_RECIPES["tas"],
    "pr": CAM_RECIPES["pr"],
}

# CMOR-named sources (MIROC-ES2H, UKESM1 CMORised output): identity mapping.
CMOR_RECIPES: dict[str, list[Alternative]] = {name: [alt(name)] for name in OUTPUT_VARIABLES}

RECIPE_FAMILIES = {
    "cam": {MONTH: CAM_RECIPES, DAY: CAM_DAILY_RECIPES},
    "cmor": {MONTH: CMOR_RECIPES, DAY: {k: CMOR_RECIPES[k] for k in ("tas", "pr")}},
}

# Recipes whose alternatives are the same physical quantity, so different
# members of one model/scenario may use different ones (e.g. PRECT on one
# member, PRECC + PRECL on another). Others differ in definition (tasmax:
# TREFMXAV is a mean of daily maxima, TREFHTMX the monthly maximum; od550aer:
# AODVISdn is day+night, AODVIS daytime only) and must match across members.
MIXABLE_ACROSS_MEMBERS = {"pr", "rsdt", "rsut", "rsutcs"}

# Daily output is limited to tas + pr ("daily T and P").
DAILY_VARIABLES = ("tas", "pr")


@dataclass
class Recipe:
    """Resolved recipe for one output variable on one model/frequency."""

    output: OutputVariable
    alternatives: list[Alternative] = field(default_factory=list)
    unavailable: str = ""  # why this model can't provide the variable


def recipes_for(family: str, freq: str, extra: dict[str, list[str]] | None = None,
                override: dict[str, str | list] | None = None) -> dict[str, Recipe]:
    """Recipes for a model family at a frequency.

    ``extra`` maps output name -> list of expressions to try *after* the family
    defaults (e.g. MIROC's ``{"od550aer": ["AOD550nm"]}``): a CMOR-named file wins
    where an upload has one, the alias covers uploads that don't.

    ``override`` *replaces* the family recipe: output name -> list of
    expressions or ``[expression, comment]`` pairs (the comment goes into the
    variable's ``comment`` attribute), or a string giving the reason the model
    can't provide the variable at all.
    """
    base = RECIPE_FAMILIES[family][freq]
    names = DAILY_VARIABLES if freq == DAY else tuple(OUTPUT_VARIABLES)
    out: dict[str, Recipe] = {}
    for name in names:
        if override and name in override:
            entry = override[name]
            if isinstance(entry, str):
                out[name] = Recipe(OUTPUT_VARIABLES[name], [], unavailable=entry)
            else:
                out[name] = Recipe(OUTPUT_VARIABLES[name],
                                   [alt(e) if isinstance(e, str) else alt(*e) for e in entry])
            continue
        alts = list(base.get(name, [])) + [alt(e) for e in (extra or {}).get(name, [])]
        out[name] = Recipe(OUTPUT_VARIABLES[name], alts)
    return out


def override_expressions(override: dict[str, str | list] | None) -> list[str]:
    """Expressions in a model's ``recipes`` override (for listing source names)."""
    return [e if isinstance(e, str) else e[0]
            for entry in (override or {}).values() if not isinstance(entry, str) for e in entry]
