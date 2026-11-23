"""Position of each field along the cochlea and its adult-equivalent frequency.

Place is the distance from the apex as a percentage of cochlear length. It is read from field_place.csv in the
results folder (columns field, place_pct_from_apex) when that table exists, for example from a cochlear length
measured with the Measure_line plugin in Fiji. Fields without a value there take the middle of their turn: apex 17%,
middle 50%, base 83% from the apex.

The adult-equivalent frequency uses the place-frequency map of the adult CBA/J mouse (Muller et al. 2005, Hear Res
202:63-73): distance from the base (%) = 156.5 - 82.5 log10(frequency in kHz), fitted to recordings between 10% and
90% of the length from the base. Over that span the formula gives 59.7 to 6.4 kHz; outside it the frequency is left
blank. In neonatal cochleae the frequency only names the position that will serve that frequency in the adult.
"""
import os
import numpy as np
import pandas as pd

TURN_PLACE_PCT = {"apex": 17.0, "middle": 50.0, "base": 83.0}
MAP_SPAN_FROM_BASE_PCT = (10.0, 90.0)


def adult_equivalent_khz(place_pct_from_apex):
    d = 100.0 - np.asarray(place_pct_from_apex, float)
    f = 10 ** ((156.5 - d) / 82.5)
    return np.where((d >= MAP_SPAN_FROM_BASE_PCT[0]) & (d <= MAP_SPAN_FROM_BASE_PCT[1]), f, np.nan)


def place_of_fields(fields, turns, results_folder):
    """Series of place (% from apex) indexed by field: field_place.csv where given, else the middle of the turn."""
    place = pd.Series([TURN_PLACE_PCT.get(str(t).lower(), np.nan) for t in turns], index=fields, dtype=float)
    p = os.path.join(results_folder, "field_place.csv")
    if os.path.exists(p):
        given = pd.read_csv(p).dropna(subset=["place_pct_from_apex"])
        given = given.set_index(given.field.astype(str).str.strip()).place_pct_from_apex.astype(float)
        place.update(given[given.index.isin(place.index)])
    return place
