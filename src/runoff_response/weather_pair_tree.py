"""Ordinary residual-tree inputs with explicitly timed paired-weather state."""
import numpy as np

from . import component_tree

HALF_LIVES = (7., 30., 90.)
REPRESENTATIONS = ("paired", "signed")
SUPPORTS = ("earliest", "q_timing")


def features(ds, bank, scales, target, weather, *, support, representation, half_life_days, check=None):
    """Append weather columns without changing the original row or target rules."""
    if target not in (0, 1) or support not in SUPPORTS or representation not in REPRESENTATIONS:
        raise ValueError("Undeclared weather-tree endpoint, support, or representation")
    if half_life_days not in HALF_LIVES:
        raise ValueError("The weather-tree experiment requires a declared half-life")
    old, names = component_tree.features(ds, bank, scales, target)
    extra, weather_names = weather.features(ds, lead=(1, 7)[target], support=support,
        representation=representation, half_life_days=half_life_days, check=check)
    if extra.shape[0] != old.shape[0] or len(extra) != len(ds["issue"]):
        raise ValueError("Weather and ordinary tree rows differ")
    x = np.concatenate((old, extra), axis=1)
    if not np.isfinite(x).all() or len(set(names + weather_names)) != x.shape[1]:
        raise ValueError("Invalid or ambiguous weather-tree columns")
    if check is not None:
        check()
    return x, names + weather_names
