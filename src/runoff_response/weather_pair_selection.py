"""Symmetric selection of a complete weather-tree grid and matched panel.

The caller is responsible for supplying the source-locked 2008 selection
scores. This module validates opportunity identities, not their data origin.
"""
from itertools import product
import math

from .component_tree import program_stages
from .weather_pair_tree import HALF_LIVES, REPRESENTATIONS, SUPPORTS


def select(rows):
    """Select raw-tree risk first; break exact ties by smaller stage, then H.

    The independent panel selects one H/stage per lead and feature family.
    The common panel minimizes the equal mean of four family scores at each
    lead, giving all four families that same H/stage for matched comparisons.
    Calibration and mixture choice take place separately after this step.
    """
    stages = program_stages("R_tree")
    expected = set(product((1, 7), SUPPORTS, REPRESENTATIONS, HALF_LIVES, stages))
    lookup = {}
    for row in rows:
        key = tuple(row[k] for k in ("lead", "support", "representation", "half_life_days", "iterations"))
        if key not in expected or key in lookup:
            raise ValueError("Unknown or duplicate weather-tree candidate identity")
        value = float(row["score"])
        if not math.isfinite(value):
            raise ValueError("Selection requires finite raw-tree basin log RMSE")
        lookup[key] = value
    if set(lookup) != expected:
        raise ValueError("Selection requires every declared endpoint candidate")
    independent, common = {}, {}
    for lead in (1, 7):
        independent[str(lead)] = {}
        for support, representation in product(SUPPORTS, REPRESENTATIONS):
            menu = [dict(half_life_days=half_life, iterations=stage,
                         score=lookup[lead, support, representation, half_life, stage])
                    for half_life, stage in product(HALF_LIVES, stages)]
            chosen = min(menu, key=lambda r: (r["score"], r["iterations"], r["half_life_days"]))
            independent[str(lead)][f"{support}-{representation}"] = {**chosen, "menu": menu}
        menu = []
        for half_life, stage in product(HALF_LIVES, stages):
            values = [lookup[lead, support, representation, half_life, stage]
                      for support, representation in product(SUPPORTS, REPRESENTATIONS)]
            menu.append(dict(half_life_days=half_life, iterations=stage,
                             score=math.fsum(values) / len(values), family_scores=values))
        chosen = min(menu, key=lambda r: (r["score"], r["iterations"], r["half_life_days"]))
        common[str(lead)] = {**chosen, "menu": menu}
    return dict(independent=independent, common=common, endpoint_candidates=len(lookup),
        stage_choices=len(stages), families=[f"{s}-{r}" for s, r in product(SUPPORTS, REPRESENTATIONS)],
        criterion="raw nonnegative Q, equal-basin mean log RMSE per endpoint",
        common_criterion="equal arithmetic mean of the four family log RMSE scores at one H/stage",
        tie_rule="smaller iteration, then smaller half-life", required_score_period="2008; verified by caller",
        no_calibration_or_mixture_selection_in_this_step=True)
