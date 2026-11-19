"""Join source-checked saved weather states to an existing prediction grid."""
from dataclasses import fields
from pathlib import Path

import numpy as np

from .io import load_npz, read_json, sha256, verify_records
from .mature_weather import WeatherContext, mature_weather_context
from .weather_pair_features import paired_weather_features


class MatureWeatherInputs:
    """Read-only feature routing; neither labels nor label validity are inputs.

    A caller supplies the workspace used by the source records, the completed
    preparation directory, its input lock, and the intended station order.
    Existing query rows are retained, including repeats and arbitrary ordering.
    """

    def __init__(self, directory, *, workspace, input_lock, sites):
        self.directory, self.workspace = Path(directory).resolve(), Path(workspace).resolve()
        self.sites = tuple(sites)
        if (not self.sites or len(set(self.sites)) != len(self.sites)
                or any(not isinstance(s, str) or len(s) != 8 or not s.isdigit() for s in self.sites)):
            raise ValueError("Require the explicit unique CAMELS station order")
        self.report = read_json(self.directory / "report.json")
        if (self.report["status"] != "completed"
                or tuple(self.report["configuration"]["sites"]) != self.sites
                or self.report["source_lock_sha256"] != sha256(input_lock)):
            raise ValueError("Weather preparation, cohort, and input lock do not match")
        lock = read_json(input_lock)
        verify_records(lock["sources"], self.workspace)
        self.records = {r["path"]: r for r in self.report["output_records"]}
        if len(self.records) != len(self.report["output_records"]):
            raise ValueError("Duplicate prepared-output identities")
        self.weather = self._read(self.directory / "weather.npz")
        self.reference = self._read(self.directory / "reference.npz")
        for value in (self.weather, self.reference):
            np.testing.assert_array_equal(value["sites"], self.sites)
        np.testing.assert_array_equal(self.weather["leads"], np.arange(1, 17))
        if (self.weather["precipitation"].shape != (len(self.sites), len(self.weather["dates"]), 16)
                or self.reference["precipitation"].shape != (len(self.sites), len(self.reference["dates"]))):
            raise ValueError("Prepared source arrays have incompatible station/date dimensions")

    def _record(self, path):
        key = str(Path(path).resolve().relative_to(self.workspace))
        if key not in self.records:
            raise ValueError(f"Unbound prepared weather output: {key}")
        verify_records([self.records[key]], self.workspace)

    def _read(self, path):
        self._record(path)
        return load_npz(path)

    def features(self, queries, *, lead, support, representation, half_life_days=None, check=None):
        """Return columns aligned only to issue and site_index fields.

        With no half-life override, use the checked, saved preparation state.
        An explicit half-life regenerates states from the same archived rain,
        using only the existing query calendar and the same release rules.
        It does not fit a window or inspect a response/selection score.
        """
        if lead not in (1, 7) or support not in ("earliest", "q_timing"):
            raise ValueError("Require an explicit endpoint and weather support regime")
        issue = np.asarray(queries["issue"])
        site_index = np.asarray(queries["site_index"])
        if (issue.ndim != 1 or not len(issue) or issue.dtype.kind != "M" or np.isnat(issue).any()
                or not np.array_equal(issue, issue.astype("datetime64[D]"))
                or site_index.shape != issue.shape or site_index.dtype.kind not in "iu"
                or (site_index < 0).any() or (site_index >= len(self.sites)).any()):
            raise ValueError("Queries need valid day and station identities")
        prefix = "native" if support == "earliest" else f"q{lead}_timing"
        positions = np.arange(1, lead + 4)
        result = np.empty((len(issue), len(positions) * 9), dtype=np.float64)
        names = None
        for index in np.unique(site_index):
            index = int(index)
            rows = np.flatnonzero(site_index == index)
            days, inverse = np.unique(issue[rows], return_inverse=True)
            path = self.directory / "contexts" / f"{self.sites[index]}.npz"
            self._record(path)
            with np.load(path, allow_pickle=False) as archive:
                saved = {f.name: archive[prefix + "__" + f.name] for f in fields(WeatherContext)}
            dates = saved["issue"]
            if (dates.dtype.kind != "M" or dates.ndim != 1 or np.isnat(dates).any()
                    or not len(dates) or np.any(np.diff(dates) <= np.timedelta64(0, "D"))):
                raise ValueError("Prepared weather query calendar is invalid")
            take = np.searchsorted(dates, days)
            if (take >= len(dates)).any() or not np.array_equal(dates[take], days):
                raise ValueError("A requested prediction date has no saved weather state")
            if not np.array_equal(saved["positions"][:len(positions)], positions):
                raise ValueError("Saved weather positions do not match the requested endpoint")
            if half_life_days is None:
                values = {"issue": days, "positions": positions}
                values.update({f.name: saved[f.name][take, :len(positions)] for f in fields(WeatherContext)
                               if f.name not in ("issue", "positions")})
                context = WeatherContext(**values)
            else:
                configuration = self.report["configuration"]
                # Follow the preparation's missing-value policy; the raw cache
                # remains unchanged, including its originally recorded sentinels.
                forecast = self.weather["precipitation"][index].astype(np.float64)
                forecast[np.isfinite(forecast) & (forecast < 0)] = np.nan
                extra = None if support == "earliest" else np.maximum(lead + 2 - positions, 0)
                context = mature_weather_context(self.weather["dates"], forecast, self.reference["dates"],
                    self.reference["precipitation"][index], days, positions=positions,
                    half_life_days=half_life_days, reference_delay_days=configuration["reference_delay_days"],
                    forecast_delivery_days=configuration["forecast_delivery_days"], extra_delay_days=extra,
                    check=check)
            x, columns = paired_weather_features(context, self.weather["dates"], self.weather["precipitation"][index],
                self.reference["dates"], self.reference["precipitation"][index], representation=representation)
            if names is not None and names != columns:
                raise ValueError("Weather columns differ across stations")
            names = columns
            result[rows] = x[inverse]
            if check is not None:
                check()
        if not np.isfinite(result).all():
            raise ValueError("The weather input join introduced nonfinite features")
        return result, names
