"""Read physical reference rain without parsing runoff or future rain values."""
from pathlib import Path

import numpy as np


def read_reference_rain(path, start, stop):
    """Read CAMELS daily precipitation on the declared half-open date interval.

    This follows the existing CAMELS precipitation QC: finite, nonnegative
    values are retained; negative sentinels, nonfinite values, and missing
    rows stay missing. Other numerical weather columns and Q are not parsed.
    The file's nominal date is preserved; no UTC interpretation is inferred.
    """
    start, stop = np.datetime64(start, "D"), np.datetime64(stop, "D")
    if np.isnat(start) or np.isnat(stop) or start >= stop:
        raise ValueError("Require a nonempty explicit reference interval")
    dates = np.arange(start, stop)
    rain = np.full(len(dates), np.nan, dtype=np.float64)
    seen = np.zeros(len(dates), dtype=bool)
    negative = nonfinite = 0
    previous = None
    nominal_hour = None
    with Path(path).open() as stream:
        headers = [next(stream).strip() for _ in range(3)]
        columns = next(stream).split()
        if columns[:4] != ["Year", "Mnth", "Day", "Hr"] or columns[5:6] != ["prcp(mm/day)"]:
            raise ValueError("Unexpected CAMELS forcing date or precipitation header")
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            date = np.datetime64(f"{int(fields[0]):04}-{int(fields[1]):02}-{int(fields[2]):02}", "D")
            if previous is not None and date <= previous:
                raise ValueError("Reference dates must be unique and increasing")
            previous = date
            if date < start:
                continue
            if date >= stop:
                break
            # The package README describes Hr=0, but the source-verified
            # daily Daymet files used here have Hr=12 on every dated row.
            # Preserve the nominal date; neither label establishes UTC timing.
            if len(fields) != len(columns) or fields[3] not in ("0", "00", "12"):
                raise ValueError("Unexpected daily reference row layout")
            hour = int(fields[3])
            if nominal_hour is not None and hour != nominal_hour:
                raise ValueError("Daily reference nominal hour changes within the interval")
            nominal_hour = hour
            i = int((date - start).astype(int))
            value = float(fields[5])
            seen[i] = True
            if not np.isfinite(value):
                nonfinite += 1
            elif value < 0:
                negative += 1
            else:
                rain[i] = value
    return dates, rain, dict(
        start=str(start), stop_exclusive=str(stop), units="mm/day",
        nominal_file_dates=True, nominal_hour=nominal_hour,
        hour_is_not_a_release_time=True, utc_day_boundary_verified=False,
        file_header_lines=headers, present_rows=int(seen.sum()),
        missing_rows=int((~seen).sum()), negative_values=negative,
        nonfinite_values=nonfinite, valid_values=int(np.isfinite(rain).sum()),
        zero_values=int((rain == 0).sum()),
        numerical_precipitation_outside_interval_read=False,
        runoff_or_temperature_values_read=False,
    )
