"""Read an explicitly bounded CAMELS slice from verified local CHIRPS-GEFS blocks.

Unlike the original study's reader, station mapping uses the complete basin
coordinate rather than a hard-coded, previously selected study subset. No
network access or whole-time-axis numerical decompression is performed here.
"""
import gc
from pathlib import Path

import numpy as np

from .io import read_json, sha256, source_record
from .raw_inputs import BloscItems


def read_weather_slice(sites, start, stop, *, cache, metadata_path, audit_path,
                       source_root, check=None):
    from numcodecs import blosc
    blosc.set_nthreads(1)
    cache, metadata_path, audit_path, root = map(Path, (cache, metadata_path, audit_path, source_root))
    check = check or (lambda: None)
    if not sites or len(set(sites)) != len(sites):
        raise ValueError("A nonempty unique station order is required")
    first, last = np.datetime64(start, "D"), np.datetime64(stop, "D")
    if np.isnat(first) or np.isnat(last) or first >= last:
        raise ValueError("Invalid declared forecast-origin interval")
    audit = read_json(audit_path)
    if sha256(metadata_path) != audit["metadata_sha256"]:
        raise ValueError("Weather metadata identity changed")
    metadata = read_json(metadata_path)["metadata"]
    spec = metadata["chirpsgefs_precipitation/.zarray"]
    if (spec["shape"] != [18655, 8797, 16] or spec["chunks"] != [128, 8797, 16]
            or spec["dtype"] != "<f4" or spec["order"] != "C" or spec["filters"]):
        raise ValueError("Unexpected weather layout")
    if metadata["chirpsgefs_precipitation/.zattrs"]["_ARRAY_DIMENSIONS"] != ["basin", "date", "lead_time"]:
        raise ValueError("Unexpected weather dimensions")
    sources = [source_record(metadata_path, root), source_record(audit_path, root)]
    known = {record["path"]: record for record in audit["coordinate_sources"]}

    def coordinate(name):
        rule = metadata[name + "/.zarray"]
        parts = []
        for i in range((rule["shape"][0] + rule["chunks"][0] - 1) // rule["chunks"][0]):
            path = cache / "coordinates" / f"{name}-{i}.bin"
            if sha256(path) != known[str(path.relative_to(root))]["sha256"]:
                raise ValueError("Coordinate identity changed")
            sources.append(source_record(path, root))
            parts.append(np.frombuffer(blosc.decompress(path.read_bytes()), dtype=rule["dtype"]))
        values = np.concatenate(parts)[:rule["shape"][0]]
        if len(np.unique(values)) != len(values):
            raise ValueError("Duplicate coordinate")
        return values

    basins, offsets, leads = [coordinate(name) for name in ("basin", "date", "lead_time")]
    if not np.array_equal(leads, np.arange(1, 17)):
        raise ValueError("Unexpected forecast leads")
    epoch = np.datetime64(metadata["date/.zattrs"]["units"].removeprefix("days since "))
    dates = epoch + offsets.astype("timedelta64[D]")
    take = np.flatnonzero((dates >= first) & (dates < last))
    if not np.array_equal(dates[take], np.arange(first, last)):
        raise ValueError("Forecast-origin calendar is incomplete or unordered")
    lookup = {str(value): i for i, value in enumerate(basins)}
    try:
        mapping = {site: lookup["camels_" + site] for site in sites}
    except KeyError as error:
        raise ValueError("Station absent from the complete weather coordinate") from error
    rain = np.empty((len(sites), len(take), 16), dtype=np.float32)
    extractions = []
    for chunk in sorted({i // 128 for i in mapping.values()}):
        path = cache / "chunks" / f"{chunk}.0.0.blosc"
        receipt_path = path.with_suffix(".fetch.json")
        receipt = read_json(receipt_path)
        if sha256(path) != receipt["sha256"]:
            raise ValueError("Weather block identity changed")
        sources.extend((source_record(path, root), source_record(receipt_path, root)))
        encoded = path.read_bytes()
        reader = BloscItems(encoded, audit["bytes_per_uncompressed_chunk"])
        for i, site in enumerate(sites):
            if mapping[site] // 128 != chunk:
                continue
            local = mapping[site] % 128
            begin = (local * len(dates) + int(take[0])) * 16
            rain[i] = reader.extract(begin, len(take) * 16).reshape(len(take), 16)
            for j in (0, len(take) // 2, len(take) - 1):
                if not np.array_equal(reader.extract(begin + j * 16, 16), rain[i, j], equal_nan=True):
                    raise ValueError("Partial row extraction disagrees with slice")
            extractions.append(dict(site=site, basin_index=mapping[site], chunk=chunk, local_row=local,
                first_item=begin, count=len(take) * 16, first_date=str(dates[take[0]]), last_date=str(dates[take[-1]])))
            check()
        del encoded, reader
        gc.collect()
    # Missing and invalid weather rows are retained for common paired-date QC.
    # Silently replacing these values would alter the cohort's data conditions.
    return dict(sites=np.array(sites), dates=dates[take], leads=leads, precipitation=rain), sources, extractions
