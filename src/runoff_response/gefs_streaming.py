"""Small bounded HTTP ranges and release-after-extraction GRIB decoding."""
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

import numpy as np

from .io import sha256, timestamp, write_json

MEMBERS = ("c00", "p01", "p02", "p03", "p04")
VARIABLES = {"apcp_sfc": ("APCP", "surface", "acc", 1, 8, 1),
             "tmin_2m": ("TMIN", "2 m above ground", "min", 0, 5, 3),
             "tmax_2m": ("TMAX", "2 m above ground", "max", 0, 4, 2)}
GRID_KEYS = ("gridType", "Ni", "Nj", "numberOfDataPoints", "iScansNegatively", "jScansPositively",
    "jPointsAreConsecutive", "alternativeRowScanning", "latitudeOfFirstGridPointInDegrees",
    "longitudeOfFirstGridPointInDegrees", "latitudeOfLastGridPointInDegrees", "longitudeOfLastGridPointInDegrees",
    "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees", "shapeOfTheEarth", "radius")
META_KEYS = ("edition", "dataDate", "dataTime", "discipline", "parameterCategory", "parameterNumber",
    "shortName", "name", "units", "typeOfLevel", "level", "typeOfEnsembleForecast", "perturbationNumber",
    "numberOfForecastsInEnsemble", "productDefinitionTemplateNumber", "stepType", "startStep", "endStep",
    "stepUnits", "validityDate", "validityTime", "bitmapPresent", "numberOfMissing", "packingType",
    "typeOfStatisticalProcessing", "lengthOfTimeRange", "indicatorOfUnitForTimeRange")+GRID_KEYS


def parse_index(text, origin, member, variable, total_size):
    expected = VARIABLES[variable][:3]
    rows = []
    for line in text.splitlines():
        match = re.fullmatch(r"(\d+):(\d+):d=(\d+):([^:]+):([^:]+):(\d+)-(\d+) hour (acc|min|max) fcst:ENS=(.+)", line)
        if match is None:
            raise ValueError("Unrecognized GRIB index row")
        number, offset, date, field, level, start, end, op, role = match.groups()
        if date != origin or (field, level, op) != expected:
            raise ValueError("The index variable, level, operator or origin changed")
        if role != ("low-res ctl" if member == "c00" else "+"+str(int(member[1:]))):
            raise ValueError("Index ensemble role changed")
        rows.append(dict(number=int(number), offset=int(offset), start_hour=int(start), end_hour=int(end)))
    if len(rows) != 80 or [v["number"] for v in rows] != list(range(1,81)):
        raise ValueError("The reviewed first-ten-day message inventory changed")
    for i,row in enumerate(rows):
        end = rows[i+1]["offset"] if i+1 < len(rows) else total_size
        row.update(end_inclusive=end-1, bytes=end-row["offset"])
        if row["bytes"] <= 16:
            raise ValueError("An index message range is invalid")
    return rows


class HttpRanges:
    """At most two callers; reserve the largest possible response before dispatch."""
    def __init__(self, root, maximum_bytes=1_000_000_000, deadline=None):
        self.root = Path(root)
        self.maximum = maximum_bytes
        self.deadline = deadline
        self.lock = threading.Lock()
        self.reserved = 0
        self.receipts = [json.loads(p.read_text()) for p in self.root.rglob("attempt-*.json")] if self.root.exists() else []
        self.charged = sum(r["charged_http_bytes"] for r in self.receipts)

    def _contract(self, receipt, job):
        first, last = job["range"]
        fields = receipt.get("curl", {})
        expected = f"bytes {first}-{last}/{job['object_size_bytes']}"
        return (receipt.get("returncode") == 0 and fields.get("http_code") == 206
            and fields.get("url_effective") == job["url"] and receipt.get("requested_url") == job["url"]
            and receipt.get("etag") == job["etag"] and receipt.get("content_range") == expected
            and receipt.get("body_bytes") == last-first+1 and receipt.get("range") == list(job["range"]))

    def fetch(self, job):
        directory = self.root / job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        existing = sorted(directory.glob("attempt-*.json"))
        for path in existing:
            old = json.loads(path.read_text())
            payload = directory / old["body_file"]
            if old.get("committed") and self._contract(old, job) and payload.exists() and sha256(payload) == old["body_sha256"]:
                return dict(old, payload_path=str(payload), cache_reused=True)
        if len(existing) >= 2:
            raise RuntimeError("This range exhausted its one permitted retry")
        executable = shutil.which("curl")
        if executable is None:
            raise RuntimeError("Install curl and make it available on PATH to fetch GEFS ranges")
        for attempt in range(len(existing)+1, 3):
            timeout = 45 if self.deadline is None else min(45, self.deadline-time.monotonic()-3)
            if timeout < 1:
                raise RuntimeError("No request fits within the remaining run time")
            length = job["range"][1]-job["range"][0]+1
            reservation = length+65_536
            with self.lock:
                if self.charged+self.reserved+reservation > self.maximum:
                    raise RuntimeError("The cumulative HTTP transfer allocation would be exceeded")
                self.reserved += reservation
            prefix = directory / f"attempt-{attempt:02d}"
            body, headers, receipt_path = prefix.with_suffix(".body"), prefix.with_suffix(".headers"), prefix.with_suffix(".json")
            if body.exists() or headers.exists() or receipt_path.exists():
                raise RuntimeError("Keep an incomplete request intact; recover under a new attempt")
            command = [executable, "--disable", "--location", "--max-redirs", "3", "--silent", "--show-error",
                "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "15", "--max-time", str(timeout),
                "--max-filesize", str(length), "--range", f"{job['range'][0]}-{job['range'][1]}",
                "--header", "If-Match: "+job["etag"], "--dump-header", str(headers), "--output", str(body),
                "--write-out", "%{json}", job["url"]]
            start = time.monotonic()
            error, returncode, fields = "", -1, {}
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=timeout+2)
                returncode, error = result.returncode, result.stderr
                fields = json.loads(result.stdout) if result.stdout.strip() else {}
            except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                error = repr(exc)
            text = headers.read_text(errors="replace") if headers.exists() else ""
            etags = re.findall(r"(?im)^etag:\s*(.+)$",text)
            ranges = re.findall(r"(?im)^content-range:\s*(.+)$",text)
            nbody = body.stat().st_size if body.exists() else 0
            charged = max(nbody, int(fields.get("size_download",0)))+max(headers.stat().st_size if headers.exists() else 0, int(fields.get("size_header",0)))
            kept = {k:fields.get(k) for k in ("http_code","url_effective","size_download","size_header","time_total",
                "time_starttransfer","time_connect","time_appconnect","speed_download","num_connects")}
            receipt = dict(created_utc=timestamp(), committed=False, request_id=job["id"], requested_url=job["url"], range=list(job["range"]),
                expected_etag=job["etag"], expected_object_bytes=job["object_size_bytes"], returncode=returncode,
                error=error.strip(), curl=kept, body_file=body.name, body_bytes=nbody,
                body_sha256=sha256(body) if body.exists() else None,
                etag=etags[-1].strip() if etags else None, content_range=ranges[-1].strip() if ranges else None,
                charged_http_bytes=charged, seconds=time.monotonic()-start, tls_verified=True, cache_reused=False)
            receipt["committed"] = bool(self._contract(receipt, job) and nbody <= length)
            write_json(receipt_path,receipt)
            with self.lock:
                self.charged += charged
                self.reserved -= reservation
                self.receipts.append(receipt)
            if self.charged > self.maximum:
                raise RuntimeError("Recorded transfer crossed its allocation")
            if receipt["committed"]:
                return dict(receipt,payload_path=str(body))
        raise RuntimeError("Two range attempts failed; their receipts and any payloads are retained")


def decode(ec, blob, origin, member, variable, row, indices, verify_grid=False):
    if len(blob) != row["bytes"] or blob[:4] != b"GRIB" or blob[7] != 2 or blob[-4:] != b"7777":
        raise ValueError("The requested range is not a complete GRIB2 message")
    if int.from_bytes(blob[8:16],"big") != len(blob):
        raise ValueError("GRIB Section 0 length differs from the index range")
    handle = ec.codes_new_from_message(blob)
    field = None
    try:
        meta = {key:ec.codes_get(handle,key) for key in META_KEYS}
        _,_,op,category,number,stat = VARIABLES[variable]
        expected_level = ("surface",0) if variable == "apcp_sfc" else ("heightAboveGround",2)
        if (meta["edition"],meta["dataDate"],meta["dataTime"]) != (2,int(origin[:8]),0):
            raise ValueError("Message origin changed")
        if (meta["discipline"],meta["parameterCategory"],meta["parameterNumber"]) != (0,category,number):
            raise ValueError("Message parameter changed")
        if (meta["typeOfLevel"],meta["level"]) != expected_level:
            raise ValueError("Message level changed")
        if meta["units"] != ("kg m**-2" if variable == "apcp_sfc" else "K"):
            raise ValueError("Message unit changed")
        if (meta["startStep"],meta["endStep"],meta["stepUnits"]) != (row["start_hour"],row["end_hour"],1):
            raise ValueError("Message time interval changed")
        if meta["stepType"] != ("accum" if op == "acc" else op):
            raise ValueError("Message statistical operator changed")
        if (meta["typeOfStatisticalProcessing"],meta["lengthOfTimeRange"],meta["indicatorOfUnitForTimeRange"]) != (stat,6,1):
            raise ValueError("Message statistical period changed")
        end = datetime.strptime(origin,"%Y%m%d%H")+timedelta(hours=row["end_hour"])
        if (meta["validityDate"],meta["validityTime"]) != (int(end.strftime("%Y%m%d")),100*end.hour):
            raise ValueError("Message end validity changed")
        if (meta["perturbationNumber"],meta["typeOfEnsembleForecast"]) != (int(member[1:]),1 if member == "c00" else 3):
            raise ValueError("Message ensemble member changed")
        if (meta["gridType"],meta["Ni"],meta["Nj"],meta["numberOfDataPoints"],meta["radius"]) != ("regular_ll",1440,721,1038240,6371229):
            raise ValueError("The geometry-weight grid identity changed")
        if any(meta[k] != 0 for k in ("iScansNegatively","jScansPositively","jPointsAreConsecutive","alternativeRowScanning","numberOfMissing")):
            raise ValueError("Grid scan or missing-value inventory changed")
        if tuple(meta[k] for k in ("latitudeOfFirstGridPointInDegrees","longitudeOfFirstGridPointInDegrees",
            "latitudeOfLastGridPointInDegrees","longitudeOfLastGridPointInDegrees",
            "iDirectionIncrementInDegrees","jDirectionIncrementInDegrees")) != (90,0,-90,359.75,.25,.25):
            raise ValueError("Grid coordinate convention changed")
        if verify_grid:
            grid_index = np.arange(1038240)
            lat,lon = ec.codes_get_array(handle,"latitudes"),ec.codes_get_array(handle,"longitudes")
            np.testing.assert_array_equal(lat,90-.25*(grid_index//1440))
            np.testing.assert_array_equal(lon,.25*(grid_index%1440))
            del lat,lon,grid_index
        field = ec.codes_get_values(handle)
        if field.shape != (1038240,) or not np.isfinite(field).all() or np.any(field < 0):
            raise ValueError("The decoded P or Kelvin field is invalid")
        selected = field[indices].copy()
        elements = ec.codes_get_elements(handle,"values",indices.tolist())
        np.testing.assert_array_equal(selected,elements)
        return selected, dict(metadata=meta, raw_message_sha256=hashlib.sha256(blob).hexdigest(),
            selected_grid_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),global_minimum=float(field.min()),
            global_maximum=float(field.max()), element_api_bitwise=True, grid_scan_checked=verify_grid)
    finally:
        del field
        ec.codes_release(handle)


def aggregate(selected, weights, independent, variable):
    if selected.shape[0] % 4 or not np.isfinite(selected).all():
        raise ValueError("Four complete six-hour intervals are needed per UTC day")
    cube = selected.reshape(-1,4,selected.shape[1])
    if variable == "apcp_sfc":
        grid_daily = cube.sum(axis=1)
        alternate = (selected@weights.T).reshape(-1,4,len(weights)).sum(axis=1)
    elif variable == "tmin_2m":
        grid_daily = cube.min(axis=1)
        alternate = (selected@weights.T).reshape(-1,4,len(weights)).min(axis=1)
    elif variable == "tmax_2m":
        grid_daily = cube.max(axis=1)
        alternate = (selected@weights.T).reshape(-1,4,len(weights)).max(axis=1)
    else:
        raise ValueError(variable)
    daily = grid_daily@weights.T
    if variable == "apcp_sfc":
        np.testing.assert_allclose(daily,alternate,rtol=1e-12,atol=1e-10)
    scalar = np.asarray([[sum(float(v)*float(w) for v,w in zip(values,row)) for row in weights] for values in grid_daily])
    np.testing.assert_allclose(daily,scalar,rtol=1e-12,atol=1e-10)
    independent_daily = grid_daily@independent.T
    bound = np.max(np.abs(grid_daily),axis=1)[:,None]*np.sum(np.abs(weights-independent),axis=1)[None,:]+1e-10
    if np.any(np.abs(daily-independent_daily)>bound):
        raise AssertionError("Independent area-weight discrepancy exceeds its algebraic bound")
    return dict(grid_daily=grid_daily, daily=daily-(0 if variable=="apcp_sfc" else 273.15),
        independent_daily=independent_daily-(0 if variable=="apcp_sfc" else 273.15),
        scalar_max_difference=float(np.max(np.abs(daily-scalar))),
        independent_weight_max_difference=float(np.max(np.abs(daily-independent_daily))),
        swapped_operator_max_difference=float(np.max(np.abs(daily-alternate))))
