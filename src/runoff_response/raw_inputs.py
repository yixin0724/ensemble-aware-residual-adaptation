"""Date-bounded public-data inputs with already fitted preprocessing.

The feature order, rounding, QC rules and unit arithmetic reproduce the
project's forecast_information_probe.py and prepare.py, followed by the
regional and residual preparation recipes. This module fits nothing.
Blosc access uses the documented validate/getitem API; it does not request
the full numerical weather time axis. Raw bytes may still contain later dates.
"""
import ctypes
from pathlib import Path
import struct

import numpy as np


def read_camels_slice(flow_path, forcing_path, site, start, stop):
    """Convert Q/P/T only after accepting the date, on [start, stop)."""
    start, stop = np.datetime64(start, 'D'), np.datetime64(stop, 'D')
    if start >= stop:
        raise ValueError('Empty date interval')
    days = np.arange(start, stop)
    arrays = {k: np.full(len(days), np.nan) for k in ('Q', 'P', 'T')}
    arrays['A_only'] = np.zeros(len(days), bool)
    forcing_seen, flow_seen = set(), set()
    with Path(forcing_path).open() as stream:
        latitude, elevation, area = [float(next(stream).strip()) for _ in range(3)]
        header = next(stream).split()
        if not (np.isfinite(area) and area > 0 and header[5] == 'prcp(mm/day)'
                and header[8:10] == ['tmax(C)', 'tmin(C)']):
            raise ValueError('Unexpected CAMELS forcing header')
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            date = np.datetime64(f'{int(fields[0]):04}-{int(fields[1]):02}-{int(fields[2]):02}', 'D')
            if date < start:
                continue
            if date >= stop:
                break
            i = int((date-start).astype(int))
            if i in forcing_seen:
                raise ValueError('Duplicate forcing date')
            forcing_seen.add(i)
            rain, high, low = [float(fields[j]) for j in (5, 8, 9)]
            if np.isfinite(rain) and rain >= 0:
                arrays['P'][i] = rain
            if np.isfinite(high+low) and high >= low and high > -900 and low > -900:
                arrays['T'][i] = (high+low)/2
    indices, values, flags = [], [], []
    with Path(flow_path).open() as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            date = np.datetime64(f'{int(fields[1]):04}-{int(fields[2]):02}-{int(fields[3]):02}', 'D')
            if date < start:
                continue
            if date >= stop:
                break
            i = int((date-start).astype(int))
            if fields[0] != site or i in flow_seen:
                raise ValueError('Wrong station or duplicate flow date')
            flow_seen.add(i)
            indices.append(i)
            values.append(float(fields[4]))
            flags.append(fields[5])
    indices, values, flags = np.array(indices, int), np.array(values), np.array(flags)
    good = np.isfinite(values) & (values >= 0) & np.isin(flags, ['A', 'A:e'])
    # Keep the original vector-operation order, including each conversion factor.
    arrays['Q'][indices[good]] = values[good]*.028316846592*86400*1000/area
    arrays['A_only'][indices[good]] = flags[good] == 'A'
    return dict(dates=days, **arrays), dict(
        site=site, start=str(start), stop_exclusive=str(stop), area_m2=area,
        latitude=latitude, elevation=elevation, present_flow_rows=len(flow_seen),
        present_forcing_rows=len(forcing_seen),
        valid={k: int(np.isfinite(arrays[k]).sum()) for k in ('Q', 'P', 'T')},
        numeric_conversion_outside_interval=False)


class BloscItems:
    """Validate a compressed block once, then request bounded float32 items."""
    def __init__(self, encoded, expected_nbytes):
        from numcodecs import blosc
        if len(encoded) < 16:
            raise ValueError('Truncated Blosc header')
        _, _, _, typesize, nbytes, _, cbytes = struct.unpack('<BBBBIII', encoded[:16])
        if typesize != 4 or nbytes != expected_nbytes or cbytes != len(encoded):
            raise ValueError('Blosc shape/type/byte-size mismatch')
        self.nitems = nbytes//4
        self.buffer = ctypes.create_string_buffer(encoded)
        self.library = ctypes.CDLL(blosc.__file__)
        validate = self.library.blosc_cbuffer_validate
        validate.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        validate.restype = ctypes.c_int
        checked = ctypes.c_size_t()
        if validate(self.buffer, len(encoded), ctypes.byref(checked)) != 0 or checked.value != nbytes:
            raise ValueError('Invalid compressed buffer')
        self.getitem = self.library.blosc_getitem
        self.getitem.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.getitem.restype = ctypes.c_int

    def extract(self, start, count):
        if not 0 <= start < self.nitems or not 0 < count <= self.nitems-start:
            raise ValueError('Partial extraction exceeds block')
        output = np.empty(count, dtype='<f4')
        written = self.getitem(self.buffer, int(start), int(count), output.ctypes.data_as(ctypes.c_void_p))
        if written != output.nbytes:
            raise ValueError('Incomplete partial decompression')
        return output


def forecast_features(panel, horizon, context, precipitation):
    """Original 39 history/calendar columns followed by the fixed-origin path."""
    q, p, t = [panel[k] for k in ('Q', 'P', 'T')]
    context = np.asarray(context)
    if context.min() < 29 or context.max()+horizon >= len(panel['dates']):
        raise ValueError('Feature window outside calendar')
    if precipitation.shape != (len(context), horizon+1):
        raise ValueError('Incorrect forecast prefix')
    cols = []
    for lag in (0, 1, 2, 3, 6, 13, 29):
        cols.extend([q[context-lag], np.log1p(q[context-lag])])
    for width in (3, 7, 14, 30):
        v = q[context[:, None]+np.arange(1-width, 1)]
        cols.extend([np.mean(v, axis=1), np.mean(np.log1p(v), axis=1)])
    for width in (1, 3, 7, 14, 30):
        v = p[context[:, None]+np.arange(1-width, 1)]
        cols.extend([np.mean(v, axis=1), np.mean(np.log1p(v), axis=1)])
    for width in (1, 7, 30):
        cols.append(np.mean(t[context[:, None]+np.arange(1-width, 1)], axis=1))
    dates = panel['dates'][context+horizon]
    doy = (dates-dates.astype('datetime64[Y]')).astype(int)
    for harmonic in (1, 2):
        cols.extend([np.sin(doy*2*np.pi*harmonic/365.25), np.cos(doy*2*np.pi*harmonic/365.25)])
    if len(cols) != 39:
        raise AssertionError('History and calendar feature count changed')
    for v in (np.sum(precipitation[:, :horizon], axis=1),
              np.max(precipitation[:, :horizon], axis=1), precipitation[:, horizon]):
        cols.extend([v, np.log1p(v)])
    for j in range(horizon+1):
        cols.extend([precipitation[:, j], np.log1p(precipitation[:, j])])
    return np.round(np.column_stack(cols).astype(float), 8)


def standardize(values, stats):
    mean, std = np.array(stats['mean']), np.array(stats['std'])
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0)):
        raise ValueError('Invalid frozen preprocessing')
    result = np.nan_to_num((values-mean)/std, nan=0.).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite standardized input')
    return result


def history_bank(panel, stats):
    raw = np.column_stack((np.log1p(panel['Q']), np.log1p(panel['P']), panel['T']/10.))
    return np.concatenate((standardize(raw, stats), np.isfinite(raw).astype(np.float32)), axis=1)


def frozen_site_inputs(panel, weather_dates, weather, issue_start, stop, site_index,
                       topography, original_scale, q90, scalers, base_metadata, baselines):
    """One station, two aligned horizons; uses no label to select a model."""
    dates = panel['dates']
    issue = weather_dates+np.timedelta64(1, 'D')
    contexts = np.searchsorted(dates, issue-np.timedelta64(2, 'D'))
    scope = ((issue >= np.datetime64(issue_start)) & (issue+np.timedelta64(7, 'D') < np.datetime64(stop))
             & (contexts >= 127) & (contexts+9 < len(dates)))
    context, origin, rain = contexts[scope], weather_dates[scope], weather[scope, :10].astype(float)
    if not np.array_equal(dates[context]+np.timedelta64(1, 'D'), origin):
        raise ValueError('Forecast origin/history misalignment')
    targets = panel['Q'][context[:, None]+np.array([3, 9])]
    anchor = panel['Q'][context]
    good = np.isfinite(anchor) & np.isfinite(targets).all(axis=1) & np.isfinite(rain).all(axis=1)
    if np.any(rain[np.isfinite(rain)] < 0):
        raise ValueError('Negative precipitation')
    exclusions = dict(calendar_origins=int(scope.sum()), invalid_anchor=int((~np.isfinite(anchor)).sum()),
        invalid_target_by_lead=(~np.isfinite(targets)).sum(axis=0).tolist(),
        invalid_weather=int((~np.isfinite(rain).all(axis=1)).sum()), excluded_union=int((~good).sum()))
    context, origin, rain, targets, anchor = context[good], origin[good], rain[good], targets[good], anchor[good]
    if len(context) < 20:
        raise ValueError('Too few valid paired rows; stop rather than replace station')
    features = [forecast_features(panel, h, context, rain[:, :h+1]) for h in (3, 9)]
    if not np.array_equal(features[0][:, :35], features[1][:, :35], equal_nan=True):
        raise ValueError('Unequal history between horizons')
    n = len(context)
    static = [float(topography['gauge_lat']), float(topography['gauge_lon']),
              *[float(np.log1p(float(topography[k]))) for k in ('elev_mean', 'slope_mean', 'area_gages2')],
              *np.log1p(original_scale)]
    hist = features[0][:, :35]
    state = np.column_stack((hist, np.isfinite(hist).astype(float), np.tile(static, (n, 1))))
    base = np.empty((n, 2), dtype=float)
    issue = origin+np.timedelta64(1, 'D')
    for j, cp in enumerate(baselines):
        if cp['year'] != 2004 or np.datetime64(cp['last_target'])+np.timedelta64(2, 'D') > issue.min():
            raise ValueError('Historical base is not frozen before confirmation')
        delta = 0. if cp['model'] is None else cp['scale']*cp['model'].predict(features[j][:, :39])
        base[:, j] = np.maximum(anchor+delta, 0.)
    scale = np.tile(np.maximum(original_scale, base_metadata['loss_scale_floor']), (n, 1))
    base_state = np.stack((base/scale, (base-anchor[:, None])/scale, np.log1p(base)), axis=2)
    result = dict(site_index=np.full(n, site_index, np.int16), context=context.astype(np.int32),
        issue=issue, forecast_origin=origin, target_date=dates[context[:, None]+np.array([3, 9])],
        y=targets, anchor=anchor, original_scale=np.tile(original_scale, (n, 1)), scale=scale,
        q90=np.tile(q90, (n, 1)), base=base, base_year=np.full(n, 2004, np.int16),
        base_state=standardize(base_state, dict(mean=base_metadata['base_state_mean'], std=base_metadata['base_state_std'])))
    raw = dict(state=state, season=np.stack([v[:, 35:39] for v in features], axis=1),
               summary=np.stack([v[:, 39:45] for v in features], axis=1),
               path1=features[0][:, 39:], path7=features[1][:, 39:])
    result.update({k: standardize(v, scalers[k]) for k, v in raw.items()})
    return result, exclusions
