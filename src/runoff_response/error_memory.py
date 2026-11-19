"""Features from already matured forecast errors, sorted across basins and leads."""
import numpy as np

MEMBERS = ('C', 'Huber', 'CMAL', 'Tree_selected')
LEADS = (1, 7)
HALF_LIVES = (3, 7, 30)


def feature_names():
    names = [f'latest_h{h}_{m}' for h in LEADS for m in MEMBERS]
    names += [f'mean_t{t}_h{h}_{m}' for t in HALF_LIVES for h in LEADS for m in MEMBERS]
    names += [f'rms_t{t}_h{h}_{m}' for t in HALF_LIVES for h in LEADS for m in MEMBERS]
    names += [f'age_h{h}' for h in LEADS]
    names += [f'log_support_t{t}_h{h}' for t in HALF_LIVES for h in LEADS]
    names += [f'available_h{h}' for h in LEADS]
    return names


def build_memory(current, cp, history=None, hp=None, *, sites=None, guard=None):
    """Read error values only after their target date + 2, including old other-lead errors.

    The returned features contain no current forecast, future weather or target.
    Current-lead forecasts may be attached separately by a method's information contract.
    """
    if cp.shape != (len(current['y']), 2, 4):
        raise ValueError('Expected four experts at both leads')
    issue = current['issue'].astype('datetime64[D]').astype(int)
    first = int(issue.min())
    if sites is None:
        sites = int(current['site_index'].max())+1
    keys = ('site_index', 'target_date', 'scale', 'y')
    if history is None:
        source = {k:current[k] for k in keys}
        forecasts = cp
    else:
        if hp is None or hp.shape != (len(history['y']), 2, 4):
            raise ValueError('Invalid history forecasts')
        if history['target_date'].astype('datetime64[D]').astype(int).max()+2 > first:
            raise ValueError('Initialization includes unavailable labels')
        source = {k:np.concatenate((history[k], current[k])) for k in keys}
        forecasts = np.concatenate((hp, cp))
    mature = source['target_date'].astype('datetime64[D]').astype(int).reshape(-1)+2
    row = np.repeat(np.arange(len(forecasts)), 2)
    lead = np.tile(np.arange(2), len(forecasts))
    station = source['site_index'][row]
    order = np.lexsort((station, lead, mature))
    times = mature[order]
    means = np.zeros((3, sites, 2, 4))
    squares = np.zeros_like(means)
    support = np.zeros((3, sites, 2))
    latest = np.zeros((sites, 2, 4))
    latest_date = np.full((sites, 2), first-10000, dtype=int)
    present = np.zeros((sites, 2), dtype=bool)
    values = np.empty((len(cp), len(feature_names())), dtype=float)
    pointer, last, maximum_read = 0, first, None
    for date in np.unique(issue):
        decay = np.exp2(-(date-last)/np.asarray(HALF_LIVES))
        means *= decay[:, None, None, None]
        squares *= decay[:, None, None, None]
        support *= decay[:, None, None]
        end = int(np.searchsorted(times, date, side='right'))
        ready = order[pointer:end]
        if len(ready):
            rr, hh, si = row[ready], lead[ready], station[ready]
            if mature[ready].max() > date:
                raise AssertionError('Maturity queue exposed a future observation')
            error = (forecasts[rr, hh]-source['y'][rr, hh, None])/source['scale'][rr, hh, None]
            for t, half in enumerate(HALF_LIVES):
                weights = np.exp2(-(date-mature[ready])/half)
                np.add.at(means[t], (si, hh), weights[:, None]*error)
                np.add.at(squares[t], (si, hh), weights[:, None]*error**2)
                np.add.at(support[t], (si, hh), weights)
            # Select the chronologically last item independently for each basin/lead.
            _, reverse_index = np.unique((si*2+hh)[::-1], return_index=True)
            loc = len(ready)-1-reverse_index
            latest[si[loc], hh[loc]] = error[loc]
            latest_date[si[loc], hh[loc]] = mature[ready[loc]]
            present[si[loc], hh[loc]] = True
            maximum_read = int(mature[ready].max())
        pointer = end
        ix = np.flatnonzero(issue == date)
        si = current['site_index'][ix]
        if len(np.unique(si)) != len(si):
            raise ValueError('Duplicate basin/issue')
        count = np.maximum(support[:, si], 1e-20)
        mu = (means[:, si]/count[..., None]).transpose(1, 0, 2, 3).reshape(len(ix), -1)
        rms = np.sqrt(squares[:, si]/count[..., None]).transpose(1, 0, 2, 3).reshape(len(ix), -1)
        age = np.minimum(date-latest_date[si], 365).astype(float)
        values[ix] = np.column_stack((latest[si].reshape(len(ix), -1), mu, rms,
                                     np.log1p(age)/np.log(366),
                                     np.log1p(support[:, si]).transpose(1, 0, 2).reshape(len(ix), -1),
                                     present[si].astype(float)))
        last = date
        if guard:
            guard.check()
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite mature-error features')
    return values, dict(rows=len(values), columns=len(feature_names()), released_feedback=pointer,
                        maximum_read_maturity=maximum_read, global_calendar_queue=True,
                        current_forecasts_not_in_memory_features=True, half_lives=list(HALF_LIVES))


def memory_columns(representation, target):
    names = feature_names()
    current_lead = LEADS[target]
    heads = (current_lead,) if representation in ('latest_same', 'memory_same') else LEADS
    members = MEMBERS if representation == 'all_expert_memory' else ('CMAL',)
    features = [f'latest_h{h}_{m}' for h in heads for m in members]
    if representation != 'latest_same':
        features += [f'mean_t{t}_h{h}_{m}' for t in HALF_LIVES for h in heads for m in members]
    if representation not in ('latest_same', 'memory_same', 'memory_both', 'all_expert_memory'):
        raise ValueError(representation)
    return np.array([names.index(name) for name in features], dtype=int)
