"""Explicit local-source preparation for the paper's fixed daily-data recipe.

No network access, model-family selection, or implicit project directory is
used. Existing, tested numerical functions retain their original arithmetic.
Later outcome values require a separate, hash-bound evaluation plan.
"""
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .cohort_inputs import paired_forecast_cases
from .cohort_weather import read_weather_slice
from .context_data import expand_sequence, load_bank, load_phase
from .execution import ExecutionBudget, ExecutionGuard
from .historical_baseline import prepare_history, predict_baseline
from .historical_preprocessing import paired_training_raw, fit_preprocessing, fit_response_preprocessing
from .io import load_npz, read_json, save_npz, sha256, source_record, timestamp, verify_records, write_json
from .raw_inputs import history_bank, read_camels_slice
from .training_coverage import mature_base_years, paired_training_inputs

TRAIN_PHASES = ('train', 'selection', 'calibration')
EMPTY_CASES = ('No finite paired targets, observed anchors and forecast prefixes',
               'No aligned forecast cases in the declared calendar interval')


class PaperInputs:
    def __init__(self, sources_path, source_root, settings_path, output):
        self.sources_path = Path(sources_path).resolve()
        self.source_root = Path(source_root).resolve()
        self.settings_path = Path(settings_path).resolve()
        self.output = Path(output).resolve()
        self.sources, self.settings = read_json(self.sources_path), read_json(self.settings_path)
        if self.sources.get('format') != 'paper_local_sources_v1':
            raise ValueError('Expected an explicit paper_local_sources_v1 manifest')
        self.sites = self.sources['sites']
        if (len(self.sites) < 2 or len(set(self.sites)) != len(self.sites)
                or any(not isinstance(s, str) or len(s) != 8 or not s.isdigit() for s in self.sites)):
            raise ValueError('Declare at least two unique eight-digit CAMELS identifiers')
        self.entries = {r['site']: r for r in self.sources['entries']}
        if len(self.entries) != len(self.sources['entries']) or set(self.entries) != set(self.sites):
            raise ValueError('Source entries do not match the declared station order')
        expected = [('2000-01-02', '2004-01-01'), ('2004-01-02', '2005-01-01'), ('2005-01-02', '2006-01-01')]
        for name, dates in zip(TRAIN_PHASES, expected):
            rule = self.settings['phases'][name]
            if (rule['issue_start'], rule['target_stop']) != dates or rule['minimum_rows'] < 1:
                raise ValueError('This module reconstructs the fixed paper training/selection recipe')
        self.budget = ExecutionBudget.from_mapping(self.settings['execution'])

    def checked_source(self, record):
        path = (self.source_root / record['path']).resolve()
        if not path.is_relative_to(self.source_root) or sha256(path) != record['sha256']:
            raise ValueError('Missing, out-of-root or changed local source: ' + record['path'])
        return path

    def identity(self):
        return dict(source_manifest_sha256=sha256(self.sources_path), settings_sha256=sha256(self.settings_path),
                    preparation_code_sha256=sha256(Path(__file__)))

    def raw_manifest(self):
        data = read_json(self.output / 'raw-training/manifest.json')
        if data['status'] != 'completed' or any(data[k] != v for k, v in self.identity().items()):
            raise ValueError('Raw preparation is incomplete or its source/recipe changed')
        return data

    def weather(self, sites, start, stop, guard):
        spec = self.sources['weather']
        return read_weather_slice(sites, start, stop,
            cache=self.source_root / spec['cache'], metadata_path=self.checked_source(spec['metadata']),
            audit_path=self.checked_source(spec['coordinate_audit']), source_root=self.source_root,
            check=guard.check)

    def panel(self, site, start, stop):
        entry = self.entries[site]
        return read_camels_slice(self.checked_source(entry['flow']), self.checked_source(entry['forcing']),
                                 site, start, stop)

    def paired(self, panel, dates, rain, rule):
        try:
            return paired_forecast_cases(panel, dates, rain, issue_start=rule['issue_start'],
                                         target_stop=rule['target_stop'], context_length=128)
        except ValueError as error:
            if str(error) not in EMPTY_CASES:
                raise
            return None, dict(valid_paired_origins=0, reason=str(error))

    def prepare_raw(self):
        out = self.output / 'raw-training'
        out.mkdir(parents=True, exist_ok=False)
        report = dict(created_utc=timestamp(), status='running', **self.identity(),
                      sites=[], entries=[], exclusions=[], numerical_stop_exclusive='2006-01-01')
        write_json(out / 'access-start.json', dict(**self.identity(), created_utc=timestamp(),
            observation_start='1980-01-01', observation_stop_exclusive='2006-01-01',
            weather_start='2000-01-01', weather_stop_exclusive='2006-01-01'))
        guard = ExecutionGuard(self.budget, out)
        try:
            w, sources, extraction = self.weather(self.sites, '2000-01-01', '2006-01-01', guard)
            save_npz(out / 'weather.npz', **w)
            for i, site in enumerate(self.sites):
                panel, quality = self.panel(site, '1980-01-01', '2006-01-01')
                path = out / 'panels' / (site + '.npz')
                save_npz(path, **panel)
                row = dict(site=site, quality=quality, panel=source_record(path, self.output), phases={}, reasons=[])
                for h in (3, 9):
                    history, _ = prepare_history(panel, h)
                    if not np.any(history['target_date'] < np.datetime64('2000-01-01')):
                        row['reasons'].append(f'No pre-2000 historical target for h{h}')
                for phase in TRAIN_PHASES:
                    rule = self.settings['phases'][phase]
                    pair, qc = self.paired(panel, w['dates'], w['precipitation'][i], rule)
                    row['phases'][phase] = dict(quality=qc, files=[])
                    if qc['valid_paired_origins'] < rule['minimum_rows']:
                        row['reasons'].append(f'{phase} below declared minimum paired rows')
                    if pair is not None:
                        for h, case in zip((3, 9), pair):
                            path = out / f'cases/{phase}/{site}-h{h}.npz'
                            save_npz(path, **case)
                            row['phases'][phase]['files'].append(source_record(path, self.output))
                report['entries'].append(row)
                if row['reasons']:
                    report['exclusions'].append(dict(site=site, reasons=row['reasons']))
                else:
                    report['sites'].append(site)
                guard.check()
            if len(report['sites']) < 2:
                raise ValueError('Fewer than two eligible basins; no automatic replacement')
            report.update(status='completed', weather=source_record(out/'weather.npz', self.output),
                weather_sources=sources, weather_extraction=extraction, resources=guard.check())
        except Exception as error:
            report.update(status='stopped', error=repr(error))
            raise
        finally:
            guard.close()
            write_json(out / 'manifest.json', report)
        return report

    def rebuild_history(self, code_root):
        raw = self.raw_manifest()
        worker = Path(code_root).resolve() / 'scripts/rebuild_historical.py'
        if not worker.is_file():
            raise ValueError('Supply the source package containing scripts/rebuild_historical.py')
        entries = {r['site']: r for r in raw['entries']}
        files = []
        for site in raw['sites']:
            panel = entries[site]['panel']
            verify_records([panel], self.output)
            for h in (3, 9):
                out = self.output / f'history/{site}-h{h}'
                log = self.output / f'logs/history-{site}-h{h}.log'
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open('x') as stream:
                    subprocess.run([sys.executable, '-B', str(worker), '--panel', str(self.output/panel['path']),
                        '--site', site, '--horizon', str(h), '--output', str(out),
                        '--expected-panel-sha256', panel['sha256']], cwd=self.output,
                        stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=330)
                files.append(source_record(out/'report.json', self.output))
                print(dict(stage='historical_rebuilding', site=site, horizon=h), flush=True)
        result = dict(created_utc=timestamp(), status='completed', reports=files,
                      worker_sha256=sha256(worker), **self.identity())
        write_json(self.output/'history-complete.json', result)
        return result

    def baselines(self, site, history_root, panel_record):
        root = Path(history_root).resolve()
        cps, files = {}, []
        for h in (3, 9):
            folder = root / f'{site}-h{h}'
            report = read_json(folder/'report.json')
            if (report['status'] != 'completed' or report['panel_sha256'] != panel_record['sha256']
                    or (report['site'], report['horizon']) != (site, h)):
                raise ValueError('Historical fit does not match this raw panel/site/horizon')
            files.append(source_record(folder/'report.json', root))
            for fold in report['folds']:
                year = fold['prediction_year']
                path = folder/f'before-{year}.joblib'
                if sha256(path) != fold['model_sha256']:
                    raise ValueError('Historical checkpoint changed')
                cp = joblib.load(path)
                if (cp['site'], cp['horizon'], cp['year'], cp['last_target']) != (site, h, year, fold['last_target']):
                    raise ValueError('Historical checkpoint has inconsistent metadata')
                cps.setdefault(year, []).append(cp)
                files.append(source_record(path, root))
        return cps, files

    @staticmethod
    def base_values(pair, cps):
        issue = pair[0]['issue']
        if not np.array_equal(issue, pair[1]['issue']):
            raise ValueError('Mismatched baseline issue dates')
        years = mature_base_years(issue, {y: [cp['last_target'] for cp in values] for y, values in cps.items()})
        value = np.empty((len(issue), 2))
        for year in np.unique(years):
            take = years == year
            for j, cp in enumerate(cps[int(year)]):
                value[take, j] = predict_baseline(cp, pair[j]['x'][take, :39], pair[j]['anchor'][take])
        return value, years

    @staticmethod
    def concatenate(rows):
        values = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        counts = np.bincount(values['site_index'])
        values['weight'] = (len(values['y'])/((counts > 0).sum()*counts[values['site_index']])).astype(np.float32)
        return values

    def prepare_training(self, history_root):
        raw = self.raw_manifest()
        sites, entries = raw['sites'], {r['site']: r for r in raw['entries']}
        out = self.output/'training'
        out.mkdir(exist_ok=False)
        guard = ExecutionGuard(self.budget, out)
        report = dict(created_utc=timestamp(), status='running', **self.identity())
        try:
            prepared, panels, pairs, bases, histories = [], {}, {}, {}, []
            for i, site in enumerate(sites):
                row = entries[site]
                verify_records([row['panel']], self.output)
                panels[site] = load_npz(self.output/row['panel']['path'])
                for phase in TRAIN_PHASES:
                    records = row['phases'][phase]['files']
                    verify_records(records, self.output)
                    pairs[(site, phase)] = [load_npz(self.output/r['path']) for r in records]
                prepared.append(paired_training_raw(panels[site], pairs[(site, 'train')],
                    self.entries[site]['topography'], site_index=i))
                bases[site], source = self.baselines(site, history_root, row['panel'])
                histories += source
                guard.check()
            scalers = fit_preprocessing(prepared)
            sampled = []
            with threadpool_limits(limits=self.budget.threads):
                for i, site in enumerate(sites):
                    pair = pairs[(site, 'train')]
                    base, _ = self.base_values(pair, bases[site])
                    take = (pair[0]['issue']-np.datetime64('2000-01-02')).astype(int) % 4 == 0
                    sampled.append(dict(issue=pair[0]['issue'][take],
                        target_date=np.column_stack([p['target_date'][take] for p in pair]),
                        site_index=np.full(int(take.sum()), i, np.int16),
                        original_scale=np.tile(prepared[i]['statistics']['q_scale'], (int(take.sum()), 1)),
                        base=base[take], anchor=pair[0]['anchor'][take]))
                    guard.check()
            response = fit_response_preprocessing({k: np.concatenate([r[k] for r in sampled]) for k in sampled[0]})
            write_json(out/'scalers.json', scalers)
            write_json(out/'response-preprocessing.json', response)
            stages, bank, availability = {p: [] for p in TRAIN_PHASES}, [], []
            with threadpool_limits(limits=self.budget.threads):
                for i, site in enumerate(sites):
                    stats = prepared[i]['statistics']
                    bank.append(history_bank(panels[site], scalers['sequence']))
                    for phase in TRAIN_PHASES:
                        pair, rule = pairs[(site, phase)], self.settings['phases'][phase]
                        ds = paired_training_inputs(pair, issue_start=rule['issue_start'], stop=rule['target_stop'],
                            site_index=i, topography=self.entries[site]['topography'], original_scale=stats['q_scale'],
                            q90=stats['q90'], scalers=scalers, base_metadata=response, baselines=bases[site])
                        direct, years = self.base_values(pair, bases[site])
                        np.testing.assert_array_equal(ds['base'], direct)
                        np.testing.assert_array_equal(ds['base_year'], years)
                        for year in np.unique(years):
                            last = [cp['last_target'] for cp in bases[site][int(year)]]
                            first = ds['issue'][years == year].min()
                            if any(np.datetime64(t)+np.timedelta64(2, 'D') > first for t in last):
                                raise ValueError('A historical baseline is not yet available')
                            availability.append(dict(site=site, phase=phase, base_year=int(year),
                                                     first_issue=str(first), last_targets=last))
                        stages[phase].append(ds)
                    guard.check()
            save_npz(out/'bank.npz', sites=np.array(sites), dates=panels[sites[0]]['dates'], sequence=np.stack(bank))
            manifest = dict(format_version=1, sites=sites, context_length=128, units='mm/day',
                source_product='CHIRPS-GEFS externally corrected mean', issue='D 00 UTC virtual',
                history_cutoff='D-2', leads=[1, 7], phases={},
                bank=dict(path='bank.npz', sha256=sha256(out/'bank.npz')),
                statistics=[p['statistics'] for p in prepared], scalers=source_record(out/'scalers.json', out),
                response_preprocessing=source_record(out/'response-preprocessing.json', out), **self.identity())
            loaded = {}
            for phase, rows in stages.items():
                ds = self.concatenate(rows)
                save_npz(out/f'{phase}.npz', **ds)
                manifest['phases'][phase] = dict(path=f'{phase}.npz', sha256=sha256(out/f'{phase}.npz'),
                    rows=len(ds['y']), target_start=str(ds['target_date'].min()), target_end=str(ds['target_date'].max()))
                loaded[phase] = ds
            for a, b in zip(TRAIN_PHASES, TRAIN_PHASES[1:]):
                if loaded[a]['target_date'].max()+np.timedelta64(2, 'D') > loaded[b]['issue'].min():
                    raise ValueError('Adjacent stages overlap in label availability')
            write_json(out/'manifest.json', manifest)
            for phase in TRAIN_PHASES:
                ds = load_phase(out, phase)
                expand_sequence({k: v[:256] for k, v in ds.items()}, load_bank(out))
            report.update(status='completed', rows={p: len(v['y']) for p, v in loaded.items()},
                historical_sources=histories, historical_source_root_role='explicit history_directory',
                raw_manifest_sha256=sha256(self.output/'raw-training/manifest.json'),
                availability=availability, manifest_sha256=sha256(out/'manifest.json'), resources=guard.check())
        except Exception as error:
            report.update(status='stopped', error=repr(error))
            raise
        finally:
            guard.close()
            write_json(out/'preparation-report.json', report)
        return report

    def prepare_evaluation(self, history_root, plan_path):
        plan, raw = read_json(plan_path), self.raw_manifest()
        train = self.output/'training'
        if (plan.get('format') != 'paper_input_evaluation_v1'
                or plan.get('training_manifest_sha256') != sha256(train/'manifest.json')
                or plan.get('source_manifest_sha256') != sha256(self.sources_path)
                or plan.get('evidence') not in ('input_reconstruction', 'reused_development', 'fixed_confirmation')):
            raise ValueError('Declare and bind the evaluation inputs before reading later values')
        original = read_json(train/'manifest.json')
        rule = plan['phase']
        start, stop = np.datetime64(rule['issue_start'], 'D'), np.datetime64(rule['target_stop'], 'D')
        obs_start, obs_stop = np.datetime64(plan['observation_start'], 'D'), np.datetime64(plan['observation_stop'], 'D')
        weather_start, weather_stop = np.datetime64(plan['weather_start'], 'D'), np.datetime64(plan['weather_stop'], 'D')
        if (any(np.isnat(v) for v in (start, stop, obs_start, obs_stop, weather_start, weather_stop))
                or not isinstance(rule['minimum_rows'], int) or isinstance(rule['minimum_rows'], bool)
                or rule['minimum_rows'] < 1
                or start <= np.datetime64('2006-01-01') or start >= stop or obs_start > start-np.timedelta64(129, 'D')
                or obs_stop < stop or weather_start > start-np.timedelta64(1, 'D') or weather_stop < stop):
            raise ValueError('Evaluation calendar does not cover the declared context/targets')
        out = self.output/'evaluation'
        out.mkdir(exist_ok=False)
        write_json(out/'access-start.json', dict(created_utc=timestamp(), plan_sha256=sha256(plan_path), **self.identity()))
        guard = ExecutionGuard(self.budget, out)
        report = dict(created_utc=timestamp(), status='running', evidence=plan['evidence'], quality=[], exclusions=[])
        try:
            sites = original['sites']
            scalers, response = read_json(train/'scalers.json'), read_json(train/'response-preprocessing.json')
            verify_records([original['scalers'], original['response_preprocessing']], train)
            w, sources, extraction = self.weather(sites, plan['weather_start'], plan['weather_stop'], guard)
            save_npz(out/'weather.npz', **w)
            rows, banks, historical_sources = [], [], []
            entries = {r['site']: r for r in raw['entries']}
            with threadpool_limits(limits=self.budget.threads):
                for i, site in enumerate(sites):
                    panel, qc = self.panel(site, plan['observation_start'], plan['observation_stop'])
                    banks.append(history_bank(panel, scalers['sequence']))
                    pair, quality = self.paired(panel, w['dates'], w['precipitation'][i], rule)
                    report['quality'].append(dict(site=site, raw=qc, paired=quality))
                    if quality['valid_paired_origins'] < rule['minimum_rows']:
                        report['exclusions'].append(dict(site=site, rows=quality['valid_paired_origins']))
                        continue
                    cps, source = self.baselines(site, history_root, entries[site]['panel'])
                    historical_sources += source
                    stats = original['statistics'][i]
                    if stats['site_index'] != i:
                        raise ValueError('Training preprocessing has a different site order')
                    ds = paired_training_inputs(pair, issue_start=rule['issue_start'], stop=rule['target_stop'],
                        site_index=i, topography=self.entries[site]['topography'], original_scale=stats['q_scale'],
                        q90=stats['q90'], scalers=scalers, base_metadata=response, baselines=cps)
                    np.testing.assert_array_equal(ds['base'], self.base_values(pair, cps)[0])
                    if not np.all(ds['base_year'] == 2004):
                        raise ValueError('The fixed evaluation baseline is no longer before-2004')
                    rows.append(ds)
                    guard.check()
            if len(rows) < 2:
                raise ValueError('Fewer than two eligible evaluation basins')
            ds = self.concatenate(rows)
            save_npz(out/'development.npz', **ds)
            save_npz(out/'bank.npz', sites=np.array(sites), dates=panel['dates'], sequence=np.stack(banks))
            manifest = dict(format_version=1, sites=sites, evaluation_sites=[sites[int(r['site_index'][0])] for r in rows],
                context_length=128, units='mm/day', bank=dict(path='bank.npz', sha256=sha256(out/'bank.npz')),
                phases=dict(development=dict(path='development.npz', sha256=sha256(out/'development.npz'), rows=len(ds['y']),
                    target_start=str(ds['target_date'].min()), target_end=str(ds['target_date'].max()))),
                phase_semantics=dict(development=plan['evidence']), training_manifest_sha256=sha256(train/'manifest.json'),
                evaluation_plan_sha256=sha256(plan_path), **self.identity())
            write_json(out/'manifest.json', manifest)
            load_phase(out, 'development')
            expand_sequence({k: v[:256] for k, v in ds.items()}, load_bank(out))
            report.update(status='completed', rows=len(ds['y']), sites=sites, weather_sources=sources,
                weather_extraction=extraction, historical_sources=historical_sources,
                plan_sha256=sha256(plan_path), manifest_sha256=sha256(out/'manifest.json'), resources=guard.check())
        except Exception as error:
            report.update(status='stopped', error=repr(error))
            raise
        finally:
            guard.close()
            write_json(out/'preparation-report.json', report)
        return report
