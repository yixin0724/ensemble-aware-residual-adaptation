"""Source and time-boundary checks for the new path-based coordinator."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from runoff_response.io import read_json, sha256, write_json
from runoff_response.paper_inputs import PaperInputs


class PaperInputContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root/'result'
        self.output.mkdir()
        self.sources, self.settings = self.root/'sources.json', self.root/'settings.json'
        write_json(self.sources, dict(format='paper_local_sources_v1', sites=['00000001', '00000002'],
                                     entries=[dict(site=s) for s in ('00000001', '00000002')]))
        write_json(self.settings, dict(phases={k: dict(issue_start=a, target_stop=b, minimum_rows=20)
            for k, a, b in [('train', '2000-01-02', '2004-01-01'), ('selection', '2004-01-02', '2005-01-01'),
                            ('calibration', '2005-01-02', '2006-01-01')]}, execution={}))
        self.runner = PaperInputs(self.sources, self.root, self.settings, self.output)
        write_json(self.output/'raw-training/manifest.json', dict(status='completed', **self.runner.identity()))
        write_json(self.output/'training/manifest.json', dict(sites=['00000001', '00000002']))

    def plan(self):
        return dict(format='paper_input_evaluation_v1', training_manifest_sha256=sha256(self.output/'training/manifest.json'),
            source_manifest_sha256=sha256(self.sources), evidence='input_reconstruction',
            phase=dict(issue_start='2006-01-02', target_stop='2015-01-01', minimum_rows=20),
            observation_start='2005-01-01', observation_stop='2015-01-01',
            weather_start='2006-01-01', weather_stop='2015-01-01')

    def test_changed_source_prevents_reusing_raw_preparation(self):
        old = read_json(self.sources)
        old['changed'] = True
        write_json(self.sources, old, replace=True)
        with self.assertRaisesRegex(ValueError, 'source/recipe changed'):
            self.runner.raw_manifest()

    def test_hash_and_path_checked_before_source_use(self):
        path = self.root/'value.txt'
        path.write_text('not a numerical dataset')
        record = dict(path='value.txt', sha256=sha256(path))
        self.assertEqual(self.runner.checked_source(record), path)
        with self.assertRaises(ValueError):
            self.runner.checked_source(dict(record, sha256='0'*64))
        with self.assertRaises(ValueError):
            self.runner.checked_source(dict(record, path='../outside.txt'))

    def test_evaluation_rejects_wrong_identity_without_reading_values(self):
        plan = self.plan()
        plan['training_manifest_sha256'] = '0'*64
        path = self.root/'plan.json'
        write_json(path, plan)
        with patch.object(self.runner, 'panel', side_effect=AssertionError('labels read')) as reader:
            with self.assertRaisesRegex(ValueError, 'before reading later values'):
                self.runner.prepare_evaluation(self.root/'history', path)
            reader.assert_not_called()
        self.assertFalse((self.output/'evaluation').exists())

    def test_invalid_or_overlapping_calendar_rejected_before_values(self):
        for i, (key, value) in enumerate((('issue_start', 'NaT'), ('issue_start', '2005-01-02'),
                                        ('target_stop', '2004-01-01'), ('minimum_rows', 0))):
            plan = self.plan()
            plan['phase'][key] = value
            path = self.root/f'plan-{i}.json'
            write_json(path, plan)
            with patch.object(self.runner, 'panel', side_effect=AssertionError('labels read')) as reader:
                with self.assertRaisesRegex(ValueError, 'Evaluation calendar'):
                    self.runner.prepare_evaluation(self.root/'history', path)
                reader.assert_not_called()
            self.assertFalse((self.output/'evaluation').exists())


if __name__ == '__main__':
    unittest.main()
