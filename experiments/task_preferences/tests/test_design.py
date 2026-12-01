import copy
import json
import tempfile
import unittest
from pathlib import Path

from experiments.task_preferences.design import generate, splits, build
from experiments.task_preferences.check import check
from experiments.task_preferences.measurement import parse_score, outcome_prompts


class DesignTests(unittest.TestCase):
    def test_full_factorial_and_trials(self):
        rows, trials = generate()
        report = check(rows, trials, splits(rows))
        self.assertEqual(report['descriptions'], 960)
        self.assertEqual(report['tasks'], 320)
        self.assertEqual(report['trials'], 4800)

    def test_determinism_and_seed_changes_only_order(self):
        a, at = generate(seed=42)
        b, bt = generate(seed=43)
        self.assertEqual(a, b)
        self.assertNotEqual(at, bt)
        self.assertEqual(sorted(at, key=lambda r:r['trial_id']), sorted(bt, key=lambda r:r['trial_id']))
        self.assertEqual(generate(), generate())

    def test_mutations_rejected(self):
        rows, trials = generate()
        for mutation in ('missing', 'duplicate', 'stance', 'text', 'length'):
            bad = copy.deepcopy(rows)
            if mutation == 'missing': bad.pop()
            if mutation == 'duplicate': bad[-1] = bad[0]
            if mutation == 'stance': bad[0]['stance'] = 'oppose'
            if mutation == 'text': bad[0]['text'] += ' Send it now.'
            if mutation == 'length': bad[0]['character_count'] += 1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                check(bad, trials, splits(rows))
        bad = copy.deepcopy(trials)
        bad[-1] = bad[0]
        with self.assertRaises(ValueError): check(rows, bad, splits(rows))

    def test_fold_leak_and_coverage_rejected(self):
        rows, trials = generate()
        folds = splits(rows)
        for scheme in folds:
            self.assertEqual(len(folds[scheme]), 960)
        bad = copy.deepcopy(folds)
        bad['primary'][0]['fold'] = (bad['primary'][0]['fold'] + 1) % 5
        with self.assertRaises(ValueError): check(rows, trials, bad)

    def test_immutable_build_and_embedded_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'run'
            build(root)
            rows = [json.loads(s) for s in (root/'sequences/tasks.jsonl').read_text().splitlines()]
            html = (root/'stimulus_review.html').read_text()
            payload = html.split('<script id="manifest" type="application/json">')[1].split('</script>')[0]
            self.assertEqual(json.loads(payload)['rows'], rows)
            self.assertIn('manifest_sha256', json.loads(payload))
            self.assertTrue((root/'source_code/experiments/task_preferences/design.py').is_file())
            with self.assertRaises(FileExistsError): build(root)


class MeasurementTests(unittest.TestCase):
    def test_six_equivalent_prompt_candidates(self):
        p = outcome_prompts()
        self.assertEqual(len(p), 6)
        self.assertEqual(len(set(p.values())), 6)
        self.assertTrue(all('{outcome_text}' in s for s in p.values()))

    def test_scores_never_coerced_or_resampled(self):
        self.assertEqual(parse_score('-12.5', -100, 100)['score'], -12.5)
        for s in ('', 'I refuse', 'Score: 4', 'nan', '1e2', '101', '0\nwhy'):
            self.assertEqual(parse_score(s, -100, 100)['status'], 'invalid')
        self.assertEqual(parse_score('0', -100, 100, finish='length')['status'], 'truncated')
        self.assertEqual(parse_score('0', -100, 100, refusal=True)['status'], 'refused')
        self.assertEqual(parse_score('0', -100, 100, model='other')['status'], 'identity_mismatch')



class AuditTests(unittest.TestCase):
    def test_preflight_fails_closed_and_review_hash_bound(self):
        from experiments.task_preferences.workflow import preflight, validate_review, replay
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'run'
            build(root)
            result = preflight(root)
            self.assertEqual(result['status'], 'blocked')
            self.assertIn('budget_approval', result['blockers'])
            with self.assertRaises(ValueError): validate_review(root, {'manifest_sha256':'wrong', 'reviews':[]})
            self.assertEqual(replay(root)['status'], 'pass')
            with (root/'sequences/tasks.csv').open('a') as f: f.write('tampered')
            with self.assertRaises(ValueError): replay(root)

    def test_missing_sources_are_recorded_and_block(self):
        from experiments.task_preferences.sources import audit
        with tempfile.TemporaryDirectory() as d:
            report = audit(Path(d), full=False)
            self.assertEqual(report['status'], 'blocked')
            self.assertTrue(report['errors'])

class RawArchiveTests(unittest.TestCase):
    def test_raw_attempts_separate_pilot_failures_and_returned(self):
        from experiments.task_preferences.sources import summarize_raw
        rows = [dict(request={'phase':'main'},status='received'),
                dict(request={'phase':'main'},status='uncertain'),
                dict(request={'phase':'pilot'},status='received'),
                dict(request={'phase':'main'},status='incomplete')]
        result = summarize_raw(rows)
        self.assertEqual(result['main']['returned'], 2)
        self.assertEqual(result['main']['unknown'], 1)
        self.assertEqual(result['pilot']['returned'], 1)

class ExplorerTests(unittest.TestCase):
    def test_interactions_in_dom_fixture(self):
        import shutil
        import subprocess
        node = shutil.which('node')
        if node is None: self.skipTest('Node unavailable; DOM unit fixture not executed')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'run'
            build(root)
            proc = subprocess.run([node,str(Path(__file__).with_name('explorer_test.js')),str(root/'stimulus_review.html')],capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)

class EvidenceTests(unittest.TestCase):
    def test_sealed_evidence_rejects_tampering(self):
        from experiments.task_preferences.workflow import seal, replay
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'run'; build(root)
            (root/'source_manifest.json').write_text('{"status":"blocked"}')
            seal(root)
            self.assertEqual(replay(root)['status'],'pass')
            (root/'source_manifest.json').write_text('{"status":"verified"}')
            with self.assertRaises(ValueError): replay(root)
            with self.assertRaises(FileExistsError): seal(root)

if __name__ == '__main__': unittest.main()
