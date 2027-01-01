"""Offline regression tests: the fake generator never reads a model."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class RunnerTest(unittest.TestCase):
    def invoke(self, exit_code, *, empty=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / 'fake-generator'
            binary.write_text(f'#!/bin/sh\necho B\nexit {exit_code}\n')
            binary.chmod(0o700)
            questions = root / 'questions.jsonl'
            questions.write_text('' if empty else json.dumps(dict(
                id='fixture', question='Pick B', answer='B',
                choices={k: k for k in 'ABCD'})) + '\n')
            out = root / 'out'
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('run_mcq.py')),
                '--questions', str(questions), '--binary', str(binary), '--model', 'stub=unused',
                '--out', str(out)], capture_output=True, text=True, timeout=5)
            summary = out / 'summary.json'
            return result, json.loads(summary.read_text()) if summary.exists() else None

    def test_partial_output_is_not_scored(self):
        result, summary = self.invoke(7)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('exited with status 7', result.stderr)
        self.assertIsNone(summary)

    def test_successful_completion_is_scored(self):
        result, summary = self.invoke(0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(summary['stub']['correct'], 1)

    def test_empty_input_is_rejected(self):
        result, summary = self.invoke(0, empty=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('no questions', result.stderr)
        self.assertIsNone(summary)
