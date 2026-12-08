"""Exercise paid-request checkpointing and the unchanged experiment contract offline."""

from contextlib import redirect_stdout
import io
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import NotFoundError, OpenAI

from BAMAS.research.evaluate_baselines import FIELDS, MODELS, replace_file, run_baseline


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "dataset.jsonl"
        self.samples = [{"question": "1 + 1?", "answer": "#### 2"},
                        {"question": "2 + 2?", "answer": "#### 4"}]
        self.dataset.write_text("".join(json.dumps(s) + "\n" for s in self.samples))
        self.requests = []
        self.fail_second = False
        self.incomplete = False
        self.no_usage = False
        http_client = httpx.Client(transport=httpx.MockTransport(self.respond))
        self.client = OpenAI(api_key="fixture", base_url="https://fixture.test/openai/v1/",
                             http_client=http_client, max_retries=0)
        self.addCleanup(self.client.close)

    def respond(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if self.fail_second and body["input"] == "2 + 2?":
            return httpx.Response(404, json={"error": {"message": "missing deployment"}})
        text = "" if self.incomplete else ("2" if body["input"] == "1 + 1?" else "4")
        data = {
            "id": "resp-fixture", "object": "response", "created_at": 1,
            "status": "incomplete" if self.incomplete else "completed",
            "incomplete_details": {"reason": "max_output_tokens"} if self.incomplete else None,
            "model": "gpt-5-nano-2025-08-07",
            "output": [{"type": "message", "id": "msg", "role": "assistant",
                        "status": "completed", "content": [{"type": "output_text",
                        "text": text, "annotations": []}]}],
            "usage": {"input_tokens": 20, "output_tokens": 30, "total_tokens": 50,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 10}},
        }
        if self.no_usage:
            data["usage"] = None
        return httpx.Response(200, json=data)

    def run_model(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return run_baseline(self.client, "weak", self.samples, self.dataset, self.root, **kwargs)

    def test_resume_does_not_repeat_paid_requests_and_saves_raw_responses(self):
        partial = self.run_model(limit=1)
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["completed"], 1)
        self.assertEqual(self.requests, [{"model": "gpt-5-nano", "input": "1 + 1?",
                                         "max_output_tokens": 500}])
        final = self.run_model()
        self.assertTrue(final["complete"])
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(final["accuracy"], 1.0)
        self.assertAlmostEqual(final["total_cost_usd"], 2 * (20 * .05 + 30 * .4) / 1e6)
        self.run_model()
        self.assertEqual(len(self.requests), 2)
        records = [json.loads(line) for line in (
            self.root / "gsm8k_baseline_all_weak.responses.jsonl").read_text().splitlines()]
        self.assertEqual(records[0]["response"]["id"], "resp-fixture")
        self.assertEqual(records[0]["result"]["response_model"], "gpt-5-nano-2025-08-07")
        self.assertEqual(records[0]["result"]["reasoning_tokens"], 10)

    def test_partial_batch_failure_retains_successful_responses(self):
        self.fail_second = True
        with self.assertRaises(NotFoundError):
            self.run_model(workers=2)
        saved = json.loads((self.root / "gsm8k_baseline_all_weak.summary.json").read_text())
        self.assertEqual(saved["completed"], 1)
        self.fail_second = False
        self.run_model(workers=2)
        self.assertEqual(len(self.requests), 3)

    def test_modified_dataset_cannot_mix_with_existing_results(self):
        self.run_model(limit=1)
        self.dataset.write_text(self.dataset.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Protocol changed"):
            self.run_model()
        self.assertEqual(len(self.requests), 1)

    def test_incomplete_empty_output_uses_original_grader(self):
        self.incomplete = True
        summary = self.run_model(limit=1)
        self.assertEqual(summary["incomplete_responses"], 1)
        self.assertEqual(summary["empty_answers"], 1)
        self.assertEqual(summary["correct"], 0)
        self.assertGreater(summary["total_cost_usd"], 0)

    def test_missing_usage_is_not_saved_as_free_response(self):
        self.no_usage = True
        with self.assertRaisesRegex(ValueError, "no token usage"):
            self.run_model(limit=1)
        summary = json.loads((self.root / "gsm8k_baseline_all_weak.summary.json").read_text())
        self.assertEqual(summary["completed"], 0)

    def test_model_mapping_matches_previous_runs(self):
        self.assertEqual([(m["deployment"], m["input_price"], m["output_price"])
                          for m in MODELS.values()],
                         [("gpt-5-nano", .05, .4), ("gpt-4.1-mini", .4, 1.6),
                          ("gpt-5.1", 1.375, 11.)])

    def test_csv_matches_original_layout_with_context_and_no_invented_ucb(self):
        context = {1: {"difficulty_weak": "0.3", "difficulty_intermediate": "0.2",
                       "difficulty_strong": "0.1"}}
        self.run_model(limit=1, contexts=context)
        path = self.root / "gsm8k_baseline_all_weak.csv"
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, [
                "question_id", "selected_arm", "model_name", "difficulty_weak",
                "difficulty_intermediate", "ucb_nano", "ucb_mini", "ucb_strong",
                "selection_phase", "difficulty_strong", "input_tokens", "output_tokens",
                "correctness", "cost", "budget", "cost_weight", "latency", "reward",
            ])
            rows = list(reader)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["difficulty_weak"], "0.3")
        self.assertEqual(rows[0]["selection_phase"], "fixed_baseline")
        self.assertEqual(rows[0]["ucb_nano"], "")
        self.assertEqual(rows[0]["model_name"], "nano")
        self.assertNotIn("model_answer", rows[0])
        record = json.loads((self.root / "gsm8k_baseline_all_weak.responses.jsonl").read_text())
        self.assertEqual(record["result"]["model_answer"], "2")

    def test_transient_windows_replace_lock_is_retried(self):
        temporary = self.root / "retry.tmp"
        target = self.root / "retry.json"
        temporary.write_text("saved")
        real_replace = Path.replace
        calls = []

        def replace(path, destination):
            calls.append(path)
            if len(calls) == 1:
                raise PermissionError("temporary sharing violation")
            return real_replace(path, destination)

        with patch.object(Path, "replace", replace), patch("BAMAS.research.evaluate_baselines.time.sleep"):
            replace_file(temporary, target)
        self.assertEqual(len(calls), 2)
        self.assertEqual(target.read_text(), "saved")


if __name__ == "__main__":
    unittest.main()
