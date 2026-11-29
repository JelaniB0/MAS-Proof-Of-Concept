"""Exercise shared loading, per-question reporting and prompt isolation together."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from BAMAS.single_agent.__main__ import main
from BAMAS.single_agent.common import GROUPS, append_jsonl, read_jsonl, write_json
from BAMAS.single_agent.demo import FixturePredictor, demo_config
from BAMAS.single_agent.index import NeighborIndex
from BAMAS.single_agent.providers import Embedder, embedding_spec


class BatchCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = directory = Path(self.temporary.name)
        self.cache = directory / "cache.sqlite3"
        embedder = Embedder(embedding_spec("demo"), self.cache)
        try:
            training = [
                {"split": "train", "prompt": text, "difficulty": dict(zip(GROUPS, values))}
                for text, values in (("seed oranges arithmetic exercise", (.1, .05, .01)),
                                     ("seed polynomial algebra exercise", (.8, .4, .1)))
            ]
            index = NeighborIndex.build(training, [{"split": "validation", "prompt": "seed oranges practice"}],
                                        embedder, FixturePredictor.contract, "synthetic-test")
            index.save(directory / "index")
        finally:
            embedder.close()
        write_json(directory / "config.json", demo_config())
        self.tasks = [{"sample_id": "task-1", "question": "seed oranges arithmetic task", "expected_answer": "DO-NOT-SEND-THIS"},
                      {"sample_id": "task-2", "question": "seed polynomial algebra task"}]
        for task in self.tasks:
            append_jsonl(directory / "tasks.jsonl", task)
        self.predictor = FixturePredictor()
        self.predictor.model = None

    def arguments(self, command, *extra):
        return [command, "--output", str(self.directory / (command + ".jsonl")),
                "--config", str(self.directory / "config.json"),
                "--index", str(self.directory / "index"), "--cache", str(self.cache),
                "--env-file", str(self.directory / "missing.env"), "--show-neighbors", "1", *extra]

    def assert_preview(self, record):
        self.assertEqual(record["status"], "routed")
        self.assertEqual(record["answer_api_requests"], 0)
        self.assertEqual(set(record["difficulty"]), set(GROUPS))
        for field in ("answer", "usage", "estimated_answer_cost_usd", "response_model"):
            self.assertNotIn(field, record)
        self.assertNotIn("answer_seconds", record["timing"])

    def test_batch_loads_predictor_once_and_reports_previews_without_answer_calls(self):
        terminal = io.StringIO()
        with patch("BAMAS.single_agent.__main__.NeuralPredictor", return_value=self.predictor) as load_predictor, \
             patch("requests.post", side_effect=AssertionError("Unexpected real network request")) as request, \
             patch("BAMAS.single_agent.providers.answer_once", side_effect=AssertionError("Unexpected answering call")) as answer, \
             redirect_stdout(terminal):
            status = main(self.arguments("batch", "--input", str(self.directory / "tasks.jsonl")))
        self.assertEqual(status, 0)
        load_predictor.assert_called_once()
        request.assert_not_called()
        answer.assert_not_called()
        records = read_jsonl(self.directory / "batch.jsonl")
        self.assertEqual([r["source_task_id"] for r in records], ["task-1", "task-2"])
        self.assertEqual([r["batch_position"] for r in records], [1, 2])
        output = terminal.getvalue()
        for task, record in zip(self.tasks, records):
            self.assert_preview(record)
            self.assertEqual(record["question"], task["question"])
            self.assertEqual(len(record["retrieval"]["neighbors"]), 2)
            neighbor = record["retrieval"]["neighbors"][0]
            self.assertIn(neighbor["prompt"], output)
            self.assertIn(f"similarity={neighbor['cosine_similarity']:.4f}", output)
        self.assertEqual(output.count("  1. similarity="), 2)
        self.assertNotIn("  2. similarity=", output)
        self.assertIn("Question 1/2 [task-1]", output)
        self.assertIn("Question 2/2 [task-2]", output)
        self.assertIn("Predicted difficulty", output)
        self.assertNotIn("Input tokens:", output)
        self.assertNotIn("Estimated answer cost:", output)
        self.assertNotIn("DO-NOT-SEND-THIS", output)

    def test_interactive_and_run_route_aliases_reuse_predictor_for_multiple_questions(self):
        for command in ("interactive", "run", "route"):
            with self.subTest(command=command):
                terminal = io.StringIO()
                with patch("BAMAS.single_agent.__main__.NeuralPredictor", return_value=self.predictor) as load_predictor, \
                     patch("builtins.input", side_effect=["", *[t["question"] for t in self.tasks], "/quit"]), \
                     patch("requests.post", side_effect=AssertionError("Unexpected network request")) as request, \
                     redirect_stdout(terminal):
                    status = main(self.arguments(command))
                self.assertEqual(status, 0)
                load_predictor.assert_called_once()
                request.assert_not_called()
                records = read_jsonl(self.directory / (command + ".jsonl"))
                self.assertEqual([r["question"] for r in records], [t["question"] for t in self.tasks])
                for record in records:
                    self.assert_preview(record)

    def test_run_with_text_is_also_a_preview(self):
        with patch("BAMAS.single_agent.__main__.NeuralPredictor", return_value=self.predictor), \
             patch("requests.post", side_effect=AssertionError("Unexpected network request")) as request, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(main(self.arguments("run", "--text", self.tasks[0]["question"])), 0)
        request.assert_not_called()
        records = read_jsonl(self.directory / "run.jsonl")
        self.assertEqual(len(records), 1)
        self.assert_preview(records[0])

    def test_interactive_closes_cleanly_on_end_of_input_or_interrupt(self):
        for ending in (EOFError, KeyboardInterrupt):
            with self.subTest(ending=ending), \
                 patch("BAMAS.single_agent.__main__.NeuralPredictor", return_value=self.predictor), \
                 patch("builtins.input", side_effect=ending), redirect_stdout(io.StringIO()):
                self.assertEqual(main(self.arguments("interactive")), 0)

    def test_interactive_can_recover_from_an_embedding_failure_without_reloading(self):
        original_encode = Embedder.encode
        calls = 0
        def encode(embedder, texts):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Embedding provider temporarily unavailable")
            return original_encode(embedder, texts)
        errors = io.StringIO()
        with patch("BAMAS.single_agent.__main__.NeuralPredictor", return_value=self.predictor) as load_predictor, \
             patch("builtins.input", side_effect=[*[t["question"] for t in self.tasks], "/exit"]), \
             patch.object(Embedder, "encode", autospec=True, side_effect=encode), \
             patch("requests.post", side_effect=AssertionError("Unexpected network request")), \
             redirect_stdout(io.StringIO()), redirect_stderr(errors):
            self.assertEqual(main(self.arguments("interactive")), 0)
        load_predictor.assert_called_once()
        self.assertIn("Embedding provider temporarily unavailable", errors.getvalue())
        records = read_jsonl(self.directory / "interactive.jsonl")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["question"], self.tasks[1]["question"])
        self.assert_preview(records[0])


if __name__ == "__main__":
    unittest.main()
