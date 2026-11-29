import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from BAMAS.single_agent.common import GROUPS, append_jsonl
from BAMAS.single_agent.demo import FixturePredictor, demo_config
from BAMAS.single_agent.expand_embeddings import aggregate_training
from BAMAS.single_agent.index import NeighborIndex
from BAMAS.single_agent.pipeline import SingleAgentPipeline
from BAMAS.single_agent.providers import Embedder, embedding_spec
from BAMAS.single_agent.report import export_reports


def row(text, labels, split="train"):
    return {"question": text, "difficulty": dict(zip(GROUPS, labels)), "split": split}


class ExpansionTests(unittest.TestCase):
    def test_repeated_questions_merge_observed_labels_without_inventing_missing_labels(self):
        records, audit = aggregate_training([
            row("A question", (.2, None, .1)), row(" a QUESTION ", (.8, None, None)),
            row("Another question", (.3, .2, .1))])
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["difficulty"], dict(zip(GROUPS, (.5, None, .1))))
        self.assertEqual(audit[0]["observations"], 2)
        with self.assertRaisesRegex(ValueError, "split=train"):
            aggregate_training([row("held out", (.2, .1, 0), split="test")])

    def test_large_cloud_batches_obey_byte_bound_and_reuse_committed_vectors_after_failure(self):
        spec = {"backend": "azure", "model": "fixture", "endpoint": "https://example.invalid",
                "key_env": "KEY", "auth_header": "api-key"}
        texts = [f"{i:02d}" + "a" * 8189 for i in range(40)]
        requests, events = [], []

        def response(endpoint, key_env, auth_header, payload, timeout):
            content = payload["input"]
            self.assertLessEqual(sum(len(t.encode("utf-8")) for t in content), 16 * 8191)
            requests.append(content)
            if len(requests) == 2:
                raise RuntimeError("Cloud request failed (ConnectionError)")
            return {"data": [{"index": i, "embedding": [1, 0]} for i in range(len(content))],
                    "usage": {"total_tokens": len(content)}}

        with tempfile.TemporaryDirectory() as directory:
            embedder = Embedder(spec, Path(directory)/"vectors.sqlite3", batch_size=128)
            try:
                with patch("BAMAS.single_agent.providers.post_json", side_effect=response):
                    with self.assertRaisesRegex(RuntimeError, "ConnectionError"):
                        embedder.encode(texts, progress=events.append)
                    vectors, usage = embedder.encode(texts, progress=events.append)
                    self.assertEqual(len(vectors), 40)
                    self.assertEqual(usage["cache_hits"], 16)
                    self.assertEqual(usage["new_vectors"], 24)
                    self.assertEqual(sum(e["new_vectors"] for e in events), 40)
                    _, cached = embedder.encode(texts)
                    self.assertEqual(cached["api_requests"], 0)
                    self.assertEqual(cached["cache_hits"], 40)
            finally:
                embedder.close()

    def test_readable_exports_preserve_runs_and_hide_selection_internals(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            embedder = Embedder(embedding_spec("demo"), directory/"vectors.sqlite3")
            try:
                index = NeighborIndex.build([row("apple addition", (.2, .1, .05)),
                                             row("algebra roots", (.8, .4, .1))],
                                            [row("apple question", (.2, .1, .05), "validation")],
                                            embedder, FixturePredictor.contract)
                pipeline = SingleAgentPipeline(FixturePredictor(), index, embedder, demo_config())
                source = directory/"routing.jsonl"
                for label in ("Earlier preview", "Expanded training index"):
                    record = pipeline.run("apple arithmetic question")
                    record.update(run_label=label, reference_questions=2, suite_run_id=label)
                    append_jsonl(source, record)
                original = source.read_bytes()
                exports = export_reports(source)
                self.assertEqual(exports["records"], 2)
                self.assertEqual(source.read_bytes(), original)
                data = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertEqual([r["run"] for r in data], ["Earlier preview", "Expanded training index"])
                self.assertTrue(all("similar_questions" in r and "predicted_difficulty" in r for r in data))
                self.assertTrue(all("selected_model" not in r and "selected_pool" not in r for r in data))
                text = source.with_suffix(".txt").read_text(encoding="utf-8")
                self.assertEqual(text.count("Predicted difficulty (0=easier, 1=harder):"), 2)
                self.assertIn("Expanded training index", text)
            finally:
                embedder.close()


if __name__ == "__main__":
    unittest.main()
