import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from BAMAS.single_agent.__main__ import evaluate
from BAMAS.single_agent.common import GROUPS, load_config, load_env, write_json
from BAMAS.single_agent.demo import FixturePredictor, demo_config, run_demo
from BAMAS.single_agent.index import NeighborIndex
from BAMAS.single_agent.pipeline import SingleAgentPipeline, blend, select_model
from BAMAS.single_agent.providers import Embedder, answer_once, embedding_spec, usage_of


def row(text, targets=(.2, .1, .05), split="train"):
    return {"prompt": text, "split": split, "difficulty": dict(zip(GROUPS, targets))}


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.embedder = Embedder(embedding_spec("demo"), self.directory / "cache.sqlite3")
        self.training = [row("apple orange arithmetic"), row("algebra roots polynomial", (.8, .4, .1))]
        self.validation = [row("apple orange question", split="validation")]

    def tearDown(self):
        self.embedder.close()
        self.temporary.cleanup()

    def build(self):
        return NeighborIndex.build(self.training, self.validation, self.embedder, FixturePredictor.contract)

    def test_calibration_does_not_depend_on_validation_outcomes(self):
        first = self.build()
        self.validation[0]["difficulty"] = {g: 1 for g in GROUPS}
        second = self.build()
        self.assertEqual(first.metadata["min_similarity"], second.metadata["min_similarity"])

    def test_training_rejects_test_rows_and_cross_split_duplicates(self):
        self.training[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "split=train"):
            self.build()
        self.training[0]["split"] = "train"
        self.validation[0]["prompt"] = "  APPLE orange arithmetic "
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.build()

    def test_self_match_is_excluded(self):
        index = self.build()
        vector, _ = self.embedder.encode([self.training[0]["prompt"]])
        result = index.query(self.training[0]["prompt"], vector[0])
        self.assertTrue(result["self_match_excluded"])
        self.assertEqual(len(result["neighbors"]), 1)
        self.assertEqual(result["neighbors"][0]["prompt"], self.training[1]["prompt"])

    def test_unknown_targets_are_not_zero_or_failure(self):
        self.training[0]["difficulty"]["weak"] = None
        index = self.build()
        index.metadata["min_similarity"] = -1
        vector, _ = self.embedder.encode(["apple orange"])
        result = index.query("apple orange", vector[0], prior_strength=0)
        self.assertEqual(result["observed_neighbors"]["weak"], 1)
        self.assertAlmostEqual(result["difficulty"]["weak"], .8)

    def test_retrieval_weights_similarity_and_obeys_support(self):
        index = self.build()
        vector, _ = self.embedder.encode(["apple orange"])
        index.metadata["min_similarity"] = -1
        result = index.query("apple orange", vector[0], prior_strength=0)
        self.assertLess(result["difficulty"]["weak"], .3)
        index.metadata["min_similarity"] = 1
        result = index.query("apple orange", vector[0])
        self.assertFalse(result["within_support"])
        self.assertTrue(all(v is None for v in result["difficulty"].values()))

    def test_cache_is_reused_and_namespaced(self):
        first, usage = self.embedder.encode(["orange apple"])
        second, usage = self.embedder.encode(["orange apple"])
        np.testing.assert_array_equal(first, second)
        self.assertEqual(usage["new_vectors"], 0)
        self.assertEqual(usage["cache_hits"], 1)
        spec = dict(self.embedder.spec, model="another-fixture")
        other = Embedder(spec, self.directory / "cache.sqlite3")
        try:
            _, usage = other.encode(["orange apple"])
            self.assertEqual(usage["cache_hits"], 0)
        finally:
            other.close()

    def test_artifact_round_trip_and_tampering(self):
        index = self.build()
        index.save(self.directory / "index")
        loaded = NeighborIndex.load(self.directory / "index")
        np.testing.assert_allclose(index.vectors, loaded.vectors, atol=1e-7)
        payload = json.loads((self.directory / "index/index.json").read_text())
        payload["rows"][0]["difficulty"]["weak"] = .99
        write_json(self.directory / "index/index.json", payload)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            NeighborIndex.load(self.directory / "index")

    def test_predictor_contract_and_embedding_mismatch_rejected(self):
        index = self.build()
        index.metadata["pool_contract_id"] = "wrong-roster"
        with self.assertRaisesRegex(ValueError, "pool contracts"):
            SingleAgentPipeline(FixturePredictor(), index, self.embedder, demo_config())
        index.metadata["pool_contract_id"] = FixturePredictor.contract
        index.metadata["embedding"] = {"backend": "openai"}
        with self.assertRaisesRegex(ValueError, "embedding configurations"):
            SingleAgentPipeline(FixturePredictor(), index, self.embedder, demo_config())

    def test_run_returns_preview_without_calling_answering_provider(self):
        pipeline = SingleAgentPipeline(FixturePredictor(), self.build(), self.embedder, demo_config())
        with patch("BAMAS.single_agent.providers.answer_once", side_effect=AssertionError("Unexpected answering call")) as answer:
            record = pipeline.run("apple orange addition")
        answer.assert_not_called()
        self.assertEqual(record["answer_api_requests"], 0)
        self.assertEqual(record["status"], "routed")
        for field in ("answer", "usage", "estimated_answer_cost_usd"):
            self.assertNotIn(field, record)

    def test_evaluation_rejects_training_and_validation_questions(self):
        pipeline = SingleAgentPipeline(FixturePredictor(), self.build(), self.embedder, demo_config())
        for text in (self.training[0]["prompt"], self.validation[0]["prompt"]):
            with self.assertRaisesRegex(ValueError, "disjoint"):
                evaluate(pipeline, [row(text, split="test")])

    def test_evaluation_reports_masked_pool_mse_for_real_observed_labels(self):
        pipeline = SingleAgentPipeline(FixturePredictor(), self.build(), self.embedder, demo_config())
        report = evaluate(pipeline, [row("apple orange held out problem", (.5, None, .1), split="test")])
        self.assertEqual(report["questions"], 1)
        self.assertEqual(report["metrics"]["neural"]["macro_mse"], 0)
        self.assertIsNone(report["metrics"]["neural"]["per_pool_mse"]["intermediate"])
        self.assertEqual(sum(report["selection_counts"].values()), 1)


class RoutingTests(unittest.TestCase):
    def test_neural_predictor_is_retained_when_neighbors_are_missing(self):
        neural = dict(zip(GROUPS, [.8, .5, .1]))
        retrieval = {"difficulty": dict.fromkeys(GROUPS), "effective_neighbors": dict.fromkeys(GROUPS, 0)}
        result, weights = blend(neural, retrieval)
        self.assertEqual(result, neural)
        self.assertEqual(sum(weights.values()), 0)

    def test_each_pool_can_be_selected_and_unsupported_uses_strong(self):
        for values, expected in (((.1, .05, .01), "weak"), ((.8, .1, .05), "intermediate"), ((.9, .8, .1), "strong")):
            model, _ = select_model(dict(zip(GROUPS, values)), True, demo_config(), .8)
            self.assertEqual(model["pool"], expected)
        model, result = select_model(dict.fromkeys(GROUPS, 0), False, demo_config())
        self.assertEqual(model["pool"], "strong")
        self.assertFalse(result["target_met_by_estimate"])

    def test_configured_costs_can_select_cheaper_eligible_model(self):
        config = demo_config()
        for model, price in zip(config["models"], (3, 1, 5)):
            model["input_usd_per_million"] = price
            model["output_usd_per_million"] = price
        chosen, selection = select_model(dict.fromkeys(GROUPS, .1), True, config)
        self.assertEqual(chosen["pool"], "intermediate")
        self.assertIn("configured rates", selection["cost_order_basis"])

    def test_demo_exercises_three_pools_without_network(self):
        with tempfile.TemporaryDirectory() as temporary, patch("requests.post", side_effect=AssertionError("Unexpected network")):
            result = run_demo(temporary)
        self.assertEqual(result["cloud_calls"], 0)
        self.assertEqual(result["answer_api_requests"], 0)
        self.assertEqual(result["questions_routed"], 3)
        self.assertEqual([r["pool"] for r in result["selections"]], list(GROUPS))


class ProviderTests(unittest.TestCase):
    def test_config_accepts_base_urls_and_preserves_full_operation_urls(self):
        config = demo_config()
        cases = [
            ("https://resource.openai.azure.com/openai/v1", "https://resource.openai.azure.com/openai/v1/chat/completions"),
            ("https://api.example.com/v1/?option=value", "https://api.example.com/v1/chat/completions?option=value"),
            ("https://resource.openai.azure.com/openai/deployments/chat/chat/completions?api-version=2024-10-21",
             "https://resource.openai.azure.com/openai/deployments/chat/chat/completions?api-version=2024-10-21"),
        ]
        for model, (endpoint, _) in zip(config["models"], cases):
            model["endpoint"] = endpoint
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            write_json(path, config)
            loaded = load_config(path)
        self.assertEqual([m["endpoint"] for m in loaded["models"]], [expected for _, expected in cases])

    def test_azure_embedding_spec_handles_v1_and_deployment_urls(self):
        base = {"AZURE_API_KEY": "secret", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "embed-v3"}
        for endpoint, expected in (("https://resource.openai.azure.com/openai/v1/chat/completions", "/openai/v1/embeddings"),
                                   ("https://resource.openai.azure.com/openai/deployments/chat/chat/completions?api-version=2024-10-21",
                                    "/openai/deployments/embed-v3/embeddings?api-version=2024-10-21")):
            with patch.dict(os.environ, dict(base, AZURE_CHAT_ENDPOINT=endpoint), clear=True):
                spec = embedding_spec("azure")
                self.assertEqual(spec["endpoint"], "https://resource.openai.azure.com" + expected)
                self.assertEqual(spec["model"], "embed-v3")

    def test_embedding_response_order_and_cache_accounting(self):
        spec = {"backend": "azure", "model": "embed", "endpoint": "https://example.invalid", "key_env": "KEY", "auth_header": "api-key"}
        response = {"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}], "usage": {"total_tokens": 9}}
        with tempfile.TemporaryDirectory() as temporary, patch("BAMAS.single_agent.providers.post_json", return_value=response) as request:
            embedder = Embedder(spec, Path(temporary)/"cache.sqlite3")
            try:
                vectors, usage = embedder.encode(["first", "second"])
                np.testing.assert_array_equal(vectors, np.eye(2))
                self.assertEqual(usage["api_tokens"], 9)
                _, usage = embedder.encode(["first"])
                self.assertEqual(usage["api_tokens"], 0)
                request.assert_called_once()
            finally:
                embedder.close()

    def test_chat_is_one_request_with_api_usage_and_no_tools(self):
        config = demo_config()
        response = {"model": "cloud-version", "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26,
                              "completion_tokens_details": {"reasoning_tokens": 4}}}
        with patch("BAMAS.single_agent.providers.post_json", return_value=response) as request:
            record = answer_once(config["models"][0], "question", config)
        request.assert_called_once()
        body = request.call_args.args[3]
        self.assertEqual(body["n"], 1)
        self.assertNotIn("tools", body)
        self.assertEqual(record["usage"]["total_tokens"], 26)
        self.assertEqual(record["usage"]["reasoning_tokens"], 4)
        self.assertIsNone(record["estimated_answer_cost_usd"])

    def test_unreported_tokens_are_null_instead_of_invented_zeros(self):
        result = usage_of({})
        self.assertIsNone(result["prompt_tokens"])
        self.assertEqual(result["source"], "unavailable")

    def test_answer_cost_uses_per_million_rates_without_double_counting_reasoning(self):
        config = demo_config()
        model = config["models"][0]
        model.update(input_usd_per_million=.25, output_usd_per_million=2)
        response = {"choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 6,
                              "completion_tokens_details": {"reasoning_tokens": 4}}}
        with patch("BAMAS.single_agent.providers.post_json", return_value=response):
            result = answer_once(model, "question", config)
        self.assertAlmostEqual(result["estimated_answer_cost_usd"], .000017)

    def test_dotenv_preserves_existing_process_environment(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"TEST_KEY": "process-value"}, clear=True):
            path = Path(temporary)/".env"
            path.write_text('TEST_KEY="file-value"\nDEPLOYMENT="text-embedding-3-small" # comment\n')
            load_env(path)
            self.assertEqual(os.environ["TEST_KEY"], "process-value")
            self.assertEqual(os.environ["DEPLOYMENT"], "text-embedding-3-small")


if __name__ == "__main__":
    unittest.main()
