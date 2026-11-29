"""Free routing-only mechanics demo with synthetic predictions and labels."""

from datetime import datetime, timezone
from pathlib import Path

from .common import GROUPS, append_jsonl, fingerprint, write_json
from .index import NeighborIndex
from .pipeline import SingleAgentPipeline
from .providers import Embedder, embedding_spec


class FixturePredictor:
    contract = "synthetic-three-pool-fixture"
    identity = "synthetic-constant-predictor"

    def predict(self, text):
        return {"difficulty": dict(zip(GROUPS, [.5, .3, .1])), "input_support": {"within_support": True}}


def demo_config():
    models = [{"id": g, "pool": g, "model": "fixture-" + g, "endpoint": "https://example.invalid/chat/completions",
               "api_key_env": "UNUSED", "auth_header": "Authorization", "token_limit_field": "max_completion_tokens",
               "extra_body": {}, "input_usd_per_million": 0, "output_usd_per_million": 0} for g in GROUPS]
    config = {"models": models, "max_output_tokens": 256, "timeout": 30, "system_prompt": "Solve the task."}
    config["runtime_id"] = fingerprint(config)
    return config


def run_demo(output):
    directory = Path(output) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    predictor = FixturePredictor()
    training = []
    examples = [("arithmetic add apples", [0, .01, .01]),
                ("algebra quadratic roots", [.95, .02, .01]),
                ("proof topology compactness", [1, .99, .1])]
    for subject, target in examples:
        for variant in ("exercise", "problem"):
            training.append({"split": "train", "prompt": subject + " " + variant,
                             "difficulty": dict(zip(GROUPS, target))})
    validation = [{"split": "validation", "prompt": subject + " question"} for subject, _ in examples]
    queries = [subject + " task" for subject, _ in examples]
    embedder = Embedder(embedding_spec("demo"), directory / "cache.sqlite3")
    try:
        index = NeighborIndex.build(training, validation, embedder, predictor.contract, "synthetic-demo-only")
        index.save(directory / "index")
        index = NeighborIndex.load(directory / "index")
        pipeline = SingleAgentPipeline(predictor, index, embedder, demo_config(), k=2, weight=1, target=.65)
        records = []
        for text in queries:
            record = pipeline.run(text)
            append_jsonl(directory / "episodes.jsonl", record)
            records.append(record)
        summary = {"synthetic": True, "interpretation": "Mechanics only; no trained-model quality or cloud measurements.",
                   "questions_routed": len(records), "answer_api_requests": 0, "cloud_calls": 0, "output": str(directory),
                   "selections": [{"question": r["question"], "pool": r["selected_pool"], "difficulty": r["difficulty"]} for r in records]}
        write_json(directory / "summary.json", summary)
        return summary
    finally:
        embedder.close()
