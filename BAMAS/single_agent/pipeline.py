"""Predict difficulty and preview model selection without generating an answer."""

from datetime import datetime, timezone
import time

from .common import GROUPS, normalize, number


class NeuralPredictor:
    def __init__(self, path, device="auto"):
        from BAMAS.difficulty.model import DifficultyPredictor
        from BAMAS.difficulty.inputs import contract_id
        self.model = DifficultyPredictor.load(path, device=device)
        self.contract = contract_id(self.model.manifest)
        self.identity = self.model.metadata["predictor_id"]

    def predict(self, text):
        from BAMAS.difficulty.inputs import controller_features
        return controller_features(self.model, [text])[0]


def blend(neural, retrieval, weight=.5, k=8):
    weight = number(weight, "retrieval_weight", 0, 1)
    result, weights = {}, {}
    for group in GROUPS:
        base = number(neural[group], f"neural difficulty.{group}", 0, 1)
        neighbor = retrieval["difficulty"][group]
        amount = weight * min(1, retrieval["effective_neighbors"][group] / k) if neighbor is not None else 0
        result[group] = (1-amount)*base + amount*(neighbor if neighbor is not None else base)
        weights[group] = amount
    return result, weights


def select_model(difficulty, supported, config, target_quality=.8):
    target = number(target_quality, "target_quality", 0, 1)
    all_models = config["models"]
    eligible = [m for m in all_models if 1-difficulty[m["pool"]] >= target] if supported else []
    reason = "lowest configured cost among pools meeting estimated quality target"
    if not eligible:
        eligible = [m for m in all_models if m["pool"] == "strong"]
        reason = "strong-pool fallback: " + ("insufficient input-similarity support" if not supported else "no pool meets estimated quality target")
    priced = all(m["input_usd_per_million"] > 0 and m["output_usd_per_million"] > 0 for m in eligible)
    if supported and eligible and reason.startswith("lowest") and not priced:
        reason = "lowest pool tier meeting estimated quality target; token prices unavailable"
    def order(model):
        cost = (1000*model["input_usd_per_million"] + config["max_output_tokens"]*model["output_usd_per_million"])/1e6
        return (cost if priced else GROUPS.index(model["pool"]), model["id"])
    model = min(eligible, key=order)
    return model, {"selected_pool": model["pool"], "selected_model_id": model["id"], "selected_model": model["model"],
                   "reason": reason, "quality_target": target,
                   "target_met_by_estimate": bool(supported and 1-difficulty[model["pool"]] >= target),
                   "cost_order_basis": "configured rates at 1000 input tokens and output cap" if priced else "pool tier order; prices unavailable",
                   "eligible_model_ids": [m["id"] for m in eligible]}


class SingleAgentPipeline:
    def __init__(self, predictor, index, embedder, config, k=8, weight=.5, target=.8):
        if predictor.contract != index.metadata["pool_contract_id"]:
            raise ValueError("Retrieval index and neural predictor have different pool contracts")
        if embedder.spec != index.metadata["embedding"]:
            raise ValueError("Retrieval index and query embedding configurations differ; rebuild the index")
        if k < 1:
            raise ValueError("k must be positive")
        self.predictor, self.index, self.embedder, self.config = predictor, index, embedder, config
        self.k, self.weight, self.target = k, number(weight, "retrieval_weight", 0, 1), number(target, "target", 0, 1)

    def route(self, text):
        start = time.perf_counter()
        text = normalize(text)
        neural_start = time.perf_counter()
        features = self.predictor.predict(text)
        neural_seconds = time.perf_counter() - neural_start
        vectors, embedding_usage = self.embedder.encode([text])
        retrieval = self.index.query(text, vectors[0], k=self.k)
        difficulty, weights = blend(features["difficulty"], retrieval, self.weight, self.k)
        neural_support = features.get("input_support")
        # Both similarity checks must pass. Neither is an accuracy guarantee.
        supported = retrieval["within_support"] and bool(neural_support and neural_support["within_support"])
        model, selection = select_model(difficulty, supported, self.config, self.target)
        record = {"schema": "bamas-single-agent-v1", "created_at": datetime.now(timezone.utc).isoformat(),
                  "question": text, "runtime_id": self.config["runtime_id"], "predictor_id": self.predictor.identity,
                  "pool_contract_id": self.predictor.contract, "index_id": self.index.metadata.get("index_id"),
                  "label_source": self.index.metadata["label_source"],
                  "interpretation": "Historical pool quality-deficit estimates transferred to configured cloud pools; not calibrated live-model success probabilities.",
                  "neural_difficulty": features["difficulty"], "neural_input_support": neural_support,
                  "retrieval": retrieval, "retrieval_weight": weights, "difficulty": difficulty,
                  "estimated_quality": {g: 1-difficulty[g] for g in GROUPS}, "within_support": supported,
                  **selection, "timing": {"predictor_seconds": neural_seconds, "embedding_seconds": embedding_usage["seconds"],
                                          "routing_seconds": time.perf_counter()-start},
                  "embedding_usage": embedding_usage, "answer_api_requests": 0, "status": "routed"}
        record["routing_settings"] = {"k": self.k, "max_retrieval_weight": self.weight, "target_quality": self.target}
        return record, model

    def run(self, text):
        """Return a routing preview. Never invoke the selected answering model."""
        return self.route(text)[0]
