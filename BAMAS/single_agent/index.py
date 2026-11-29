"""Training-only neighbors with validation-only input-support calibration."""

from pathlib import Path

import numpy as np

from .common import (GROUPS, file_hash, fingerprint, number, question_key,
                     read_json, text_of, write_json)
from .providers import unit


def difficulty_vector(row):
    target = row.get("difficulty", {})
    return [np.nan if target.get(g) is None else number(target[g], f"difficulty.{g}", 0, 1) for g in GROUPS]


def sample_rows(rows, limit):
    if limit is None:
        return rows
    if limit < 1:
        raise ValueError("Row limits must be positive")
    # Hash order prevents selecting the first dataset family in sorted exports.
    return sorted(rows, key=lambda r: question_key(text_of(r)))[:limit]


def clean_rows(rows, split):
    clean, seen = [], {}
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"Expected explicit split={split}; never fit retrieval on validation/test rows")
        text = text_of(row)
        key = question_key(text)
        values = difficulty_vector(row) if split == "train" else None
        if key in seen:
            if split == "train" and not np.allclose(seen[key], values, equal_nan=True):
                raise ValueError("Duplicate question has conflicting difficulty labels")
            continue
        seen[key] = values
        clean.append({"prompt": text, "question_key": key, "sample_id": row.get("sample_id"),
                      "eval_name": row.get("eval_name"),
                      **({"difficulty": dict(zip(GROUPS, [None if np.isnan(v) else v for v in values]))} if values is not None else {})})
    if not clean:
        raise ValueError(f"No usable {split} questions")
    return clean


def nearest_similarities(vectors, training):
    return np.concatenate([(vectors[start:start+128] @ training.T).max(axis=1)
                           for start in range(0, len(vectors), 128)])


class NeighborIndex:
    def __init__(self, rows, vectors, metadata):
        self.rows, self.vectors, self.metadata = rows, unit(vectors), metadata
        if len(rows) != len(self.vectors):
            raise ValueError("Index row/vector count mismatch")
        self.targets = np.array([difficulty_vector(r) for r in rows], dtype=float)
        if not np.isfinite(self.targets).any(axis=0).all():
            raise ValueError("Each pool needs observed training labels; missing labels are never failures")
        self.means = np.nanmean(self.targets, axis=0)

    @classmethod
    def build(cls, training, validation, embedder, contract, label_source="historical-routerbench"):
        train_keys = {question_key(text_of(row)) for row in training}
        validation_keys = {question_key(text_of(row)) for row in validation}
        if train_keys & validation_keys:
            raise ValueError("Training/validation question overlap; use disjoint normalized questions")
        rows, calibration = clean_rows(training, "train"), clean_rows(validation, "validation")
        targets = np.array([difficulty_vector(r) for r in rows])
        if not np.isfinite(targets).any(axis=0).all():
            raise ValueError("Each pool requires observed training labels")
        vectors, train_usage = embedder.encode([r["prompt"] for r in rows])
        heldout, val_usage = embedder.encode([r["prompt"] for r in calibration])
        threshold = float(np.quantile(nearest_similarities(heldout, vectors), .05))
        metadata = {"schema": "single-agent-neighbors-v1", "embedding": embedder.spec,
                    "pool_contract_id": contract, "label_source": label_source,
                    "input_version": "routerbench-task-v1", "min_similarity": threshold,
                    "support_method": "validation 5th percentile of nearest-training cosine similarity",
                    "training_questions": len(rows), "validation_questions": len(calibration),
                    "validation_keys": sorted(validation_keys),
                    "build_usage": {"train": train_usage, "validation": val_usage}}
        return cls(rows, vectors, metadata)

    def save(self, directory):
        directory = Path(directory)
        if (directory / "index.json").exists():
            raise ValueError("Index already exists; choose a new output directory")
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "vectors.npz", vectors=self.vectors)
        payload = {"metadata": self.metadata, "rows": self.rows,
                   "vectors_sha256": file_hash(directory / "vectors.npz")}
        payload["index_id"] = fingerprint(payload)
        write_json(directory / "index.json", payload)

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        payload = read_json(directory / "index.json")
        identity = payload.pop("index_id")
        if fingerprint(payload) != identity or file_hash(directory / "vectors.npz") != payload["vectors_sha256"]:
            raise ValueError("Index fingerprint/checksum mismatch")
        if payload["metadata"]["schema"] != "single-agent-neighbors-v1":
            raise ValueError("Unsupported index schema")
        payload["metadata"]["index_id"] = identity
        with np.load(directory / "vectors.npz", allow_pickle=False) as archive:
            return cls(payload["rows"], archive["vectors"], payload["metadata"])

    def query(self, text, vector, k=8, temperature=.1, prior_strength=2):
        if k < 1:
            raise ValueError("k must be positive")
        temperature = number(temperature, "temperature", .000001, 100)
        prior_strength = number(prior_strength, "prior_strength", 0, 100000)
        vector = unit([vector])[0]
        if len(vector) != self.vectors.shape[1]:
            raise ValueError("Query and index embedding dimensions differ")
        similarity = np.clip(self.vectors @ vector, -1, 1)
        # Exclude exact normalized self matches even during interactive demos.
        key = question_key(text)
        valid = np.array([r["question_key"] != key for r in self.rows])
        candidates = np.flatnonzero(valid)
        selected = candidates[np.argsort(-similarity[candidates], kind="stable")[:k]]
        threshold = self.metadata["min_similarity"]
        supported = selected[similarity[selected] >= threshold]
        estimates, effective, counts = {}, {}, {}
        for j, group in enumerate(GROUPS):
            observed = supported[np.isfinite(self.targets[supported, j])]
            counts[group] = len(observed)
            if not len(observed):
                estimates[group], effective[group] = None, 0.0
                continue
            weights = np.exp((similarity[observed] - similarity[observed].max())/temperature)
            weights /= weights.sum()
            n_eff = float(1 / (weights @ weights))
            estimate = float(weights @ self.targets[observed, j])
            estimates[group] = (n_eff*estimate + prior_strength*self.means[j])/(n_eff+prior_strength)
            effective[group] = n_eff
        return {"difficulty": estimates, "effective_neighbors": effective, "observed_neighbors": counts,
                "within_support": bool(len(supported)), "nearest_similarity": float(similarity[selected[0]]) if len(selected) else None,
                "min_similarity": threshold, "self_match_excluded": bool((~valid).any()),
                "neighbors": [{"sample_id": self.rows[i].get("sample_id"), "prompt": self.rows[i]["prompt"],
                    "cosine_similarity": float(similarity[i]), "used": bool(similarity[i] >= threshold),
                    "difficulty": self.rows[i]["difficulty"]} for i in selected]}
