"""Build the full training reference index and repeat the saved 100 previews.

python -m BAMAS.single_agent.expand_embeddings

Uses Azure embeddings, never an answering LLM. Successful embedding batches are
cached immediately; re-running resumes from the cache and completed suite IDs.
"""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

from .common import (DEFAULT_OUTPUT, DEFAULT_PREDICTOR, DEFAULT_PREPARED, GROUPS,
                     ROOT, append_jsonl, file_hash, load_env, number, question_key,
                     read_json, read_jsonl, text_of, write_json)
from .index import NeighborIndex, clean_rows
from .providers import Embedder, embedding_spec

FULL_INDEX = DEFAULT_OUTPUT / "azure_index_full_training_v1"
BUILD_LOG = DEFAULT_OUTPUT / "full_embedding_batches.jsonl"


def aggregate_training(rows):
    """One reference per normalized question; mean observed labels per pool.

    Repeated observations contribute to one reference's label, never additional
    neighbor votes. Unknown labels remain unknown. The source files are untouched.
    """
    grouped = defaultdict(list)
    for row in rows:
        if row.get("split") != "train":
            raise ValueError("Reference rows must have split=train")
        grouped[question_key(text_of(row))].append(row)
    result, duplicates = [], []
    for key, observations in grouped.items():
        labels = {}
        for group in GROUPS:
            values = [number(r["difficulty"][group], f"difficulty.{group}", 0, 1)
                      for r in observations if r.get("difficulty", {}).get(group) is not None]
            labels[group] = sum(values) / len(values) if values else None
        first = observations[0]
        result.append({"question": text_of(first), "sample_id": first.get("sample_id"),
                       "eval_name": first.get("eval_name"), "split": "train", "difficulty": labels})
        if len(observations) > 1:
            duplicates.append({"question_key": key, "source_sample_ids": [r.get("sample_id") for r in observations],
                               "observations": len(observations), "merged_difficulty": labels,
                               "source_difficulties": [r.get("difficulty") for r in observations]})
    return result, duplicates


def build_full_index():
    from BAMAS.difficulty.inputs import contract_id

    load_env(ROOT / ".env")
    manifest = read_json(DEFAULT_PREPARED / "manifest.json")
    contract = contract_id(manifest)
    if contract != contract_id(read_json(DEFAULT_PREDICTOR / "manifest.json")):
        raise ValueError("Predictor/prepared pool contract mismatch")
    spec = embedding_spec("azure")
    sources = {split: file_hash(DEFAULT_PREPARED / f"{split}.jsonl")
               for split in ("train", "validation", "test")}
    if (FULL_INDEX / "index.json").exists():
        index = NeighborIndex.load(FULL_INDEX)
        if (index.metadata.get("prepared_source_sha256") != sources
                or index.metadata["embedding"] != spec or index.metadata["pool_contract_id"] != contract):
            raise ValueError("Existing full index differs from current data/configuration; choose a new version")
        print(f"Reusing verified full index: {len(index.rows):,} reference questions.", flush=True)
        return index

    raw_train = read_jsonl(DEFAULT_PREPARED / "train.jsonl")
    training, duplicates = aggregate_training(raw_train)
    validation = read_jsonl(DEFAULT_PREPARED / "validation.jsonl")
    calibration = clean_rows(validation, "validation")
    train_keys = {question_key(text_of(r)) for r in training}
    val_keys = {question_key(text_of(r)) for r in validation}
    test_keys = {question_key(text_of(r)) for r in read_jsonl(DEFAULT_PREPARED / "test.jsonl")}
    if train_keys & val_keys or train_keys & test_keys or val_keys & test_keys:
        raise ValueError("Normalized question overlap across development/evaluation splits")
    print(f"Full corpus: {len(training):,} unique training references; {len(calibration):,} validation questions.", flush=True)
    print(f"Merged repeated training observations: {len(raw_train)-len(training)}. Test labels excluded.", flush=True)
    write_json(DEFAULT_OUTPUT / "full_reference_duplicates.json", {
        "policy": "Per-pool mean of observed labels for repeated normalized training questions; missing labels excluded.",
        "source_training_rows": len(raw_train), "unique_training_questions": len(training), "duplicates": duplicates})
    started = time.perf_counter()
    usage = {}
    embedder = Embedder(spec, DEFAULT_OUTPUT / "embeddings.sqlite3", batch_size=128)
    try:
        for split, texts in (("train", [text_of(r) for r in training]),
                             ("validation", [r["prompt"] for r in calibration])):
            totals = {"new_vectors": 0, "api_requests": 0, "api_tokens": 0, "transient_failures": 0}
            last_progress = 0

            def progress(event):
                nonlocal last_progress
                for field in ("new_vectors", "api_requests"):
                    totals[field] += event[field]
                if totals["api_tokens"] is not None:
                    totals["api_tokens"] = None if event["api_tokens"] is None else totals["api_tokens"] + event["api_tokens"]
                append_jsonl(BUILD_LOG, {"created_at": datetime.now(timezone.utc).isoformat(),
                                        "split": split, **event})
                if totals["new_vectors"] - last_progress >= 1024:
                    print(f"{split}: cached {totals['new_vectors']:,} new vectors this invocation ({len(texts):,} questions total).", flush=True)
                    last_progress = totals["new_vectors"]

            for attempt in range(4):
                try:
                    vectors, final_usage = embedder.encode(texts, progress=progress)
                    del vectors
                    break
                except RuntimeError as exc:
                    transient = any(label in str(exc) for label in
                                    ("ConnectionError", "Timeout", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504"))
                    if not transient or attempt == 3:
                        raise
                    totals["transient_failures"] += 1
                    delay = 5 * (attempt + 1)
                    print(f"{split}: transient embedding failure; resume cached progress in {delay}s (retry {attempt+1}/3).", flush=True)
                    time.sleep(delay)
            usage[split] = {**totals, "questions": len(texts),
                            "initially_cached_questions": len(texts)-totals["new_vectors"],
                            "final_encode_usage": final_usage,
                            "accounting_note": "API-reported usage for successful batches in this invocation. Usage for failed requests, if charged, is unknown."}
            print(f"{split}: all {len(texts):,} question embeddings ready.", flush=True)
            write_json(DEFAULT_OUTPUT / "full_embedding_progress.json", usage)

        print("Calibrating similarity support against the full training collection...", flush=True)
        index = NeighborIndex.build(training, validation, embedder, contract)
        index.metadata.update(reserved_training_keys=sorted(train_keys), reserved_validation_keys=sorted(val_keys),
                              prepared_source_sha256=sources, prefetch_usage=usage,
                              duplicate_policy="observed per-pool mean for repeated normalized training questions",
                              source_training_rows=len(raw_train), source_validation_rows=len(validation),
                              build_seconds=time.perf_counter()-started, test_questions_in_reference=0)
        index.save(FULL_INDEX)
        index = NeighborIndex.load(FULL_INDEX)
        print(f"Full index verified: {len(index.rows):,} references; similarity threshold={index.metadata['min_similarity']:.4f}.", flush=True)
        return index
    finally:
        embedder.close()


def activate(index):
    """Keep an archived copy of the previous default before publishing the pair."""
    active = DEFAULT_OUTPUT / "azure_index"
    if (active / "index.json").exists():
        previous = NeighborIndex.load(active)
        if previous.metadata["index_id"] == index.metadata["index_id"]:
            return
        archive = DEFAULT_OUTPUT / f"azure_index_previous_{previous.metadata['index_id'][:12]}"
        archive.mkdir(exist_ok=True)
        for name in ("index.json", "vectors.npz"):
            destination = archive / name
            if destination.exists() and file_hash(destination) != file_hash(active / name):
                raise ValueError("Previous index archive differs; refusing overwrite")
            if not destination.exists():
                shutil.copy2(active / name, destination)
        NeighborIndex.load(archive)
    active.mkdir(exist_ok=True)
    for name in ("vectors.npz", "index.json"):
        staging = active / (name + ".next")
        shutil.copy2(FULL_INDEX / name, staging)
        staging.replace(active / name)
    if NeighborIndex.load(active).metadata["index_id"] != index.metadata["index_id"]:
        raise RuntimeError("Default index activation verification failed")
    print("Default Azure index updated; the previous index is archived.", flush=True)


def compare_runs(index):
    """Describe retrieval changes, without treating coverage tags as truth."""
    records = read_jsonl(DEFAULT_OUTPUT / "routing_previews.jsonl")
    suites = defaultdict(list)
    for record in records:
        if record.get("suite_run_id"):
            suites[record["suite_run_id"]].append(record)
    latest = [r for r in records if r.get("suite_run_id") and r["index_id"] == index.metadata["index_id"]]
    if len(latest) != 100:
        raise ValueError("Expected exactly one complete expanded-index suite")
    old_runs = [rows for rows in suites.values() if len(rows) == 100 and rows[0]["index_id"] != index.metadata["index_id"]]
    if not old_runs:
        return
    old = old_runs[-1]
    previous = {r["source_task_id"]: r for r in old}
    if set(previous) != {r["source_task_id"] for r in latest}:
        raise ValueError("Comparison suites have different questions")
    for record in latest:
        before = previous[record["source_task_id"]]
        if (record["question"] != before["question"] or record["predictor_id"] != before["predictor_id"]
                or record["runtime_id"] != before["runtime_id"]
                or record["routing_settings"] != before["routing_settings"]):
            raise ValueError("Question, predictor, runtime or routing settings changed between runs")
        if any(abs(record["neural_difficulty"][g]-before["neural_difficulty"][g]) > 1e-6 for g in GROUPS):
            raise ValueError("Neural difficulty changed during retrieval-only comparison")

    def metrics(rows):
        return {"index_id": rows[0]["index_id"], "questions": len(rows),
                "similarity_threshold": rows[0]["retrieval"]["min_similarity"],
                "retrieval_supported": sum(r["retrieval"]["within_support"] for r in rows),
                "combined_supported": sum(r["within_support"] for r in rows),
                "mean_nearest_cosine_similarity": sum(r["retrieval"]["nearest_similarity"] for r in rows)/len(rows),
                "embedding_api_requests": sum(r["embedding_usage"]["api_requests"] for r in rows),
                "answer_api_requests": sum(r["answer_api_requests"] for r in rows)}

    write_json(DEFAULT_OUTPUT / "expanded_index_comparison.json", {
        "earlier": metrics(old), "expanded": metrics(latest),
        "mean_absolute_difficulty_change": {
            g: sum(abs(r["difficulty"][g]-previous[r["source_task_id"]]["difficulty"][g]) for r in latest)/100
            for g in GROUPS},
        "interpretation": "Same-question retrieval comparison with unchanged neural predictions and routing settings. Similarity/support changes are not measured accuracy gains."})


def main():
    from .run_diverse_suite import main as run_suite
    index = build_full_index()
    run_suite(["--index", str(FULL_INDEX), "--run-label", "Expanded training index",
               "--summary", str(DEFAULT_OUTPUT / "diverse_100_full_summary.json")])
    compare_runs(index)
    activate(index)
    print("Expansion, same-question rerun, and readable reports completed.", flush=True)


if __name__ == "__main__":
    main()
