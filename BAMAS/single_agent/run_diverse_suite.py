"""Run the balanced 100-question routing suite, appending without answer calls.

python -m BAMAS.single_agent.run_diverse_suite

Intended levels are author-assigned coverage tags, never predictor inputs or
measured accuracy labels. Identical completed runs are skipped on re-invocation.
"""

from collections import Counter
from contextlib import redirect_stdout
import argparse
from pathlib import Path
import time

from .__main__ import show
from .common import (DEFAULT_OUTPUT, DEFAULT_PREDICTOR, DEFAULT_PREPARED, GROUPS,
                     ROOT, append_jsonl, file_hash, fingerprint, load_config,
                     load_env, question_key, read_jsonl, text_of, write_json)
from .index import NeighborIndex
from .pipeline import NeuralPredictor, SingleAgentPipeline
from .providers import Embedder, embedding_spec

SUITE = Path(__file__).with_name("diverse_queries_100.jsonl")
OUTPUT = DEFAULT_OUTPUT / "routing_previews.jsonl"
SUMMARY = DEFAULT_OUTPUT / "diverse_100_summary.json"
LEVELS = ("introductory", "easy", "intermediate", "advanced", "expert")
SUITE_ID = "diverse-100-v1"


def validate_suite(tasks):
    if len(tasks) != 100 or len({t["sample_id"] for t in tasks}) != 100:
        raise ValueError("Expected exactly 100 unique task IDs")
    keys = {question_key(text_of(task)) for task in tasks}
    if len(keys) != 100:
        raise ValueError("Duplicate normalized questions in suite")
    subjects = Counter(task["subject"] for task in tasks)
    levels = Counter(task["intended_level"] for task in tasks)
    if len(subjects) != 10 or set(subjects.values()) != {10}:
        raise ValueError("Expected ten questions in each of ten subjects")
    if dict(levels) != dict.fromkeys(LEVELS, 20):
        raise ValueError("Expected twenty questions at each intended level")
    for subject in subjects:
        if Counter(t["intended_level"] for t in tasks if t["subject"] == subject) != Counter(dict.fromkeys(LEVELS, 2)):
            raise ValueError("Each subject needs two questions at each intended level")
    overlap = {}
    for split in ("train", "validation", "test"):
        path = DEFAULT_PREPARED / f"{split}.jsonl"
        overlap[split] = sum(question_key(text_of(row)) in keys for row in read_jsonl(path))
    if any(overlap.values()):
        raise ValueError(f"Exact normalized overlap with predictor development questions: {overlap}")
    return {"subjects": dict(subjects), "intended_levels": dict(levels),
            "exact_normalized_overlap": overlap,
            "interpretation": "Coverage tags are subjective, not validated difficulty targets. Exact matching does not exclude semantic overlap or pretraining exposure."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_OUTPUT / "azure_index")
    parser.add_argument("--run-label", default="Routing suite")
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    tasks = read_jsonl(SUITE)
    audit = validate_suite(tasks)
    print("Validated 100 unique questions: 10 subjects, 5 intended levels, zero exact development matches.", flush=True)
    load_env(ROOT / ".env")
    config = load_config(ROOT / "configs/azure.local.json")
    predictor = NeuralPredictor(DEFAULT_PREDICTOR)
    index = NeighborIndex.load(args.index)
    spec = embedding_spec("azure", predictor.model)
    embedder = Embedder(spec, DEFAULT_OUTPUT / "embeddings.sqlite3", predictor.model)
    try:
        pipeline = SingleAgentPipeline(predictor, index, embedder, config)
        descriptor = {"suite_id": SUITE_ID, "suite_sha256": file_hash(SUITE),
                      "predictor_id": predictor.identity, "index_id": index.metadata["index_id"],
                      "runtime_id": config["runtime_id"], "routing_settings": {"k": 8, "retrieval_weight": .5, "target_quality": .8}}
        run_id = fingerprint(descriptor)
        prefix = OUTPUT.read_bytes() if OUTPUT.exists() else b""
        existing = read_jsonl(OUTPUT) if prefix.strip() else []
        completed = [row for row in existing if row.get("suite_run_id") == run_id]
        ids = {row["source_task_id"] for row in completed}
        if len(ids) != len(completed) or not ids <= {t["sample_id"] for t in tasks}:
            raise ValueError("Duplicate or unknown suite IDs in destination log")
        pending = [t for t in tasks if t["sample_id"] not in ids]
        startup = time.perf_counter() - started
        print(f"Predictor loaded once. Existing suite records: {len(completed)}; questions remaining: {len(pending)}.", flush=True)
        prefetch = None
        if pending:
            # Cache embeddings in batches of sixteen instead of one cloud request
            # per question. Subsequent route() calls read these exact cached vectors.
            _, prefetch = embedder.encode([text_of(task) for task in pending])
            print(f"Embeddings ready: {prefetch['new_vectors']} new vectors, {prefetch['api_requests']} embedding requests. No answering requests.", flush=True)
            if prefix and not prefix.endswith(b"\n"):
                with OUTPUT.open("ab") as stream:
                    stream.write(b"\n")
            positions = {task["sample_id"]: i for i, task in enumerate(tasks, 1)}
            terminal_path = DEFAULT_OUTPUT / "diverse_100_terminal.log"
            with terminal_path.open("a", encoding="utf-8") as terminal:
                for task in pending:
                    record = pipeline.run(text_of(task))
                    if record["answer_api_requests"] != 0 or "answer" in record:
                        raise RuntimeError("Suite must only produce routing previews")
                    record.update(suite_id=SUITE_ID, suite_run_id=run_id,
                                  source_task_id=task["sample_id"], subject=task["subject"],
                                  intended_level=task["intended_level"],
                                  batch_position=positions[task["sample_id"]], batch_size=100)
                    record.update(run_label=args.run_label, reference_questions=len(index.rows),
                                  validation_questions=index.metadata["validation_questions"])
                    record["timing"]["startup_seconds"] = startup
                    append_jsonl(OUTPUT, record)
                    with redirect_stdout(terminal):
                        show(record)
                    terminal.flush()
                    completed.append(record)
                    if len(completed) % 10 == 0 or len(completed) == 100:
                        print(f"Saved {len(completed)}/100 routing previews.", flush=True)
        all_rows = read_jsonl(OUTPUT)
        records = [row for row in all_rows if row.get("suite_run_id") == run_id]
        if len(records) != 100 or {r["source_task_id"] for r in records} != {t["sample_id"] for t in tasks}:
            raise RuntimeError("Suite output is incomplete or duplicated")
        expected = {t["sample_id"]: text_of(t) for t in tasks}
        for row in records:
            if row["question"] != expected[row["source_task_id"]] or row["status"] != "routed":
                raise RuntimeError("Question/preview status mismatch")
            if row["answer_api_requests"] != 0 or {"answer", "usage", "estimated_answer_cost_usd"}.intersection(row):
                raise RuntimeError("Unexpected answer data in routing preview")
            if set(row["difficulty"]) != set(GROUPS) or any(not 0 <= v <= 1 for v in row["difficulty"].values()):
                raise RuntimeError("Invalid difficulty estimates")
        with OUTPUT.open("rb") as stream:
            if stream.read(len(prefix)) != prefix:
                raise RuntimeError("Existing output content changed")
        report = {**descriptor, "suite_run_id": run_id, "output": str(OUTPUT),
                  "questions_completed": 100, "new_records_this_invocation": len(pending),
                  "other_preserved_records": len(all_rows)-100, "total_output_records": len(all_rows),
                  "answer_api_requests": 0, "audit": audit,
                  "within_similarity_support": sum(bool(r["within_support"]) for r in records),
                  "mean_difficulty_by_intended_level": {
                      level: {g: sum(r["difficulty"][g] for r in records if r["intended_level"] == level)/20
                              for g in GROUPS} for level in LEVELS},
                  "embedding_prefetch_this_invocation": prefetch,
                  "elapsed_seconds": time.perf_counter()-started,
                  "interpretation": "Routing observations only. No answer generation, grading, policy learning, or calibrated difficulty-accuracy measurement."}
        report.update(run_label=args.run_label, reference_questions=len(index.rows),
                      validation_questions=index.metadata["validation_questions"])
        write_json(args.summary, report)
        from .report import export_reports
        exports = export_reports(OUTPUT)
        print(f"Complete: 100 suite records; {len(all_rows)-100} other records preserved; {len(all_rows)} total rows.", flush=True)
        print(f"Saved to {OUTPUT}", flush=True)
        print(f"Summary saved to {args.summary}", flush=True)
        print(f"Readable JSON and text refreshed: {exports['records']} saved previews.", flush=True)
        return 0
    finally:
        embedder.close()


if __name__ == "__main__":
    raise SystemExit(main())
