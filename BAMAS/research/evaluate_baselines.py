r"""Fixed-model GSM8K baselines using the existing Condition B evaluation protocol.

Run from the repository root:
    .\.venv-research\Scripts\python.exe -m BAMAS.research.evaluate_baselines
Completed responses are checkpointed and reused on the next invocation.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

from . import evaluator


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "BAMAS/data/processed/gsm8k_unused_predictor_train.jsonl"
MODELS = {
    "weak": {"arm": 0, "label": "nano", "deployment": "gpt-5-nano",
             "input_price": 0.05, "output_price": 0.40},
    "intermediate": {"arm": 1, "label": "mini", "deployment": "gpt-4.1-mini",
                     "input_price": 0.40, "output_price": 1.60},
    "strong": {"arm": 2, "label": "strong", "deployment": "gpt-5.1",
               "input_price": 1.375, "output_price": 11.00},
}
FIELDS = [
    "question_id", "selected_arm", "model_name", "difficulty_weak",
    "difficulty_intermediate", "ucb_nano", "ucb_mini", "ucb_strong",
    "selection_phase", "difficulty_strong", "input_tokens", "output_tokens",
    "correctness", "cost", "budget", "cost_weight", "latency", "reward",
]
DIFFICULTY_FIELDS = ("difficulty_weak", "difficulty_intermediate", "difficulty_strong")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_file(temporary, path):
    """Retry brief Windows/OneDrive locks without repeating answering requests."""
    for attempt in range(12):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(0.1 * 2 ** attempt, 1.0))


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    replace_file(temporary, path)


def save_csv(path, rows, contexts=None):
    contexts = contexts or {}
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=lambda row: row["question_id"]):
            writer.writerow({**row, **contexts.get(row["question_id"], {}),
                             "selection_phase": "fixed_baseline",
                             "ucb_nano": "", "ucb_mini": "", "ucb_strong": ""})
    replace_file(temporary, path)


def load_contexts(path, total):
    """Reuse question difficulty features; fixed models have no UCB scores."""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != total or [int(row["question_id"]) for row in rows] != list(range(1, total + 1)):
        raise ValueError("Reference results must contain the same ordered question IDs")
    return {int(row["question_id"]): {field: row[field] for field in DIFFICULTY_FIELDS}
            for row in rows}


def load_samples(path):
    with path.open(encoding="utf-8-sig") as stream:
        samples = [json.loads(line) for line in stream if line.strip()]
    if not samples:
        raise ValueError("The dataset is empty")
    for sample in samples:
        if not isinstance(sample.get("question"), str) or not isinstance(sample.get("answer"), str):
            raise ValueError("Every sample must have a question and reference answer")
    if path.resolve() == DATASET.resolve() and len(samples) != 2216:
        raise ValueError("Expected the same 2,216-question dataset used by Condition B")
    return samples


def protocol(path, base_url, model):
    return {
        "protocol_version": 1,
        "dataset_sha256": sha256(path),
        "grader_sha256": sha256(evaluator.__file__),
        "model": model,
        "base_url": base_url.rstrip("/"),
        "api": "responses",
        "prompt": "unmodified question; no system message",
        "max_output_tokens": 500,
        "temperature": "provider default",
        "reasoning_effort": "provider default",
        "budget": 0.001,
        "cost_weight": 0.2,
        "cost_scope": "answering tokens only; fixed experiment prices; no cached discount",
    }


def load_checkpoint(path, samples):
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            row = record["result"]
            qid = row["question_id"]
            if not 1 <= qid <= len(samples) or qid in records:
                raise ValueError("Checkpoint has an invalid or duplicate question ID")
            if (row["question"], row["reference_answer"]) != (
                    samples[qid - 1]["question"], samples[qid - 1]["answer"]):
                raise ValueError("Checkpoint questions differ from the dataset")
            records[qid] = row
    return records


def evaluate_one(client, baseline, spec, qid, sample):
    started = time.perf_counter()
    response = client.responses.create(
        model=spec["deployment"], input=sample["question"], max_output_tokens=500,
    )
    wall_latency = time.perf_counter() - started
    if response.usage is None:
        raise ValueError("Response has no token usage; cost cannot be recorded accurately")
    # Preserve incomplete responses too: the original runs grade the returned
    # output_text even when the 500-token cap exhausts a reasoning model's output.
    answer = response.output_text
    usage = response.usage
    cost = evaluator.calculate_cost(usage.input_tokens, usage.output_tokens,
                                    spec["input_price"], spec["output_price"])
    correctness = evaluator.evaluate_answer(answer, sample["answer"])
    completed = getattr(response, "completed_at", None)
    created = getattr(response, "created_at", None)
    latency = completed - created if completed is not None and created is not None else wall_latency
    incomplete = getattr(response, "incomplete_details", None)
    row = {
        "question_id": qid,
        "sample_id": sample.get("sample_id", "sha256:" + hashlib.sha256(
            sample["question"].encode()).hexdigest()),
        "baseline": "all_" + baseline,
        "selected_arm": spec["arm"], "model_name": spec["label"],
        "deployment": spec["deployment"], "response_model": response.model,
        "response_id": response.id, "response_status": response.status,
        "incomplete_reason": getattr(incomplete, "reason", "") or "",
        "question": sample["question"], "reference_answer": sample["answer"],
        "model_answer": answer, "extracted_answer": evaluator.extract_final_answer(answer),
        "input_tokens": usage.input_tokens,
        "cached_input_tokens": getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0),
        "output_tokens": usage.output_tokens,
        "reasoning_tokens": getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", 0),
        "correctness": correctness, "cost": cost,
        "input_usd_per_million": spec["input_price"],
        "output_usd_per_million": spec["output_price"],
        "budget": 0.001, "cost_weight": 0.2,
        "latency": latency, "wall_latency": wall_latency,
        "reward": evaluator.calculate_reward(correctness, cost, 0.001, 0.2),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return {"result": row, "response": response.model_dump(mode="json")}


def summarize(baseline, records, total):
    rows = list(records.values())
    count = len(rows)
    return {
        "baseline": "all_" + baseline, "deployment": MODELS[baseline]["deployment"],
        "completed": count, "expected": total, "complete": count == total,
        "correct": sum(row["correctness"] for row in rows),
        "accuracy": sum(row["correctness"] for row in rows) / count if count else None,
        "total_cost_usd": sum(row["cost"] for row in rows),
        "mean_latency_seconds": sum(row["latency"] for row in rows) / count if count else None,
        "mean_reward": sum(row["reward"] for row in rows) / count if count else None,
        "incomplete_responses": sum(row["response_status"] == "incomplete" for row in rows),
        "empty_answers": sum(not row["model_answer"].strip() for row in rows),
    }


def run_baseline(client, baseline, samples, dataset_path, output_dir, limit=None, workers=1, contexts=None):
    spec = MODELS[baseline]
    stem = output_dir / f"gsm8k_baseline_all_{baseline}"
    manifest_path = stem.with_suffix(".manifest.json")
    checkpoint_path = stem.with_suffix(".responses.jsonl")
    csv_path = stem.with_suffix(".csv")
    summary_path = stem.with_suffix(".summary.json")
    identity = protocol(dataset_path, str(client.base_url), spec)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"Protocol changed for {baseline}; use a new output directory")
    else:
        if checkpoint_path.exists() or csv_path.exists():
            raise ValueError(f"Existing results have no manifest: {stem}")
        save_json(manifest_path, identity)
    records = load_checkpoint(checkpoint_path, samples)
    pending = [(qid, sample) for qid, sample in enumerate(samples, 1)
               if qid not in records and (limit is None or qid <= limit)]
    print(f"{baseline}: {len(records)}/{len(samples)} saved; {len(pending)} pending", flush=True)
    # Batches bound in-flight calls. Stop submitting on failure and still save
    # any successful requests already in the same batch, avoiding paid repeats.
    with checkpoint_path.open("a", encoding="utf-8") as checkpoint, ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for offset in range(0, len(pending), workers):
                batch = pending[offset:offset + workers]
                futures = [pool.submit(evaluate_one, client, baseline, spec, qid, sample)
                           for qid, sample in batch]
                errors = []
                for future in futures:
                    try:
                        record = future.result()
                    except Exception as error:
                        errors.append(error)
                        continue
                    checkpoint.write(json.dumps(record, ensure_ascii=False) + "\n")
                    checkpoint.flush()
                    os.fsync(checkpoint.fileno())
                    records[record["result"]["question_id"]] = record["result"]
                # CSVs are sorted by dataset order even with concurrent requests.
                save_csv(csv_path, records.values(), contexts)
                save_json(summary_path, summarize(baseline, records, len(samples)))
                if errors:
                    raise errors[0]
                if offset == 0 or len(records) % 25 < workers or offset + workers >= len(pending):
                    summary = summarize(baseline, records, len(samples))
                    print(f"{baseline}: {len(records)}/{len(samples)}; "
                          f"accuracy={summary['accuracy']:.2%}; "
                          f"cost=${summary['total_cost_usd']:.6f}", flush=True)
        finally:
            save_csv(csv_path, records.values(), contexts)
            save_json(summary_path, summarize(baseline, records, len(samples)))
    return summarize(baseline, records, len(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--limit", type=int, help="Only process the first N questions; later runs resume")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent requests per model")
    parser.add_argument("--base-url", help="Azure /openai/v1/ URL; defaults to local environment")
    parser.add_argument("--dry-run", action="store_true", help="Validate data and print settings without API calls")
    parser.add_argument("--export-only", action="store_true", help="Rebuild CSVs from saved responses without API calls")
    parser.add_argument("--context-results", type=Path,
                        help="Existing results supplying difficulty features for the same question IDs")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    samples = load_samples(args.dataset)
    models = list(MODELS) if args.model == "all" else [args.model]
    context_path = args.context_results
    if context_path is None and args.dataset.resolve() == DATASET.resolve():
        context_path = ROOT / "results/gsm8k_conditionB_finalres.csv"
    contexts = load_contexts(context_path, len(samples)) if context_path else {}
    if args.dry_run:
        print(json.dumps({"questions": len(samples), "models": {m: MODELS[m] for m in models},
                          "output_dir": str(args.output_dir), "max_output_tokens": 500}, indent=2))
        return
    if args.export_only:
        for baseline in models:
            stem = args.output_dir / f"gsm8k_baseline_all_{baseline}"
            records = load_checkpoint(stem.with_suffix(".responses.jsonl"), samples)
            save_csv(stem.with_suffix(".csv"), records.values(), contexts)
            save_json(stem.with_suffix(".summary.json"), summarize(baseline, records, len(samples)))
            print(f"{baseline}: exported {len(records)} saved responses; no API calls")
        return
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("AZURE_API_KEY")
    base_url = args.base_url or os.environ.get("AZURE_OPENAI_BASE_URL") or os.environ.get("AZURE_CHAT_ENDPOINT")
    if not api_key or not base_url:
        parser.error("Set AZURE_OPENAI_API_KEY/AZURE_API_KEY and AZURE_OPENAI_BASE_URL/AZURE_CHAT_ENDPOINT")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    with OpenAI(api_key=api_key, base_url=base_url, timeout=90.0, max_retries=2) as client:
        for baseline in models:
            try:
                run_baseline(client, baseline, samples, args.dataset, args.output_dir,
                             args.limit, args.workers, contexts)
            except APIStatusError as error:
                failures.append(baseline)
                print(f"{baseline}: Azure HTTP {error.status_code} "
                      f"(code={error.code or 'unspecified'}) for deployment "
                      f"'{MODELS[baseline]['deployment']}' on '{client.base_url.host}'. "
                      "Check deployment availability, credentials, and endpoint. "
                      "Completed responses remain saved.", flush=True)
            except APIConnectionError:
                failures.append(baseline)
                print(f"{baseline}: cannot connect to '{client.base_url.host}'. "
                      "Completed responses remain saved.", flush=True)
    if failures:
        parser.exit(1, "Baselines requiring a retry: " + ", ".join(failures) + "\n")


if __name__ == "__main__":
    main()
