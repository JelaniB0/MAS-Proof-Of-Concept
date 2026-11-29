"""Run from the workspace root: python -m BAMAS.single_agent --help."""

import argparse
import json
from pathlib import Path
import sys
import textwrap
import time

import numpy as np

from .common import (DEFAULT_OUTPUT, DEFAULT_PREDICTOR, DEFAULT_PREPARED, GROUPS, ROOT,
                     append_jsonl, load_config, load_env, question_key, read_json,
                     read_jsonl, text_of, write_json)
from .index import NeighborIndex, difficulty_vector, sample_rows
from .pipeline import NeuralPredictor, SingleAgentPipeline
from .providers import Embedder, embedding_spec


def show(record, neighbor_limit=3):
    print("\n" + "=" * 72)
    label = f"Question {record['batch_position']}/{record['batch_size']}" if "batch_position" in record else "Question"
    if record.get("source_task_id") is not None:
        label += f" [{record['source_task_id']}]"
    print(label + ": " + record["question"])
    print("Predicted difficulty (0=easier, 1=harder): " + ", ".join(f"{g}={v:.3f}" for g, v in record["difficulty"].items()))
    print("Difficulty estimates describe historical pools transferred to the configured cloud models.")
    if neighbor_limit:
        retrieval = record["retrieval"]
        neighbors = retrieval["neighbors"]
        print(f"Similar reference questions (showing {min(neighbor_limit, len(neighbors))} of {len(neighbors)}):")
        print(f"  Cosine similarity: higher means closer; support threshold={retrieval['min_similarity']:.4f}.")
        if not neighbors:
            print("  No reference neighbors returned.")
        for rank, neighbor in enumerate(neighbors[:neighbor_limit], 1):
            support = "above support threshold" if neighbor["used"] else "below support threshold"
            reference = f" | reference={neighbor['sample_id']}" if neighbor.get("sample_id") is not None else ""
            print(f"  {rank}. similarity={neighbor['cosine_similarity']:.4f} | {support}{reference}")
            print(textwrap.indent(neighbor["prompt"], "     "))
    print("Timing: " + ", ".join(f"{key}={value:.3f}s" for key, value in record["timing"].items() if key != "startup_seconds"))
    print(f"Similarity support: {record['within_support']}; query embedding cache hits: {record['embedding_usage']['cache_hits']}")


def parser():
    result = argparse.ArgumentParser(description="Preview difficulty and model selection across three pools; no answering-model calls.")
    sub = result.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Free synthetic mechanics demo; no cloud calls")
    demo.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "demo")
    build = sub.add_parser("build-index", help="Embed training questions, calibrate support using validation text (cloud charges apply)")
    build.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    build.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "azure_index")
    build.add_argument("--embedding-backend", choices=("azure", "openai", "mpnet"), default="azure")
    build.add_argument("--max-reference", type=int, default=500)
    build.add_argument("--max-validation", type=int, default=100)
    build.add_argument("--predictor", type=Path, default=DEFAULT_PREDICTOR)
    build.add_argument("--device", default="auto")
    build.add_argument("--env-file", type=Path, default=ROOT / ".env")
    build.add_argument("--cache", type=Path, default=DEFAULT_OUTPUT / "embeddings.sqlite3")
    for name, help_text in (("interactive", "Enter questions repeatedly, loading the predictor once; no answer calls"),
                            ("route", "Preview difficulty and selection; prompts interactively when --text is omitted"),
                            ("run", "Alias for routing previews; no answer calls"),
                            ("batch", "Preview difficulty and selection for a task JSONL; no answer calls"),
                            ("evaluate", "Compare neural, neighbor and hybrid pool-difficulty MSE on held-out labels")):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--index", type=Path, default=DEFAULT_OUTPUT / "azure_index")
        command.add_argument("--predictor", type=Path, default=DEFAULT_PREDICTOR)
        command.add_argument("--device", default="auto")
        command.add_argument("--config", type=Path, default=ROOT / "config.local.json")
        command.add_argument("--env-file", type=Path, default=ROOT / ".env")
        command.add_argument("--cache", type=Path, default=DEFAULT_OUTPUT / "embeddings.sqlite3")
        command.add_argument("--k", type=int, default=8)
        command.add_argument("--retrieval-weight", type=float, default=.5)
        command.add_argument("--target-quality", type=float, default=.8)
        if name != "evaluate":
            command.add_argument("--show-neighbors", type=int, default=3,
                                 help="Print this many retrieved reference questions with cosine scores (default: 3; 0 hides them)")
        if name in ("interactive", "route", "run"):
            if name != "interactive":
                command.add_argument("--text", help="Question to preview; omit to enter questions interactively")
            command.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "routing_previews.jsonl")
            command.add_argument("--details", action="store_true")
        else:
            command.add_argument("--input", required=True, type=Path)
            command.add_argument("--limit", type=int, default=100)
            command.add_argument("--output", required=True, type=Path)
    return result


def build_index(args):
    from BAMAS.difficulty.inputs import contract_id
    if (args.output / "index.json").exists():
        raise ValueError("Index already exists; reuse it or choose a new output directory")
    manifest = read_json(args.prepared / "manifest.json")
    checkpoint_manifest = read_json(args.predictor / "manifest.json")
    contract = contract_id(manifest)
    if contract != contract_id(checkpoint_manifest):
        raise ValueError("Prepared labels do not match the predictor's historical model pools")
    training = read_jsonl(args.prepared / "train.jsonl")
    validation = read_jsonl(args.prepared / "validation.jsonl")
    full_train_keys = {question_key(text_of(r)) for r in training}
    full_val_keys = {question_key(text_of(r)) for r in validation}
    if full_train_keys & full_val_keys:
        raise ValueError("Training and validation questions overlap")
    predictor = NeuralPredictor(args.predictor, args.device) if args.embedding_backend == "mpnet" else None
    model = predictor.model if predictor else None
    spec = embedding_spec(args.embedding_backend, model)
    embedder = Embedder(spec, args.cache, model)
    try:
        index = NeighborIndex.build(sample_rows(training, args.max_reference), sample_rows(validation, args.max_validation), embedder, contract)
        index.metadata["reserved_training_keys"] = sorted(full_train_keys)
        index.metadata["reserved_validation_keys"] = sorted(full_val_keys)
        index.save(args.output)
        print(f"Saved {len(index.rows)} training questions to {args.output}")
        print(f"Support threshold: {index.metadata['min_similarity']:.4f}; fitted on validation text only")
        print(json.dumps(index.metadata["build_usage"], indent=2))
        return 0
    finally:
        embedder.close()


def evaluate(pipeline, rows):
    reserved = {r["question_key"] for r in pipeline.index.rows}
    for field in ("validation_keys", "reserved_training_keys", "reserved_validation_keys"):
        reserved.update(pipeline.index.metadata.get(field, []))
    seen = set()
    for row in rows:
        key = question_key(text_of(row))
        if row.get("split") != "test" or key in reserved or key in seen:
            raise ValueError("Evaluation needs unique test questions disjoint from all training/validation questions")
        seen.add(key)
    estimates = {name: [] for name in ("neural", "neighbor", "hybrid", "training_mean")}
    truth, selections = [], dict.fromkeys(GROUPS, 0)
    for row in rows:
        record, _ = pipeline.route(text_of(row))
        truth.append(difficulty_vector(row))
        selections[record["selected_pool"]] += 1
        estimates["neural"].append([record["neural_difficulty"][g] for g in GROUPS])
        estimates["neighbor"].append([record["retrieval"]["difficulty"][g] if record["retrieval"]["difficulty"][g] is not None else pipeline.index.means[i] for i, g in enumerate(GROUPS)])
        estimates["hybrid"].append([record["difficulty"][g] for g in GROUPS])
        estimates["training_mean"].append(pipeline.index.means.tolist())
    truth = np.array(truth)
    mask = np.isfinite(truth)
    if not mask.any():
        raise ValueError("No observed held-out difficulty labels")
    scores = {}
    for name, values in estimates.items():
        error = (np.array(values) - truth)**2
        by_pool = {g: float(error[mask[:, i], i].mean()) if mask[:, i].any() else None for i, g in enumerate(GROUPS)}
        scores[name] = {"per_pool_mse": by_pool, "macro_mse": float(np.mean([v for v in by_pool.values() if v is not None]))}
    return {"questions": len(rows), "metrics": scores, "selection_counts": selections,
            "interpretation": "Historical pool-label MSE only; not live cloud-answer quality. Existing predictor test sets have been inspected during development.",
            "predictor_id": pipeline.predictor.identity, "index_id": pipeline.index.metadata.get("index_id"),
            "settings": {"k": pipeline.k, "retrieval_weight": pipeline.weight, "target_quality": pipeline.target}}


def main(argv=None):
    args = parser().parse_args(argv)
    # Some Windows terminals cannot encode every character in benchmark prompts.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if args.command == "demo":
        from .demo import run_demo
        print(json.dumps(run_demo(args.output), indent=2))
        return 0
    load_env(args.env_file)
    if args.command == "build-index":
        return build_index(args)
    if getattr(args, "show_neighbors", 0) < 0:
        raise ValueError("--show-neighbors must be nonnegative")
    start = time.perf_counter()
    config = load_config(args.config)
    predictor = NeuralPredictor(args.predictor, args.device)
    index = NeighborIndex.load(args.index)
    model = predictor.model
    # Re-resolve endpoint/deployment from the current environment and reject changes.
    spec = embedding_spec(index.metadata["embedding"]["backend"], model)
    embedder = Embedder(spec, args.cache, model)
    try:
        pipeline = SingleAgentPipeline(predictor, index, embedder, config, args.k, args.retrieval_weight, args.target_quality)
        startup_seconds = time.perf_counter()-start
        if args.command == "evaluate":
            report = evaluate(pipeline, sample_rows(read_jsonl(args.input), args.limit))
            write_json(args.output, report)
            print(json.dumps(report, indent=2))
            return 0

        def emit(text, position=None, total=None, task_id=None):
            record = pipeline.run(text)
            record["timing"]["startup_seconds"] = startup_seconds
            if position is not None:
                record.update(batch_position=position, batch_size=total)
            if task_id is not None:
                record["source_task_id"] = str(task_id)
            append_jsonl(args.output, record)
            show(record, neighbor_limit=args.show_neighbors)
            if getattr(args, "details", False):
                details = {key: value for key, value in record.items() if key not in {
                    "selected_pool", "selected_model", "selected_model_id", "eligible_model_ids",
                    "reason", "cost_order_basis"}}
                print(json.dumps(details, ensure_ascii=True, indent=2))
            return record

        print(f"Loaded predictor and index once in {startup_seconds:.3f}s.", flush=True)
        print("Routing preview: no answering-model calls. Uncached questions still use the configured embedding API.", flush=True)
        interactive = args.command == "interactive" or (args.command in ("route", "run") and args.text is None)
        if interactive:
            print("Enter a question and press Enter. Type /quit or /exit to finish.", flush=True)
            while True:
                try:
                    text = input("\nQuestion> ")
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if text.strip().casefold() in {"/quit", "/exit", ":q", "quit", "exit"}:
                    break
                if not text.strip():
                    continue
                # Invalid questions and temporary embedding failures should not
                # discard an otherwise usable, already-loaded interactive session.
                try:
                    emit(text)
                except (ValueError, RuntimeError) as exc:
                    print(f"Could not preview this question: {exc}", file=sys.stderr)
            print(f"Saved routing previews to {args.output}")
            return 0
        if args.command == "batch":
            if args.output.exists():
                raise ValueError("Batch output already exists; use a fresh path")
            tasks = read_jsonl(args.input)
            if args.limit < 1:
                raise ValueError("--limit must be positive")
            tasks = tasks[:args.limit]
            # Validate every task before querying the embedding provider.
            texts = [text_of(row) for row in tasks]
            task_ids = [row.get("sample_id") for row in tasks]
        else:
            texts = [args.text]
            task_ids = [None]
        print(f"Processing {len(texts)} question(s).", flush=True)
        for position, (text, task_id) in enumerate(zip(texts, task_ids), 1):
            print(f"Processing question {position}/{len(texts)}...", flush=True)
            emit(text, position=position if args.command == "batch" else None,
                 total=len(texts), task_id=task_id)
        print(f"Saved routing previews to {args.output}")
        return 0
    finally:
        embedder.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
