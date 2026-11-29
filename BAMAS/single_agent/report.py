"""Readable exports of existing previews; no model loading or API calls."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import textwrap

from .common import DEFAULT_OUTPUT, read_jsonl, write_json


def export_reports(source=DEFAULT_OUTPUT / "routing_previews.jsonl"):
    from .__main__ import show

    source = Path(source)
    records = read_jsonl(source)
    readable = []
    buffer = StringIO()
    with redirect_stdout(buffer):
        print(f"Routing previews | {len(records)} saved results")
        print("Runs appear in saved order. Expanded-index results follow the earlier previews.")
        print("Difficulty: 0 = easier, 1 = harder. Top 3 similar reference questions are shown.")
        print("The JSONL retains full precision, all neighbors and internal metadata.")
        print("Selected pool/model names are hidden, matching the terminal display.")
        current_run = None
        for position, record in enumerate(records, 1):
            count = record.get("reference_questions", 120)
            label = record.get("run_label", "Earlier preview")
            run = record.get("suite_run_id", record["index_id"])
            if current_run != run:
                print("\n" + "#" * 80)
                print(f"{label} | {count:,} reference questions | first report entry: {position}")
                print("#" * 80)
                current_run = run
            show(record, neighbor_limit=3)
            item = {"report_entry": position, "run": label, "reference_questions": count,
                    "question": record["question"]}
            for field in ("source_task_id", "subject", "intended_level"):
                if record.get(field) is not None:
                    item[field] = record[field]
            item.update(
                predicted_difficulty={g: round(v, 4) for g, v in record["difficulty"].items()},
                difficulty_scale="0 = easier; 1 = harder",
                similar_questions=[{"rank": i, "question": neighbor["prompt"],
                                    "cosine_similarity": round(neighbor["cosine_similarity"], 4),
                                    "above_support_threshold": neighbor["used"]}
                                   for i, neighbor in enumerate(record["retrieval"]["neighbors"][:3], 1)],
                similarity_support_threshold=round(record["retrieval"]["min_similarity"], 4),
                similarity_support=record["within_support"],
                timing_seconds={k: round(v, 4) for k, v in record["timing"].items() if k != "startup_seconds"},
                embedding_cache_hits=record["embedding_usage"]["cache_hits"],
                answer_api_requests=record["answer_api_requests"])
            readable.append(item)
    wrapped = []
    for line in buffer.getvalue().splitlines():
        indent = line[:len(line)-len(line.lstrip())]
        wrapped.append(textwrap.fill(line, width=110, subsequent_indent=indent,
                                     replace_whitespace=False, break_long_words=False,
                                     break_on_hyphens=False) if line.strip() else "")
    report_text = "\n".join(wrapped) + "\n"
    if report_text.count("Predicted difficulty (0=easier, 1=harder):") != len(records):
        raise RuntimeError("Readable report omitted a preview")
    write_json(source.with_suffix(".json"), readable)
    destination = source.with_suffix(".txt")
    staging = destination.with_suffix(".txt.tmp")
    staging.write_text(report_text, encoding="utf-8")
    staging.replace(destination)
    return {"records": len(records), "json": str(source.with_suffix(".json")), "text": str(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT / "routing_previews.jsonl")
    args = parser.parse_args()
    result = export_reports(args.input)
    print(f"Exported {result['records']} previews to {result['json']} and {result['text']}")


if __name__ == "__main__":
    main()
