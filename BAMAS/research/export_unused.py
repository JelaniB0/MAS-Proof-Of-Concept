@'
import hashlib
import json
from collections import Counter
from pathlib import Path
from BAMAS.difficulty.inputs import task_text

base = Path("BAMAS")
prepared = base / "difficulty/runs/all_routerbench_v1/prepared/main"
protocol_path = base / "difficulty/runs/all_routerbench_v1/main/protocol.json"
protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
source = [json.loads(line) for line in
          (base / "data/gsm8k/train.jsonl").open(encoding="utf-8") if line.strip()]
assert len(source) == 7473

def key(text):
    return " ".join(task_text(text).split())

membership = {}
for split in ("train", "validation", "test"):
    path = prepared / f"{split}.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol["prepared_sha256"][split], path
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row["eval_name"] != "grade-school-math":
            continue
        prefix, suffix = row["sample_id"].rsplit(".", 1)
        assert prefix == "grade-school-math.dev"
        index = int(suffix)
        assert key(row["prompt"]) == key(source[index]["question"]), index
        assert index not in membership
        membership[index] = split

assert Counter(membership.values()) == {"train": 5257, "validation": 1098, "test": 1095}
unused = []
for index, original in enumerate(source):
    split = membership.get(index, "absent")
    if split != "train":
        unused.append({
            **original,
            "sample_id": f"gsm8k-train-{index:04d}",
            "gsm8k_train_index": index,
            "predictor_split": split,
        })

primary = [row for row in unused if row["predictor_split"] != "validation"]
assert len(unused) == 2216 and len(primary) == 1118
for name, rows in [
    ("gsm8k_unused_predictor_train.jsonl", unused),
    ("gsm8k_paired_candidates_1118.jsonl", primary),
]:
    path = base / "research" / name
    path.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows),
                    encoding="utf-8")
    print(f"{path}: {len(rows)} questions")

for row in primary[:5]:
    print(f"\n{row['sample_id']} [{row['predictor_split']}] {row['question']}")
    