# GSM8K handoff: neural-only vs blended difficulty for LinUCB

Prepared November 28, 2026. Run commands from the `MAS-Proof-Of-Concept` repository root. PowerShell examples are provided for Windows.

## Objective

Compare two LinUCB conditions on the **same question IDs**:

| Condition | Difficulty features supplied to LinUCB |
| --- | --- |
| A: neural only / unblended | Frozen MPNet embedding -> trained MLP ensemble -> three difficulty scores |
| B: blended | The same neural scores blended with historical difficulty labels from similar training questions retrieved using Azure embeddings |

MPNet is itself an embedding model. The additional Azure `text-embedding-3-small` model supplies similarity vectors; historical neighbor labels supply the retrieval-based difficulty estimate. Neither embedding model is fine-tuned by these scoring paths. The three scores describe historical weak/intermediate/strong pools, not calibrated failure probabilities for today's answering deployments.

The question is whether blending changes difficulty estimates, changes model choices, and improves observed correctness/cost. Changed scores or model choices alone do not establish an improvement.

## 1. What data was excluded from predictor fitting?

The selected checkpoint is:

```text
BAMAS/difficulty/runs/all_routerbench_v1/main/selected_model
```

Its GSM8K portion contains 7,450 RouterBench question records, partitioned approximately 70/15/15. The predictor also trained on other task families.

| Predictor split | GSM8K questions | Role |
| --- | ---: | --- |
| Training | 5,257 | Prediction-head fitting |
| Validation | 1,098 | Checkpoint/configuration selection and support calibration |
| Internal test | 1,095 | Predictor evaluation; previously inspected |

All 7,450 map to rows in the **official GSM8K training file**, which contains 7,473 questions. The remaining 23 official-training questions are absent from all three prepared predictor splits.

Available question pools:

| Pool | Count | Intended use |
| --- | ---: | --- |
| All official-training questions excluded from predictor fitting | **2,216** | Exploratory analysis; includes validation |
| Exclude predictor validation as well | **1,118** | Recommended common candidate pool for the two conditions: 1,095 internal-test + 23 absent |
| Official GSM8K test | **1,319** | Additional pool, disjoint from all three predictor splits by normalized exact question text |

The 1,118-question pool and official test are not guaranteed never-inspected datasets. The internal test has been evaluated before, and the official test has been used for prediction diagnostics. These checks also do not establish what appeared in the original pretraining of MPNet, Azure embeddings, or answering LLMs.

### Embedding/index exposure

The local audit found **zero of the 2,216 questions in the labeled Azure retrieval reference index**. The 1,098 validation questions were used to calibrate similarity support. Three internal-test questions had cached Azure query vectors (official-training zero-based indices `566`, `1298`, `2977`). A cached vector does not contain the question's answer or outcome labels and does not update embedding-model weights.

Do not exclude a question merely because its vector was previously computed. Keep evaluation questions and their labels out of the retrieval reference collection. Query caches and labeled retrieval references are different artifacts.

## 2. Files partner needs

Start from branch `linucb`, and ensure the shared checkout includes the latest local changes. **At preparation time, several relevant files were uncommitted or untracked, including `BAMAS/single_agent/` and the exported GSM8K file. A Git pull alone will not retrieve those local-only files.** Share them explicitly or arrange for them to be included in the shared repository revision.

Required assets:

| Path | Purpose |
| --- | --- |
| `BAMAS/research/` | LinUCB, answering client, grader, research runner |
| `BAMAS/single_agent/` | Neighbor retrieval and blending implementation |
| `BAMAS/difficulty/` | Predictor loader, input normalization, support code |
| `BAMAS/data/gsm8k/train.jsonl` | Original 7,473 questions and reference answers |
| `BAMAS/difficulty/runs/all_routerbench_v1/prepared/main/{train,validation,test}.jsonl` | Exact predictor split membership and historical labels |
| `BAMAS/difficulty/runs/all_routerbench_v1/main/protocol.json` | Prepared-file hashes and study settings |
| `BAMAS/difficulty/runs/all_routerbench_v1/main/selected_model/` | Encoder, three heads, manifests and support artifacts |
| `BAMAS/single_agent/outputs/azure_index_full_training_v1/` | Existing full retrieval index: `index.json` and `vectors.npz` |
| `configs/azure.local.json` | Local preview configuration, if using the hybrid pipeline API below |

Model weights, generated datasets, indexes and caches may be ignored by Git. Missing assets must be transferred or reproduced; source code alone is insufficient. The existing `BAMAS/research/gsm8k_unused_predictor_train.jsonl` can also be shared directly after verifying its provenance. It contains 2,216 rows locally.

Use Python 3.11+ and an existing environment, or create one:

```powershell
python -m venv .venv-research
.\.venv-research\Scripts\python.exe -m pip install -r BAMAS/research/requirements.txt -r BAMAS/single_agent/requirements.txt
```

Configure credentials locally; do not email API keys or attach `.env`. Required environment settings include an Azure key (`AZURE_API_KEY` or `AZURE_OPENAI_API_KEY`), the actual answering deployment names, and their token prices. The hybrid preview config specifically expects `AZURE_API_KEY` and the variables referenced in `configs/azure.local.json`.

For Azure retrieval, configure `AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small` using the actual deployment name. The embedding endpoint can be derived from `AZURE_CHAT_ENDPOINT` or supplied with `AZURE_OPENAI_EMBEDDING_ENDPOINT`. Deployment variables name existing resources; they do not create deployments. A transferred index binds its embedding configuration, including endpoint; incompatible settings require rebuilding an index, not editing its fingerprint.

## 3. Export the exact unused GSM8K rows

This command creates **two data files** and previews five questions. It verifies the saved split-file hashes and matches every GSM8K sample ID against the original question text before using its row index. It does not change Python source or call any API. Re-running replaces these two exports.

```powershell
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
'@ | .\.venv-research\Scripts\python.exe -B -
```

Each exported record contains `question`, `answer`, `sample_id`, `gsm8k_train_index` and `predictor_split`. The reference `answer` is for post-generation grading only. Never include the reference answer, original difficulty labels or a dataset/split ID in the model's question or LinUCB context.

## 4. Condition A: neural-only scores

Use this API in the LinUCB implementation. Load the predictor once, then reuse it across questions:

```python
from BAMAS.difficulty.model import DifficultyPredictor
from BAMAS.difficulty.inputs import controller_features

predictor = DifficultyPredictor.load(
    "BAMAS/difficulty/runs/all_routerbench_v1/main/selected_model",
    device="auto",
)

features = controller_features(predictor, [sample["question"]])[0]
x_neural = [1.0] + features["difficulty_vector"]
```

Here `sample` is one exported JSONL record. The fixed context order is:

```text
[bias, weak difficulty, intermediate difficulty, strong difficulty]
```

This path performs MPNet inference and neural-head prediction. It makes no Azure embedding request and uses no neighbor blend. Keep the same predictor checkpoint and pool definitions in both conditions.

### Existing research runner limitation

```powershell
.\.venv-research\Scripts\python.exe BAMAS/research/run_experiment.py
```

That command is an existing paid **neural-only, 20-question pilot**. It still reads `BAMAS/data/processed/gsm8k_train_w_curriculum.jsonl`, not the new exports. It has no dataset/mode CLI switch and is not a command to launch both proposed experiments. Its CSV is replaced on rerun and bandit parameters are not persisted. The implementation must explicitly load the chosen export and select the appropriate scoring path.

## 5. Condition B: blended scores

Reuse the existing implementation rather than implementing a different blend. Its default behavior uses eight neighbors, cosine-based support filtering, similarity weights with temperature 0.1, and shrinkage toward training means with prior strength 2. Per pool:

```text
blend_weight = 0.5 * min(1, effective_neighbor_count / 8)
blended_difficulty = (1 - blend_weight) * neural_difficulty
                     + blend_weight * neighbor_difficulty
```

Without usable neighbor evidence for a pool, its blend weight is zero. Exact normalized self-matches are excluded by retrieval. The reference collection must remain training-only; never add evaluation questions with their labels.

### Reuse or build the full reference index

Use the existing `BAMAS/single_agent/outputs/azure_index_full_training_v1/` when its saved configuration matches the current embedding deployment/endpoint. It contains 25,701 unique training references across all task families, with validation text used only for support calibration. It is not a GSM8K-only index.

If that index is missing and the required prepared files/manifests are available, this existing function builds it. **Uncached reference and validation embeddings incur API charges.**

```powershell
.\.venv-research\Scripts\python.exe -c "from BAMAS.single_agent.expand_embeddings import build_full_index; build_full_index()"
```

An existing incompatible index causes an error. Arrange a fresh index location/build in the implementation for a different embedding configuration; do not silently replace saved identity metadata. Use the same frozen reference index throughout the comparison.

### Obtain a blended context

This is a Python API example to incorporate into the runner. Initialize once, call `route` per question, and close the embedding cache at the end:

```python
from pathlib import Path
from BAMAS.single_agent.common import load_env, load_config, DEFAULT_PREDICTOR
from BAMAS.single_agent.index import NeighborIndex
from BAMAS.single_agent.pipeline import NeuralPredictor, SingleAgentPipeline
from BAMAS.single_agent.providers import Embedder, embedding_spec

load_env(".env")
neural = NeuralPredictor(DEFAULT_PREDICTOR, device="auto")
index = NeighborIndex.load(
    Path("BAMAS/single_agent/outputs/azure_index_full_training_v1")
)
embedder = Embedder(
    embedding_spec("azure"),
    Path("BAMAS/single_agent/outputs/embeddings.sqlite3"),
)
pipeline = SingleAgentPipeline(
    neural, index, embedder, load_config("configs/azure.local.json"),
    k=8, weight=0.5, target=0.8,
)

try:
    record, _ = pipeline.route(sample["question"])
    groups = ("weak", "intermediate", "strong")
    x_blended = [1.0] + [record["difficulty"][group] for group in groups]
    # For paired score diagnostics, the SAME record also contains:
    x_neural = [1.0] + [record["neural_difficulty"][group] for group in groups]
finally:
    embedder.close()
```

The example shows one `sample`; put the per-question work inside the runner's loop, keeping initialization outside it. `record["retrieval"]`, `record["retrieval_weight"]`, `record["embedding_usage"]` and `record["timing"]` provide diagnostics.

**Feed `x_blended` into LinUCB.** The preview record's `selected_model`/`selected_pool` fields come from a separate deterministic quality/cost rule. They are not LinUCB decisions and must not replace the controller choice. `pipeline.route()` makes no answering-model call and performs no bandit update; uncached questions can make paid embedding requests.

For a quick preview using the exported pool, this existing CLI processes five questions and saves both score types:

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent batch --input BAMAS/research/gsm8k_paired_candidates_1118.jsonl --limit 5 --config configs/azure.local.json --index BAMAS/single_agent/outputs/azure_index_full_training_v1 --output BAMAS/research/blended_preview_5.jsonl
```

This is a **scoring/selection preview**, not the full blended LinUCB experiment. Its output appends on rerun; use a fresh filename to avoid duplicate analysis rows. Do not use the `single_agent evaluate` CLI on these exports: that command expects historical pool-difficulty targets and internal test records, not just GSM8K reference answers.

## 6. Connect each scoring path to the full LinUCB loop

For each condition, the runner should perform:

```text
question only -> condition's difficulty scores -> [1, d_weak, d_intermediate, d_strong]
             -> LinUCB chooses one model -> that model generates an answer
             -> compare final numeric answer with reference
             -> calculate observed cost/reward -> update selected arm only
```

Use `BAMAS/research/linucb.py` for the existing controller and `BAMAS/research/evaluator.py` for `grade_answer`, `calculate_cost` and `calculate_reward`. The current pilot starts with `n_arms=3`, `d=4`, `alpha=0.5`, ridge statistics initialized to identity, and one forced attempt per arm before choosing the largest UCB score.

The existing pilot's reward is:

```text
reward = correctness - 0.2 * (answer_cost_usd / 0.001)
```

The denominator is a normalization scale, not a hard spending cap. Preserve the same reward in both conditions when reproducing that pilot. Record embedding cost/latency separately and include it in total-system comparisons; the original reward does not include retrieval costs. If changing the reward to penalize total answering + retrieval cost, declare it as a separate configuration and apply the same definition to both conditions.

The answering prompt requests a separate `#### <number>` final line. The grader compares numeric values and returns `correctness=None` for ambiguous/unparseable answers. Log those as ungradable, assign no reward, and skip the bandit update. Include all API costs in spending totals and report the ungradable count alongside accuracy.

## 7. Comparison protocol and output

1. Choose the same candidate question IDs for both conditions. Prefer the 1,118-question pool above for the main exploratory comparison; report the 1,098 predictor-validation questions separately if analyzed.
2. Before tuning, divide candidate question IDs into controller-learning/development and a reserved controller-evaluation group. Keep all uses of a question in one group and save that assignment. Never tune on or train from reserved evaluation outcomes.
3. Run two independent controllers with identical initial state, arm/deployment mapping, question order, exploration settings, prompts, token caps, graders, prices and reward definition. Verify the actual Azure deployment names. Start with a small paid smoke run, then repeat with multiple saved question orders/seeds.
4. For sequential learning, update each condition from its own selected model's observed outcome. Do not reuse another condition's selected-arm outcome as the result for an uncalled model. Later choices reflect both changed features and diverging learning histories.
5. For the reserved evaluation phase, freeze each trained controller, disable updates and use the same declared evaluation selection rule (for example, greedy predicted reward) in both. Record that choice; it differs from online UCB exploration. Report learning-phase and frozen-evaluation results separately.
6. Keep a paired score diagnostic by comparing `neural_difficulty` and blended `difficulty` for the same questions. A shared hybrid scoring pass is fine for this diagnostic, but charge Azure retrieval only to the blended condition in runtime comparisons. A pure neural-only run should not call Azure embeddings.
7. Save separate output files and controller states for each condition. A full 1,118-question paired pass can require 2,236 answering requests, plus retrieval and any additional trials/baselines. One cached answering response is not a new independent sample.

Recommended per-question fields:

| Field group | Record |
| --- | --- |
| Identity | `sample_id`, official GSM8K index, predictor split, controller split, condition, order/seed, step |
| Scores | Neural scores, blended scores, per-pool differences, effective blend weights, context vector |
| Retrieval | Index identity, neighbor IDs/similarities/support, effective neighbor counts, query cache hit |
| Decision | Per-arm UCB scores, chosen arm/deployment, forced-exploration flag, controller-state identity |
| Outcome | Raw answer, reference, extracted values, grader version, correctness, ungradable status, reward |
| Resources | Answer input/output tokens, estimated answer cost, embedding usage/cost, routing/answer/total latency |
| Provenance | Predictor/pool/index identities, deployment IDs, prompts, token caps, prices and reward settings |

Summarize paired score differences, model-choice change rate, accuracy and grading coverage, total/average cost, latency, per-model selections and learning curves. Add an always-weak baseline on the same evaluation questions to check whether either router improves on simply choosing the cheaper model. If comparing difficulty-prediction error, use actual held-out historical pool labels; a gold GSM8K answer alone is not a three-pool difficulty label.

### Optional diagnostic on previously indexed questions

To inspect behavior on questions used by the original retrieval pipeline, form a separate group from the 5,257 predictor-training GSM8K rows. The export script's `membership[index] == "train"` identifies their official source rows. Run both scorers on the same IDs, keep exact self-match exclusion enabled, and report this group separately: the neural heads were fitted on these questions, so it cannot measure generalization to unseen questions. Previous query-cache presence alone is not a reason to place a question in this training-reference group.

## References within this checkout

- [Research runner](run_experiment.py): existing neural-only pilot; dataset and sample count are currently hardcoded.
- [LinUCB implementation](linucb.py).
- [Numeric grader](evaluator.py).
- [Blending implementation](../single_agent/pipeline.py).
- [Training-only retrieval index](../single_agent/index.py).
- [Hybrid CLI and setup](../single_agent/README.md).
- [Predictor training report and split counts](../difficulty/reports/all_routerbench_2026-10-24/REPORT.md).
- [Predictor feature contract](../difficulty/CONTROLLER_INTEGRATION.md).

This handoff documents existing APIs and the integration work. It does not add a blended LinUCB runner, launch a paid experiment, or alter the existing Python implementation.
