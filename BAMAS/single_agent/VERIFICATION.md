# Verification on November 12, 2026 (America/New_York)

The live smoke test used the existing saved neural difficulty predictor, Azure
`text-embedding-3-small`, and one selected Groq answering model. No multi-agent
executor or LinUCB exploration ran.

## Offline checks

```powershell
.\.venv-research\Scripts\python.exe -m unittest discover -s BAMAS/single_agent/tests -v
```

All **20 tests passed**. Coverage includes one answer invocation, explicit API
failure handling, retained neural predictions, all three pool selections,
validation-text-only similarity calibration, missing targets, split overlap,
self-match exclusion, artifact tampering, embedding configuration mismatch,
cache identities, provider response ordering and API token accounting.
Compilation and whitespace checks also passed. The synthetic demo exercises all
three pool selections without network calls; its answers and labels are fixtures.

## Live cloud check

The workspace `.env` contains exactly one
`AZURE_OPENAI_EMBEDDING_DEPLOYMENT="text-embedding-3-small"` entry. Other entries
were preserved. The existing Azure credential and resource endpoint were reused;
credential values were never printed or added to source files.

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent build-index --max-reference 120 --max-validation 30
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent run --text "A store has 17 apples and receives 25 more. How many apples are there?" --output BAMAS/single_agent/outputs/cloud_smoke.jsonl
```

The embedding build completed with 120 training references and 30 disjoint
validation questions. Azure reported 12,783 training embedding tokens and 2,884
validation embedding tokens. The validation-calibrated minimum cosine similarity
was approximately 0.3035. The cached index is at `outputs/azure_index/`.

The answering episode selected the **intermediate** pool's `qwen/qwen3.8-27b`.
It returned **42**, with one answering request. API-reported usage was **56 prompt
tokens, 73 completion tokens**, and **18 query embedding tokens**. Timing was:

| Measurement | Seconds |
| --- | ---: |
| Predictor inference | 0.719 |
| Query embedding | 1.182 |
| Routing, including predictor and embedding | 1.906 |
| Answer request | 0.821 |
| Query pipeline total, excluding startup | 2.726 |
| Separate startup, including loading predictor | 64.788 |

These are one-run observations, not latency benchmarks. Startup can be shared by
using `batch`. Token prices in the existing Groq config were unconfigured zeros,
so answer dollars are recorded as unknown. This was a successful arithmetic
smoke test, not a cloud-model accuracy study.

## Historical comparison smoke test

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent evaluate --input BAMAS/difficulty/runs/all_routerbench_v1/prepared/main/test.jsonl --limit 12 --output BAMAS/single_agent/outputs/historical_comparison.json
```

This ran on 12 deterministically hash-selected historical test questions. No
answering LLM calls occurred; query embeddings used Azure. No parameters were
tuned using this result.

| Estimator | Macro pool-difficulty MSE |
| --- | ---: |
| Neural predictor | 0.081124 |
| Neighbor estimator | 0.080061 |
| Neural + neighbor blend | 0.077346 |
| Reference-training mean | 0.096872 |

Selections were weak=1, intermediate=0, strong=11. Defaults are conservative and
the reference set is small. These 12 questions and previously inspected historical
labels cannot establish a reliable improvement, live-model calibration, cost
savings, or novelty. Current cloud outcomes and a larger fresh evaluation are
still needed for those claims. Missing pool outcomes were masked independently.

Generated caches, vectors and episode logs are ignored by Git. The retained
source, tests and [run guide](README.md) reproduce the workflow when the existing
prepared data/checkpoint and configured cloud deployments are available.

## Azure run with configured prices

A later check on the same local date used the configured Azure representatives:
weak=`gpt-4.1-mini`, intermediate=`gpt-5-mini`, strong=`gpt-5`. Configured rates
were read from `.env` as USD per million tokens; they were not independently
verified against Azure billing.

The first request returned HTTP 404 because `AZURE_CHAT_ENDPOINT` contained the
`/openai/v1` base URL. The loader now appends `/chat/completions` to v1 base URLs,
while preserving full operation URLs. Answer cost is also printed in the terminal.
Both changes were checked, with **22 offline tests passing** after the update.

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent run --config configs/azure.local.json --text "A store has 17 apples and receives 25 more. How many apples are there?" --output BAMAS/single_agent/outputs/azure_priced_verified_20261112.jsonl
```

The corrected run selected `gpt-5-mini` and returned **42 apples**, with one
answer request. It reported **45 input tokens and 38 completion tokens**. At the
configured intermediate rates of $0.25 input and $2.00 output per million tokens,
the estimated answer cost was **$0.00008725**. This excludes embedding charges and
discounts. The query embedding was cached: no new embedding API tokens were used.

The measured query pipeline time was 2.656 seconds, including 2.225 seconds for
the answer request. Separate startup took 19.796 seconds. These are single-run
measurements; other questions may route to different pools and have different
token use and latency. This run verifies Azure answer execution and configured
cost accounting; it does not validate all three deployments or routing quality.

## Per-question terminal reporting and ten-question batch

The terminal now shows the input question and task ID, model/pool, predicted
pool difficulties, input/output tokens, estimated answer cost, and retrieved
reference questions with cosine similarities and support-threshold markers.
It shows three neighbors by default; `--show-neighbors` controls the display
count without removing any retrieved records from the saved JSONL.

All **23 offline tests passed** after this update. A command-level batch test
processed two independent questions with one predictor load, two mocked answer
requests, real fixture retrieval, aligned per-question metrics, and no real
network calls. It also checked that the answer-guide field was absent from answer
requests and that hiding neighbors in the terminal did not remove them from logs.
Terminal output was additionally inspected using the saved real Azure episode.

The ten questions in `test_queries.jsonl` have unique normalized text and zero
exact normalized matches against the current prepared train/validation/test
files. This does not establish semantic disjointness or pretraining exclusion.
Manual reference answers are in `test_queries_answers.md`; they are separate
from the model inputs. The ten-question cloud batch was left for the user to run.

## Routing-only interactive pipeline

The current pipeline stops after difficulty estimation and model selection.
`run`, `route`, `batch`, and the new `interactive` command make zero answering
model requests. The Python `SingleAgentPipeline.run()` API also returns only a
routing preview. Prior answer-generation results above describe the earlier
pipeline behavior; historical logs were preserved.

All **27 offline tests passed**. They cover shared predictor loading across
interactive questions, the `run`/`route` interactive aliases, single-question and
batch previews, zero answering calls, absence of answer/token/cost fields,
quit/EOF/interrupt handling at the prompt, and recovery from an embedding failure
without reloading the predictor.

A real-checkpoint interactive smoke test processed two previously embedded demo
questions and then `/quit`. The predictor/index loaded once in 30.421 seconds.
The first routing preview took 0.724 seconds and the second took 0.032 seconds.
Both query embeddings were cached, so no embedding API requests occurred in this
check. Both records had `status: routed`, `answer_api_requests: 0`, and no answer,
answer usage, estimated answer dollars, or answer latency. The log is
`outputs/interactive_preview_smoke_20261112.jsonl`.

New uncached questions still use the configured Azure embedding deployment;
those embedding requests can incur charges. The existing threshold/cost
selection rule is unchanged; no LinUCB policy has been connected or trained.

## Full embedding expansion and same-question rerun (2026-11-13)

Embedded all 25,701 unique normalized training questions from 25,710 source rows,
and all 5,402 unique validation questions from 5,406 source rows. Nine repeated
training observations were consolidated using per-pool observed-label means;
missing labels remained unknown. The audit is
`outputs/full_reference_duplicates.json`. No test labels enter retrieval.

The build made 246 successful Azure embedding requests, reporting 3,516,267 input
tokens, and took 981.29 seconds including calibration/artifact creation. Existing
120 training and 30 validation embeddings were reused. No transient failures were
observed. The versioned artifact is `outputs/azure_index_full_training_v1`; the
default `outputs/azure_index` now matches it. The earlier index is archived in
`outputs/azure_index_previous_084067fd4e17`.

The exact original 100-question suite was rerun with the same predictor, runtime,
blend parameters and selection settings. All 100 query vectors were cached, so
the rerun made zero embedding requests and zero answering-model requests. Neural
predictions matched the earlier run within 1e-6. New records were appended to
`outputs/routing_previews.jsonl`, preserving all 106 existing records, including
an additional individual preview saved since the original 100-question run.
The saved original-byte-prefix hash matched after the append: 206 total records.

Readable JSON and terminal-style text were regenerated for all 206 records, with
explicit expanded-run labels, top-three neighbors and hidden selection metadata.
JSON uses rounded display fields; full precision and all eight neighbors remain
in JSONL. The expanded summary is `outputs/diverse_100_full_summary.json`.

`outputs/expanded_index_comparison.json` records exploratory retrieval changes:
mean nearest cosine increased from 0.2835 to 0.4923; retrieval support passed for
28 to 38 of 100 questions, and combined neural/retrieval support passed for 16 to
32. The validation-derived cosine threshold changed from 0.3035 to 0.5103.
These are retrieval/support observations, not measured answer-quality or
difficulty-accuracy gains. The intended difficulty tags were never model inputs.

All 30 offline tests passed, including byte-bounded bulk requests, committed-cache
recovery after a failed batch, duplicate-label aggregation and readable exports.
Artifact checks additionally verified training-only references, complete unique
suite IDs, preserved prior records, unchanged neural estimates, both readable
exports, zero rerun API calls and default-index activation.
