# Difficulty and model-selection previews

Each question gets three difficulty estimates and a proposed model from weak,
intermediate, or strong pools. The existing difficulty predictor remains active.
**The current pipeline stops at selection: it never calls the answering model.**
Uncached questions still use the configured embedding API for similarity retrieval.

For a readable explanation of the predictor's data, training, embedding blend,
and proposed threshold-guided LinUCB model selection, see
[Difficulty prediction and LinUCB](../difficulty/DIFFICULTY_AND_LINUCB_README.md).

```text
question -> existing frozen MPNet + MLP predictor -> three neural difficulties
         -> Azure text-embedding-3-small -> similar labeled training questions
         -> blend neural and neighbor difficulty -> propose pool + one model
         -> display difficulty, similar questions, cosine scores and routing time
```

The supplied local config has one representative per pool. The runner also accepts
multiple models with explicit `"pool": "weak"`, `"intermediate"`, or `"strong"`.
It chooses a model using configured costs within eligible pools; pool estimates
do not establish which individual cloud model is more accurate.

See [verification notes](VERIFICATION.md) for prior answer-generation experiments
and current preview checks. Old answer logs are retained as historical results.
The original demo used 120 references. The full-data expansion command below
builds a versioned index and makes it the default after a successful rerun,
archiving the previous index.

## Algorithm

"Blanket algorithm" here means one common rule across task families, rather than
a separately established algorithm name. For a new question `x`:

1. Normalize actual task text with the existing `routerbench-task-v1` transform.
   The trained predictor produces `N_g(x)` for each historical pool `g`.
2. Embed `x` and retrieve the top `k=8` training questions by cosine similarity.
   Exact normalized self matches are excluded. No answers or labels are embedded.
3. Use only neighbors above the support threshold. The threshold is the fifth
   percentile of nearest-training similarities for disjoint validation questions;
   validation outcomes are never used to fit it. This is a similarity heuristic,
   not a confidence probability.
4. For each pool, drop unknown outcomes and calculate weights
   `w_i = softmax(cosine(x, x_i) / 0.1)` and
   `n_eff = 1 / sum(w_i ** 2)`. With `d_ig = 1 - observed pool mean quality`,
   calculate `K_g = (n_eff * sum(w_i * d_ig) + 2 * training_mean_g) / (n_eff + 2)`.
   The prior prevents one neighbor from dominating as strongly.
5. Blend `D_g = (1 - rho_g) * N_g + rho_g * K_g`, where
   `rho_g = retrieval_weight * min(1, n_eff / k)` and the default maximum weight
   is 0.5. Missing neighbor evidence leaves the neural prediction unchanged.
   The three scores stay independent; stronger pools are not forcibly clamped
   to have lower difficulty.
6. If both the existing neural input-support check and retrieval support pass,
   consider pools with `1 - D_g >= target_quality` (default 0.8). Among their
   models, use configured token prices at a fixed reference workload of 1,000
   input tokens and the output cap. This orders costs; it is not a token forecast.
   If any candidate lacks prices, use weak/intermediate/strong order and model ID
   as a deterministic tie breaker. If unsupported or no candidate qualifies,
   select a strong-pool fallback. A fallback does not imply the quality target
   will be met.
7. Display and save the routing preview. `answer_api_requests` is always zero;
   no answer text, answer tokens, answer cost, or answer latency is generated.
   The selection rule is still the existing threshold/cost rule; LinUCB has not
   been connected or trained.

Similarity measures familiarity with our reference set. It cannot determine
whether a proprietary LLM saw a question during pretraining. Historical pool
quality deficits are not calibrated success probabilities for current models.

## Run interactive routing previews

Run from `MAS-Proof-Of-Concept`. Use the existing research environment:

```powershell
.\.venv-research\Scripts\python.exe -m pip install -r BAMAS/single_agent/requirements.txt
```

The runner loads the workspace `.env` automatically without overriding existing
environment variables. The requested entry has been added:

```dotenv
AZURE_OPENAI_EMBEDDING_DEPLOYMENT="text-embedding-3-small"
```

This must be the **actual deployment name** in your Azure resource. A variable
does not create a deployment. The runner reuses `AZURE_API_KEY` (or
`AZURE_OPENAI_API_KEY`) and derives the embedding endpoint from your existing
`AZURE_CHAT_ENDPOINT`. Alternatively, set `AZURE_OPENAI_ENDPOINT` to the resource
URL or `AZURE_OPENAI_EMBEDDING_ENDPOINT` to an explicit full embeddings URL.
Deployment-style chat URLs retain their API version when converted; other
resource URLs use `/openai/v1/embeddings`.
For answering models, `AZURE_CHAT_ENDPOINT` accepts an `/openai/v1` base URL
or a full `/chat/completions` URL; the runner appends the chat operation to a
v1 base URL automatically.

Build the reference index once. This embeds up to 500 training and 100 validation
questions using Azure and can incur charges. Hash sampling avoids selecting just
the first benchmark family. The existing prepared historical labels and predictor
checkpoint must already exist at the defaults shown by `--help`.

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent build-index
```

Use a new `--output` directory to rebuild. Vector caching persists across commands
and is keyed by exact text, provider, deployment/encoder, and endpoint. Embedding
inputs above a conservative 8,191 UTF-8 byte limit are rejected, never silently
truncated. Azure/OpenAI batch size defaults to 16. The full-data expansion uses
up to 128 inputs per batch, capped at 131,056 UTF-8 bytes in total. Local MPNet retains its checkpoint token
limit. Increase reference coverage with `--max-reference 5000 --max-validation 500`
and a new index path when ready; small samples make support and neighbors coarse.

Enter questions in a terminal, loading the predictor and index once:

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent interactive --config configs/azure.local.json
```

At `Question>`, type a question and press Enter. The terminal prints the three
difficulty scores, similar reference questions with cosine scores, input-support
checks, cache hits, and routing timing. Selected pool/model and selection reasons
are retained in JSONL logs but hidden from terminal output, including `--details`.
It does not print answers, answer tokens, or answer cost. Type `/quit` or `/exit`
to finish. Blank lines are skipped; EOF and Ctrl+C exit cleanly. Individual input
or embedding errors are shown without unloading the predictor.

Run one question directly:

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent route --config configs/azure.local.json --text "A store has 17 apples and receives 25 more. How many apples are there?"
```

`run` is now an alias for routing previews, so older `run --text ...` commands
also stop at model selection. Omitting `--text` from `run` or `route` opens the
interactive prompt. Use `--details` to additionally print the full saved JSON,
including raw neural scores, neighbor estimates, and blend weights.

Use `--config config.local.json` for your Groq model roster or
`--config configs/azure.local.json` for Azure. The default roster remains
`config.local.json`; this only determines which model names would be selected.
Configured prices still rank eligible candidates but no answering API is called.

Preview several questions in one process:

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent batch --config configs/azure.local.json --input BAMAS/single_agent/example_tasks.jsonl --output BAMAS/single_agent/outputs/routing_batch_01.jsonl
```

`interactive`, `run`, `route`, and `batch` all make zero answering-model requests.
They share the predictor/index for the duration of the process. Changing the model
roster does not change historical labels or make those models calibrated. Batch
output must be a new path. Interactive and single-question previews append to
`BAMAS/single_agent/outputs/routing_previews.jsonl` by default. Existing historical
answer logs are not overwritten.

A varied ten-question demo with a separate manual answer guide is also provided:

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent batch --config configs/azure.local.json --input BAMAS/single_agent/test_queries.jsonl --output BAMAS/single_agent/outputs/routing_queries_01.jsonl --show-neighbors 3
```

For each question, the terminal prints the question and task ID, predicted
difficulty for all three pools, routing timing, and the full text and cosine
scores of the top three retrieved reference questions. A neighbor is marked as
above or below the support threshold. Higher cosine similarity means closer
embedding representations; it is not a probability of correctness.
Use `--show-neighbors 8` to print all eight default neighbors, or `0` to hide them.
The complete retrieved list remains in the JSONL log regardless of display limits.
The predictor and index load once for the whole batch; cached embeddings are reused.
Task IDs and batch positions are preserved in logs without embedding them.
[The answer guide](test_queries_answers.md) is retained for any separate future
answer-quality experiments. Previews produce no answers to grade and do not learn.

Run the balanced 100-question suite (ten subjects, twenty questions at each of
five intended levels) with the Azure config and existing Azure index:

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent.run_diverse_suite
```

This loads the predictor once, caches Azure embeddings in batches, and appends to
`outputs/routing_previews.jsonl`, preserving existing records. Identical completed
runs are skipped; interrupted runs resume missing questions. The source questions
are in [diverse_queries_100.jsonl](diverse_queries_100.jsonl). The runner also saves
`outputs/diverse_100_summary.json` and `outputs/diverse_100_terminal.log`. Intended
levels are subjective coverage tags, never predictor inputs or accuracy labels.
The summary records embedding prefetch usage; subsequent previews use the cache.

To expand to the complete prepared training split, recalibrate on the complete
validation split, and rerun those same 100 questions:

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent.expand_embeddings
```

This embeds 25,701 unique training questions (25,710 source rows) and 5,402 unique
validation questions (5,406 source rows). Repeated training questions become one
reference with the per-pool mean of their observed labels; missing labels stay
unknown. The source files and neural predictor are unchanged. The duplicate audit
is saved as `outputs/full_reference_duplicates.json`. Validation text calibrates
the similarity threshold; its labels and all test labels stay outside retrieval.

The versioned full index lives in `outputs/azure_index_full_training_v1`. Successful
embedding batches are committed to the existing cache and recorded in
`outputs/full_embedding_batches.jsonl`; bounded retries resume cached progress
after transient failures. Failed-request billing, if any, is not reported as
known token usage. Completed suite records are skipped on resume. The rerun uses
the same predictor, questions, blend parameters, and selection rule as before.

Both runs remain in `outputs/routing_previews.jsonl`. The readable
`outputs/routing_previews.json` contains rounded display fields and the top three
neighbors; `outputs/routing_previews.txt` uses the terminal formatter with run
headings and wrapped prompts. Full precision, all neighbors and selection metadata
remain in JSONL. The expanded-run summary is `outputs/diverse_100_full_summary.json`.
Refresh these two display files from saved results without calling any models:

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent.report
```

For direct OpenAI embeddings, set `OPENAI_API_KEY` and build with
`--embedding-backend openai --output BAMAS/single_agent/outputs/openai_index`.
For local embeddings, build with
`--embedding-backend mpnet --output BAMAS/single_agent/outputs/mpnet_index`.
Pass that same directory with `--index` to later commands. The index binds its
embedding configuration and historical pool contract; mismatches are rejected.

## Measurements and evaluation

Each episode records neural/retrieval/blended difficulty, neighbors and their
similarities, effective blend weights, support checks, pool/model selection and
reason, predictor/index/runtime identities, preview status, and:

- Predictor startup separately from per-query predictor, embedding and routing
  latency. Startup is shared across interactive questions and batch runs.
- New-vector counts and cache hits. Cached embeddings consume no new API tokens;
  MPNet/demo tokens are `null`, because no embedding API reported them.
- `answer_api_requests: 0`. Answer text, answer token counts, answer latency and
  estimated answer dollars are absent. The retained embedding-usage metadata in
  JSONL tracks actual embedding API activity; it is not answering-model usage.

Compare historical difficulty estimation against neural-only, neighbor-only, and
training-mean baselines on the existing test fold:

```powershell
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent evaluate --input BAMAS/difficulty/runs/all_routerbench_v1/prepared/main/test.jsonl --limit 100 --output BAMAS/single_agent/outputs/comparison.json
```

This makes query embedding calls for uncached texts. It reports pool
MSE, not cloud-answer correctness. Reserved training/validation matches and
duplicate test questions are rejected. The historical test fold was inspected
during prior development, so these are exploratory diagnostics. Choose `k`, blend
weight, and quality thresholds on a separate development set before a fresh final
test. The default settings are demo heuristics, not selected validation winners.

To validate current cloud routing, collect independently graded outcomes for the
actual deployment IDs, system prompt, and token caps. Compare routed single-model
episodes with always-weak, always-intermediate, always-strong and random routing
at equal question sets/budgets. Record quality, latency and tokens for each
independent episode. Historical pool-average outcomes cannot establish the quality
of an individual current cloud model, and no cloud accuracy claim is made here.

The current `contextual_bandit.py` LinUCB experiment is not used by this runner.
An untrained bandit has no measured rewards on which to base cloud model choices.
The deterministic rule above gives an inspectable baseline before adding online
feedback or exploration.

## Free checks and novelty

```powershell
.\.venv-research\Scripts\python.exe -m unittest discover -s BAMAS/single_agent/tests -v
.\.venv-research\Scripts\python.exe -m BAMAS.single_agent demo
```

`demo` uses a constant fixture predictor, lexical hash vectors and synthetic labels.
It exercises all three selections and writes timestamped
artifacts. It makes no network requests and establishes no learned quality.
Cloud commands use the real saved predictor and configured embedding deployment.

Embedding-based routing and predicted-difficulty routing are established ideas:
[RouteLLM](https://arxiv.org/html/2406.18665v4) includes similarity-weighted ranking;
[Hybrid LLM](https://arxiv.org/abs/2404.14618) routes by predicted difficulty and
desired quality. Combining your predictor with local outcome evidence is a useful
experiment, but novelty would require a distinct method and measured gains over
these baselines. This source check is not an exhaustive novelty review.

API references: [OpenAI embeddings](https://developers.openai.com/api/reference/python/resources/embeddings/methods/create),
[Azure embeddings](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/embeddings),
[OpenAI chat](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create),
[Groq chat](https://console.groq.com/docs/api-reference).
