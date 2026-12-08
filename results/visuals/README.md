# Evaluation graphs and reproduction

This collection contains saved difficulty-predictor and LinUCB evaluation
figures, their input data, and the scripts used to generate them. Plotting uses
recorded results and runs locally without API credentials, model downloads,
or retraining.

## Setup

Use Python 3.10 or newer. From a checkout of the `linucb` branch, run all commands
from the repository root (`MAS-Proof-Of-Concept/`).

```sh
git clone --branch linucb https://github.com/JelaniB0/MAS-Proof-Of-Concept.git
cd MAS-Proof-Of-Concept
python -m venv .venv-plots
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv-plots\Scripts\Activate.ps1
```

Or on macOS/Linux:

```sh
source .venv-plots/bin/activate
```

Then install the plotting dependencies:

```sh
python -m pip install -r BAMAS/research/requirements-plots.txt
```

If PowerShell prevents activation, use `.\.venv-plots\Scripts\python.exe`
in place of `python` in subsequent commands. The dependency file includes
OpenAI and dotenv because the plotter imports shared settings and file utilities
from the baseline runner; plotting does not call the API or read credentials.

## Generate the graphs

First, regenerate the full LinUCB and baseline gallery:

```sh
python -m BAMAS.research.plot_results
```

Then regenerate the 12 selected presentation/report figures, including the four
difficulty-predictor figures:

```sh
python results/visuals/build_presentation_collection.py
```

Run these commands in that order. The second script copies selected LinUCB
figures from the gallery and renders predictor figures from the saved metrics
in `results/visuals/sources/difficulty_predictor/`.

Open `results/visuals/index.html` locally to browse the full gallery.
`presentation_report_selection/` contains the numbered PNG selection and a
`README.txt` describing each figure. Figures are already checked in, so they can
also be viewed directly without installing Python.

The gallery exports each graph as PNG and editable SVG. The presentation
collection exports PNG. `manifest.json` and
`presentation_report_selection/source_manifest.json` record source hashes,
captions, and provenance. New exports update timestamps; output hashes can
also differ across plotting-library versions and platforms.

## Included files

| Location | Contents |
| --- | --- |
| `results/gsm8k_baseline_all_weak.csv` | Fixed GPT-5 Nano baseline; 2,216 questions |
| `results/gsm8k_baseline_all_intermediate.csv` | Fixed GPT-4.1 Mini baseline; 2,216 questions |
| `results/gsm8k_baseline_all_strong.csv` | Fixed GPT-5.1 baseline; 2,216 questions |
| `results/gsm8k_conditionB_full.csv` | Earlier LinUCB run; 2,216 questions |
| `results/gsm8k_conditionB_finalres.csv` | LinUCB run with 30 logged warm-start questions; 2,216 questions |
| `results/gsm8k_baseline_all_*.responses.jsonl` | Saved answers, reference answers, raw API responses, response status, and token usage |
| `results/gsm8k_baseline_all_*.manifest.json` | Dataset/grader hashes and experiment settings |
| `results/gsm8k_baseline_all_*.summary.json` | Baseline completion counts and aggregate metrics |
| `BAMAS/research/plot_results.py` | Full comparison and LinUCB diagnostic plotter |
| `BAMAS/research/evaluate_baselines.py` | Baseline collection/export script and shared experiment settings |
| `BAMAS/research/evaluator.py` | Original answer grading, cost, and reward functions |
| `results/visuals/build_presentation_collection.py` | Predictor plots and selection of presentation/report figures |
| `results/visuals/sources/difficulty_predictor/` | Saved comparison, validation, and three training-history JSON files |
| `results/visuals/comparisons/` | Accuracy, cost, latency, reward, tokens, and paired comparisons |
| `results/visuals/linucb_earlier/`, `linucb_warm_start/` | Routing, difficulty, UCB scores, and learning diagnostics |
| `results/visuals/data/` | Derived summary, outcome, and difficulty tables |
| `results/visuals/snapshots/` | Exact source CSV snapshots used for the gallery |
| `results/visuals/archive/` | Older graph layouts/snapshots retained for reference; not the current results |

Predictor metrics are byte-for-byte copies of `comparison.json`,
`validation_results.json`, and
`candidates/task_model_sqrt_mse/seed_{42,43,44}/training.json` from the local
`BAMAS/difficulty/runs/all_routerbench_v1/main/` study. The checked-in copies
let the plots run independently of that training directory and its checkpoints.
The current scripts regenerate the current gallery and selection; archived
layouts remain historical artifacts.

The raw baseline response files are needed for the answer-completeness and
reasoning-token figures. Keep them alongside the CSVs to reproduce the full
gallery. The two LinUCB CSVs did not log equivalent raw response metadata.

## Adjust the plots

Choose another trailing window (default: 100 questions):

```sh
python -m BAMAS.research.plot_results --window 50
```

Use another folder of result files or write a separate gallery:

```sh
python -m BAMAS.research.plot_results --input-dir results --output-dir results/visuals_custom --window 100
```

The input folder must contain the five CSV filenames listed above, with the
original schema. The plotter checks unique question IDs, token-based costs,
reward calculations, and aligned difficulty features. Comparison plots use
question IDs present in all five runs; partial comparisons are labeled.
The presentation collection always reads the default `results/visuals/` gallery.

To edit appearance or chart selection, modify `configure_style()` and plotting
functions in `BAMAS/research/plot_results.py`, or the presentation builder's
`chart()` function and `selections` list. Re-run the generation commands.

## Read the figures

- **Dataset question ID** is the question's sequence position in the experiment.
  All compared runs use the same order; larger IDs do not mean harder questions.
- **Rolling mean** uses the latest 100 evaluated questions, including the current
  one. At question 500, that means questions 401–500. Initial windows use the
  available questions, with at least 20 observations before plotting by default.
- **Cumulative mean** averages every evaluated question so far. At question 500,
  that means questions 1–500. Cumulative totals sum values instead of averaging.
- In the selected presentation figures, **06 (accuracy)** and **07 (reward)**
  use cumulative means; **08–09 (routing shares)** and **11 (UCB scores)** use
  rolling means.
- The predictor convergence plot uses **training epoch** on the x-axis and
  **validation family macro MSE** on the y-axis. Each line is one independently
  seeded head; stars mark the restored best checkpoints. The three selected
  heads are averaged at inference. Training loss was not recorded.

## Evaluation scope

The LinUCB pool contains 2,216 GSM8K official-training questions excluded from
predictor fitting, including predictor-validation questions. It is not the
official GSM8K test set. The historical predictor evaluation uses its separate
saved RouterBench splits. Historical model pools differ from the current Azure
answering deployments, so the difficulty scores are not calibrated failure
probabilities for those deployments.

Reward is `correctness - 0.2 * cost / 0.001`. Costs use the recorded experiment
prices and answering-token usage, excluding predictor/routing overhead.
Latency is recorded answering-call latency, not a controlled end-to-end speed
comparison. Routing trends and reward curves are exploratory descriptive
results. See the figure captions and [research README](../../BAMAS/research/README.md)
for further methodology.

## Offline checks

```sh
python -m unittest discover -s BAMAS/research/tests -p test_plot_results.py -v
python -m unittest discover -s BAMAS/research/tests -p test_baselines.py -v
```

These tests check paired comparisons, metric validation, and baseline
checkpointing with mocked API responses. To collect new baseline answers,
follow the separate instructions in the research README; the commands above
only reproduce plots and run offline checks.
