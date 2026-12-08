PRESENTATION / REPORT FIGURE SELECTION

12 separate PNG images, arranged in suggested reading order.
Difficulty predictor: 01-04. LinUCB: 05-12.

For a short presentation, start with 01, 03, 05, 07, 08 and 10.
For a fuller report, include 02, 04, 06, 09, 11 and 12 as well.

SCOPE AND INTERPRETATION
Predictor: frozen MPNet + three MLP heads, main all-RouterBench checkpoint; separate RAG model omitted.
Training curves show recorded validation error during training, since training loss was not saved.
LinUCB: completed earlier and 30-question warm-start runs, matched on 2,216 question IDs.
The LinUCB pool excludes predictor fitting but includes predictor validation questions; it is not the official GSM8K test set.
These are exploratory results. Reward = correctness - cost_weight * cost / budget.
Costs use recorded experiment prices and cover answering tokens only; predictor overhead is excluded.
Historical predictor pools differ from the three current Azure answering models.
Routing and reward curves are descriptive online results; they do not establish causality or regret bounds.

FIGURES

01_difficulty_training_convergence.png
Main presentation: explains learning and checkpoint selection.
Stars mark restored best checkpoints; early stopping uses patience 12. Each line is a single head.
The three selected heads are averaged at inference. Recorded histories contain validation error, not training loss.

02_difficulty_validation_selection.png
Report methods: explains why the final configuration was selected.
Each benchmark family receives equal weight during configuration selection. Balanced sampling uses inverse square-root
training-family size. The small validation difference is a selection result, not a claim of statistical significance.

03_difficulty_held_out_error.png
Main presentation: strongest concise predictor result.
Pooled MSE averages observed errors equally across the three historical model pools. Family-mean uses training outcomes.
Paired MSE reduction: 0.01432; 95% bootstrap interval [0.01245, 0.01619]. Exploratory historical test split.

04_difficulty_error_by_family.png
Report results: shows variation and the two regressions transparently.
ARC-Challenge and Winogrande have higher error than the family-mean baseline. MT-Bench contains only nine test questions.
Scores estimate historical pool quality deficits; they are not calibrated failure probabilities for current answering models.

05_linucb_cost_vs_accuracy.png
Main presentation: compares both routers with all fixed baselines.
All five runs: the same 2,216 question IDs. Rolling window: 100 questions.
The frontier contains runs not beaten on both cost and accuracy by another run in this snapshot. Its connecting line is a guide, not an interpolated routing policy.

06_linucb_accuracy_over_questions.png
Main presentation: shows online cumulative accuracy.
All five runs: the same 2,216 question IDs. Rolling window: 100 questions.

07_linucb_reward_over_questions.png
Main presentation: shows the cost-aware learning objective.
All five runs: the same 2,216 question IDs. Rolling window: 100 questions.
Reward = correctness - 0.2 * cost / $0.001.

08_linucb_warm_start_routing.png
Main presentation: shows which models the warm-start router learns to call.
LinUCB: 30 warm-start questions: all 2,216 questions. Weak (gpt-5-nano): n=10; Intermediate (gpt-4.1-mini): n=2,158; Strong (gpt-5.1): n=48. Shaded region: 30 logged warm-start questions.

09_linucb_earlier_routing.png
Report comparison: contrasts earlier routing with warm-start routing.
LinUCB: earlier run: all 2,216 questions. Weak (gpt-5-nano): n=2; Intermediate (gpt-4.1-mini): n=2; Strong (gpt-5.1): n=2,212. Initialization phase was not logged.

10_linucb_difficulty_vs_called_model.png
Main presentation: connects predicted difficulty with adaptive model choice.
LinUCB: 30 warm-start questions: 2,186 questions. Excludes the 30 logged warm-start questions; remaining adaptive-selection calls only.
Each group averages all three pool estimates over the same questions assigned to that called model. Counts are shown; very small groups are descriptive only. Historical difficulty scores are not calibrated failure probabilities.

11_linucb_ucb_score_evolution.png
Report methods: illustrates LinUCB decision scores during adaptation.
LinUCB: 30 warm-start questions: all 2,216 questions. Weak (gpt-5-nano): n=10; Intermediate (gpt-4.1-mini): n=2,158; Strong (gpt-5.1): n=48.

12_linucb_cost_savings.png
Report results: compares cost savings against each fixed model.
All five runs: the same 2,216 question IDs. Rolling window: 100 questions.
Positive values favor LinUCB. Cost savings = (1 - router cost / baseline cost) * 100; accuracy changes are percentage points. Read both charts together.

REPRODUCE
See ../README.md for environment setup and input descriptions.
From the repository root, with the plotting environment activated:
python -m BAMAS.research.plot_results
python results/visuals/build_presentation_collection.py

Source paths, hashes and image dimensions are recorded in source_manifest.json.