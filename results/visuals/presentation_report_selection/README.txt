PRESENTATION / REPORT FIGURE SELECTION

Difficulty predictor: numbered figures 01-04. Earlier routing pilot: numbered figures 05-12.
Current live routing: routing_3warm, routing_30warm, routing_warmup_comparison.
The live routing folders use the revised reward and matched question orders 1-5.

SCOPE AND INTERPRETATION
Predictor: frozen MPNet + three MLP heads, main all-RouterBench checkpoint; separate RAG model omitted.
Training curves show recorded validation error during training, since training loss was not saved.
Earlier routing pilot: two blended runs with cost weight 0.2.
The LinUCB pool excludes predictor fitting but includes predictor validation questions; it is not the official GSM8K test set.
These are exploratory results. Reward = correctness - cost_weight * cost / budget.
The pilot tracks answering costs. Live captions state when the LLM scoring cost is included.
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

routing_3warm/accuracy.png
Live routing with 3 warm-up questions.
Every policy uses the same shared orders (1, 2, 3, 4, 5). Legends show full-run means or totals with sample SD. Shading shows ±1 SD across orders. Dashed lines show fixed models. Gray marks the routers’ 3 warm-up questions.

routing_3warm/reward.png
Live routing with 3 warm-up questions.
Every policy uses the same shared orders (1, 2, 3, 4, 5). Legends show full-run means or totals with sample SD. Shading shows ±1 SD across orders. Dashed lines show fixed models. Gray marks the routers’ 3 warm-up questions. LLM scoring charges are included. The original logs include answering cost only. Original predictor cost, tokens, and timing were unrecorded.

routing_3warm/tracked_cost.png
Live routing with 3 warm-up questions.
Every policy uses the same shared orders (1, 2, 3, 4, 5). Legends show full-run means or totals with sample SD. Shading shows ±1 SD across orders. Dashed lines show fixed models. Gray marks the routers’ 3 warm-up questions. LLM scoring charges are included. The original logs include answering cost only. Original predictor cost, tokens, and timing were unrecorded.

routing_3warm/answering_time.png
Live routing with 3 warm-up questions.
Every policy uses the same shared orders (1, 2, 3, 4, 5). Legends show full-run means or totals with sample SD. Shading shows ±1 SD across orders. Dashed lines show fixed models. Gray marks the routers’ 3 warm-up questions. Timing covers the answering call. The two live ablations use client wall time. Historical logs use provider timestamps when available and client wall time otherwise.

routing_3warm/adaptive_model_share.png
Live routing with 3 warm-up questions.
Mean selection share on shared orders 1, 2, 3, 4, 5, with 2,213 adaptive choices per condition and order. The 3 forced warm-up choices are excluded.

routing_3warm/llm_reward_gap.png
Live routing with 3 warm-up questions.
For each order, the two bars add to the diamond. Answering outcomes include correctness and answering cost. The scorer penalty is the additional API cost divided by the reward budget.

routing_30warm/accuracy.png
Live routing with 30 warm-up questions.
Every policy uses the same shared orders (1, 2, 3, 4, 5). Legends show full-run means or totals with sample SD. Shading shows ±1 SD across orders. Dashed lines show fixed models. Gray marks the routers’ 30 warm-up questions.

routing_30warm/reward.png
Live routing with 30 warm-up questions.
Every policy uses the same shared orders (1, 2, 3, 4, 5). Legends show full-run means or totals with sample SD. Shading shows ±1 SD across orders. Dashed lines show fixed models. Gray marks the routers’ 30 warm-up questions. LLM scoring charges are included. The original logs include answering cost only. Original predictor cost, tokens, and timing were unrecorded.

routing_30warm/tracked_cost.png
Live routing with 30 warm-up questions.
Every policy uses the same shared orders (1, 2, 3, 4, 5). Legends show full-run means or totals with sample SD. Shading shows ±1 SD across orders. Dashed lines show fixed models. Gray marks the routers’ 30 warm-up questions. LLM scoring charges are included. The original logs include answering cost only. Original predictor cost, tokens, and timing were unrecorded.

routing_30warm/answering_time.png
Live routing with 30 warm-up questions.
Every policy uses the same shared orders (1, 2, 3, 4, 5). Legends show full-run means or totals with sample SD. Shading shows ±1 SD across orders. Dashed lines show fixed models. Gray marks the routers’ 30 warm-up questions. Timing covers the answering call. The two live ablations use client wall time. Historical logs use provider timestamps when available and client wall time otherwise.

routing_30warm/adaptive_model_share.png
Live routing with 30 warm-up questions.
Mean selection share on shared orders 1, 2, 3, 4, 5, with 2,186 adaptive choices per condition and order. The 30 forced warm-up choices are excluded.

routing_30warm/llm_reward_gap.png
Live routing with 30 warm-up questions.
For each order, the two bars add to the diamond. Answering outcomes include correctness and answering cost. The scorer penalty is the additional API cost divided by the reward budget.

routing_warmup_comparison/accuracy.png
Live comparison of 3 and 30 warm-up questions.
Each line connects results for the same order. Diamonds and whiskers show the mean ± sample SD across orders. Both lengths use fresh answering calls.

routing_warmup_comparison/reward.png
Live comparison of 3 and 30 warm-up questions.
Each line connects results for the same order. Diamonds and whiskers show the mean ± sample SD across orders. Both lengths use fresh answering calls. LLM scoring is included. The blended condition records answering cost only.

routing_warmup_comparison/tracked_cost.png
Live comparison of 3 and 30 warm-up questions.
Each line connects results for the same order. Diamonds and whiskers show the mean ± sample SD across orders. Both lengths use fresh answering calls. LLM scoring is included. The blended condition records answering cost only.

routing_warmup_comparison/answering_time.png
Live comparison of 3 and 30 warm-up questions.
Each line connects results for the same order. Diamonds and whiskers show the mean ± sample SD across orders. Both lengths use fresh answering calls. This timing covers the answering call; historical and newer runs can use different clocks.

routing_warmup_comparison/accuracy_by_policy_and_order.png
Live comparison of 3 and 30 warm-up questions.
Cells show full-run accuracy. Color shows the percentage-point difference versus always using GPT-4.1 Mini. The fixed baselines reuse the same answers across orders. Router cells use each run’s observed answers.

routing_warmup_comparison/all_policy_cost_accuracy.png
Live comparison of 3 and 30 warm-up questions.
Points show full-run means for Orders 1–5. Whiskers show ±1 sample SD in cost and accuracy. Each fixed model appears once because both warm-up reports reuse its recorded answers. LLM scoring charges are included. The original logs include answering cost only. Original predictor cost, tokens, and timing were unrecorded.

routing_warmup_comparison/cumulative_reward_gap_3warm.png
Live comparison of 3 and 30 warm-up questions.
At each question, we subtract the reward from always using GPT-4.1 Mini and add the difference to the running total. Positive values favor the policy. Lines average Orders 1–5, with bands showing ±1 sample SD. Gray marks warm-up. LLM scoring charges are included. The original logs include answering cost only. Original predictor cost, tokens, and timing were unrecorded.

routing_warmup_comparison/cumulative_reward_gap_30warm.png
Live comparison of 3 and 30 warm-up questions.
At each question, we subtract the reward from always using GPT-4.1 Mini and add the difference to the running total. Positive values favor the policy. Lines average Orders 1–5, with bands showing ±1 sample SD. Gray marks warm-up. LLM scoring charges are included. The original logs include answering cost only. Original predictor cost, tokens, and timing were unrecorded.

routing_warmup_comparison/model_share_original_3warm.png
Live comparison of 3 and 30 warm-up questions.
Each band shows a model’s share of answering calls through that question, averaged across Orders 1–5. The dashed line marks the end of warm-up. Legend percentages show the final shares.

routing_warmup_comparison/model_share_original_30warm.png
Live comparison of 3 and 30 warm-up questions.
Each band shows a model’s share of answering calls through that question, averaged across Orders 1–5. The dashed line marks the end of warm-up. Legend percentages show the final shares.

routing_warmup_comparison/model_share_llm_3warm.png
Live comparison of 3 and 30 warm-up questions.
Each band shows a model’s share of answering calls through that question, averaged across Orders 1–5. The dashed line marks the end of warm-up. Legend percentages show the final shares.

routing_warmup_comparison/model_share_llm_30warm.png
Live comparison of 3 and 30 warm-up questions.
Each band shows a model’s share of answering calls through that question, averaged across Orders 1–5. The dashed line marks the end of warm-up. Legend percentages show the final shares.

routing_warmup_comparison/model_share_none_3warm.png
Live comparison of 3 and 30 warm-up questions.
Each band shows a model’s share of answering calls through that question, averaged across Orders 1–5. The dashed line marks the end of warm-up. Legend percentages show the final shares.

routing_warmup_comparison/model_share_none_30warm.png
Live comparison of 3 and 30 warm-up questions.
Each band shows a model’s share of answering calls through that question, averaged across Orders 1–5. The dashed line marks the end of warm-up. Legend percentages show the final shares.

REPRODUCE
See ../README.md for environment setup and input descriptions.
From the repository root, with the plotting environment activated:
python -m BAMAS.research.plot_results --live-ablation --warm-start both
python -m BAMAS.research.plot_results
python results/visuals/build_presentation_collection.py

Source paths, hashes and image dimensions are recorded in source_manifest.json.