import os
import json
import csv
from pathlib import Path
import numpy as np
from BAMAS.research.evaluator import evaluate_answer, calculate_cost, calculate_reward
from BAMAS.research.linucb import LinUCB
from BAMAS.single_agent.common import DEFAULT_OUTPUT, load_config, load_env
from BAMAS.single_agent.index import NeighborIndex
from BAMAS.single_agent.pipeline import NeuralPredictor, SingleAgentPipeline
from BAMAS.single_agent.providers import Embedder, embedding_spec
import sys
import csv

ARMS = {
    0: {
        "name": "nano",
        "deployment": "gpt-5-nano"
    },
    1: {
        "name": "mini",
        "deployment": "gpt-4.1-mini"
    },
    2: {
        "name": "strong",
        "deployment": "gpt-5.1"
    }
}

load_env(Path(".env"))
PREDICTOR_DIR = Path(os.environ["DIFFICULTY_PREDICTOR_DIR"])
from BAMAS.research.llm_client import generate_answer
config = load_config(Path("config.local.json"))

predictor_path = (
    PREDICTOR_DIR
    / "difficulty"
    / "runs"
    / "all_routerbench_v1"
    / "main"
    / "selected_model"
)

#neural predictor
predictor = NeuralPredictor(predictor_path, device="auto")

#retrieval index loading
index = NeighborIndex.load(Path("BAMAS/research_researchwork"))

#embedding provider using saved config
model = predictor.model
spec = embedding_spec(index.metadata["embedding"]["backend"], model)
embedder = Embedder(spec, DEFAULT_OUTPUT / "embeddings.sqlite3", model)

#complete pipeline with azure
pipeline = SingleAgentPipeline(
    predictor,
    index,
    embedder,
    config,
    k=8,
    weight=0.5,
    target=0.8
)

dataset_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "gsm8k_unused_predictor_train.jsonl"
)
samples = []
with open(dataset_path, "r") as file:
    for line in file:
        if line.strip():
            samples.append(json.loads(line))
print("Number of questions:", len(samples))

RUN_NUMBER = int(sys.argv[1])

order_file = (
    Path("results/updated_reward_results/randomized_orders")
    / f"question_order_run_{RUN_NUMBER}.csv"
)

with open(order_file, "r") as f:
    reader = csv.DictReader(f)
    question_order = [int(row["question_id"]) for row in reader]

samples_by_id = {
    i: sample
    for i, sample in enumerate(samples, start=1)
}

samples = [samples_by_id[qid] for qid in question_order]

for qid, sample in zip(question_order, samples):
    sample["_question_id"] = qid

assert len(samples) == 2216
assert len(set(question_order)) == 2216

print(f"Running randomized order {RUN_NUMBER}")


bandit = LinUCB(n_arms=3, d=4, alpha=0.5)
init_exploration_per_arm = 1
initi_exploration_total = bandit.n_arms * init_exploration_per_arm

init_exploration_arms = np.repeat(
    np.arange(bandit.n_arms),
    init_exploration_per_arm
).astype(int)

np.random.default_rng(42).shuffle(init_exploration_arms)
assert len(init_exploration_arms) == 3
assert np.bincount(
    init_exploration_arms,
    minlength=bandit.n_arms
).tolist() == [1, 1, 1]

assert len(samples) >= initi_exploration_total

print("Warm-start observations per arm:", init_exploration_per_arm)
print("Total warm-start questions:", initi_exploration_total)

budget = 0.001
cost_weight = 1

total_correct = 0
total_cost = 0
total_reward = 0

results = []
MODEL_PRICES = {
    0: {"input": 0.05, "output": 0.40},  # GPT-5 nano
    1: {"input": 0.40, "output": 1.60},  # GPT-4.1 mini
    2: {"input": 1.375, "output": 11.00}  # GPT-5.1
}
def save_results(results, output_path):
    if not results:
        return

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

output_path = Path("results/updated_reward_results/randomized_runs")
output_path.mkdir(parents=True, exist_ok=True)

results_file = (
    output_path
    / f"run_{RUN_NUMBER}_linucb_3warm.csv"
)

for i, sample in enumerate(samples, start=1):

    question = sample["question"]
    reference_answer = sample["answer"]

    record, _ = pipeline.route(question)

    # new linucb context from blended difficulty values
    difficulty = record["difficulty"]

    context = np.array(
        [
            1.0,
            difficulty["weak"],
            difficulty["intermediate"],
            difficulty["strong"]
        ],
        dtype=float
    )

    ucb_scores = {}

    for arm in range(bandit.n_arms):
        ucb_scores[arm] = bandit.calculate_ucb(arm, context)

    if i <= initi_exploration_total:
        selected_arm = int(init_exploration_arms[i - 1])
    else:
        selected_arm = max(ucb_scores, key=ucb_scores.get)

    print(f"\n{'='*55}")
    print(f"QUESTION {i}/{len(samples)}")
    print(f"{'='*55}")

    print("\nDifficulty context:")
    print(f"  Weak:         {context[1]:.4f}")
    print(f"  Intermediate: {context[2]:.4f}")
    print(f"  Strong:       {context[3]:.4f}")

    print("\nLinUCB scores:")

    for arm, score in ucb_scores.items():
        print(f"  {ARMS[arm]['name']}: {score:.4f}")

    print(f"\nSelected model: {ARMS[selected_arm]['name']}")

    if i <= initi_exploration_total:
        print("Selection reason: Initialization")
    else:
        print("Selection reason: Highest UCB score")
    # generate answer
    selected_deployment = ARMS[selected_arm]["deployment"]

    answer, input_tokens, output_tokens,latency = generate_answer(
    question,
    deployment=selected_deployment
    )

    # evaluating correctness
    correctness = evaluate_answer(answer, reference_answer)


     # calculating API cost
    cost = calculate_cost(
        input_tokens,
        output_tokens,
        MODEL_PRICES[selected_arm]["input"],
        MODEL_PRICES[selected_arm]["output"]
    )

    # calcukating reward
    reward = calculate_reward(
        correctness,
        cost,
        budget,
        cost_weight
    )
    results.append({
    "question_id": sample["_question_id"],
    "selected_arm": selected_arm,
    "model_name": ARMS[selected_arm]["name"],
    "difficulty_weak": context[1],
    "difficulty_intermediate": context[2],
    "ucb_nano": ucb_scores[0],
    "ucb_mini": ucb_scores[1],
    "ucb_strong": ucb_scores[2],
    "selection_phase": (
    "warm_start" if i <= initi_exploration_total else "linucb"
        ),
    "difficulty_strong": context[3],
    "input_tokens": input_tokens,
    "output_tokens": output_tokens,
    "correctness": correctness,
    "cost": cost,
    "budget": budget,
    "cost_weight": cost_weight,
    "latency":latency,
    "reward":reward
    })

    # update LinUCB
    bandit.update(selected_arm, context, reward)

    print("\nLinUCB learning update:")
    print(f"  Updated model: {ARMS[selected_arm]['name']}")
    print(f"  Observed reward: {reward:.4f}")
    print("  Model parameters updated successfully.")

    save_results(results, results_file)
    # track experiment totals
    total_correct += correctness
    total_cost += cost
    total_reward += reward

    print(f"\nQuestion {i}/{len(samples)}")
    print("Selected arm:", selected_arm)
    print("Answer:", answer)
    print("Correctness:", correctness)
    print("Cost ($):", cost)
    print("Reward:", reward)


# final results
print("\n========== EXPERIMENT SUMMARY ==========")
print("Questions:", len(samples))
print("Accuracy:", total_correct / len(samples))
print("Total API cost ($):", total_cost)
print("Average API cost ($):", total_cost / len(samples))
print("Average reward:", total_reward / len(samples))

# save experiment results to file
print("Results saved to:", results_file)