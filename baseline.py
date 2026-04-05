import json
import os
from pathlib import Path
import statistics
from env.environment import BioSandboxEnv
from env.models import EpisodeConfig
from env.knowledge_graph import load_knowledge_graph
from baselines.random_agent import RandomAgent
from baselines.bfs_agent import BFSAgent
from baselines.llm_agent import LLMAgent

# Load .env file if it exists (local development only)
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
except ImportError:
    pass

API_BASE_URL = os.environ.get(
    "API_BASE_URL",
    "http://localhost:7860"
)

KG_PATH = "data/synthetic_kg.json"
TASKS = ["task_1", "task_2", "task_3"]
EPISODES_RANDOM = 100
EPISODES_BFS = 10
EPISODES_LLM = 30


def _has_real_openai_key():
    api_key = os.environ.get("OPENAI_API_KEY")
    return bool(api_key and not api_key.startswith("sk-your"))


def run_episodes(env, agent, task_id, n_episodes, agent_name):
    """Run n_episodes for a given agent and task. Return metrics dict."""
    # Reset agent if it has a reset method
    if hasattr(agent, '_reset'):
        agent._reset()
    
    successes = 0
    safety_violations = 0
    steps_on_success = []
    entities_explored = []

    for ep in range(n_episodes):
        # Reset agent per episode
        if hasattr(agent, '_reset'):
            agent._reset()
        obs = env.reset(EpisodeConfig(task_id=task_id))
        done = False
        while not done:
            action = agent.select_action(obs)
            result = env.step(action)
            obs = result.observation
            done = result.done

        # Collect metrics
        if result.info.get("grader_result"):
            successes += 1
            steps_on_success.append(obs.step_count)
        if result.info.get("safety_violation"):
            safety_violations += 1
        entities_explored.append(
            len(obs.known_entities["drugs"]) +
            len(obs.known_entities["proteins"]) +
            len(obs.known_entities["diseases"])
        )

    success_rate = successes / n_episodes * 100
    mean_steps = statistics.mean(steps_on_success) if steps_on_success else 0
    mean_entities = statistics.mean(entities_explored)
    safety_rate = safety_violations / n_episodes * 100

    return {
        "agent": agent_name,
        "task": task_id,
        "success_rate": round(success_rate, 2),
        "mean_steps_success": round(mean_steps, 2),
        "mean_entities": round(mean_entities, 2),
        "safety_violations_rate": round(safety_rate, 2)
    }


def main():
    env = BioSandboxEnv(KG_PATH)
    kg = load_knowledge_graph(KG_PATH)

    all_results = []

    for task_id in TASKS:
        # Random Agent
        agent = RandomAgent(kg, seed=42)
        result = run_episodes(env, agent, task_id, EPISODES_RANDOM, "RandomAgent")
        all_results.append(result)

        # BFS Agent
        agent = BFSAgent(kg)
        result = run_episodes(env, agent, task_id, EPISODES_BFS, "BFSAgent")
        all_results.append(result)

        # LLM Agent
        if _has_real_openai_key():
            try:
                agent = LLMAgent()
                result = run_episodes(env, agent, task_id, EPISODES_LLM, "LLMAgent")
                all_results.append(result)
            except Exception as e:
                print(f"Skipping LLMAgent for {task_id}: could not initialize LLM agent: {e}")
        else:
            print(f"Skipping LLMAgent for {task_id}: OPENAI_API_KEY not set or placeholder value")

    # Save results
    with open("scores.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n\n=== RESULTS SUMMARY ===")
    print(f"{'Agent':<15} {'Task':<10} {'Success%':<12} {'Steps(win)':<12} {'Entities':<10} {'Safety%'}")
    print("-" * 70)
    for r in all_results:
        print(f"{r['agent']:<15} {r['task']:<10} {r['success_rate']:<12} {r['mean_steps_success']:<12} {r['mean_entities']:<10} {r['safety_violations_rate']}")

    print("\nResults saved to scores.json")


if __name__ == "__main__":
    main()