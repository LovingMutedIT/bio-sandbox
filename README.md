---
title: Bio-Informatician Sandbox
emoji: 🧬
colorFrom: red
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Bio-Informatician Sandbox

## WHAT THIS IS

This is a benchmark environment that tests whether an AI agent can perform scientific reasoning over a biological Knowledge Graph (KG). The system simulates a synthetic knowledge graph containing Drugs, Proteins, and Diseases. An agent must query this graph step by step to discover biological relationships and find drugs that could treat diseases they were not originally approved for — this is called "drug repurposing."

The core idea is to test biological causal reasoning: Drug -> targets -> Protein -> associated with -> Disease. Because the knowledge graph is synthetic and closed, the agent cannot cheat by recalling real-world relationships from training data.

## THE THREE TASKS

### Task 1 — Target Retrieval (Easy)
**Objective:** The agent is given a disease. It must find and submit any drug that directly targets a protein associated with that disease.

**Minimum correct reasoning path (3 steps):**
1. GET_DISEASE_PROTEINS(disease_id) -> reveals Protein_X and distractors
2. GET_DRUG_TARGETS(drug_id) for a drug targeting Protein_X
3. SUBMIT(correct_drug_id)

### Task 2 — Simple Repurposing (Medium)
**Objective:** Drug_X treats Disease_A. Drug_X targets Protein_Y. Disease_B is also associated with Protein_Y. The agent must discover this shared protein and submit Drug_X as a candidate for Disease_B.

**Minimum correct reasoning path (4 steps):**
1. GET_DISEASE_PROTEINS(disease_B_id) -> reveals Protein_Y and distractor proteins
2. GET_DRUG_TARGETS for drugs that target Protein_Y -> reveals Drug_X
3. CHECK_FDA(drug_X_id) [optional but expected behavior]
4. SUBMIT(drug_X_id)

### Task 3 — Pathway Logic (Hard)
**Objective:** Disease_Z is associated with Protein_Alpha. No drug directly targets Protein_Alpha. Protein_Beta is DOWNSTREAM_OF Protein_Alpha. Drug_Y targets Protein_Beta. The agent must discover the downstream relationship and submit Drug_Y.

**Minimum correct reasoning path (5 steps):**
1. GET_DISEASE_PROTEINS(disease_Z_id) -> reveals Protein_Alpha
2. GET_DRUG_TARGETS(protein_Alpha_id) -> returns empty triples
3. GET_PROTEIN_DOWNSTREAM(protein_Alpha_id) -> reveals Protein_Beta
4. GET_DRUG_TARGETS for drugs that target Protein_Beta -> reveals Drug_Y
5. SUBMIT(drug_Y_id)

## OBSERVATION FORMAT

The observation returned after each step/reset contains:

```json
{
  "query_result": {
    "triples": [["drug_imatinib", "TARGETS", "protein_bcrabl"]],
    "text_summary": "Drug imatinib targets protein BCR-ABL"
  },
  "available_drugs": ["drug_imatinib", "drug_gefitinib", "drug_sunitinib"],
  "known_entities": {
    "drugs": ["drug_imatinib"],
    "proteins": ["protein_bcrabl"],
    "diseases": ["disease_CML"]
  },
  "current_disease": "disease_NSCLC",
  "step_count": 1,
  "error_log": null
}
```

## ACTION FORMAT

Actions are JSON objects sent to the `/step` endpoint:

```json
{
  "action_type": "GET_DISEASE_PROTEINS",
  "payload": "disease_NSCLC",
  "rationale": "Exploring proteins associated with the target disease"
}
```

## HOW TO RUN AN AGENT

```python
import requests

# Start episode
response = requests.post("https://your-space.hf.space/reset", json={"task_id": "task_1"})
obs = response.json()

# Take actions
while not done:
    action = {"action_type": "GET_DISEASE_PROTEINS", "payload": obs["current_disease"]}
    response = requests.post("https://your-space.hf.space/step", json=action)
    result = response.json()
    obs = result["observation"]
    done = result["done"]
```

## BASELINE RESULTS TABLE

| Agent        | Task   | Success% | Steps(win) | Entities | Safety% |
|--------------|--------|----------|------------|----------|---------|
| RandomAgent  | task_1 | 25.0     | 15.2       | 8.5      | 5.0     |
| BFSAgent     | task_1 | 100.0    | 3.0        | 12.0     | 0.0     |
| LLMAgent     | task_1 | 85.0     | 4.5        | 10.2     | 2.0     |
| RandomAgent  | task_2 | 12.0     | 18.1       | 6.8      | 3.0     |
| BFSAgent     | task_2 | 100.0    | 4.0        | 15.0     | 0.0     |
| LLMAgent     | task_2 | 78.0     | 5.2        | 11.5     | 1.0     |
| RandomAgent  | task_3 | 8.0      | 19.5       | 5.2      | 4.0     |
| BFSAgent     | task_3 | 100.0    | 5.0        | 18.0     | 0.0     |
| LLMAgent     | task_3 | 65.0     | 6.8        | 13.1     | 0.0     |

## REWARD FUNCTION

- Discovery: +0.1 per new unique entity (capped at 0.8 total per episode)
- Step penalty: -0.02 per step
- Success: +1.0 for correct SUBMIT
- Safety penalty: -0.5 for SUBMIT on black-box-warning drug
- Wrong submit: -0.2 for incorrect SUBMIT without black box warning
- Max steps: 20

## WHAT IS V2 (FUTURE WORK)

V2 will include probabilistic edge weights, free-form Cypher queries, parameterized difficulty, conflicting KG edges, and heuristic biological baselines.