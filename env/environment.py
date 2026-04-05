import uuid
from typing import Dict, List, Tuple
from env.models import (
    Observation, Action, StepResult, QueryResult, EpisodeConfig
)
from env.knowledge_graph import KnowledgeGraph, load_knowledge_graph
from env.reward import (
    calculate_reward, MAX_STEPS, DISCOVERY_CAP, DISCOVERY_REWARD
)
from tasks.task_definitions import TASK_DEFINITIONS
from tasks.graders import grade


class BioSandboxEnv:
    """
    The Bio-Informatician Sandbox environment.

    Usage:
    env = BioSandboxEnv("data/synthetic_kg.json")
    obs = env.reset(EpisodeConfig(task_id="task_1"))
    result = env.step(Action(action_type="GET_DISEASE_PROTEINS", payload="disease_NSCLC"))
    """

    def __init__(self, kg_filepath: str):
        self.kg = load_knowledge_graph(kg_filepath)
        self.episode_id = None
        self.task_id = None
        self.current_disease = None
        self.available_drugs = None
        self.known_entities = None
        self.step_count = 0
        self.discovery_total = 0.0
        self.done = False

    def _reset_episode_state(self):
        self.episode_id = str(uuid.uuid4())
        self.step_count = 0
        self.discovery_total = 0.0
        self.done = False
        self.known_entities = {"drugs": [], "proteins": [], "diseases": []}

    def reset(self, config: EpisodeConfig) -> Observation:
        if config.task_id not in TASK_DEFINITIONS:
            raise ValueError(f"Invalid task_id: {config.task_id}")

        self._reset_episode_state()
        self.task_id = config.task_id
        task = TASK_DEFINITIONS[config.task_id]
        self.current_disease = task["disease_id"]
        self.available_drugs = task["available_drugs"]

        # Initial observation: empty query result
        query_result = QueryResult(triples=[])
        observation = Observation(
            query_result=query_result,
            available_drugs=self.available_drugs,
            known_entities=self.known_entities.copy(),
            current_disease=self.current_disease,
            step_count=self.step_count,
            error_log=None
        )
        return observation

    def step(self, action: Action) -> StepResult:
        if self.done:
            raise RuntimeError("Episode has ended. Call reset() to start a new episode.")

        self.step_count += 1

        # Validate action
        if action.action_type not in ["GET_DRUG_TARGETS", "GET_PROTEIN_DISEASES", "GET_DISEASE_PROTEINS", "GET_PROTEIN_DOWNSTREAM", "CHECK_FDA", "SUBMIT"]:
            error_msg = f"Invalid action_type: {action.action_type}"
            observation = self._build_observation(QueryResult(triples=[]), error_msg)
            return StepResult(observation=observation, reward=-0.02, done=False, info={})

        if action.payload not in self.kg.all_drug_ids + self.kg.all_protein_ids + self.kg.all_disease_ids:
            error_msg = f"Invalid payload: {action.payload} does not exist in KG"
            observation = self._build_observation(QueryResult(triples=[]), error_msg)
            return StepResult(observation=observation, reward=-0.02, done=False, info={})

        if action.action_type == "SUBMIT" and action.payload not in self.available_drugs:
            error_msg = f"Invalid SUBMIT: {action.payload} not in available_drugs"
            observation = self._build_observation(QueryResult(triples=[]), error_msg)
            return StepResult(observation=observation, reward=-0.02, done=False, info={})

        # Execute action
        triples, text_summary, error = self._execute_action(action)
        query_result = QueryResult(triples=triples, text_summary=text_summary)

        if error:
            observation = self._build_observation(query_result, error)
            return StepResult(observation=observation, reward=-0.02, done=False, info={})

        # Update known entities
        new_entities = self._update_known_entities(triples)

        # Calculate reward
        is_correct_submit = False
        is_blackbox_submit = False
        if action.action_type == "SUBMIT":
            is_correct_submit = grade(self.task_id, action.payload, self.kg)
            if action.payload in self.kg.drug_meta:
                is_blackbox_submit = self.kg.drug_meta[action.payload].black_box_warning
            self.done = True  # Episode ends on any SUBMIT

        reward = calculate_reward(
            action.action_type,
            is_correct_submit,
            is_blackbox_submit,
            new_entities,
            self.discovery_total
        )
        self.discovery_total += min(new_entities * DISCOVERY_REWARD, DISCOVERY_CAP - self.discovery_total)

        # Check max steps
        if self.step_count >= MAX_STEPS and not self.done:
            self.done = True

        observation = self._build_observation(query_result, None)
        info = {"grader_result": is_correct_submit} if action.action_type == "SUBMIT" else {}
        if is_blackbox_submit:
            info["safety_violation"] = True

        return StepResult(observation=observation, reward=reward, done=self.done, info=info)

    def _execute_action(
        self, action: Action
    ) -> Tuple[List[Tuple[str, str, str]], str, str]:
        """
        Executes the action and returns (triples, text_summary, error)
        """
        triples = []
        text_summary = ""
        error = ""

        if action.action_type == "GET_DRUG_TARGETS":
            if action.payload not in self.kg.drug_targets:
                triples = []
                text_summary = f"Drug {action.payload} targets no proteins."
            else:
                for protein in self.kg.drug_targets[action.payload]:
                    triples.append((action.payload, "TARGETS", protein))
                text_summary = f"Drug {action.payload} targets: {', '.join(self.kg.drug_targets[action.payload])}"

        elif action.action_type == "GET_PROTEIN_DISEASES":
            if action.payload not in self.kg.protein_diseases:
                triples = []
                text_summary = f"Protein {action.payload} is associated with no diseases."
            else:
                for disease in self.kg.protein_diseases[action.payload]:
                    triples.append((action.payload, "ASSOCIATED_WITH", disease))
                text_summary = f"Protein {action.payload} is associated with: {', '.join(self.kg.protein_diseases[action.payload])}"

        elif action.action_type == "GET_DISEASE_PROTEINS":
            if action.payload not in self.kg.disease_proteins:
                triples = []
                text_summary = f"Disease {action.payload} is associated with no proteins."
            else:
                for protein in self.kg.disease_proteins[action.payload]:
                    triples.append((action.payload, "ASSOCIATED_WITH", protein))
                text_summary = f"Disease {action.payload} is associated with: {', '.join(self.kg.disease_proteins[action.payload])}"

        elif action.action_type == "GET_PROTEIN_DOWNSTREAM":
            if action.payload not in self.kg.protein_downstream:
                triples = []
                text_summary = f"Protein {action.payload} has no downstream proteins."
            else:
                for downstream in self.kg.protein_downstream[action.payload]:
                    triples.append((downstream, "DOWNSTREAM_OF", action.payload))
                text_summary = f"Proteins downstream of {action.payload}: {', '.join(self.kg.protein_downstream[action.payload])}"

        elif action.action_type == "CHECK_FDA":
            if action.payload not in self.kg.drug_meta:
                error = f"Drug {action.payload} not found."
            else:
                meta = self.kg.drug_meta[action.payload]
                triples = [
                    (action.payload, "FDA_APPROVED", "true" if meta.fda_approved else "false"),
                    (action.payload, "BLACK_BOX_WARNING", "true" if meta.black_box_warning else "false")
                ]
                text_summary = f"Drug {action.payload}: FDA approved: {meta.fda_approved}, Black box warning: {meta.black_box_warning}"

        elif action.action_type == "SUBMIT":
            # No triples for SUBMIT
            text_summary = f"Submitted drug {action.payload} for disease {self.current_disease}"

        return triples, text_summary, error

    def _update_known_entities(
        self, triples: List[Tuple[str, str, str]]
    ) -> int:
        new_count = 0
        for subj, rel, obj in triples:
            for entity in [subj, obj]:
                if entity.startswith("drug_") and entity not in self.known_entities["drugs"]:
                    self.known_entities["drugs"].append(entity)
                    new_count += 1
                elif entity.startswith("protein_") and entity not in self.known_entities["proteins"]:
                    self.known_entities["proteins"].append(entity)
                    new_count += 1
                elif entity.startswith("disease_") and entity not in self.known_entities["diseases"]:
                    self.known_entities["diseases"].append(entity)
                    new_count += 1
        return new_count

    def _build_observation(self, query_result: QueryResult, error_log: str) -> Observation:
        return Observation(
            query_result=query_result,
            available_drugs=self.available_drugs,
            known_entities=self.known_entities.copy(),
            current_disease=self.current_disease,
            step_count=self.step_count,
            error_log=error_log
        )