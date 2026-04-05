import random
from env.models import Action, Observation
from env.knowledge_graph import KnowledgeGraph
from env.reward import MAX_STEPS


class RandomAgent:
    def __init__(self, kg: KnowledgeGraph, seed: int = 42):
        random.seed(seed)
        self.kg = kg
        self.all_entities = kg.all_drug_ids + kg.all_protein_ids + kg.all_disease_ids

    def select_action(self, obs: Observation) -> Action:
        action_types = [
            "GET_DRUG_TARGETS",
            "GET_PROTEIN_DISEASES",
            "GET_DISEASE_PROTEINS",
            "GET_PROTEIN_DOWNSTREAM",
            "CHECK_FDA",
            "SUBMIT"
        ]

        # If near max steps, bias towards SUBMIT
        if obs.step_count >= MAX_STEPS - 1:
            action_type = "SUBMIT"
        else:
            action_type = random.choice(action_types)

        # Select payload
        if action_type == "SUBMIT":
            payload = random.choice(obs.available_drugs)
        else:
            # Choose from known entities, or random if none
            known = obs.known_entities["drugs"] + obs.known_entities["proteins"] + obs.known_entities["diseases"]
            if known:
                payload = random.choice(known)
            else:
                payload = random.choice(self.all_entities)

        return Action(action_type=action_type, payload=payload)