from pydantic import BaseModel, validator
from typing import List, Tuple, Dict, Optional, Literal


class QueryResult(BaseModel):
    """
    The structured result of a graph query.
    triples: list of (entity_id, relation, entity_id) tuples.
             This is the machine-readable ground truth.
    text_summary: optional human-readable description.
                  /* Lines 339-340 omitted */
                  Only for making LLM agent prompts more readable.
    """
    triples: List[Tuple[str, str, str]]
    text_summary: Optional[str] = None


class Observation(BaseModel):
    """
    Everything the agent sees after each step or reset.

    query_result: structured output of the last action.
    available_drugs: the complete list of drug IDs the agent is allowed
                     /* Lines 352-353 omitted */
                     rejected by the environment immediately.
    known_entities: the agent's accumulated working memory.
                    /* Lines 355-356 omitted */
                    The agent cannot write to this directly.
    current_disease: the disease ID the agent is trying to treat.
    step_count: how many steps have been taken in this episode.
    error_log: if the last action was invalid, explains why.
               None if the last action was valid.
    """
    query_result: QueryResult
    available_drugs: List[str]
    known_entities: Dict[str, List[str]]
    current_disease: str
    step_count: int
    error_log: Optional[str] = None


class Action(BaseModel):
    """
    The action the agent takes each step.

    action_type: one of the 6 allowed action types (see below).
    payload: the entity ID this action is applied to.
             Must be a valid ID that exists in the KG.
    rationale: optional explanation of why the agent chose this action.
               /* Lines 378-379 omitted */
               Logged for research analysis only.
    """
    action_type: Literal[
        "GET_DRUG_TARGETS",
        "GET_PROTEIN_DISEASES",
        "GET_DISEASE_PROTEINS",
        "GET_PROTEIN_DOWNSTREAM",
        "CHECK_FDA",
        "SUBMIT"
    ]
    payload: str
    rationale: Optional[str] = None


class StepResult(BaseModel):
    """
    What the environment returns after processing an action.
    """
    observation: Observation
    reward: float
    done: bool
    info: Dict


class EpisodeConfig(BaseModel):
    """
    Configuration for starting a new episode.
    """
    task_id: Literal["task_1", "task_2", "task_3"]
    seed: Optional[int] = None