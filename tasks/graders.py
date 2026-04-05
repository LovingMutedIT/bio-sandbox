from env.knowledge_graph import KnowledgeGraph
from tasks.task_definitions import TASK_DEFINITIONS


def grade(task_id: str, submitted_drug_id: str, kg: KnowledgeGraph) -> bool:
    """
    Returns True if submitted_drug_id is a correct answer for task_id.
    Returns False otherwise.
    This is the only grading function. It is deterministic and pure.
    """
    task = TASK_DEFINITIONS.get(task_id)
    if task is None:
        raise ValueError(f"Unknown task_id: {task_id}")

    correct_ids = task["correct_drug_ids"]
    return submitted_drug_id in correct_ids


# The three functions below are convenience wrappers for clarity.
# They all call grade() internally.

def grade_task_1(submitted_drug_id: str, kg: KnowledgeGraph) -> bool:
    return grade("task_1", submitted_drug_id, kg)

def grade_task_2(submitted_drug_id: str, kg: KnowledgeGraph) -> bool:
    return grade("task_2", submitted_drug_id, kg)

def grade_task_3(submitted_drug_id: str, kg: KnowledgeGraph) -> bool:
    return grade("task_3", submitted_drug_id, kg)