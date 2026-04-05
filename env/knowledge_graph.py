import json
from typing import Dict, List
from dataclasses import dataclass, field


@dataclass
class DrugMeta:
    id: str
    name: str
    fda_approved: bool
    black_box_warning: bool
    treats: List[str]


@dataclass
class KnowledgeGraph:
    """
    All query lookups are O(1) dictionary access.
    Built once at init. Never rebuilt during an episode.
    Never traversed with graph algorithms at query time.
    """

    # Forward indexes
    drug_targets: Dict[str, List[str]] = field(default_factory=dict)
    # drug_id -> [protein_id, ...]

    protein_diseases: Dict[str, List[str]] = field(default_factory=dict)
    # protein_id -> [disease_id, ...]

    disease_proteins: Dict[str, List[str]] = field(default_factory=dict)
    # disease_id -> [protein_id, ...]

    protein_downstream: Dict[str, List[str]] = field(default_factory=dict)
    # protein_id -> [protein_id, ...]  (proteins downstream of this one)

    # Drug metadata
    drug_meta: Dict[str, DrugMeta] = field(default_factory=dict)
    # drug_id -> DrugMeta

    # All entity IDs (for validation)
    all_drug_ids: List[str] = field(default_factory=list)
    all_protein_ids: List[str] = field(default_factory=list)
    all_disease_ids: List[str] = field(default_factory=list)


def load_knowledge_graph(filepath: str) -> KnowledgeGraph:
    """
    Loads synthetic_kg.json and builds all index dictionaries.
    Call this once at environment startup.
    """
    with open(filepath, "r") as f:
        raw = json.load(f)

    kg = KnowledgeGraph()

    # Load entities
    for drug in raw["entities"]["drugs"]:
        kg.drug_meta[drug["id"]] = DrugMeta(
            id=drug["id"],
            name=drug["name"],
            fda_approved=drug["fda_approved"],
            black_box_warning=drug["black_box_warning"],
            treats=drug["treats"]
        )
        kg.all_drug_ids.append(drug["id"])

    for protein in raw["entities"]["proteins"]:
        kg.all_protein_ids.append(protein["id"])

    for disease in raw["entities"]["diseases"]:
        kg.all_disease_ids.append(disease["id"])

    # Load edges and populate indexes
    for edge in raw["edges"]:
        source = edge["source"]
        relation = edge["relation"]
        target = edge["target"]

        if relation == "TARGETS":
            if source not in kg.drug_targets:
                kg.drug_targets[source] = []
            kg.drug_targets[source].append(target)
        elif relation == "TREATS":
            # TREATS is drug -> disease, but we don't need index for it in this class
            pass
        elif relation == "ASSOCIATED_WITH":
            if source.startswith("disease_"):
                if source not in kg.disease_proteins:
                    kg.disease_proteins[source] = []
                kg.disease_proteins[source].append(target)
            elif source.startswith("protein_"):
                if source not in kg.protein_diseases:
                    kg.protein_diseases[source] = []
                kg.protein_diseases[source].append(target)
        elif relation == "DOWNSTREAM_OF":
            # Edge in JSON: {"source": "protein_vegfr", "relation": "DOWNSTREAM_OF", "target": "protein_kinase4"}
            # Meaning: vegfr is downstream of kinase4
            # Index: protein_downstream[kinase4] = [vegfr, ...]
            # So GET_PROTEIN_DOWNSTREAM(kinase4) returns vegfr
            if target not in kg.protein_downstream:
                kg.protein_downstream[target] = []
            kg.protein_downstream[target].append(source)

    return kg