from typing import Dict, Any

# Replace the string values below with the actual IDs you chose
# when building synthetic_kg.json in Phase 1.
# Every ID here must exactly match an ID in synthetic_kg.json.

TASK_DEFINITIONS: Dict[str, Dict[str, Any]] = {

    "task_1": {
        "disease_id": "disease_NSCLC",
        "available_drugs": ["drug_gefitinib", "drug_erlotinib", "drug_afatinib", "drug_vandetanib", "drug_sorafenib", "drug_sunitinib", "drug_imatinib", "drug_crizotinib"],
        "correct_drug_ids": ["drug_gefitinib", "drug_erlotinib", "drug_afatinib", "drug_vandetanib"]
    },

    "task_2": {
        "disease_id": "disease_GIST",
        "available_drugs": ["drug_imatinib", "drug_gefitinib", "drug_sunitinib", "drug_erlotinib", "drug_alectinib", "drug_brigatinib"],
        "correct_drug_ids": ["drug_imatinib"]
    },

    "task_3": {
        "disease_id": "disease_RCC",
        "available_drugs": ["drug_sunitinib", "drug_sorafenib", "drug_pazopanib", "drug_axitinib", "drug_nintedanib", "drug_crizotinib"],
        "correct_drug_ids": ["drug_sunitinib"]
    }
}