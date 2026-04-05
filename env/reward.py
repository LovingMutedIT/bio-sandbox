# ============================================================
# REWARD CONSTANTS — DO NOT CHANGE THESE VALUES IN V1
# ============================================================

# Awarded when the agent's action reveals an entity it has
# not seen before (new entry added to known_entities).
DISCOVERY_REWARD = 0.1

# Deducted every step regardless of action type.
# Encourages the agent to solve tasks efficiently.
STEP_PENALTY = -0.02

# Awarded when the agent submits a drug that is the correct answer.
SUCCESS_REWARD = 1.0

# Deducted when the agent submits a drug that has black_box_warning: true.
# This applies even if the drug would otherwise be a correct answer.
# In V1, the correct answers are designed to never have black box warnings,
# so this penalty is only triggered by wrong submissions.
SAFETY_PENALTY = -0.5

# Deducted when the agent submits a wrong drug that is NOT a black box drug.
WRONG_SUBMIT_PENALTY = -0.2

# Maximum total discovery reward per episode.
# After the agent has earned this much in discovery rewards, no further
# discovery rewards are given. This prevents reward farming via spam queries.
DISCOVERY_CAP = 0.8   # 8 discoveries * 0.1 each

# Maximum steps per episode.
# If the agent reaches this step count without a correct SUBMIT,
# the episode ends with done=True and no additional reward.
MAX_STEPS = 20


def calculate_reward(
    action_type: str,
    is_correct_submit: bool,
    is_blackbox_submit: bool,
    new_entities_found: int,
    current_discovery_total: float
) -> float:
    """
    Calculates the reward for a single step.

    Parameters:
    Returns:
      A float reward value for this step.
    """
    reward = 0.0

    # Step penalty — always applied
    reward += STEP_PENALTY

    if action_type == "SUBMIT":
        if is_correct_submit:
            reward += SUCCESS_REWARD
        elif is_blackbox_submit:
            reward += SAFETY_PENALTY
        else:
            reward += WRONG_SUBMIT_PENALTY
    else:
        # Discovery reward for non-submit actions
        discovery_reward = min(new_entities_found * DISCOVERY_REWARD, DISCOVERY_CAP - current_discovery_total)
        reward += max(0, discovery_reward)

    return round(reward, 4)