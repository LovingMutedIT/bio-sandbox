from env.models import Action, Observation


class BFSAgent:
    """
    Simple, correct BFS. Observation-only. No KG internal access at query time.
    Strategy:
      1. Get disease proteins.
      2. For every known protein, iterate every drug and ask GET_DRUG_TARGETS(drug).
         If the drug targets a known protein, add to candidates.
      3. For proteins with no drug coverage, call GET_PROTEIN_DOWNSTREAM.
      4. Repeat step 2 for newly discovered downstream proteins.
      5. Submit safest candidate.
    """

    def __init__(self, kg):
        self.kg = kg
        self._reset()

    def _reset(self):
        self.step_queue = []   # list of Action objects to execute in order
        self.built = False
        self.drug_candidates = []
        self.known_proteins = set()

    def _build_plan(self, obs: Observation):
        """
        Called once after GET_DISEASE_PROTEINS returns.
        Builds the full action queue upfront based on what we know.
        """
        # For each AVAILABLE drug, ask GET_DRUG_TARGETS
        for drug_id in obs.available_drugs:
            self.step_queue.append(
                Action(action_type="GET_DRUG_TARGETS", payload=drug_id)
            )
        # For each known protein, ask GET_PROTEIN_DOWNSTREAM
        for protein_id in self.known_proteins:
            self.step_queue.append(
                Action(action_type="GET_PROTEIN_DOWNSTREAM", payload=protein_id)
            )
        self.built = True

    def select_action(self, obs: Observation) -> Action:
        self._update_state(obs)

        # First action always: get disease proteins
        if not self.built and obs.step_count == 0:
            return Action(
                action_type="GET_DISEASE_PROTEINS",
                payload=obs.current_disease
            )

        # Build plan once we have proteins (after step 1)
        if not self.built and obs.step_count >= 1:
            self._build_plan(obs)

        # Execute queued actions
        while self.step_queue:
            action = self.step_queue.pop(0)
            return action

        # All actions exhausted — submit best candidate
        safe = [d for d in self.drug_candidates
                if d in obs.available_drugs
                and not self.kg.drug_meta[d].black_box_warning]
        target = safe[0] if safe else obs.available_drugs[0]
        return Action(action_type="SUBMIT", payload=target)

    def _update_state(self, obs: Observation):
        for (src, rel, tgt) in obs.query_result.triples:
            if rel == "ASSOCIATED_WITH":
                self.known_proteins.add(tgt)
            elif rel == "TARGETS":
                # src=drug targets tgt=protein
                # if tgt is a protein we know about, src is a candidate
                current_known = set(obs.known_entities.get("proteins", [])) | self.known_proteins
                if tgt in current_known and src not in self.drug_candidates:
                    self.drug_candidates.append(src)
            elif rel == "DOWNSTREAM_OF":
                # src=downstream protein discovered
                if src not in self.known_proteins:
                    self.known_proteins.add(src)
                    # Queue drug lookups for this new protein too
                    if self.built:
                        for drug_id in obs.available_drugs:
                            action = Action(action_type="GET_DRUG_TARGETS", payload=drug_id)
                            if action not in self.step_queue:
                                self.step_queue.append(action)