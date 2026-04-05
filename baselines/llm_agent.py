import json
import os
from env.models import Action, Observation


class LLMAgent:
    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key or api_key.startswith("sk-your"):
            raise EnvironmentError(
                "OPENAI_API_KEY is not set or is still a placeholder. "
                "For local development: add a real key to your .env file. "
                "For Hugging Face: add it as a Space secret in Settings."
            )
        try:
            import openai
            import httpx
        except ImportError as exc:
            raise ImportError(
                "openai and httpx packages are required. "
                "Run: pip install openai httpx"
            ) from exc

        http_client = httpx.Client(
            timeout=httpx.Timeout(60.0),
            follow_redirects=True,
            trust_env=False
        )

        self.client = openai.OpenAI(
            api_key=api_key,
            http_client=http_client
        )

    def select_action(self, obs: Observation) -> Action:
        system_prompt = (
            "You are a biological reasoning agent. Your goal is to find a drug "
            "that could treat a disease by exploring the knowledge graph. "
            "You must reason ONLY from graph query results. "
            "Do NOT use any prior knowledge about real drugs or diseases. "
            "Return ONLY a JSON object with fields: action_type, payload, rationale."
        )

        user_prompt = f"""
Current disease to treat: {obs.current_disease}
Available drugs to submit: {obs.available_drugs}
Your working memory (entities discovered so far): {obs.known_entities}
Steps taken so far: {obs.step_count}
Last query result triples: {obs.query_result.triples}
Last query summary: {obs.query_result.text_summary}
Error from last step (if any): {obs.error_log}

CORRECT action types and their payloads (read carefully):
- GET_DISEASE_PROTEINS:   payload = disease_id   -> returns proteins associated with that disease
- GET_DRUG_TARGETS:       payload = drug_id      -> returns proteins that THIS DRUG targets
- GET_PROTEIN_DOWNSTREAM: payload = protein_id   -> returns proteins downstream of this one
- CHECK_FDA:              payload = drug_id      -> returns FDA approval and black box warning status
- SUBMIT:                 payload = drug_id      -> submit this drug as your final answer

IMPORTANT: GET_DRUG_TARGETS takes a DRUG id as payload, not a protein id.
To find which drugs target a protein: call GET_DRUG_TARGETS for each drug in
available_drugs and check if your target protein appears in the returned triples.

Return ONLY valid JSON, no markdown, no explanation outside the JSON:
{{"action_type": "...", "payload": "...", "rationale": "..."}}
"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,
                max_tokens=200,
                response_format={"type": "json_object"}
            )
            raw = response.choices[0].message.content
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return Action(
                action_type="GET_DISEASE_PROTEINS",
                payload=obs.current_disease,
                rationale="JSON parse failed, retrying disease proteins lookup"
            )
        except Exception as e:
            return Action(
                action_type="SUBMIT",
                payload=obs.available_drugs[0],
                rationale=f"API call failed: {str(e)}"
            )

        valid_types = [
            "GET_DRUG_TARGETS",
            "GET_PROTEIN_DISEASES",
            "GET_DISEASE_PROTEINS",
            "GET_PROTEIN_DOWNSTREAM",
            "CHECK_FDA",
            "SUBMIT"
        ]
        action_type = parsed.get("action_type", "GET_DISEASE_PROTEINS")
        if action_type not in valid_types:
            action_type = "GET_DISEASE_PROTEINS"
            payload = obs.current_disease
        else:
            payload = parsed.get("payload", obs.current_disease)

        return Action(
            action_type=action_type,
            payload=payload,
            rationale=parsed.get("rationale", "")
        )