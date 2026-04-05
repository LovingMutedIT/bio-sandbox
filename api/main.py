import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from env.models import Observation, Action, StepResult, EpisodeConfig
from env.environment import BioSandboxEnv

# Load .env file if it exists (local development only)
# On Hugging Face Spaces, secrets are injected as environment variables
# and there is no .env file — this block does nothing in that case.
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
except ImportError:
    pass  # python-dotenv not installed — rely on system environment variables

app = FastAPI(
    title="Bio-Informatician Sandbox",
    description="A benchmark for biological reasoning over knowledge graphs.",
    version="1.0.0"
)

# Load the environment once at startup. Not per request.
KG_PATH = os.environ.get("KG_PATH", "data/synthetic_kg.json")
env = BioSandboxEnv(KG_PATH)


@app.post("/reset", response_model=Observation)
def reset_episode(config: EpisodeConfig) -> Observation:
    """
    Start a new episode for the specified task.
    Returns the initial Observation.
    task_id must be one of: "task_1", "task_2", "task_3"
    """
    try:
        obs = env.reset(config)
        return obs
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Invalid task_id: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step", response_model=StepResult)
def take_step(action: Action) -> StepResult:
    """
    Execute one action in the current episode.
    Returns Observation, reward, done flag, and info dict.
    Raises 400 if the episode has already ended (call /reset first).
    """
    try:
        result = env.step(action)
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def root():
    """Landing endpoint for Hugging Face Spaces root checks."""
    return {
        "status": "ok",
        "version": "1.0.0",
        "message": "Bio-Informatician Sandbox API. Use /reset, /step, /health."
    }


@app.get("/health")
def health():
    """Simple health check endpoint."""
    return {"status": "ok", "version": "1.0.0"}