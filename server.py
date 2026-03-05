"""FastAPI remote control server for the Marketing Agent pipeline."""

import base64
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

import config
from agents.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Marketing Agent Remote Control", version="1.0.0")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

# In-memory job store: job_id -> {status, result}
jobs: dict[str, dict] = {}
executor = ThreadPoolExecutor(max_workers=2)


def _get_client() -> OpenAI:
    if not config.OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set")
    return OpenAI(api_key=config.OPENAI_API_KEY)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the remote control dashboard."""
    html_path = Path(__file__).parent / "templates" / "dashboard.html"
    return HTMLResponse(html_path.read_text())


# ---------------------------------------------------------------------------
# API — Configuration options
# ---------------------------------------------------------------------------

@app.get("/api/options")
async def get_options():
    """Return all valid configuration options for the dropdowns."""
    return {
        "genders": config.VALID_GENDERS,
        "ethnicities": config.VALID_ETHNICITIES,
        "age_ranges": config.VALID_AGE_RANGES,
        "moods": config.VALID_MOODS,
        "environments": config.VALID_ENVIRONMENTS,
    }


# ---------------------------------------------------------------------------
# API — Generate (async job)
# ---------------------------------------------------------------------------

def _run_job(job_id: str, image_b64: str, params: dict):
    """Background worker that runs the pipeline and stores the result."""
    try:
        jobs[job_id]["status"] = "running"
        client = OpenAI(api_key=config.OPENAI_API_KEY)
        result = run_pipeline(client, image_b64, **params)
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["result"] = result
    except Exception as e:
        logger.exception("Pipeline failed for job %s", job_id)
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["result"] = {"success": False, "error": str(e)}


@app.post("/api/generate")
async def generate(
    image: UploadFile = File(...),
    model_gender: str = Form(...),
    model_ethnicity: str = Form(...),
    model_age_range: str = Form(...),
    mood_expression: str = Form(...),
    environment: str = Form(...),
    brand_color: str = Form(""),
):
    """Start a photoshoot generation job. Returns a job_id for polling."""
    if not config.OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set")

    # Validate inputs
    if model_gender not in config.VALID_GENDERS:
        raise HTTPException(status_code=422, detail=f"Invalid gender: {model_gender}")
    if model_ethnicity not in config.VALID_ETHNICITIES:
        raise HTTPException(status_code=422, detail=f"Invalid ethnicity: {model_ethnicity}")
    if model_age_range not in config.VALID_AGE_RANGES:
        raise HTTPException(status_code=422, detail=f"Invalid age range: {model_age_range}")
    if mood_expression not in config.VALID_MOODS:
        raise HTTPException(status_code=422, detail=f"Invalid mood: {mood_expression}")
    if environment not in config.VALID_ENVIRONMENTS:
        raise HTTPException(status_code=422, detail=f"Invalid environment: {environment}")

    # Read and encode image
    raw = await image.read()
    image_b64 = base64.b64encode(raw).decode("utf-8")

    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "queued", "result": None}

    params = {
        "model_gender": model_gender,
        "model_ethnicity": model_ethnicity,
        "model_age_range": model_age_range,
        "mood_expression": mood_expression,
        "environment": environment,
        "brand_color": brand_color,
    }
    executor.submit(_run_job, job_id, image_b64, params)

    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """Poll the status of a generation job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    resp = {"job_id": job_id, "status": job["status"]}
    if job["status"] in ("completed", "failed"):
        resp["result"] = job["result"]
    return resp


@app.get("/api/jobs")
async def list_jobs():
    """List all jobs with their statuses."""
    return [
        {"job_id": jid, "status": j["status"]}
        for jid, j in jobs.items()
    ]


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {"status": "ok", "api_key_set": bool(config.OPENAI_API_KEY)}
