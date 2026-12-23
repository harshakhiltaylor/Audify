# =============================================================================
# main.py — FastAPI application entry point
# =============================================================================
# HOW TO RUN:
#   pip install -r requirements.txt
#   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
#
# API docs available at: http://localhost:8000/docs
# =============================================================================

import os
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes  import router
from app.models.loader import registry

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR   = BACKEND_DIR / "saved_models"

# ── Model file paths (override via env vars) ──────────────────────────────────
DNN_MODEL_PATH  = os.getenv("DNN_MODEL_PATH",  str(MODEL_DIR / "dnn_best.onnx"))
LSTM_MODEL_PATH = os.getenv("LSTM_MODEL_PATH", str(MODEL_DIR / "lstm_best.onnx"))
V2_MODEL_PATH   = os.getenv("V2_MODEL_PATH",   str(MODEL_DIR / "bilstm_v2.onnx"))
NORM_FILE       = os.getenv("NORM_FILE",        str(MODEL_DIR / "norm_params.npz"))
LSTM_NORM_FILE  = os.getenv("LSTM_NORM_FILE",   str(MODEL_DIR / "lstm_norm_params.npz"))

# Built React app. Served by FastAPI when present (as in the Docker image).
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", str(BACKEND_DIR.parent / "frontend" / "build")))


# ── Startup / shutdown lifecycle ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n🔄 Loading speech enhancement models ...")
    registry.load(
        dnn_path       = DNN_MODEL_PATH,
        lstm_path      = LSTM_MODEL_PATH,
        norm_path      = NORM_FILE,
        lstm_norm_path = LSTM_NORM_FILE,
        v2_path        = V2_MODEL_PATH,
    )
    yield
    print("👋 Shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Audify API",
    description = "DNN + LSTM+Attention speech enhancement — VoiceBank-DEMAND",
    version     = "2.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

app.include_router(router, prefix="/api/v1")

if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
