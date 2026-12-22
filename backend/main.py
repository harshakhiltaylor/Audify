# =============================================================================
# main.py — FastAPI application entry point
# =============================================================================
# HOW TO RUN:
#   pip install -r requirements.txt
#   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
#
# API docs available at: http://localhost:8000/docs
# =============================================================================

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes  import router
from models.loader import registry

# ── Model file paths (override via env vars) ──────────────────────────────────
DNN_MODEL_PATH  = os.getenv("DNN_MODEL_PATH",  "saved_models/dnn_best.keras")
LSTM_MODEL_PATH = os.getenv("LSTM_MODEL_PATH", "saved_models/lstm_best.keras")
NORM_FILE       = os.getenv("NORM_FILE",        "saved_models/norm_params.npz")
LSTM_NORM_FILE  = os.getenv("LSTM_NORM_FILE",   "saved_models/lstm_norm_params.npz")


# ── Startup / shutdown lifecycle ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n🔄 Loading speech enhancement models ...")
    registry.load(
        dnn_path       = DNN_MODEL_PATH,
        lstm_path      = LSTM_MODEL_PATH,
        norm_path      = NORM_FILE,
        lstm_norm_path = LSTM_NORM_FILE,
    )
    yield
    print("👋 Shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Speech Enhancement API",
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


# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
