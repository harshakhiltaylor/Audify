# =============================================================================
# api/routes.py — All FastAPI endpoint definitions
# =============================================================================

import base64
import json
import os
import traceback
from typing import Literal

from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.models.loader    import registry
from app.models.dnn_model  import enhance_with_dnn
from app.models.lstm_model import enhance_with_lstm
from app.models.bilstm_v2 import enhance_with_bilstm_v2
from app.utils.audio      import load_audio_bytes, audio_to_b64, SAMPLE_RATE
from app.utils.metrics    import compute_all_metrics
from app.utils.visualize  import spectrogram_to_b64, comparison_plot_to_b64

router = APIRouter()

ModelType = Literal["v2", "dnn", "lstm", "both", "all"]

# Longest clip accepted, in seconds. Keeps memory and response time bounded.
MAX_DURATION_SEC = float(os.getenv("MAX_DURATION_SEC", "120"))


# ── Health check ──────────────────────────────────────────────────────────────
@router.get("/health", tags=["System"])
async def health():
    """Returns model loading status."""
    return {
        "status":      "ok" if registry.ready else "partial",
        "dnn_loaded":  registry.dnn_ready,
        "lstm_loaded": registry.lstm_ready,
        "v2_loaded":   registry.v2_ready,
    }


# ── File upload enhancement ───────────────────────────────────────────────────
@router.post("/enhance", tags=["Enhancement"])
async def enhance_file(
    noisy_file:  UploadFile = File(...,  description="Noisy speech WAV"),
    clean_file:  UploadFile = File(None, description="Clean reference WAV (optional)"),
    model_type:  ModelType  = Query("both", description="v2 | dnn | lstm | both (dnn and lstm) | all"),
    plots:       bool       = Query(True, description="Include spectrogram images"),
):
    """
    Enhance a noisy speech file.

    - **noisy_file**  : required .wav file
    - **clean_file**  : optional — enables PESQ / STOI / SNR metrics
    - **model_type**  : which model(s) to run

    Returns JSON:
    - noisy audio (base64 WAV) + spectrogram (base64 PNG)
    - per-model: enhanced audio, spectrogram, metrics (if clean provided)
    - comparison spectrogram (if clean provided)
    """
    _check_models(model_type)
    try:
        y_noisy = load_audio_bytes(await noisy_file.read())
        y_clean = None
        if clean_file:
            y_clean = load_audio_bytes(await clean_file.read())

        response = _build_response(y_noisy, y_clean, model_type,
                                    filename=noisy_file.filename, plots=plots)
        return _stream_json(response)

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))


# ── Microphone enhancement ────────────────────────────────────────────────────
class MicPayload(BaseModel):
    audio_b64:  str
    model_type: ModelType = "both"
    plots:      bool = True


@router.post("/enhance-mic", tags=["Enhancement"])
async def enhance_mic(payload: MicPayload):
    """
    Enhance audio recorded from browser microphone.
    Accepts base64-encoded audio (webm/wav).
    """
    _check_models(payload.model_type)
    try:
        raw     = base64.b64decode(payload.audio_b64)
        y_noisy = load_audio_bytes(raw)
        response = _build_response(y_noisy, None, payload.model_type,
                                    filename="microphone_recording",
                                    plots=payload.plots)
        return _stream_json(response)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))


# ── Shared response builder ───────────────────────────────────────────────────
def _check_models(model_type: str):
    if model_type in ("v2", "all") and not registry.v2_ready:
        raise HTTPException(503, "BiLSTM v2 model not loaded.")
    if model_type in ("dnn", "both", "all") and not registry.dnn_ready:
        raise HTTPException(503, "DNN model not loaded.")
    if model_type in ("lstm", "both", "all") and not registry.lstm_ready:
        raise HTTPException(503, "LSTM model not loaded.")


def _stream_json(payload: dict, chunk_size: int = 256 * 1024) -> StreamingResponse:
    """Send JSON in chunks: serverless hosts cap the size of buffered bodies."""
    body = json.dumps(payload).encode("utf-8")
    chunks = (body[i:i + chunk_size] for i in range(0, len(body), chunk_size))
    return StreamingResponse(chunks, media_type="application/json")


def _build_response(y_noisy, y_clean, model_type, filename="", plots=True) -> dict:
    duration = len(y_noisy) / SAMPLE_RATE
    if duration > MAX_DURATION_SEC:
        raise HTTPException(
            413, f"Audio is {duration:.0f}s long; the limit is {MAX_DURATION_SEC:.0f}s."
        )

    res = {
        "filename":               filename,
        "duration_sec":           round(len(y_noisy) / SAMPLE_RATE, 2),
        "noisy_audio_b64":        audio_to_b64(y_noisy),
    }
    if plots:
        res["noisy_spectrogram_b64"] = spectrogram_to_b64(y_noisy, "Noisy Input")

    # ── BiLSTM v2 ────────────────────────────────────────────────────────────
    if model_type in ("v2", "all"):
        y_v2  = enhance_with_bilstm_v2(y_noisy, registry.v2_model)
        entry = {
            "audio_b64":       audio_to_b64(y_v2),
        }
        if plots:
            entry["spectrogram_b64"] = spectrogram_to_b64(y_v2, "Enhanced — BiLSTM v2")
        if y_clean is not None:
            entry["metrics"] = compute_all_metrics(y_clean, y_noisy, y_v2)
            if plots:
                entry["comparison_b64"] = comparison_plot_to_b64(
                    y_noisy, y_v2, y_clean, "BiLSTM v2"
                )
        res["v2"] = entry

    # ── DNN ──────────────────────────────────────────────────────────────────
    if model_type in ("dnn", "both", "all"):
        y_dnn = enhance_with_dnn(
            y_noisy, registry.dnn_model,
            registry.mean_vec, registry.std_vec
        )
        entry = {
            "audio_b64":       audio_to_b64(y_dnn),
        }
        if plots:
            entry["spectrogram_b64"] = spectrogram_to_b64(y_dnn, "Enhanced — DNN")
        if y_clean is not None:
            entry["metrics"] = compute_all_metrics(y_clean, y_noisy, y_dnn)
            if plots:
                entry["comparison_b64"] = comparison_plot_to_b64(
                    y_noisy, y_dnn, y_clean, "DNN"
                )
        res["dnn"] = entry

    # ── LSTM ─────────────────────────────────────────────────────────────────
    if model_type in ("lstm", "both", "all"):
        y_lstm = enhance_with_lstm(
            y_noisy, registry.lstm_model,
            registry.lstm_mean, registry.lstm_std
        )
        entry = {
            "audio_b64":       audio_to_b64(y_lstm),
        }
        if plots:
            entry["spectrogram_b64"] = spectrogram_to_b64(y_lstm, "Enhanced — LSTM+Attn")
        if y_clean is not None:
            entry["metrics"] = compute_all_metrics(y_clean, y_noisy, y_lstm)
            if plots:
                entry["comparison_b64"] = comparison_plot_to_b64(
                    y_noisy, y_lstm, y_clean, "LSTM+Attention"
                )
        res["lstm"] = entry

    return res
