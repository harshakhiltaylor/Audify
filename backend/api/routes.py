# =============================================================================
# api/routes.py — All FastAPI endpoint definitions
# =============================================================================

import base64
import traceback

from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from models.loader    import registry
from models.dnn_model  import enhance_with_dnn
from models.lstm_model import enhance_with_lstm
from utils.audio      import load_audio_bytes, audio_to_b64
from utils.metrics    import compute_all_metrics
from utils.visualize  import spectrogram_to_b64, comparison_plot_to_b64

router = APIRouter()


# ── Health check ──────────────────────────────────────────────────────────────
@router.get("/health", tags=["System"])
async def health():
    """Returns model loading status."""
    return {
        "status":      "ok" if registry.ready else "partial",
        "dnn_loaded":  registry.dnn_ready,
        "lstm_loaded": registry.lstm_ready,
    }


# ── File upload enhancement ───────────────────────────────────────────────────
@router.post("/enhance", tags=["Enhancement"])
async def enhance_file(
    noisy_file:  UploadFile = File(...,  description="Noisy speech WAV"),
    clean_file:  UploadFile = File(None, description="Clean reference WAV (optional)"),
    model_type:  str        = Query("both", description="dnn | lstm | both"),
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
                                    filename=noisy_file.filename)
        return JSONResponse(content=response)

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))


# ── Microphone enhancement ────────────────────────────────────────────────────
class MicPayload(BaseModel):
    audio_b64:  str
    model_type: str = "both"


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
                                    filename="microphone_recording")
        return JSONResponse(content=response)
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))


# ── Shared response builder ───────────────────────────────────────────────────
def _check_models(model_type: str):
    if model_type in ("dnn", "both") and not registry.dnn_ready:
        raise HTTPException(503, "DNN model not loaded.")
    if model_type in ("lstm", "both") and not registry.lstm_ready:
        raise HTTPException(503, "LSTM model not loaded.")


def _build_response(y_noisy, y_clean, model_type, filename="") -> dict:
    from utils.audio import SAMPLE_RATE

    res = {
        "filename":               filename,
        "duration_sec":           round(len(y_noisy) / SAMPLE_RATE, 2),
        "noisy_audio_b64":        audio_to_b64(y_noisy),
        "noisy_spectrogram_b64":  spectrogram_to_b64(y_noisy, "Noisy Input"),
    }

    # ── DNN ──────────────────────────────────────────────────────────────────
    if model_type in ("dnn", "both"):
        y_dnn = enhance_with_dnn(
            y_noisy, registry.dnn_model,
            registry.mean_vec, registry.std_vec
        )
        entry = {
            "audio_b64":       audio_to_b64(y_dnn),
            "spectrogram_b64": spectrogram_to_b64(y_dnn, "Enhanced — DNN"),
        }
        if y_clean is not None:
            entry["metrics"] = compute_all_metrics(y_clean, y_noisy, y_dnn)
            entry["comparison_b64"] = comparison_plot_to_b64(
                y_noisy, y_dnn, y_clean, "DNN"
            )
        res["dnn"] = entry

    # ── LSTM ─────────────────────────────────────────────────────────────────
    if model_type in ("lstm", "both"):
        y_lstm = enhance_with_lstm(
            y_noisy, registry.lstm_model,
            registry.lstm_mean, registry.lstm_std
        )
        entry = {
            "audio_b64":       audio_to_b64(y_lstm),
            "spectrogram_b64": spectrogram_to_b64(y_lstm,
                                                   "Enhanced — LSTM+Attn"),
        }
        if y_clean is not None:
            entry["metrics"] = compute_all_metrics(y_clean, y_noisy, y_lstm)
            entry["comparison_b64"] = comparison_plot_to_b64(
                y_noisy, y_lstm, y_clean, "LSTM+Attention"
            )
        res["lstm"] = entry

    return res
