"""End-to-end API tests that run the real trained models."""

import base64
import io
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import app
from app.utils.audio import SAMPLE_RATE, load_audio_bytes


DATA = Path(__file__).parent / "data"


def tone(seconds=1.5):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2).astype(np.float32)


def wav(y):
    buf = io.BytesIO()
    sf.write(buf, y, SAMPLE_RATE, format="WAV")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def noisy():
    return tone() + np.random.default_rng(0).normal(0, 0.05, len(tone())).astype(np.float32)


def test_health_reports_all_models(client):
    assert client.get("/api/v1/health").json() == {
        "status": "ok", "dnn_loaded": True, "lstm_loaded": True, "v2_loaded": True,
    }


@pytest.mark.parametrize("model", ["v2", "dnn", "lstm"])
def test_enhance_returns_audio_of_same_length(client, noisy, model):
    r = client.post(f"/api/v1/enhance?model_type={model}",
                    files={"noisy_file": ("n.wav", wav(noisy))})
    assert r.status_code == 200
    out = load_audio_bytes(base64.b64decode(r.json()[model]["audio_b64"]))
    assert len(out) == len(noisy)


def test_all_models_improve_real_speech(client):
    """Guards against feature scaling that does not match the trained weights."""
    r = client.post("/api/v1/enhance?model_type=all",
                    files={"noisy_file": ("n.wav", (DATA / "noisy.wav").read_bytes()),
                           "clean_file": ("c.wav", (DATA / "clean.wav").read_bytes())})
    assert r.status_code == 200
    for model in ("v2", "dnn", "lstm"):
        m = r.json()[model]["metrics"]
        assert m["segsnr_enhanced"] > m["segsnr_noisy"], model
        assert m["stoi_enhanced"] > m["stoi_noisy"] - 0.05, model


def test_quiet_recordings_are_enhanced_equally_well(client):
    """Microphone recordings are often much quieter than the training audio."""
    def stoi(gain):
        files = {f"{k}_file": (f"{k}.wav", wav(load_audio_bytes((DATA / f"{k}.wav").read_bytes()) * gain))
                 for k in ("noisy", "clean")}
        r = client.post("/api/v1/enhance?model_type=all&plots=false", files=files).json()
        return [r[m]["metrics"]["stoi_enhanced"] for m in ("v2", "dnn", "lstm")]

    assert stoi(0.15) == pytest.approx(stoi(1.0), abs=0.03)


def test_v2_never_erases_the_input_completely(client):
    """A voice the model takes for noise must stay audible."""
    noise = np.random.default_rng(0).normal(0, 0.05, SAMPLE_RATE * 2).astype(np.float32)
    r = client.post("/api/v1/enhance?model_type=v2&plots=false", files={"noisy_file": ("n.wav", wav(noise))}).json()
    out = load_audio_bytes(base64.b64decode(r["v2"]["audio_b64"]))
    assert -23 < 20 * np.log10(out.std() / noise.std()) < -6


def test_silence_stays_silent(client):
    files = {"noisy_file": ("n.wav", wav(np.zeros(SAMPLE_RATE, dtype=np.float32)))}
    r = client.post("/api/v1/enhance?model_type=all&plots=false", files=files).json()
    for model in ("v2", "dnn", "lstm"):
        assert np.abs(load_audio_bytes(base64.b64decode(r[model]["audio_b64"]))).max() < 1e-3


def test_audio_recorded_at_16khz_is_enhanced(client):
    """Noise next to 8 kHz is absent from the training data and must not break the models."""
    clean = load_audio_bytes((DATA / "clean.wav").read_bytes())
    noise = np.random.default_rng(0).normal(0, 0.01, len(clean)).astype(np.float32)
    r = client.post("/api/v1/enhance?model_type=all",
                    files={"noisy_file": ("n.wav", wav(clean + noise)),
                           "clean_file": ("c.wav", wav(clean))})
    for model in ("v2", "dnn", "lstm"):
        m = r.json()[model]["metrics"]
        assert m["segsnr_enhanced"] > m["segsnr_noisy"], model


@pytest.mark.parametrize("fmt,codec", [("webm", "libopus"), ("mp4", "aac")])
def test_browser_recordings_are_accepted(client, noisy, tmp_path, fmt, codec):
    path = tmp_path / f"rec.{fmt}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "wav", "-i", "-", "-c:a", codec, str(path)],
                   input=wav(noisy), check=True)
    r = client.post("/api/v1/enhance-mic", json={
        "audio_b64": base64.b64encode(path.read_bytes()).decode(), "model_type": "dnn"})
    assert r.status_code == 200


def test_plots_can_be_left_out(client, noisy):
    files = {"noisy_file": ("n.wav", wav(noisy))}
    full = client.post("/api/v1/enhance?model_type=dnn", files=files).json()
    lean = client.post("/api/v1/enhance?model_type=dnn&plots=false", files=files).json()
    assert "spectrogram_b64" in full["dnn"] and "noisy_spectrogram_b64" in full
    assert "spectrogram_b64" not in lean["dnn"] and "noisy_spectrogram_b64" not in lean


def test_bad_input_is_rejected(client):
    files = {"noisy_file": ("n.wav", b"not audio")}
    assert client.post("/api/v1/enhance", files=files).status_code == 400
    assert client.post("/api/v1/enhance?model_type=nope", files=files).status_code == 422


def test_long_recordings_are_scored(client):
    """The pesq library crashes the process when it gets too many phrases at once."""
    t = np.arange(SAMPLE_RATE * 100) / SAMPLE_RATE
    phrases = np.resize(tone(), len(t)) * (t % 1.2 < 0.6)
    r = client.post("/api/v1/enhance?model_type=dnn&plots=false",
                    files={"noisy_file": ("n.wav", wav(phrases)), "clean_file": ("c.wav", wav(phrases))})
    assert r.status_code == 200
    assert r.json()["dnn"]["metrics"]["pesq_noisy"] > 4


def test_overlong_audio_is_rejected(client):
    files = {"noisy_file": ("n.wav", wav(np.zeros(SAMPLE_RATE * 121, dtype=np.float32)))}
    assert client.post("/api/v1/enhance", files=files).status_code == 413
