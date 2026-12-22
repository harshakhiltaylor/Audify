# =============================================================================
# utils/visualize.py — Spectrogram generation utilities
# =============================================================================

import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import librosa.display

from app.utils.audio import compute_stft, SAMPLE_RATE, HOP_LENGTH


def spectrogram_to_b64(y: np.ndarray, title: str = "") -> str:
    """
    Compute and return a base64-encoded PNG spectrogram image.
    Args:
        y     : waveform (float32)
        title : plot title
    Returns:
        base64 PNG string
    """
    mag, _ = compute_stft(y)
    db     = librosa.amplitude_to_db(mag, ref=np.max)

    fig, ax = plt.subplots(figsize=(9, 3))
    img = librosa.display.specshow(
        db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
        x_axis="time", y_axis="hz", ax=ax, cmap="magma"
    )
    ax.set_title(title, fontsize=11, color="#E8EDF5")
    plt.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.patch.set_facecolor("#161B24")
    ax.set_facecolor("#161B24")
    ax.tick_params(colors="#5A6478")
    ax.xaxis.label.set_color("#5A6478")
    ax.yaxis.label.set_color("#5A6478")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110,
                bbox_inches="tight", facecolor="#161B24")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def comparison_plot_to_b64(y_noisy:    np.ndarray,
                             y_enhanced: np.ndarray,
                             y_clean:    np.ndarray = None,
                             model_label: str = "Enhanced") -> str:
    """
    Side-by-side spectrogram comparison.
    Shows 2 panels (noisy, enhanced) or 3 panels if clean is provided.
    """
    signals = [y_noisy, y_enhanced]
    titles  = ["Noisy Input", f"{model_label}"]
    if y_clean is not None:
        signals.append(y_clean)
        titles.append("Clean Reference")

    n   = len(signals)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 3.5))
    if n == 1:
        axes = [axes]

    for ax, y, title in zip(axes, signals, titles):
        mag, _ = compute_stft(y)
        db     = librosa.amplitude_to_db(mag, ref=np.max)
        img    = librosa.display.specshow(
            db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
            x_axis="time", y_axis="hz", ax=ax, cmap="magma"
        )
        ax.set_title(title, fontsize=11, color="#E8EDF5")
        plt.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set_facecolor("#161B24")
        ax.tick_params(colors="#5A6478")

    fig.patch.set_facecolor("#161B24")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110,
                bbox_inches="tight", facecolor="#161B24")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
