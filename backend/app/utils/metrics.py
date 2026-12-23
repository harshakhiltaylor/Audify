# =============================================================================
# utils/metrics.py — Objective speech quality metrics
# =============================================================================

import numpy as np
from pesq import pesq
from pystoi import stoi


def segmental_snr(clean: np.ndarray, enhanced: np.ndarray,
                  frame_len: int = 256, hop: int = 128) -> float:
    """
    Compute Segmental SNR (dB), clipped to [-10, 35] dB.
    Skips frames with very low clean energy.
    """
    n        = min(len(clean), len(enhanced))
    clean    = clean[:n]
    enhanced = enhanced[:n]
    vals     = []
    for s in range(0, n - frame_len, hop):
        c  = clean[s : s + frame_len]
        e  = enhanced[s : s + frame_len]
        sp = np.dot(c, c)
        np_= np.dot(c - e, c - e)
        if sp > 1e-8 and np_ > 1e-10:
            vals.append(10 * np.log10(sp / np_))
    vals = np.clip(vals, -10, 35)
    return float(np.mean(vals)) if len(vals) > 0 else 0.0


def mean_pesq(clean: np.ndarray, others: list, sr: int, max_sec: int = 30) -> list:
    """
    Wideband PESQ of each signal against the clean one, averaged over parts.

    The pesq library has fixed-size buffers for about 50 phrases and crashes the
    whole process when a long recording holds more.
    """
    parts  = np.array_split(np.arange(len(clean)), int(np.ceil(len(clean) / (max_sec * sr))))
    scores = []
    for part in parts:
        try:
            scores.append([float(pesq(sr, clean[part], y[part], "wb")) for y in others])
        except Exception:
            continue   # nothing is said in this part
    return list(np.mean(scores, axis=0)) if scores else [0.0] * len(others)


def compute_all_metrics(y_clean:    np.ndarray,
                         y_noisy:    np.ndarray,
                         y_enhanced: np.ndarray,
                         sr:         int = 16000) -> dict:
    """
    Compute PESQ (WB), STOI, and Segmental SNR for both noisy and enhanced.
    Returns a dict with keys: pesq_noisy, pesq_enhanced, stoi_noisy,
                               stoi_enhanced, segsnr_noisy, segsnr_enhanced.
    """
    n          = min(len(y_clean), len(y_noisy), len(y_enhanced))
    y_clean    = y_clean[:n]
    y_noisy    = y_noisy[:n]
    y_enhanced = y_enhanced[:n]

    # PESQ
    pn, pe = map(float, mean_pesq(y_clean, [y_noisy, y_enhanced], sr))

    # STOI
    try:
        sn = float(stoi(y_clean, y_noisy,    sr, extended=False))
        se = float(stoi(y_clean, y_enhanced, sr, extended=False))
    except Exception:
        sn = se = 0.0

    return {
        "pesq_noisy":      round(pn, 3),
        "pesq_enhanced":   round(pe, 3),
        "stoi_noisy":      round(sn, 3),
        "stoi_enhanced":   round(se, 3),
        "segsnr_noisy":    round(segmental_snr(y_clean, y_noisy),    3),
        "segsnr_enhanced": round(segmental_snr(y_clean, y_enhanced), 3),
    }
