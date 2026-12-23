"""Builds realistic noisy speech from VoiceBank-DEMAND, MS-SNSD and simulated sounds."""

import io
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy import ndimage, signal

SR = 16000
DATASET = Path(__file__).resolve().parents[2] / "dataset"
CACHE = DATASET / "cache"
VALIDATION_SPEAKERS = ("p226", "p287")
# These DEMAND scenes also occur in the VoiceBank test set.
TEST_SCENES = re.compile(r"^(Bus|Cafe|CafeTeria|LivingRoom|Office|Square)_", re.I)
# Files that a speech detector finds voices in. A distant voice sounds like a quiet
# user, so training on these as noise teaches the model to delete the user.
VOICES = re.compile(r"^(NeighborSpeaking|AirportAnnouncement|Babble|Restaurant|Munching_2\.)", re.I)


def _read(raw):
    y, sr = sf.read(io.BytesIO(raw), dtype="float32")
    assert sr == SR and y.ndim == 1
    return y


def to16(y):
    return (np.clip(y, -1, 1) * 32767).astype(np.int16)


def build_speech():
    """Decode everything once into flat int16 files that can be memory-mapped."""
    for split in ("train", "test"):
        ids, ends, total = [], [], 0
        with open(CACHE / f"{split}_clean.i16", "wb") as fc, open(CACHE / f"{split}_noisy.i16", "wb") as fn:
            for path in sorted((DATASET / "vb").glob(f"{split}-*.parquet")):
                for batch in pq.ParquetFile(path).iter_batches(256):
                    for row in batch.to_pylist():
                        c, n = _read(row["clean"]["bytes"]), _read(row["noisy"]["bytes"])
                        m = min(len(c), len(n))
                        fc.write(to16(c[:m]).tobytes())
                        fn.write(to16(n[:m]).tobytes())
                        total += m
                        ids.append(row["id"])
                        ends.append(total)
        np.savez(CACHE / f"{split}.npz", ids=np.array(ids), ends=np.array(ends))
        print(split, len(ids), "clips", round(total / SR / 3600, 2), "hours")


def build_noise():
    clips = []
    for path in sorted((DATASET / "snsd" / "noise_train").glob("*.wav")):
        if not TEST_SCENES.match(path.name) and not VOICES.match(path.name):
            y, sr = sf.read(path, dtype="float32", always_2d=True)
            assert sr == SR
            clips.append(to16(y.mean(1)))
    np.savez(CACHE / "noise.npz", audio=np.concatenate(clips), ends=np.cumsum([len(c) for c in clips]))
    print("noise", len(clips), "clips", round(sum(map(len, clips)) / SR / 60), "minutes")


def build_rooms():
    import pyroomacoustics as pra
    rng = np.random.default_rng(0)
    full, early = [], []
    while len(full) < 3000:
        room = rng.uniform([2.5, 2.5, 2.3], [9, 7, 3.5])
        shoebox = pra.ShoeBox(room, fs=SR, materials=pra.Material(rng.uniform(0.12, 0.6)), max_order=17)
        mic = rng.uniform(0.4, room - 0.4)
        direction = rng.normal(size=3)
        source = mic + direction / np.linalg.norm(direction) * rng.uniform(0.1, 1.5)
        if (source < 0.2).any() or (source > room - 0.2).any():
            continue
        shoebox.add_source(source)
        shoebox.add_microphone(mic)
        shoebox.compute_rir()
        h = shoebox.rir[0][0]
        start = int(np.argmax(np.abs(h)))
        h = h[max(0, start - 8):][:SR // 2].astype(np.float32) / np.abs(h).max()
        h = np.pad(h, (0, SR // 2 - len(h)))
        e = h.copy()
        e[int(0.03 * SR):] = 0   # keep only what still sounds dry
        full.append(h)
        early.append(e)
    np.savez(CACHE / "rooms.npz", full=np.stack(full).astype(np.float32), early=np.stack(early).astype(np.float32))
    print("rooms", len(full))


class Mixer:
    """Draws training batches. Heavy filtering runs on the training device."""

    def __init__(self, device, seconds=4.0, seed=0):
        meta = np.load(CACHE / "train.npz")
        ends = meta["ends"]
        starts = np.concatenate([[0], ends[:-1]])
        val = np.array([str(i).startswith(VALIDATION_SPEAKERS) for i in meta["ids"]])
        self.clips = list(zip(starts[~val], ends[~val]))
        self.val_clips = list(zip(starts[val], ends[val]))
        self.clean = np.memmap(CACHE / "train_clean.i16", np.int16, "r")
        self.noisy = np.memmap(CACHE / "train_noisy.i16", np.int16, "r")
        noise = np.load(CACHE / "noise.npz")
        self.noise = noise["audio"]
        self.noise_clips = list(zip(np.concatenate([[0], noise["ends"][:-1]]), noise["ends"]))
        rooms = np.load(CACHE / "rooms.npz")
        n = int(seconds * SR)
        self.n, self.n_fft = n, 2 * 2 ** int(np.ceil(np.log2(n)))
        self.rooms = torch.from_numpy(rooms["full"]).to(device)
        self.early = torch.from_numpy(rooms["early"]).to(device)
        self.freqs = torch.fft.rfftfreq(self.n_fft, 1 / SR).to(device)
        self.device = device
        self.rng = np.random.default_rng(seed)

    def _crop(self, audio, clip):
        start, end = clip
        room = end - start - self.n
        at = start + (self.rng.integers(room) if room > 0 else 0)
        y = np.asarray(audio[at:min(at + self.n, end)], np.float32) / 32768
        if len(y) < self.n:
            y = np.roll(np.pad(y, (0, self.n - len(y))), self.rng.integers(self.n - len(y) + 1))
        return y, at

    def _pick(self, clips):
        return clips[self.rng.integers(len(clips))]

    def _noise(self):
        """Returns noise and the lowest speech-to-noise ratio it may be used at, in dB."""
        lowest = -5
        if self.rng.random() < 0.45:   # what is left after removing the speech
            lowest = 3   # can be a crowd talking: the user must stay the loudest
            clip = self._pick(self.clips)
            _, at = self._crop(self.clean, clip)
            y = np.asarray(self.noisy[at:min(at + self.n, clip[1])], np.float32) / 32768
            y = y - np.asarray(self.clean[at:min(at + self.n, clip[1])], np.float32) / 32768
        else:
            clip = self._pick(self.noise_clips)
            y, _ = self._crop(self.noise, clip)
        y = np.resize(y, self.n)
        return y / (np.sqrt((y ** 2).mean()) + 1e-5), lowest

    def _taps(self):
        """Clicks, knocks and handling sounds: short decaying resonances."""
        y = np.zeros(self.n, np.float32)
        for _ in range(self.rng.integers(1, 13)):
            length = int(SR * self.rng.uniform(0.004, 0.08))
            t = np.arange(length) / SR
            burst = self.rng.normal(size=length) * self.rng.uniform(0.1, 1)
            for _ in range(self.rng.integers(0, 4)):
                burst += np.sin(2 * np.pi * self.rng.uniform(60, 5000) * t + self.rng.uniform(0, 6)) * self.rng.uniform(0, 1)
            burst *= np.exp(-t * self.rng.uniform(3, 9) / t[-1])
            at = self.rng.integers(self.n - length)
            y[at:at + length] += burst * self.rng.uniform(0.2, 1)
        return y / (np.abs(y).max() + 1e-6)

    def _rumble(self):
        """Wind and breath: very low noise that swells and fades."""
        spec = np.fft.rfft(self.rng.normal(size=self.n))
        f = np.fft.rfftfreq(self.n, 1 / SR)
        corner = self.rng.uniform(40, 250)
        y = np.fft.irfft(spec / (1 + (f / corner) ** self.rng.uniform(2, 4)), self.n)
        points = self.rng.uniform(0, 1, self.rng.integers(3, 14)) ** 2
        y *= np.interp(np.linspace(0, 1, self.n), np.linspace(0, 1, len(points)), points)
        return (y / (y.std() + 1e-6)).astype(np.float32)

    def _hiss(self):
        """Steady microphone and room noise, mostly low frequencies."""
        spec = np.fft.rfft(self.rng.normal(size=self.n))
        f = np.fft.rfftfreq(self.n, 1 / SR)
        y = np.fft.irfft(spec / np.maximum(f, 60) ** self.rng.uniform(0.3, 1.6), self.n)
        return (y / y.std()).astype(np.float32)

    def _whisper(self, y):
        """Replace the vocal cords with breath: noise with the same formants."""
        _, _, spec = signal.stft(y, SR, nperseg=512, noverlap=384)
        envelope = ndimage.uniform_filter1d(np.abs(spec), 9, axis=0)
        noise = self.rng.normal(size=spec.shape) + 1j * self.rng.normal(size=spec.shape)
        f = np.linspace(0, SR / 2, spec.shape[0])[:, None]
        w = signal.istft(envelope * noise / (1 + (500 / np.maximum(f, 1)) ** 2), SR, nperseg=512, noverlap=384)[1]
        w = np.resize(w, len(y)).astype(np.float32)
        return w * np.sqrt((y ** 2).mean() / ((w ** 2).mean() + 1e-9))

    def batch(self, size):
        rng, n = self.rng, self.n
        clean, added = np.zeros((size, n), np.float32), np.zeros((size, n), np.float32)
        reverb = np.zeros(size, bool)
        cutoff = np.full(size, 1e5, np.float32)
        muffle = np.zeros((size, 1), np.float32)   # dB per octave above 400 Hz
        for i in range(size):
            clip = self._pick(self.clips)
            c, at = self._crop(self.clean, clip)
            if rng.random() < 0.25 and clip[1] - clip[0] >= n:   # the original pair
                clean[i] = c
                added[i] = np.asarray(self.noisy[at:at + n], np.float32) / 32768 - c
                continue
            level = np.sqrt((c ** 2).mean()) + 1e-4
            if rng.random() < 0.03:
                c = np.zeros_like(c)
            elif rng.random() < 0.08:
                c = self._whisper(c)
            if rng.random() < 0.6:
                muffle[i] = rng.uniform(-8, 2)
            clean[i] = c
            if rng.random() < 0.95:
                for _ in range(1 + (rng.random() < 0.3)):
                    noise, lowest = self._noise()
                    added[i] += noise * level * 10 ** (-rng.uniform(lowest, 22) / 20)
            if rng.random() < 0.4:
                added[i] += self._hiss() * level * 10 ** (-rng.uniform(0, 30) / 20)
            if rng.random() < 0.35:
                added[i] += self._taps() * level * 10 ** (rng.uniform(-5, 32) / 20)
            if rng.random() < 0.3:
                added[i] += self._rumble() * level * 10 ** (rng.uniform(-10, 14) / 20)
            reverb[i] = rng.random() < 0.5
            if rng.random() < 0.15:
                cutoff[i] = rng.uniform(3000, 7500)

        clean, added = (torch.from_numpy(a).to(self.device) for a in (clean, added))
        rooms = torch.from_numpy(rng.integers(len(self.rooms), size=size)).to(self.device)
        reverb = torch.from_numpy(reverb).to(self.device)[:, None]
        spec = torch.fft.rfft(clean, self.n_fft)
        octaves = torch.log2(self.freqs.clamp(min=400) / 400)[None]
        spec = spec * 10 ** (torch.from_numpy(muffle).to(self.device) * octaves / 20)

        # Same microphone for voice and noise: high-pass, optional low-pass, tilt.
        f = self.freqs[None]
        mic = highpass_gain(f) / (1 + (f / torch.from_numpy(cutoff).to(self.device)[:, None]) ** 16).sqrt()
        tilt = torch.from_numpy(rng.uniform(-3, 3, (size, 1)).astype(np.float32)).to(self.device)
        mic = mic * 10 ** (tilt * torch.log2(f.clamp(min=100) / 1000) / 20)

        def convolve(h):
            wet = spec * torch.fft.rfft(h[rooms], self.n_fft)
            return torch.fft.irfft(torch.where(reverb, wet, spec) * mic, self.n_fft)[:, :n]

        target = convolve(self.early)
        noisy = convolve(self.rooms) + torch.fft.irfft(torch.fft.rfft(added, self.n_fft) * mic, self.n_fft)[:, :n]
        gain = 10 ** (torch.from_numpy(rng.uniform(-12, 6, (size, 1)).astype(np.float32)).to(self.device) / 20)
        gain = gain * level_gain(noisy)
        return noisy * gain, target * gain


def highpass_gain(f):
    """Magnitude of a 4th-order 80 Hz high-pass, applied without phase shift."""
    r = (f / 80) ** 4
    return r / (1 + r ** 2).sqrt()


def level_gain(y, target=0.08):
    """Bring the average level to a fixed value."""
    return target / (y.square().mean(-1, keepdim=True).sqrt() + 1e-5)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    build_speech()
    build_noise()
    build_rooms()
