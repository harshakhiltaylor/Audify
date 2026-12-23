"""
Train BiLSTM v2. Run data.py once first.

    python training/v2/train.py --steps 15000
    python training/v2/train.py --name bilstm-v2.1 --init bilstm-v2 --steps 7000 --lr 5e-4

Stops and resumes safely: state is saved to dataset/runs/<name>/last.pt.
"""

import argparse
import math
import time

import numpy as np
import torch

from data import DATASET, SR, Mixer, highpass_gain, level_gain
from model import Enhancer, enhance, stft

BATCH = 16


def compress(spec):
    mag = (spec.real.square() + spec.imag.square() + 1e-8).sqrt()
    return mag ** 0.3, spec * mag ** -0.7


def loss_fn(estimate, target):
    """Compressed spectral loss, plus a waveform term that keeps the phase honest."""
    em, ec = compress(stft(estimate))
    tm, tc = compress(stft(target))
    diff = ec - tc
    spectral = 0.7 * (em - tm).square().mean() + 0.3 * (diff.real.square() + diff.imag.square()).mean()
    # Erasing speech is worse than leaving some noise behind.
    lost = (tm - em).clamp(min=0).square().mean()
    return 10 * spectral + 10 * lost + 2 * (estimate - target).abs().mean()


def validation_batches(mixer, count):
    """Held-out speakers with their original recordings, always the same crops."""
    rng = np.random.default_rng(1)
    clips = [c for c in mixer.val_clips if c[1] - c[0] >= 2 * SR]
    batches = []
    for _ in range(count):
        pairs = []
        for i in rng.choice(len(clips), BATCH, replace=False):
            at = clips[i][0]
            pairs.append([np.asarray(a[at:at + 2 * SR], np.float32) / 32768 for a in (mixer.noisy, mixer.clean)])
        noisy, clean = torch.tensor(np.array(pairs)).to(mixer.device).unbind(1)
        f = torch.fft.rfftfreq(2 * SR, 1 / SR).to(mixer.device)
        noisy, clean = (torch.fft.irfft(torch.fft.rfft(y) * highpass_gain(f), 2 * SR) for y in (noisy, clean))
        gain = level_gain(noisy)
        batches.append((noisy * gain, clean * gain))
    return batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="bilstm-v2")
    parser.add_argument("--init", help="start from the best weights of this run")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=500)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    run = DATASET / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)

    model, average = Enhancer().to(device), Enhancer().to(device)
    if args.init:
        model.load_state_dict(torch.load(DATASET / "runs" / args.init / "best.pt", map_location=device, weights_only=True))
    average.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    step, best = 0, math.inf
    if (run / "last.pt").exists():
        state = torch.load(run / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimizer.load_state_dict(state["optimizer"])
        step, best = state["step"], state["best"]
        print("resumed at step", step, flush=True)

    mixer = Mixer(device, seed=step)
    original = validation_batches(mixer, 8)
    mixed = [Mixer(device, seed=12345).batch(BATCH) for _ in range(1)]
    extra = Mixer(device, seed=54321)
    mixed += [extra.batch(BATCH) for _ in range(7)]
    untouched = [torch.stack([loss_fn(n, c) for n, c in b]).mean().item() for b in (original, mixed)]
    print("loss without a model: original %.4f, mixed %.4f" % tuple(untouched), flush=True)

    started, total, seen, skipped = time.time(), 0.0, 0, 0
    first = step
    while step < args.steps:
        warm = min(1, (step + 1) / 500)
        rate = args.lr * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = rate
        model.train()
        noisy, clean = mixer.batch(BATCH)
        loss = loss_fn(enhance(model, noisy), clean)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step += 1
        if torch.isfinite(norm):
            optimizer.step()
            total, seen = total + loss.item(), seen + 1
        else:
            skipped += 1
        decay = min(0.999, step / (step + 10))
        with torch.no_grad():
            for a, b in zip(average.state_dict().values(), model.state_dict().values()):
                a.lerp_(b, 1 - decay) if a.is_floating_point() else a.copy_(b)

        if step % 100 == 0:
            pace = (time.time() - started) / (step - first)
            print(f"step {step} loss {total / max(seen, 1):.4f} skipped {skipped} "
                  f"{pace:.2f}s/step {(args.steps - step) * pace / 60:.0f} min left", flush=True)
            total, seen = 0.0, 0
        if step % args.eval_every == 0 or step == args.steps:
            average.eval()
            with torch.no_grad():
                scores = [torch.stack([loss_fn(enhance(average, n), c) for n, c in b]).mean().item()
                          for b in (original, mixed)]
            score = sum(scores)
            print(f"validation step {step} original {scores[0]:.4f} mixed {scores[1]:.4f}"
                  f"{' best' if score < best else ''}", flush=True)
            if score < best:
                best = score
                torch.save(average.state_dict(), run / "best.pt")
            state = {"model": model.state_dict(), "average": average.state_dict(),
                     "optimizer": optimizer.state_dict(), "step": step, "best": best}
            torch.save(state, run / "tmp.pt")
            (run / "tmp.pt").replace(run / "last.pt")


if __name__ == "__main__":
    main()
