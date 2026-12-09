"""Log-mel CNN for Philharmonia instrument classification.

Usage:
    python cnn.py --tag main                       # full model, grouped split
    python cnn.py --tag no_weights --no-weights    # ablation: unweighted loss
    python cnn.py --tag no_specaug --no-specaug    # ablation: no SpecAugment
    python cnn.py --tag clip1s --clip 1.0          # ablation: first 1 s only
    python cnn.py --tag random --split random      # leaky clip-level split
    python cnn.py --tag noise_aug --noise-aug      # train with additive noise

Uses the same clips and splits as baseline_svm.py (see common.py). Log-mel
spectrograms are computed on the fly from cached waveforms, so augmentation
and noise tests act on the audio itself. The best epoch (by validation
macro-F1) is saved with its validation and test probabilities to
results/cnn_<tag>.npz and results/cnn_<tag>.pt.
"""
import argparse
import json
import time

import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (RESULTS, SR, add_noise, fmt, get_split, load_meta, load_waves,
                    scores)

N_FFT, HOP, N_MELS = 1024, 256, 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ inputs
class LogMel(nn.Module):
    """Waveform (B, T) -> log-mel spectrogram (B, 1, 64, frames)."""

    def __init__(self):
        super().__init__()
        fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=30, fmax=SR / 2)
        self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))
        self.register_buffer("win", torch.hann_window(N_FFT))

    def forward(self, w):
        spec = torch.stft(w, N_FFT, HOP, window=self.win, return_complex=True).abs() ** 2
        return torch.log(self.fb @ spec + 1e-6).unsqueeze(1)


def spec_augment(x, n_freq=2, max_f=8, n_time=2, max_t=16):
    """SpecAugment-style masking (Park et al., 2019): zero random mel bands and time spans.

    x is already standardized, so a zero mask equals the training-set mean."""
    B, _, Fq, T = x.shape
    x = x.clone()
    dev = x.device
    ar_f = torch.arange(Fq, device=dev).view(1, Fq, 1)
    ar_t = torch.arange(T, device=dev).view(1, 1, T)
    mask = torch.zeros(B, Fq, T, dtype=torch.bool, device=dev)
    for _ in range(n_freq):
        w = torch.randint(0, max_f + 1, (B, 1, 1), device=dev)
        s = (torch.rand(B, 1, 1, device=dev) * (Fq - w)).long()
        mask |= (ar_f >= s) & (ar_f < s + w)
    for _ in range(n_time):
        w = torch.randint(0, max_t + 1, (B, 1, 1), device=dev)
        s = (torch.rand(B, 1, 1, device=dev) * (T - w)).long()
        mask |= (ar_t >= s) & (ar_t < s + w)
    x[mask.unsqueeze(1)] = 0.0
    return x


# ------------------------------------------------------------------- model
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class CNN(nn.Module):
    def __init__(self, n_classes=19, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        self.logmel = LogMel()
        self.register_buffer("mu", torch.zeros(1))
        self.register_buffer("sd", torch.ones(1))
        chans = (1,) + tuple(widths)
        self.features = nn.Sequential(*[block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(widths[-1], n_classes))

    def spec(self, w):
        return (self.logmel(w) - self.mu) / self.sd

    def forward_spec(self, x):
        return self.head(self.features(x))

    def forward(self, w):
        return self.forward_spec(self.spec(w))


@torch.no_grad()
def predict_proba(model, W, batch=256):
    """Class probabilities for an array of float waveforms."""
    model.eval()
    dev = next(model.parameters()).device
    out = [F.softmax(model(torch.from_numpy(np.asarray(W[i:i + batch], dtype=np.float32)).to(dev)), 1).cpu()
           for i in range(0, len(W), batch)]
    return torch.cat(out).numpy()


def load_model(tag):
    ck = torch.load(RESULTS / f"cnn_{tag}.pt", weights_only=False, map_location="cpu")
    m = CNN(len(ck["classes"]))
    m.load_state_dict(ck["state"])
    m.to(DEVICE).eval()
    return m, ck


# ---------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--split", default="grouped", choices=["grouped", "random"])
    ap.add_argument("--clip", type=float, default=2.0, help="seconds of audio used")
    ap.add_argument("--no-weights", action="store_true")
    ap.add_argument("--no-specaug", action="store_true")
    ap.add_argument("--noise-aug", action="store_true",
                    help="add white noise at a random SNR in [0, 40] dB to half the batches")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    _, y_str, files = load_meta()
    classes = np.unique(y_str)
    y = np.searchsorted(classes, y_str)
    tr, va, te = get_split(a.split, y_str, files)
    W, L = load_waves()
    n = int(SR * a.clip)
    W = W[:, :n]
    L = np.minimum(L, n)
    print(f"[{a.tag}] train {len(tr)} val {len(va)} test {len(te)}  input {n / SR:.1f}s", flush=True)

    torch.backends.cudnn.benchmark = True
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""),
          flush=True)
    model = CNN(len(classes)).to(DEVICE)
    # Standardize with a single mean/std of the training log-mels
    with torch.no_grad():
        s = torch.cat([model.logmel(torch.from_numpy(W[tr[i:i + 512]].astype(np.float32)).to(DEVICE))
                       for i in range(0, len(tr), 512)])
        model.mu.fill_(s.mean().item())
        model.sd.fill_(s.std().item())
        del s
    print(f"params {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    counts = np.bincount(y[tr], minlength=len(classes))
    w_c = len(tr) / (len(classes) * counts)          # w_c = N_train / (C * N_c)
    weight = None if a.no_weights else torch.tensor(w_c, dtype=torch.float32, device=DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    max_t = 16 if a.clip >= 2 else 8

    Wva = W[va].astype(np.float32)
    best, best_ep, hist, wait = -1.0, -1, [], 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            if len(b) < 2:
                continue
            wb = W[b].astype(np.float32)
            if a.noise_aug and rng.random() < 0.5:
                wb = add_noise(wb, L[b], rng.uniform(0, 40), rng)
            x = model.spec(torch.from_numpy(wb).to(DEVICE))
            if not a.no_specaug:
                x = spec_augment(x, max_t=max_t)
            loss = F.cross_entropy(model.forward_spec(x), torch.from_numpy(y[b]).to(DEVICE),
                                   weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        pv = predict_proba(model, Wva)
        sv = scores(y[va], pv.argmax(1))
        sched.step(sv["macro_f1"])
        hist.append({"epoch": ep, "loss": tot / nb, **{f"val_{k}": v for k, v in sv.items()},
                     "lr": opt.param_groups[0]["lr"], "time": time.time() - t0})
        print(f"ep {ep:2d} loss {tot / nb:.4f}  val {fmt(sv)}  lr {opt.param_groups[0]['lr']:.0e}"
              f"  {time.time() - t0:.0f}s", flush=True)
        if sv["macro_f1"] > best:
            best, best_ep, wait = sv["macro_f1"], ep, 0
            torch.save({"state": model.state_dict(), "classes": classes, "args": vars(a),
                        "epoch": ep}, RESULTS / f"cnn_{a.tag}.pt")
        else:
            wait += 1
            if wait >= a.patience:
                print(f"early stop (best epoch {best_ep}, val macro-F1 {best:.1f})", flush=True)
                break

    model, _ = load_model(a.tag)
    p_va = predict_proba(model, Wva)
    p_te = predict_proba(model, W[te].astype(np.float32))
    s_va, s_te = scores(y[va], p_va.argmax(1)), scores(y[te], p_te.argmax(1))
    print(f"[{a.tag}] best epoch {best_ep}\n  VAL  {fmt(s_va)}\n  TEST {fmt(s_te)}", flush=True)
    np.savez(RESULTS / f"cnn_{a.tag}.npz", p_va=p_va, p_te=p_te, va=va, te=te, tr=tr,
             classes=classes)
    json.dump({"args": vars(a), "best_epoch": best_ep, "val": s_va, "test": s_te,
               "history": hist, "train_time_s": time.time() - t0},
              open(RESULTS / f"cnn_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
