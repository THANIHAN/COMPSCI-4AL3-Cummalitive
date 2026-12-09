"""Shared data loading, splits, preprocessing and metrics.

Everything here reproduces the exact clip list and splits used by
baseline_svm.py (via the cached features.npz), so that the SVM, the CNN and
all analyses are evaluated on the same clips.
"""
import re
import sys
from pathlib import Path

import numpy as np
import librosa
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Data"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
FIGS = HERE.parent / "Final Report" / "figures"

SR = 16000
CLIP_SEC = 2.0
N = int(SR * CLIP_SEC)
SEED = 42
N_MFCC = 20

NOTE = {"C": 0, "Cs": 1, "D": 2, "Ds": 3, "E": 4, "F": 5, "Fs": 6,
        "G": 7, "Gs": 8, "A": 9, "As": 10, "B": 11}


# ---------------------------------------------------------------- metadata
def load_meta():
    """Clip names and labels, in the order of features.npz."""
    d = np.load(HERE / "features.npz", allow_pickle=True)
    files = d["files"]
    y = np.array([f.split("_")[0] for f in files])
    return d["X"], y, files


def midi(pitch):
    m = re.fullmatch(r"([A-G]s?)(-?\d)", pitch)
    return 12 * (int(m.group(2)) + 1) + NOTE[m.group(1)] if m else -1


def parse(files):
    """Per-clip metadata from the file name: pitch (MIDI), duration, dynamic, articulation."""
    parts = [f[:-4].split("_") for f in files]
    return {
        "pitch": np.array([p[1] for p in parts]),
        "midi": np.array([midi(p[1]) for p in parts]),
        "duration": np.array([p[2] for p in parts]),
        "dynamic": np.array([p[3] for p in parts]),
        "artic": np.array(["_".join(p[4:]) for p in parts]),
    }


# ------------------------------------------------------------------ splits
def grouped_split(y, files):
    """Identical to baseline_svm.py --group: StratifiedGroupKFold(7), groups = instrument+pitch."""
    idx = np.arange(len(y))
    groups = np.array(["_".join(f.split("_")[:2]) for f in files])
    folds = [f for _, f in StratifiedGroupKFold(n_splits=7, shuffle=True,
                                                 random_state=SEED).split(idx, y, groups)]
    te, va = folds[0], folds[1]
    tr = np.concatenate(folds[2:])
    assert not set(groups[tr]) & set(groups[te])
    assert not set(groups[tr]) & set(groups[va])
    return tr, va, te


def random_split(y):
    """Identical to baseline_svm.py without --group: stratified 70/15/15 by clip."""
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
    return tr, va, te


def get_split(kind, y, files):
    return grouped_split(y, files) if kind == "grouped" else random_split(y)


# ----------------------------------------------------------------- metrics
def scores(y_true, y_pred):
    return {"acc": 100 * accuracy_score(y_true, y_pred),
            "bal_acc": 100 * balanced_accuracy_score(y_true, y_pred),
            "macro_f1": 100 * f1_score(y_true, y_pred, average="macro")}


def fmt(s):
    return f"acc {s['acc']:5.1f}  bal_acc {s['bal_acc']:5.1f}  macro_f1 {s['macro_f1']:5.1f}"


# ---------------------------------------------------------- waveform cache
def _load_wave(path):
    """Same preprocessing as baseline_svm.extract: 16 kHz mono, trim, pad/crop to 2 s."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=40)
    length = min(len(y), N)
    y = np.pad(y, (0, max(0, N - len(y))))[:N]
    return y.astype(np.float16), length


def load_waves():
    """Preprocessed waveforms (float16, n_clips x 32000) and active lengths, cached."""
    cache = HERE / "waves.npz"
    if cache.exists():
        d = np.load(cache)
        return d["W"], d["L"]
    _, _, files = load_meta()
    paths = {p.name: p for p in DATA.rglob("*.mp3")}
    print(f"decoding {len(files)} clips...", file=sys.stderr)
    out = Parallel(n_jobs=-1, verbose=2)(delayed(_load_wave)(str(paths[f])) for f in files)
    W = np.stack([o[0] for o in out])
    L = np.array([o[1] for o in out])
    np.savez(cache, W=W, L=L)
    return W, L


def to_float(w):
    return np.asarray(w, dtype=np.float32)


def add_noise(w, lengths, snr_db, rng):
    """White Gaussian noise at a given SNR, measured over the active (non-padded) part."""
    w = np.asarray(w, dtype=np.float32)
    out = w.copy()
    for i in range(len(w)):
        p = np.mean(w[i, :max(lengths[i], 1)] ** 2) + 1e-12
        out[i] += rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), w.shape[1]).astype(np.float32)
    return out


# ---------------------------------------------------- hand-crafted features
def hand_features(y):
    """The 49 SVM features of baseline_svm.extract, from an already preprocessed clip."""
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
    spec = np.vstack([
        librosa.feature.spectral_centroid(y=y, sr=SR),
        librosa.feature.spectral_rolloff(y=y, sr=SR),
        librosa.feature.spectral_flatness(y=y),
        librosa.feature.zero_crossing_rate(y),
    ])
    rms = librosa.feature.rms(y=y)[0]
    attack = np.argmax(rms) * 512 / SR
    return np.concatenate([mfcc.mean(1), mfcc.std(1),
                           spec.mean(1), spec.std(1), [attack]]).astype(np.float32)


def hand_features_batch(W):
    return np.stack(Parallel(n_jobs=-1)(delayed(hand_features)(w) for w in W))


# Column layout of the 49 features
def mfcc_cols(k):
    """First k MFCC means and stds plus all spectral features and attack time."""
    return list(range(k)) + list(range(N_MFCC, N_MFCC + k)) + list(range(40, 49))
