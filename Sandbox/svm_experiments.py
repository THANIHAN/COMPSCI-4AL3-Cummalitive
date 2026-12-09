"""Classical-model experiments for the final report (grouped split throughout).

  1. SVM with 20 MFCCs (progress-report model), re-checked
  2. SVM re-tuned with 10 MFCCs (the ablation winner)
  3. SVM with 10 MFCCs + delta / delta-delta MFCC statistics
  4. Pitch-only baseline: an SVM given only the note's MIDI number
  5. Noise robustness of the selected SVM (white noise at fixed SNRs)
  6. librosa sanity checks on synthetic signals

Writes results/svm.npz (test predictions / probabilities) and results/svm.json.
"""
import json
import time

import numpy as np
import librosa
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (N_MFCC, RESULTS, SR, add_noise, fmt, grouped_split, hand_features,
                    hand_features_batch, load_meta, load_waves, mfcc_cols, parse, scores,
                    to_float)

SNRS = [40, 30, 20, 10, 5, 0]
GRID_C = [0.1, 1, 10, 100]


def tune(Xtr, ytr, Xva, yva, label):
    d = Xtr.shape[1]
    best = (-1, None)
    for C in GRID_C:
        for g in sorted({1e-3, 1e-2, 1e-1, 1 / d}):
            f = f1_score(yva, SVC(kernel="rbf", C=C, gamma=g, class_weight="balanced")
                         .fit(Xtr, ytr).predict(Xva), average="macro")
            if f > best[0]:
                best = (f, (C, g))
    print(f"  {label}: best C={best[1][0]}, gamma={best[1][1]:.4f}, val macro-F1 {100 * best[0]:.1f}")
    return best[1], 100 * best[0]


def delta_features(y):
    """Std over time of delta and delta-delta MFCCs (their means are ~0)."""
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
    return np.concatenate([librosa.feature.delta(m).std(1),
                           librosa.feature.delta(m, order=2).std(1)]).astype(np.float32)


def librosa_checks():
    """Compare librosa features with values known analytically."""
    t = np.arange(SR * 2) / SR
    out = {}
    for f0 in [220.0, 440.0, 1000.0, 3000.0]:
        s = 0.5 * np.sin(2 * np.pi * f0 * t)
        out[f"sine_{int(f0)}"] = {
            "centroid_hz": float(np.median(librosa.feature.spectral_centroid(y=s, sr=SR))),
            "rolloff_hz": float(np.median(librosa.feature.spectral_rolloff(y=s, sr=SR))),
            "zcr_per_sample": float(np.median(librosa.feature.zero_crossing_rate(s))),
            "zcr_expected": 2 * f0 / SR,
            "flatness": float(np.median(librosa.feature.spectral_flatness(y=s))),
        }
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.1, SR * 2).astype(np.float32)
    out["white_noise"] = {
        "flatness_power": float(np.median(librosa.feature.spectral_flatness(y=noise))),
        "flatness_magnitude": float(np.median(librosa.feature.spectral_flatness(y=noise, power=1))),
        "expected_power": float(np.exp(-np.euler_gamma)),   # periodogram bins ~ Exponential
        "centroid_hz": float(np.median(librosa.feature.spectral_centroid(y=noise, sr=SR))),
        "centroid_expected_hz": SR / 4,
        "zcr_per_sample": float(np.median(librosa.feature.zero_crossing_rate(noise))),
        "zcr_expected": 0.5,
    }
    # Attack time on a linear ramp of known rise time, then a sustained tone
    res = {}
    for rise in [0.05, 0.1, 0.3, 0.6]:
        env = np.minimum(t / rise, 1.0) * np.exp(-np.maximum(t - rise, 0) * 1.0)
        s = env * np.sin(2 * np.pi * 440 * t)
        rms = librosa.feature.rms(y=s)[0]
        res[str(rise)] = float(np.argmax(rms) * 512 / SR)
    out["attack_time"] = res
    # MFCC: librosa vs an independent DCT of librosa's own log-mel (checks DCT/scaling)
    s = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.1 * rng.normal(size=t.size)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=s, sr=SR))
    import scipy.fft
    ours = scipy.fft.dct(S, axis=0, type=2, norm="ortho")[:N_MFCC]
    out["mfcc_max_abs_diff_vs_scipy_dct"] = float(np.abs(ours - librosa.feature.mfcc(y=s, sr=SR, n_mfcc=N_MFCC)).max())
    try:
        import torch
        import torchaudio
        tm = torchaudio.transforms.MFCC(sample_rate=SR, n_mfcc=N_MFCC, log_mels=False,
                                        melkwargs=dict(n_fft=2048, hop_length=512, n_mels=128,
                                                       norm="slaney", mel_scale="slaney"))
        ta = tm(torch.tensor(s, dtype=torch.float32)).numpy()
        lb = librosa.feature.mfcc(y=s.astype(np.float32), sr=SR, n_mfcc=N_MFCC)
        out["mfcc_corr_vs_torchaudio"] = float(np.corrcoef(ta.ravel(), lb.ravel())[0, 1])
    except Exception as e:  # torchaudio optional
        out["torchaudio"] = f"unavailable: {e.__class__.__name__}"
    return out


def main():
    t0 = time.time()
    X, y, files = load_meta()
    meta = parse(files)
    tr, va, te = grouped_split(y, files)
    W, L = load_waves()
    res = {}

    def fit_eval(cols_or_X, label, C=None, g=None):
        Xa = cols_or_X
        sc = StandardScaler().fit(Xa[tr])
        Xtr, Xva, Xte = sc.transform(Xa[tr]), sc.transform(Xa[va]), sc.transform(Xa[te])
        if C is None:
            (C, g), vf = tune(Xtr, y[tr], Xva, y[va], label)
        else:
            vf = 100 * f1_score(y[va], SVC(kernel="rbf", C=C, gamma=g, class_weight="balanced")
                                .fit(Xtr, y[tr]).predict(Xva), average="macro")
        m = SVC(kernel="rbf", C=C, gamma=g, class_weight="balanced").fit(Xtr, y[tr])
        s = scores(y[te], m.predict(Xte))
        print(f"  {label:<28} val F1 {vf:5.1f} | TEST {fmt(s)}")
        res[label] = {"C": C, "gamma": g, "val_macro_f1": vf, "test": s}
        return m, sc

    print("== majority ==")
    res["majority"] = {"test": scores(y[te], DummyClassifier(strategy="most_frequent")
                                      .fit(X[tr], y[tr]).predict(X[te]))}
    print("  " + fmt(res["majority"]["test"]))

    print("== SVM variants (grouped split) ==")
    fit_eval(X, "svm_20mfcc", C=10, g=0.01)
    svm10, sc10 = fit_eval(X[:, mfcc_cols(10)], "svm_10mfcc")
    print("  extracting delta-MFCC statistics...")
    D = np.stack(Parallel(n_jobs=8)(delayed(delta_features)(w) for w in to_float(W)))
    Xd = np.hstack([X[:, mfcc_cols(10)], D[:, :10], D[:, N_MFCC:N_MFCC + 10]])
    fit_eval(Xd, "svm_10mfcc_delta")

    print("== pitch-only baseline ==")
    P = meta["midi"].reshape(-1, 1).astype(float)
    pitch_svm, pitch_sc = fit_eval(P, "pitch_only")

    # Selected SVM (10 MFCCs): probabilities for ensembling and error analysis
    C, g = res["svm_10mfcc"]["C"], res["svm_10mfcc"]["gamma"]
    Xs = X[:, mfcc_cols(10)]
    svm_p = SVC(kernel="rbf", C=C, gamma=g, class_weight="balanced", probability=True,
                random_state=0).fit(sc10.transform(Xs[tr]), y[tr])
    p_va = svm_p.predict_proba(sc10.transform(Xs[va]))
    p_te = svm_p.predict_proba(sc10.transform(Xs[te]))
    pred_te = svm10.predict(sc10.transform(Xs[te]))
    pred_va = svm10.predict(sc10.transform(Xs[va]))
    pitch_pred = pitch_svm.predict(pitch_sc.transform(P[te]))

    print("== noise robustness: SVM (10 MFCCs) ==")
    rng = np.random.default_rng(123)
    Wte = to_float(W[te])
    clean_feats = hand_features_batch(Wte)
    noise = {"clean": scores(y[te], svm10.predict(sc10.transform(clean_feats[:, mfcc_cols(10)])))}
    print(f"  clean (recomputed)  {fmt(noise['clean'])}")
    for snr in SNRS:
        Fn = hand_features_batch(add_noise(Wte, L[te], snr, rng))
        noise[str(snr)] = scores(y[te], svm10.predict(sc10.transform(Fn[:, mfcc_cols(10)])))
        print(f"  SNR {snr:>2} dB  {fmt(noise[str(snr)])}")
    res["noise_svm_10mfcc"] = noise

    print("== librosa checks ==")
    res["librosa_checks"] = librosa_checks()
    print(json.dumps(res["librosa_checks"], indent=1))

    np.savez(RESULTS / "svm.npz", pred_te=pred_te, pred_va=pred_va, p_te=p_te, p_va=p_va,
             classes=svm_p.classes_, pitch_pred=pitch_pred, te=te, va=va, tr=tr)
    json.dump(res, open(RESULTS / "svm.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
