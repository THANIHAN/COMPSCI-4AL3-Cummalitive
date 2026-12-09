"""Final-report analysis: comparisons, ensemble, pitch shortcut, noise, error analysis.

Run after cnn.py (all tags) and svm_experiments.py. Prints a summary, writes
results/analysis.json, and saves figures to ../Final Report/figures/.
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import confusion_matrix, f1_score

from cnn import HOP, load_model, predict_proba
from common import (FIGS, RESULTS, add_noise, fmt, grouped_split, load_meta, load_waves,
                    parse, scores, to_float)

FIGS.mkdir(parents=True, exist_ok=True)
SNRS = [40, 30, 20, 10, 5, 0]

# Reference palette (validated categorical slots 1-3) and text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

FAMILY = {"french-horn": "brass", "trombone": "brass", "trumpet": "brass", "tuba": "brass",
          "bass-clarinet": "woodwind", "bassoon": "woodwind", "clarinet": "woodwind",
          "contrabassoon": "woodwind", "cor-anglais": "woodwind", "flute": "woodwind",
          "oboe": "woodwind", "saxophone": "woodwind",
          "banjo": "strings", "cello": "strings", "double-bass": "strings", "guitar": "strings",
          "mandolin": "strings", "viola": "strings", "violin": "strings"}
ORDER = [c for fam in ("brass", "woodwind", "strings") for c in sorted(FAMILY) if FAMILY[c] == fam]
PRETTY = {c: c.replace("-", " ").capitalize() for c in FAMILY}
PRETTY["french-horn"] = "French horn"


def load_cnn(tag):
    p = RESULTS / f"cnn_{tag}.json"
    return json.load(open(p)) if p.exists() else None


@torch.no_grad()
def class_profiles(classes, y, tr, W, L):
    """Average log-mel spectrum (over active frames, then clips) of each class's training clips."""
    model, _ = load_model("main")
    dev = next(model.parameters()).device
    prof = np.zeros((len(classes), 64))
    for i, c in enumerate(classes):
        idx = tr[y[tr] == c]
        S = torch.cat([model.logmel(torch.from_numpy(to_float(W[idx[k:k + 256]])).to(dev)).cpu()
                       for k in range(0, len(idx), 256)]).squeeze(1).numpy()  # (n, 64, T)
        for s, l in zip(S, L[idx]):
            prof[i] += s[:, :max(1, l // HOP)].mean(1)
        prof[i] /= len(idx)
    return prof


def main():
    import sys
    figures_only = "--figures-only" in sys.argv   # reuse saved noise results and spectra
    X, y, files = load_meta()
    meta = parse(files)
    tr, va, te = grouped_split(y, files)
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    out = {}

    svm = np.load(RESULTS / "svm.npz", allow_pickle=True)
    svm_json = json.load(open(RESULTS / "svm.json"))
    cnn = np.load(RESULTS / "cnn_main.npz", allow_pickle=True)
    assert (cnn["te"] == te).all() and (svm["te"] == te).all()
    assert list(svm["classes"]) == list(classes) == list(cnn["classes"])

    yt = yi[te]
    p_cnn, p_svm = cnn["p_te"], svm["p_te"]
    pred_cnn = p_cnn.argmax(1)
    pred_svm = np.searchsorted(classes, svm["pred_te"])
    pred_pitch = np.searchsorted(classes, svm["pitch_pred"])

    # ---------------------------------------------------------- run summary
    print("== CNN runs (test) ==")
    runs = {}
    for tag in ["main", "main_s1", "main_s2", "no_weights", "no_specaug", "clip1s",
                "noise_aug", "random"]:
        r = load_cnn(tag)
        if r:
            runs[tag] = {"val": r["val"], "test": r["test"], "best_epoch": r["best_epoch"],
                         "epochs_run": len(r["history"]), "minutes": r["train_time_s"] / 60}
            print(f"  {tag:<11} ep {r['best_epoch']:>2}/{len(r['history']):>2}  "
                  f"val F1 {r['val']['macro_f1']:5.1f} | TEST {fmt(r['test'])}")
    seeds = [runs[t]["test"] for t in ["main", "main_s1", "main_s2"] if t in runs]
    out["seeds"] = {k: (float(np.mean([s[k] for s in seeds])), float(np.std([s[k] for s in seeds])))
                    for k in seeds[0]}
    print(f"  seeds (n={len(seeds)}): " + ", ".join(f"{k} {m:.1f}±{s:.1f}"
                                                   for k, (m, s) in out["seeds"].items()))
    out["runs"] = runs

    # ------------------------------------------------------------- ensemble
    print("== SVM + CNN ensemble (probability average) ==")
    yv = yi[va]
    best_w, best_f = None, -1
    for w in [0, 0.25, 0.5, 0.75, 1]:
        f = f1_score(yv, (w * cnn["p_va"] + (1 - w) * svm["p_va"]).argmax(1), average="macro")
        print(f"  w_cnn={w:.2f}: val macro-F1 {100 * f:.1f}")
        if f > best_f:
            best_w, best_f = w, f
    pred_ens = (best_w * p_cnn + (1 - best_w) * p_svm).argmax(1)
    out["ensemble"] = {"w_cnn": best_w, "val_macro_f1": 100 * best_f, "test": scores(yt, pred_ens)}
    out["ensemble_equal"] = {"test": scores(yt, (0.5 * p_cnn + 0.5 * p_svm).argmax(1))}
    print(f"  selected w={best_w}: TEST {fmt(out['ensemble']['test'])}")
    print(f"  equal weights:   TEST {fmt(out['ensemble_equal']['test'])}")

    # ---------------------------------------------------- McNemar SVM vs CNN
    a, b = pred_svm == yt, pred_cnn == yt
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    out["mcnemar"] = {"svm_right_cnn_wrong": n01, "cnn_right_svm_wrong": n10,
                      "both_wrong": int((~a & ~b).sum()),
                      "p": float(binomtest(n10, n01 + n10, 0.5).pvalue)}
    print(f"== McNemar: {out['mcnemar']}")

    # ------------------------------------------------------- per-class F1
    f_svm = f1_score(yt, pred_svm, average=None, labels=range(len(classes)))
    f_cnn = f1_score(yt, pred_cnn, average=None, labels=range(len(classes)))
    f_pitch = f1_score(yt, pred_pitch, average=None, labels=range(len(classes)))
    out["per_class_f1"] = {c: {"svm": 100 * f_svm[i], "cnn": 100 * f_cnn[i],
                               "pitch": 100 * f_pitch[i], "n_test": int((yt == i).sum())}
                           for i, c in enumerate(classes)}
    print("== per-class test F1 (svm / cnn / pitch-only) ==")
    for c in ORDER:
        d = out["per_class_f1"][c]
        print(f"  {c:<14} n={d['n_test']:>3}  {d['svm']:5.1f}  {d['cnn']:5.1f}  {d['pitch']:5.1f}")

    # ------------------------------------------------------- confusions
    def top_conf(pred, k=8):
        cm = confusion_matrix(yt, pred, labels=range(len(classes)))
        off = cm.copy()
        np.fill_diagonal(off, 0)
        return [(classes[i], classes[j], int(off[i, j]))
                for i, j in zip(*np.unravel_index(np.argsort(off, axis=None)[::-1][:k], off.shape))]

    fam = np.array([FAMILY[c] for c in classes])
    for name, pred in [("svm", pred_svm), ("cnn", pred_cnn), ("pitch", pred_pitch)]:
        err = pred != yt
        out[f"errors_{name}"] = {
            "n_errors": int(err.sum()),
            "within_family_frac": float((fam[pred[err]] == fam[yt[err]]).mean()),
            "family_acc": float(100 * (fam[pred] == fam[yt]).mean()),
            "top": top_conf(pred)}
        print(f"== {name}: {err.sum()} errors, {100 * out[f'errors_{name}']['within_family_frac']:.0f}% "
              f"within family, family acc {out[f'errors_{name}']['family_acc']:.1f}")
        print("   ", out[f"errors_{name}"]["top"])

    # ------------------------------------------- pitch shortcut / overlap
    lo = {c: meta["midi"][y == c].min() for c in classes}
    hi = {c: meta["midi"][y == c].max() for c in classes}
    m_te = meta["midi"][te]
    n_inst = np.array([sum(lo[c] <= p <= hi[c] for c in classes) for p in m_te])
    out["n_inst_hist"] = dict(Counter(map(int, n_inst)))
    k = 17
    ov = n_inst >= k
    out["overlap"] = {"min_instruments": k, "midi_range": [int(m_te[ov].min()), int(m_te[ov].max())],
                      "n_test": int(ov.sum())}
    for name, pred in [("pitch", pred_pitch), ("svm", pred_svm), ("cnn", pred_cnn),
                       ("ensemble", pred_ens)]:
        out["overlap"][name] = {"inside": scores(yt[ov], pred[ov]),
                                "outside": scores(yt[~ov], pred[~ov])}
    print(f"== overlap range (>= {k} instruments, MIDI {out['overlap']['midi_range']}, "
          f"n={ov.sum()}) ==")
    for name in ["pitch", "svm", "cnn", "ensemble"]:
        print(f"  {name:<9} inside: {fmt(out['overlap'][name]['inside'])}  | outside acc "
              f"{out['overlap'][name]['outside']['acc']:.1f}")
    # Low instruments in vs out of the overlap
    low = {}
    for c in ["tuba", "contrabassoon", "double-bass"]:
        ci = np.searchsorted(classes, c)
        for region, msk in [("inside", ov), ("outside", ~ov)]:
            s = (yt == ci) & msk
            low[f"{c}_{region}"] = {"n": int(s.sum()),
                                    "svm_recall": float(100 * (pred_svm[s] == ci).mean()) if s.any() else None,
                                    "cnn_recall": float(100 * (pred_cnn[s] == ci).mean()) if s.any() else None,
                                    "pitch_recall": float(100 * (pred_pitch[s] == ci).mean()) if s.any() else None}
    out["low_instruments"] = low
    print("  low instruments:", json.dumps(low))

    # ------------------------------------------------ accuracy breakdowns
    def breakdown(key, groups):
        res = {}
        for gname, msk in groups.items():
            if msk.sum() < 20:
                continue
            res[gname] = {"n": int(msk.sum()),
                          "svm": float(100 * (pred_svm[msk] == yt[msk]).mean()),
                          "cnn": float(100 * (pred_cnn[msk] == yt[msk]).mean())}
        out[f"by_{key}"] = res
        print(f"== accuracy by {key} ==")
        for g_, d in res.items():
            print(f"  {g_:<22} n={d['n']:>4}  svm {d['svm']:5.1f}  cnn {d['cnn']:5.1f}")

    dyn, art, dur = meta["dynamic"][te], meta["artic"][te], meta["duration"][te]
    breakdown("dynamic", {d: dyn == d for d in ["pianissimo", "piano", "mezzo-piano",
                                                "mezzo-forte", "forte", "fortissimo"]})
    std_art = np.isin(art, ["normal", "arco-normal"])
    breakdown("articulation", {"standard": std_art, "other": ~std_art})
    breakdown("duration", {d: dur == d for d in ["025", "05", "1", "15", "long", "very-long", "phrase"]})
    octv = m_te // 12 - 1
    breakdown("octave", {f"octave {o}": octv == o for o in range(0, 9)})

    # ------------------------------------------- confident errors (CNN)
    conf = p_cnn.max(1)
    err = np.where(pred_cnn != yt)[0]
    top = err[np.argsort(conf[err])[::-1][:12]]
    out["confident_errors"] = [{"file": str(files[te[i]]), "true": classes[yt[i]],
                                "pred": classes[pred_cnn[i]], "p": float(conf[i]),
                                "svm_pred": classes[pred_svm[i]]} for i in top]
    print("== most confident CNN errors ==")
    for e in out["confident_errors"]:
        print(f"  {e['file']:<52} -> {e['pred']:<12} p={e['p']:.2f}  (svm: {e['svm_pred']})")
    corr = pred_cnn == yt
    out["calibration"] = {"mean_conf_correct": float(conf[corr].mean()),
                          "mean_conf_wrong": float(conf[~corr].mean()),
                          "acc_conf_gt_0.9": float(100 * corr[conf > 0.9].mean()),
                          "frac_conf_gt_0.9": float(100 * (conf > 0.9).mean())}
    print("  calibration:", out["calibration"])

    # ------------------------------------------------------- noise (CNN)
    print("== noise robustness ==")
    if figures_only:
        saved = json.load(open(RESULTS / "analysis.json"))
    else:
        W, L = load_waves()
        Wte = to_float(W[te])
    noise = saved["noise"] if figures_only else {}
    for tag in ["main", "noise_aug"]:
        if figures_only or not (RESULTS / f"cnn_{tag}.pt").exists():
            continue
        model, _ = load_model(tag)
        rng = np.random.default_rng(123)       # same noise draws as svm_experiments.py
        curve = {"clean": scores(yt, predict_proba(model, Wte).argmax(1))}
        for snr in SNRS:
            curve[str(snr)] = scores(yt, predict_proba(model, add_noise(Wte, L[te], snr, rng)).argmax(1))
        noise[f"cnn_{tag}"] = curve
        print(f"  cnn_{tag:<10} " + "  ".join(f"{k}:{v['macro_f1']:.1f}" for k, v in curve.items()))
    noise["svm_10mfcc"] = svm_json["noise_svm_10mfcc"]
    print("  svm_10mfcc     " + "  ".join(f"{k}:{v['macro_f1']:.1f}" for k, v in noise["svm_10mfcc"].items()))
    out["noise"] = noise

    # -------------------------------- class-average spectra and distances
    if figures_only:
        prof = np.load(RESULTS / "class_profiles.npy")
    else:
        prof = class_profiles(classes, y, tr, W, L)
    D = np.sqrt(((prof[:, None] - prof[None]) ** 2).sum(-1))
    cm = confusion_matrix(yt, pred_cnn, labels=range(len(classes))).astype(float)
    rate = cm / cm.sum(1, keepdims=True)
    sym = rate + rate.T
    iu = np.triu_indices(len(classes), 1)
    rho, pv = spearmanr(D[iu], sym[iu])
    cm_s = confusion_matrix(yt, pred_svm, labels=range(len(classes))).astype(float)
    rate_s = cm_s / cm_s.sum(1, keepdims=True)
    rho_s, _ = spearmanr(D[iu], (rate_s + rate_s.T)[iu])
    nearest = {classes[i]: classes[np.argsort(D[i])[1]] for i in range(len(classes))}
    # Same with pitch range overlap as a competing explanation
    ov_frac = np.array([[max(0, min(hi[a], hi[b]) - max(lo[a], lo[b])) /
                         max(1, min(hi[a] - lo[a], hi[b] - lo[b])) for b in classes] for a in classes])
    rho_ov, _ = spearmanr(ov_frac[iu], sym[iu])
    out["spectral_distance"] = {"spearman_dist_vs_cnn_confusion": float(rho), "p": float(pv),
                                "spearman_dist_vs_svm_confusion": float(rho_s),
                                "spearman_rangeoverlap_vs_cnn_confusion": float(rho_ov),
                                "nearest": nearest,
                                "closest_pairs": [(classes[i], classes[j], float(D[i, j]))
                                                  for i, j in sorted(zip(*iu), key=lambda t: D[t])[:8]]}
    print("== spectral distances ==", json.dumps(out["spectral_distance"], indent=0)[:900])

    json.dump(out, open(RESULTS / "analysis.json", "w"), indent=1, default=str)
    np.save(RESULTS / "class_profiles.npy", prof)

    # ================================================================ figures
    order_idx = [list(classes).index(c) for c in ORDER]
    labels = [PRETTY[c] for c in ORDER]

    # 1. Confusion matrices, SVM vs CNN (row-normalized recall, %)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3))
    for ax, (name, pred) in zip(axes, [("SVM (10 MFCCs)", pred_svm), ("CNN", pred_cnn)]):
        c = confusion_matrix(yt, pred, labels=range(len(classes)))[np.ix_(order_idx, order_idx)]
        r = 100 * c / c.sum(1, keepdims=True)
        ax.imshow(r, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(r)):
            for j in range(len(r)):
                if c[i, j]:
                    ax.text(j, i, f"{c[i, j]}", ha="center", va="center", fontsize=4.2,
                            color="white" if r[i, j] > 55 else INK)
        for b in (3.5, 11.5):
            ax.axhline(b, color=INK2, lw=0.6)
            ax.axvline(b, color=INK2, lw=0.6)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=5.5)
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else [""] * len(labels),
                      fontsize=5.5)
        ax.tick_params(length=0)
        ax.set_title(f"{name}: macro-F1 {100 * f1_score(yt, pred, average='macro'):.1f}", fontsize=8)
        ax.set_xlabel("Predicted")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("True")
    fig.savefig(FIGS / "confusion.pdf")
    plt.close(fig)

    # 2. Per-class F1, SVM vs CNN
    fig, ax = plt.subplots(figsize=(3.1, 3.4))
    ypos = np.arange(len(ORDER))[::-1]
    h = 0.38
    ax.barh(ypos + h / 2, [100 * f_svm[i] for i in order_idx], h, color=ORANGE,
            label="SVM (10 MFCCs)", edgecolor="white", linewidth=0.5)
    ax.barh(ypos - h / 2, [100 * f_cnn[i] for i in order_idx], h, color=BLUE, label="CNN",
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(ypos, labels)
    ax.set_xlim(50, 100)
    ax.set_xlabel("Test F1 (%)")
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for b in (len(ORDER) - 4 - 0.5, len(ORDER) - 12 - 0.5):
        ax.axhline(b, color=INK2, lw=0.5, ls=(0, (2, 2)))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1)
    fig.savefig(FIGS / "per_class_f1.pdf")
    plt.close(fig)

    # 3. Noise robustness
    fig, ax = plt.subplots(figsize=(3.1, 2.1))
    xs = ["clean"] + [str(s) for s in SNRS]
    xpos = np.arange(len(xs))
    series = [("svm_10mfcc", "SVM (10 MFCCs)", ORANGE, "s"), ("cnn_main", "CNN", BLUE, "o"),
              ("cnn_noise_aug", "CNN + noise aug.", AQUA, "^")]
    for key, lab, col, mk in series:
        if key not in noise:
            continue
        v = [noise[key][x]["macro_f1"] for x in xs]
        ax.plot(xpos, v, color=col, lw=2, marker=mk, ms=4.5, mec="white", mew=1, label=lab)
    ax.set_xticks(xpos, ["clean"] + [f"{s}" for s in SNRS])
    ax.set_xlabel("Test SNR (dB)")
    ax.set_ylabel("Test macro-F1 (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", handlelength=1.5)
    fig.savefig(FIGS / "noise.pdf")
    plt.close(fig)

    # 4. Spectral distance vs confusion, both models
    fig, ax = plt.subplots(figsize=(3.1, 2.2))
    sym_s = rate_s + rate_s.T
    d = D[iu]
    for vals, lab, col, mk in [(sym_s[iu], f"SVM ($\\rho$ = {rho_s:.2f})", ORANGE, "s"),
                               (sym[iu], f"CNN ($\\rho$ = {rho:.2f})", BLUE, "o")]:
        nz = vals > 0
        ax.scatter(d[nz], 50 * vals[nz], s=14, marker=mk, color=col, edgecolor="white", lw=0.5,
                   label=lab, zorder=3)
    ax.scatter(d[(sym_s[iu] == 0) & (sym[iu] == 0)], np.zeros(((sym_s[iu] == 0) & (sym[iu] == 0)).sum()),
               s=6, color=INK2, alpha=0.4, lw=0, label="Never confused", zorder=2)
    for i, j in zip(*iu):
        name = f"{PRETTY[classes[i]]}/{PRETTY[classes[j]].lower()}"
        if sym_s[i, j] / 2 > 0.03:      # SVM's most-confused pairs
            ax.annotate(name, (D[i, j], 50 * sym_s[i, j]), xytext=(4, 0),
                        textcoords="offset points", fontsize=5.5, va="center")
        if sym[i, j] / 2 > 0.02:        # CNN's most-confused pairs
            ax.annotate(name, (D[i, j], 50 * sym[i, j]), xytext=(4, -5),
                        textcoords="offset points", fontsize=5.5, va="center")
    ax.set_xlabel("Distance between class-average log-mel spectra")
    ax.set_ylabel("Mean pairwise\nconfusion rate (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", handletextpad=0.2)
    fig.savefig(FIGS / "distance.pdf")
    plt.close(fig)

    # 5. Accuracy by octave (register), with pitch-only for reference
    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    octs = [o for o in range(0, 9) if (octv == o).sum() >= 20]
    for pred, lab, col, mk in [(pred_svm, "SVM", ORANGE, "s"), (pred_cnn, "CNN", BLUE, "o"),
                               (pred_pitch, "Pitch only", INK2, "D")]:
        v = [100 * (pred[octv == o] == yt[octv == o]).mean() for o in octs]
        ax.plot(octs, v, color=col, lw=2 if lab != "Pitch only" else 1.2, marker=mk, ms=4,
                mec="white", mew=0.8, label=lab, ls="-" if lab != "Pitch only" else (0, (3, 2)))
    ax2_n = [int((octv == o).sum()) for o in octs]
    ax.set_xticks(octs, [f"{o}\n(n={n})" for o, n in zip(octs, ax2_n)], fontsize=6)
    ax.set_xlabel("Octave of the note")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.5,
              columnspacing=0.8)
    fig.savefig(FIGS / "octave.pdf")
    plt.close(fig)

    # 6. Validation curves of the CNN runs
    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    for tag, lab, col, ls in [("main", "Full model", BLUE, "-"),
                              ("no_specaug", "No SpecAugment", ORANGE, "-"),
                              ("no_weights", "No class weights", AQUA, "-"),
                              ("clip1s", "1 s clips", INK2, (0, (3, 2)))]:
        r = load_cnn(tag)
        if r:
            h_ = r["history"]
            ax.plot([e["epoch"] for e in h_], [e["val_macro_f1"] for e in h_], color=col, lw=1.4,
                    ls=ls, label=lab)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val. macro-F1 (%)")
    ax.set_ylim(60, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.5,
              columnspacing=0.8)
    fig.savefig(FIGS / "curves.pdf")
    plt.close(fig)
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
