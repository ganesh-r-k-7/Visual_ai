"""visual_analysis.py - evaluate whether similarity neighbourhoods recover emotion,
and whether interpretable features point the same way in paintings and songs.

Usage (project root):
    python visual_analysis.py --k 10

Writes CSVs to Data/results/:
    neighbour_agreement.csv   one row per (modality, features, target, exclusion)
    effect_sizes.csv          Cohen's d per interpretable feature and axis
    quadrant_means.csv        mean of each interpretable feature per quadrant
"""
import argparse
import os

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- helpers
def zscore(X):
    X = np.asarray(X, dtype=np.float64)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def unit(X):
    X = np.asarray(X, dtype=np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def neighbour_agreement(X, labels, k=10, exclude=None):
    """Share of each item's k nearest neighbours (cosine) that have its label.

    The item itself is never a neighbour. If `exclude` (a group id per item)
    is given, neighbours in the same group as the query are also removed.
    Returns (per-item agreement, mean chance baseline). The baseline is, per
    item, the share of ALLOWED candidates with the same label.
    """
    labels = np.asarray(labels)
    n = len(labels)
    U = unit(X)
    S = U @ U.T
    allowed = ~np.eye(n, dtype=bool)
    if exclude is not None:
        g = np.asarray(exclude)
        allowed &= g[:, None] != g[None, :]
    if allowed.sum(axis=1).min() < k:
        raise ValueError("some items have fewer than k allowed neighbours")
    S = np.where(allowed, S, -np.inf)
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    same = labels[:, None] == labels[None, :]
    per_item = np.take_along_axis(same, nn, axis=1).mean(axis=1)
    baseline = ((same & allowed).sum(axis=1) / allowed.sum(axis=1)).mean()
    return per_item, baseline


def cohens_d(x, pos):
    a, b = x[pos], x[~pos]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                 / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


def artist_of(filename):
    """'0008111_IonAlinGheorghiu-Untitled.jpg' -> 'IonAlinGheorghiu'."""
    try:
        return filename.split("_", 1)[1].split("-")[0]
    except IndexError:
        return filename


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", default="Data/art")
    ap.add_argument("--music-dir", default="Data/music")
    ap.add_argument("--features", default="Data/features")
    ap.add_argument("--out", default="Data/results")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    F = lambda name: np.load(os.path.join(a.features, name))
    cols = lambda name: open(os.path.join(a.features, name)).read().split()

    art = pd.read_csv(os.path.join(a.art_dir, "metadata.csv"))
    mus = pd.read_csv(os.path.join(a.music_dir, "metadata.csv"))
    assert (F("art_ids.npy") == art["item_id"].astype(str).to_numpy()).all(), "art rows misaligned"
    assert (F("music_ids.npy") == mus["item_id"].astype(str).to_numpy()).all(), "music rows misaligned"

    art_stats, mus_stats = F("art_stats.npy"), F("music_audiostats.npy")
    art_cols, mus_cols = cols("art_stats_columns.txt"), cols("music_audiostats_columns.txt")
    assert not np.isnan(mus_stats).any(), "NaN in music audio stats (a file was skipped)"

    sets = {
        "art": {
            "colour histogram": np.sqrt(F("art_colorhist.npy")),
            "interpretable stats": zscore(art_stats),
            "CLIP": F("art_clip.npy"),
        },
        "music": {
            "MFCC stats": zscore(F("music_mfcc.npy")),
            "interpretable stats": zscore(mus_stats),
            "spectrogram CNN": F("music_cnn.npy"),
        },
    }
    metas = {"art": art, "music": mus}
    art_groups = {"same style": art["style"].to_numpy(),
                  "same artist": art["filename"].map(artist_of).to_numpy()}

    # ---- 1. neighbour agreement
    rows = []
    for mod, feats in sets.items():
        meta = metas[mod]
        for fname, X in feats.items():
            for target in ["quadrant", "valence", "arousal"]:
                exclusions = [("none", None)]
                if mod == "art":
                    exclusions += list(art_groups.items())
                for ex_name, grp in exclusions:
                    per, base = neighbour_agreement(X, meta[target].to_numpy(), a.k, grp)
                    m = per.mean()
                    ci = 1.96 * per.std(ddof=1) / np.sqrt(len(per))
                    rows.append(dict(modality=mod, features=fname, target=target,
                                     excluded=ex_name, k=a.k, agreement=m, ci95=ci,
                                     chance=base, lift=m / base))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "neighbour_agreement.csv"), index=False)
    pd.set_option("display.width", 160)
    for mod in sets:
        print(f"\n=== {mod}: neighbour agreement, k={a.k} (ci95 ignores dependence between "
              f"overlapping neighbourhoods, so treat it as optimistic) ===")
        sub = res[res.modality == mod].copy()
        for c in ["agreement", "ci95", "chance", "lift"]:
            sub[c] = sub[c].round(3)
        print(sub.drop(columns=["modality", "k"]).to_string(index=False))

    # ---- 2. effect sizes of interpretable features per axis
    eff = []
    for mod, stats, names in [("art", art_stats, art_cols), ("music", mus_stats, mus_cols)]:
        meta = metas[mod]
        high = (meta["arousal"] == "High").to_numpy()
        posv = (meta["valence"] == "Positive").to_numpy()
        for j, nme in enumerate(names):
            x = stats[:, j].astype(np.float64)
            eff.append(dict(modality=mod, feature=nme,
                            d_arousal_high_minus_low=cohens_d(x, high),
                            d_valence_pos_minus_neg=cohens_d(x, posv)))
    eff = pd.DataFrame(eff)
    eff.to_csv(os.path.join(a.out, "effect_sizes.csv"), index=False)
    print("\n=== Cohen's d of interpretable features (positive = higher in High arousal / "
          "Positive valence) ===")
    print(eff.round(2).to_string(index=False))
    print("Rule of thumb: |d| < 0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, > 0.8 large.\n"
          "Caveat: arousal and valence are correlated in your subsets, so each axis's d is "
          "partly confounded with the other.")

    # ---- 3. continuous check for music (DEAM has numeric means)
    print("\n=== music: Spearman rank correlation with continuous DEAM scores ===")
    cont = []
    for j, nme in enumerate(mus_cols):
        r = pd.Series(mus_stats[:, j]).rank()
        cont.append(dict(feature=nme,
                         rho_arousal=r.corr(mus["arousal_mean"].rank()),
                         rho_valence=r.corr(mus["valence_mean"].rank())))
    print(pd.DataFrame(cont).round(2).to_string(index=False))

    # ---- 4. quadrant means
    qm = []
    for mod, stats, names in [("art", art_stats, art_cols), ("music", mus_stats, mus_cols)]:
        df = pd.DataFrame(stats, columns=names)
        df["quadrant"] = metas[mod]["quadrant"].to_numpy()
        g = df.groupby("quadrant").mean().reset_index()
        g.insert(0, "modality", mod)
        qm.append(g)
    qm = pd.concat(qm, ignore_index=True)
    qm.to_csv(os.path.join(a.out, "quadrant_means.csv"), index=False)
    print("\nSaved CSVs to", a.out)


if __name__ == "__main__":
    main()
