"""DRE-guided invariant feature selection (the paper's contribution).

Replaces GeMID's black-box GA with a principled two-stage selector:

  Stage 1 -- informativeness (source-only): ANOVA F-value of each feature
             against the source labels; drop non-predictive / constant columns.
  Stage 2 -- invariance (source + unlabeled target): uLSIF Pearson divergence
             per feature; keep the columns whose source->target distribution
             shift is smallest.

This parallels GeMID's two-stage design (kappa predictive vote -> GA generalize)
but swaps the opaque, costly GA for a closed-form uLSIF-PE criterion, directly
addressing GeMID's stated limitation that GA is expensive and does not scale.

Stage 2 uses only unlabeled target features, so it stays a clean unsupervised-
target domain-generalization setting -- no target-label leakage.
"""
import numpy as np
from sklearn.feature_selection import f_classif

from models.dre import per_feature_pe


def informativeness_scores(Xs, ys):
    """ANOVA F-value per feature against source labels (higher = predictive).

    Constant columns get F=0 (and are skipped inside f_classif to avoid the
    divide-by-zero warning), so they are never ranked as informative.
    """
    Xs = np.asarray(Xs, np.float64)
    std = Xs.std(0)
    nz = std > 1e-8
    F = np.zeros(Xs.shape[1])
    if nz.any():
        Fnz, _ = f_classif(Xs[:, nz], ys)
        F[nz] = np.nan_to_num(Fnz, nan=0.0, posinf=0.0, neginf=0.0)
    return F


def select_features(Xs, ys, Xt, k_informative=25, k_invariant=10, seed=0):
    """Two-stage selection -> sorted column indices into Xs/Xt.

    Stage 1 (informativeness, source-only): hard cap to the top `k_informative`
    features by ANOVA F. The cap is load-bearing: without it, near-constant
    features (PE ~ 0 but useless) dominate the invariance ranking.

    Stage 2 (invariance, source + unlabeled target): among the capped set, keep
    the `k_invariant` features with the smallest uLSIF Pearson divergence.

    Returns (selected_idx, info) with info = {"F": per-col F, "pe": PE of the
    capped set (aligned to info["top_inf"]), "top_inf": capped columns ordered
    by descending F, "order_inv": capped columns ordered most-invariant-first}.
    """
    Xs = np.asarray(Xs, np.float64)
    Xt = np.asarray(Xt, np.float64)
    d = Xs.shape[1]

    F = informativeness_scores(Xs, ys)
    k_inf = min(k_informative, d)
    top_inf = np.argsort(F)[::-1][:k_inf]           # Stage 1: top-k_inf by F

    pe = per_feature_pe(Xs[:, top_inf], Xt[:, top_inf], seed=seed)
    order_inv = top_inf[np.argsort(pe)]             # Stage 2: ascending PE

    k = min(k_invariant, k_inf)
    selected = np.sort(order_inv[:k])
    return selected, {"F": F, "pe": pe, "top_inf": top_inf,
                      "order_inv": order_inv}


def top_f_features(Xs, ys, k):
    """Stage-1-only baseline: top-k by ANOVA F (informativeness, no DRE)."""
    F = informativeness_scores(Xs, ys)
    return np.sort(np.argsort(F)[::-1][:k])
