"""uLSIF density-ratio importance weighting (DRE domain adaptation).

Estimates w(x) = p_target(x) / p_source(x) via unconstrained Least-Squares
Importance Fitting (Kanamori et al., 2009), then importance-weights the source
samples for covariate-shift / domain-adaptation training.

Reference (user's signature method): density-ratio estimation via uLSIF.
"""
import numpy as np


def sequence_summary(X):
    """(n, seq_len, feat) -> (n, 2*feat): [mean, std] of each feature over time."""
    return np.concatenate([X.mean(1), X.std(1)], axis=1).astype(np.float64)


def _rbf_chunked(X, C, sigma, chunk=2000):
    """RBF kernel matrix K(X, C) computed in row chunks to bound memory."""
    out = np.empty((len(X), len(C)), dtype=np.float64)
    for i in range(0, len(X), chunk):
        sq = ((X[i:i + chunk][:, None, :] - C[None, :, :]) ** 2).sum(2)
        out[i:i + chunk] = np.exp(-sq / (2.0 * sigma ** 2))
    return out


def ulsif_weights(Xs, Xt, b=500, sigma=None, lam=1e-3, B=10.0, seed=0):
    """Importance weights w(x) = p_t(x)/p_s(x) for each SOURCE row in Xs.

    Xs: (ns, d) source features; Xt: (nt, d) target (unlabeled) features.
    Returns float32 array of length ns, mean-normalized to 1.
    """
    rng = np.random.RandomState(seed)
    Xall = np.concatenate([Xs, Xt], 0)
    mu = Xall.mean(0)
    sd = Xall.std(0) + 1e-6
    Xs = (Xs - mu) / sd
    Xt = (Xt - mu) / sd

    ns, nt = len(Xs), len(Xt)
    b = min(b, nt)
    C = Xt[rng.choice(nt, b, replace=False)]

    if sigma is None:
        s_idx = rng.choice(ns, min(1000, ns), replace=False)
        c_idx = rng.choice(b, min(1000, b), replace=False)
        d = np.sqrt(((Xs[s_idx][:, None, :] - C[c_idx][None, :, :]) ** 2).sum(2))
        sigma = float(np.median(d)) + 1e-6

    Ksc = _rbf_chunked(Xs, C, sigma)     # (ns, b)
    Ktc = _rbf_chunked(Xt, C, sigma)     # (nt, b)
    H = (Ksc.T @ Ksc) / ns               # (b, b)
    h = Ktc.mean(0)                      # (b,)
    alpha = np.linalg.solve(H + lam * np.eye(b), h)
    alpha = np.clip(alpha, 0.0, None)    # non-negative alpha
    w = np.clip(Ksc @ alpha, 0.0, B)     # clip to [0, B]
    w = w / (w.mean() + 1e-12)           # mean-1 normalization
    return w.astype(np.float32)


def dre_weights_from_sequences(Xs, Xt, **kw):
    """Convenience: raw packet sequences -> uLSIF importance weights."""
    return ulsif_weights(sequence_summary(Xs), sequence_summary(Xt), **kw)


def ulsif_pe(Xs, Xt, b=None, sigma=None, lam=1e-3, seed=0):
    """Pearson (PE) divergence between source/target distributions via uLSIF.

    PE = 1/2 * E_s[(w-1)^2] >= 0, with w = p_t/p_s. PE == 0 iff the two
    distributions are identical. Lower PE => more environment-invariant.

    Xs: (ns, d) source features; Xt: (nt, d) target (unlabeled) features.
    Returns a non-negative scalar.
    """
    rng = np.random.RandomState(seed)
    Xs = np.asarray(Xs, np.float64)
    Xt = np.asarray(Xt, np.float64)
    Xall = np.concatenate([Xs, Xt], 0)
    mu = Xall.mean(0)
    sd = Xall.std(0) + 1e-6
    Xs = (Xs - mu) / sd
    Xt = (Xt - mu) / sd

    ns, nt = len(Xs), len(Xt)
    b = min(b or min(200, nt), nt)
    C = Xt[rng.choice(nt, b, replace=False)]

    if sigma is None:
        s_idx = rng.choice(ns, min(500, ns), replace=False)
        c_idx = rng.choice(b, min(500, b), replace=False)
        d = np.sqrt(((Xs[s_idx][:, None, :] - C[c_idx][None, :, :]) ** 2).sum(-1))
        sigma = float(np.median(d)) + 1e-6

    Ksc = _rbf_chunked(Xs, C, sigma)     # (ns, b)
    Ktc = _rbf_chunked(Xt, C, sigma)     # (nt, b)
    H = (Ksc.T @ Ksc) / ns               # (b, b)
    h = Ktc.mean(0)                      # (b,)
    alpha = np.linalg.solve(H + lam * np.eye(b), h)
    alpha = np.clip(alpha, 0.0, None)
    pe = 0.5 * float(alpha @ H @ alpha) - float(h @ alpha) + 0.5
    return max(pe, 0.0)


def per_feature_pe(Xs, Xt, seed=0, lam=1e-3):
    """Per-column Pearson divergence (uLSIF) between source and target.

    Returns a float64 array of length d; entry j = PE of feature j's marginal
    distribution shifting from source to target.
    """
    Xs = np.asarray(Xs, np.float64)
    Xt = np.asarray(Xt, np.float64)
    pes = np.array([ulsif_pe(Xs[:, j:j + 1], Xt[:, j:j + 1], seed=seed, lam=lam)
                    for j in range(Xs.shape[1])])
    return pes
