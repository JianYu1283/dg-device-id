"""
Flow-level RF baseline over CV (within-dataset) and DD (cross-dataset).

First experiment: establishes the generalization-gap signal on flow features.
Ref: UNSW's own RF (67 features) = 0.68 macro-F1 within-dataset.

Note: CIC features are session-level, UNSW are flow-level (different
granularity), so DD here is a deliberately hard cross-dataset + cross-granularity
test — the point is to observe the CV -> DD drop, not the absolute DD value.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from dataio import load_cic_flow, load_unsw_flow, FEATURE_COLS, CLASSES

LE = {c: i for i, c in enumerate(CLASSES)}


def Xy(df):
    X = df[FEATURE_COLS].astype(float).values
    y = df["category"].map(LE).values
    return X, y


def cv_macro_f1(df, n_splits=5, seed=0, max_train=None):
    X, y = Xy(df)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, te in skf.split(X, y):
        if max_train and len(tr) > max_train:
            rng = np.random.RandomState(seed)
            tr = rng.choice(tr, max_train, replace=False)
        clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        clf.fit(X[tr], y[tr])
        scores.append(f1_score(y[te], clf.predict(X[te]), average="macro"))
    return np.mean(scores), np.std(scores)


def dd_macro_f1(src_df, tgt_df, seed=0, max_train=None):
    Xs, ys = Xy(src_df)
    Xt, yt = Xy(tgt_df)
    if max_train and len(Xs) > max_train:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(Xs), max_train, replace=False)
        Xs, ys = Xs[idx], ys[idx]
    scaler = StandardScaler().fit(Xs)
    clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    clf.fit(scaler.transform(Xs), ys)
    pred = clf.predict(scaler.transform(Xt))
    return f1_score(yt, pred, average="macro")


if __name__ == "__main__":
    cic = load_cic_flow()
    unsw = load_unsw_flow()
    print(f"CIC sessions={len(cic)}  UNSW flows={len(unsw)}")

    print("\n=== CV (within-dataset, macro-F1) ===")
    mc, sc = cv_macro_f1(cic)
    print(f"  CIC : {mc:.3f} +/- {sc:.3f}")
    mu, su = cv_macro_f1(unsw, max_train=50000)
    print(f"  UNSW: {mu:.3f} +/- {su:.3f}  (train subsampled to 50k)")

    print("\n=== DD (cross-dataset, macro-F1) ===")
    print(f"  CIC -> UNSW: {dd_macro_f1(cic, unsw, max_train=None):.3f}")
    print(f"  UNSW -> CIC: {dd_macro_f1(unsw, cic, max_train=50000):.3f}")
