import hashlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from codeperf.metrics import accuracy, auroc, bootstrap_by_group

VISIBLE_COLS = ["d_bytes", "d_lines"]
SPEC_COLS = ["d_bytes", "d_order", "d_user", "problem_code"]


def majority_p(y_dev) -> float:
    return float(np.mean(np.asarray(y_dev, dtype=float)))


def shorter_is_faster(n_tokens_a, n_tokens_b) -> np.ndarray:
    a, b = np.asarray(n_tokens_a), np.asarray(n_tokens_b)
    return np.where(a < b, 1.0, np.where(a > b, 0.0, 0.5))


def swap_sides(X: pd.DataFrame) -> pd.DataFrame:
    """Exchange a_* and b_* columns and negate d_* columns."""
    out = X.copy()
    for col in X.columns:
        if col.startswith("a_"):
            out["b_" + col[2:]] = X[col]
        elif col.startswith("b_"):
            out["a_" + col[2:]] = X[col]
        elif col.startswith("d_"):
            out[col] = -X[col]
    return out[X.columns]


class Model:
    def __init__(self, clf: HistGradientBoostingClassifier):
        self._clf = clf

    def predict_p(self, X: pd.DataFrame) -> np.ndarray:
        p_ab = self._clf.predict_proba(X)[:, 1]
        p_ba = self._clf.predict_proba(swap_sides(X))[:, 1]
        return (p_ab + 1 - p_ba) / 2


def fit_feature_gbt(X_dev: pd.DataFrame, y_dev) -> Model:
    y = np.asarray(y_dev).astype(int)
    X = pd.concat([X_dev, swap_sides(X_dev)], ignore_index=True)
    clf = HistGradientBoostingClassifier(random_state=0)
    clf.fit(X, np.concatenate([y, 1 - y]))
    return Model(clf)


def metadata_lr(meta: pd.DataFrame, y, groups, cols: list[str], n_boot: int = 2000) -> dict:
    X = meta[cols].to_numpy(dtype=float)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    p = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=5).split(X, y, groups):
        lr = make_pipeline(StandardScaler(), LogisticRegression())
        lr.fit(X[train], y[train])
        p[test] = lr.predict_proba(X[test])[:, 1]
    df = pd.DataFrame({"y": y, "p": p, "group": groups})
    acc, acc_lo, acc_hi, _ = bootstrap_by_group(
        df, lambda d: accuracy(d.y, d.p), group="group", n=n_boot)
    auc, auc_lo, auc_hi, _ = bootstrap_by_group(
        df, lambda d: auroc(d.y, d.p), group="group", n=n_boot)
    return {
        "accuracy": acc, "accuracy_lo": acc_lo, "accuracy_hi": acc_hi,
        "auroc": auc, "auroc_lo": auc_lo, "auroc_hi": auc_hi,
        "at_chance": bool(acc_lo <= 0.5 <= acc_hi), "cols": list(cols), "n": len(y),
    }


def _hash_code(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0.0
    return int(hashlib.sha256(str(value).encode()).hexdigest()[:8], 16) / 2**32


def spec_meta(pairs: pd.DataFrame, programs: pd.DataFrame) -> pd.DataFrame:
    """Numeric metadata for the four spec features, one row per pair (A minus B).

    pairs needs pair_id, problem_id, a, b; programs needs program_id, n_bytes, n_lines,
    submitted_at, user_hash. Returns pair_id, problem_id, d_bytes, d_lines, d_order (A's
    submission time minus B's), d_user (hash code difference; 0 for same-user pairs) and
    problem_code (hash code of the problem id).
    """
    prog = programs.set_index("program_id")
    a, b = prog.loc[pairs["a"]], prog.loc[pairs["b"]]
    out = pd.DataFrame({"pair_id": pairs["pair_id"].to_numpy(),
                        "problem_id": pairs["problem_id"].to_numpy()})
    out["d_bytes"] = a["n_bytes"].to_numpy() - b["n_bytes"].to_numpy()
    out["d_lines"] = a["n_lines"].to_numpy() - b["n_lines"].to_numpy()
    out["d_order"] = (a["submitted_at"].astype(float).to_numpy()
                      - b["submitted_at"].astype(float).to_numpy())
    out["d_user"] = (a["user_hash"].map(_hash_code).to_numpy()
                     - b["user_hash"].map(_hash_code).to_numpy())
    out["problem_code"] = pairs["problem_id"].map(_hash_code).to_numpy()
    return out


def label_balance(faster: pd.Series) -> tuple[float, float, float]:
    """Share of pairs where A is faster, with a Wilson 95% interval."""
    n = len(faster)
    share = float((faster == "A").mean())
    z = 1.959964
    denom = 1 + z**2 / n
    centre = (share + z**2 / (2 * n)) / denom
    half = z * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2)) / denom
    return share, float(centre - half), float(centre + half)


def faster_is_longer_rate(df: pd.DataFrame, a_col: str = "a_n_tokens",
                          b_col: str = "b_n_tokens", faster_col: str = "faster") -> float:
    """Share of pairs, among those whose lengths differ, where the faster program is longer."""
    d = df[df[a_col] != df[b_col]]
    a_faster = d[faster_col] == "A"
    faster_longer = np.where(a_faster, d[a_col] > d[b_col], d[b_col] > d[a_col])
    return float(np.mean(faster_longer))
