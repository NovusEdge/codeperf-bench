"""Frozen-feature probe: extraction runs on the GPU box, the fit runs anywhere.

The probe input is h(ab) - h(ba), the last prompt-token hidden state in both
orders, so a constant offset and any position-only bias cancel out.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from codeperf.metrics import accuracy, auroc, bootstrap_by_group, ece

LAYER_FRACS = (0.25, 0.5, 0.75, 1.0)


def _save_atomic(path: Path, arrays: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def num_hidden_layers(config) -> int:
    """Multimodal configs (Qwen3.5 checkpoints) keep the language model's depth in `text_config`."""
    return getattr(config, "text_config", config).num_hidden_layers


def _load_model(repo: str, dtype):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    try:
        return AutoModelForCausalLM.from_pretrained(repo, dtype=dtype)
    except (ValueError, KeyError):
        # A multimodal config that has no causal-LM mapping loads through its conditional class.
        return AutoModelForImageTextToText.from_pretrained(repo, dtype=dtype)


def extract(repo: str, items: list[tuple[str, str, str]], layer_fracs=LAYER_FRACS,
            out: Path = Path("features.npz"), batch: int = 8, device: str = "cuda") -> Path:
    """items are (pair_id, order, prompt). Hidden-state indices are int(frac * n_layers),
    where index 0 is the embedding output. Reruns skip (pair_id, order) rows already saved."""
    import torch
    from transformers import AutoTokenizer

    out = Path(out)
    done: dict[str, np.ndarray] = {}
    if out.exists():
        with np.load(out) as z:
            done = {k: z[k] for k in z.files}
    seen = set(zip(done.get("pair_id", []), done.get("order", [])))
    todo = [it for it in items if (it[0], it[1]) not in seen]
    if not todo:
        return out

    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = _load_model(repo, dtype).to(device).eval()
    n_layers = num_hidden_layers(model.config)
    layers = sorted({int(f * n_layers) for f in layer_fracs})

    ids, orders = [], []
    feats: dict[int, list[np.ndarray]] = {k: [] for k in layers}
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        # The prompt already carries the chat template, so no extra special tokens.
        enc = tok([c[2] for c in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states
        last = enc["attention_mask"].sum(1) - 1
        rows = torch.arange(len(chunk), device=device)
        for k in layers:
            feats[k].append(hs[k][rows, last].float().cpu().numpy())
        ids += [c[0] for c in chunk]
        orders += [c[1] for c in chunk]

    arrays = {"pair_id": np.array(list(done.get("pair_id", [])) + ids),
              "order": np.array(list(done.get("order", [])) + orders)}
    for k in layers:
        new = np.concatenate(feats[k])
        arrays[f"layer_{k}"] = np.concatenate([done[f"layer_{k}"], new]) if f"layer_{k}" in done else new
    _save_atomic(out, arrays)
    return out


def antisym(npz) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per layer, (pair_ids, h_ab - h_ba) for pairs that have both orders."""
    z = np.load(npz) if isinstance(npz, (str, Path)) else npz
    ids, orders = np.asarray(z["pair_id"]), np.asarray(z["order"])
    pos = {(p, o): i for i, (p, o) in enumerate(zip(ids, orders))}
    both = sorted(p for p in set(ids) if (p, "ab") in pos and (p, "ba") in pos)
    ab = [pos[(p, "ab")] for p in both]
    ba = [pos[(p, "ba")] for p in both]
    out = {}
    for name in z.files if hasattr(z, "files") else z:
        if name.startswith("layer_"):
            h = np.asarray(z[name])
            out[int(name.removeprefix("layer_"))] = (np.array(both), h[ab] - h[ba])
    return out


def _fit_oof(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int,
             seed: int) -> np.ndarray:
    oof = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=n_splits).split(X, y, groups):
        # Inner folds are grouped too, so C is never tuned on a problem it is scored on.
        inner = list(GroupKFold(n_splits=3).split(X[train], y[train], groups[train]))
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(alphas=[1e4, 1e3, 1e2, 10.0, 1.0], cv=inner,
                                 scoring="neg_log_loss", max_iter=2000, random_state=seed),
        )
        clf.fit(X[train], y[train])
        oof[test] = clf.predict_proba(X[test])[:, 1]
    return oof


def fit_probe(feats: dict, y: dict[str, int], groups: dict[str, str], n_splits: int = 5,
              seed: int = 0) -> pd.DataFrame:
    """y[pair_id] = 1 when program A is faster. Scores are out-of-fold only."""
    rows = []
    for layer, (ids, X) in sorted(feats.items()):
        ids = [i for i in ids]
        yy = np.array([y[i] for i in ids])
        gg = np.array([groups[i] for i in ids])
        p = _fit_oof(np.asarray(X), yy, gg, n_splits, seed)
        df = pd.DataFrame({"problem_id": gg, "y": yy, "p": p})
        acc, lo, hi, skipped = bootstrap_by_group(df, lambda d: accuracy(d["y"], d["p"]), seed=seed)
        rows.append({"layer": layer, "accuracy": acc, "acc_lo": lo, "acc_hi": hi,
                     "auroc": auroc(yy, p), "ece": ece(yy, p), "boot_skipped": skipped})
    return pd.DataFrame(rows)


def _extract_cli(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from codeperf.infer.prompts import PairView, build_prompt

    tok = AutoTokenizer.from_pretrained(a.model)
    df = pd.read_parquet(a.views)
    fields = PairView.__dataclass_fields__
    items = []
    for r in df.to_dict("records"):
        v = PairView(**{k: r[k] for k in fields})
        for order in ("ab", "ba"):
            items.append((v.pair_id, order, build_prompt(v, "ab", order, tok, a.answer_prefix)))
    extract(a.model, items, out=a.out, batch=a.batch, device=a.device)


def _fit_cli(a: argparse.Namespace) -> None:
    lab = pd.read_parquet(a.labels)
    y = dict(zip(lab["pair_id"], lab["y"].astype(int)))
    groups = dict(zip(lab["pair_id"], lab["problem_id"]))
    frames = []
    for f in sorted(a.feats.glob("*.npz")):
        keep = {}
        for k, (ids, X) in antisym(f).items():
            mask = np.array([i in y for i in ids])
            keep[k] = (ids[mask], X[mask])
        res = fit_probe(keep, y, groups)
        res.insert(0, "model", f.stem)
        frames.append(res)
    out = pd.concat(frames, ignore_index=True)
    if a.out:
        out.to_parquet(a.out)
    print(out.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--model", required=True)
    e.add_argument("--views", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--answer-prefix", default="")
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--device", default="cuda")
    f = sub.add_parser("fit")
    f.add_argument("--feats", type=Path, required=True)
    f.add_argument("--labels", type=Path, required=True)
    f.add_argument("--out", type=Path)
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    _extract_cli(a) if a.cmd == "extract" else _fit_cli(a)


if __name__ == "__main__":
    main()
