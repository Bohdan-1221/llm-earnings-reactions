import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import dspy
import numpy as np
import pandas as pd
import statsmodels.api as sm
from tqdm.auto import tqdm

from src.config import PROCESSED_DIR
from src.predictor import PredictEarningsReturn


MAX_TOKENS = {"mistral-medium-3-5": 16000, "mistral-large-2512": 16000}
DEFAULT_MAX_TOKENS = 2048
NO_PREVIEW = "No pre-earnings preview report is available for this event."
INPUTS = ("pre_earnings_preview_report", "key_facts_discussed_in_earnings_call")
FATAL_ERRORS = ("BillingError", "AuthenticationError")


def make_lm(model, **overrides):
    params = dict(temperature=0.0, max_tokens=MAX_TOKENS.get(model, DEFAULT_MAX_TOKENS),
                  num_retries=5, timeout=120)
    params.update(overrides)
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY is missing (check .env)")
    return dspy.LM(f"mistral/{model}", api_key=api_key, **params)


def make_inputs(row):
    preview = row.get("earnings_preview")
    return {
        "pre_earnings_preview_report": preview if isinstance(preview, str) and preview.strip() else NO_PREVIEW,
        "key_facts_discussed_in_earnings_call": "\n".join(f"- {f}" for f in row["earnings_facts"]),
    }


def make_program(model):
    program = dspy.ChainOfThought(PredictEarningsReturn)
    program.set_lm(make_lm(model))
    return program


def to_pct(x):
    x = float(x)
    return float(np.clip(x / 100 if x > 1 else x, 0, 1))


def predict_one(program, name, row):
    base = {"event_id": row["event_id"], "source_quarter": row["source_quarter"], "model": name}
    try:
        p = program(**make_inputs(row))
        return {**base, "predict_class": p.predict_class, "predict_percentile": to_pct(p.predict_percentile),
                "rationale": p.rationale, "status": "ok"}
    except Exception as e:
        if any(k in type(e).__name__ for k in FATAL_ERRORS):
            raise
        return {**base, "predict_class": None, "predict_percentile": 0.5,
                "rationale": None, "status": f"fallback: {type(e).__name__}"}


def run_predictions(program, name, data, quarter, workers=5, out_dir=PROCESSED_DIR):
    path = out_dir / f"pred_{name}_{quarter}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if path.exists() and path.stat().st_size > 0:
        cached = pd.read_json(path, lines=True)
        assert set(cached["model"]) <= {name}, f"{path.name} contains predictions of another model"
        done = set(cached["event_id"])

    rows = [r for r in data.to_dict("records") if r["event_id"] not in done]
    print(f"{name}: cached={len(done)}, remaining={len(rows)}")

    if rows:
        executor = ThreadPoolExecutor(max_workers=workers)
        try:
            with path.open("a", encoding="utf-8") as f:
                futures = [executor.submit(predict_one, program, name, r) for r in rows]
                for fut in tqdm(as_completed(futures), total=len(futures), desc=name):
                    f.write(json.dumps(fut.result(), default=str) + "\n")
                    f.flush()
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    out = pd.read_json(path, lines=True).drop_duplicates("event_id", keep="last")
    if "status" not in out:
        out["status"] = "ok"
    return out[out["event_id"].isin(data["event_id"])].reset_index(drop=True)


def add_ranks(data, by="source_quarter"):
    d = data.copy()
    g = d.groupby(by) if by else d
    d["car_rank"] = g["car1"].rank(pct=True)
    d["surprise_rank"] = g["earnings_surprise"].rank(pct=True)
    return d


def fit_ols(data, features, target="car_rank"):
    return sm.OLS(data[target], sm.add_constant(data[features])).fit(cov_type="HC3")


def evaluate(data, col, target="car_rank"):
    es = fit_ols(data, ["surprise_rank"], target).rsquared
    llm = fit_ols(data, [col], target).rsquared
    both = fit_ols(data, ["surprise_rank", col], target).rsquared
    return {"model": col, "n": len(data), "es_r2": es, "llm_r2": llm, "combined_r2": both,
            "incremental_r2": both - es, "spearman": data[col].corr(data[target], method="spearman")}


def _r2(y, X):
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))


def bootstrap_delta(data, a, b, combined=True, n=2000, seed=0, target="car_rank"):
    extra = ["surprise_rank"] if combined else []
    y = data[target].to_numpy()
    Xa = data[extra + [a]].to_numpy()
    Xb = data[extra + [b]].to_numpy()

    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = _r2(y[idx], Xb[idx]) - _r2(y[idx], Xa[idx])

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    label = f"{b} − {a}" + (" (+ surprise)" if combined else " (LLM only)")
    return pd.Series({"delta_pp": diffs.mean() * 100, "ci_low_pp": lo * 100, "ci_high_pp": hi * 100,
                      "significant": bool(lo > 0 or hi < 0)}, name=label)


def cls(x):
    return "down" if x < 0.25 else "up" if x > 0.75 else "neutral"


def score_fn(p, a):
    return 1 + (p - 0.5) * (a - 0.5) - (p - a) ** 2