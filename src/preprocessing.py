import re
import pandas as pd

from src.config import RAW_DIR, OUTPUT_PATH
from src.extractors import (
    as_dict, is_empty, extract_ticker, extract_returns,
    extract_surprise, extract_items, extract_baseline,
)

BASELINES = {
    "openai/ea-explain-contemp-summary": "baseline_openai",
    "gemini/ea-explain-contemp-summary": "baseline_gemini",
    "deepseek/ea-explain-contemp-summary": "baseline_deepseek",
    "moonshotai/ea-explain-contemp-summary": "baseline_moonshotai",
    "z-ai/ea-explain-contemp-summary": "baseline_z_ai",
    "openai/ea-explain-contemp-summary-preview": "baseline_openai_preview",
}

NESTED_COLS = ["focal_assets", "event_returns", "metrics", "disclosure", "baseline_predictions"]
SERVICE_COLS = ["event_type", "timing_category", "status", "return_status", "returns_computed_at"]


def load_data():
    files = sorted(RAW_DIR.glob("*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"No archive files in {RAW_DIR}")

    datasets = {
        re.search(r"\d{4}Q[1-4]", f.name).group(): pd.read_json(f, lines=True, compression="gzip")
        for f in files
    }
    return (pd.concat(datasets, names=["source_quarter", "row_id"])
              .reset_index()
              .drop(columns="row_id"))


def extract_features(df):
    df = df.copy()

    for col in ["event_datetime", "knowledge_cutoff"]:
        df[col] = pd.to_datetime(df[col], utc=True)
        
    df["ticker"] = df["focal_assets"].map(extract_ticker)

    returns = pd.DataFrame(df.apply(extract_returns, axis=1).tolist(), index=df.index)
    df = df.join(returns.rename(columns={"return_status": "asset_return_status"}))

    sur = df["metrics"].map(extract_surprise)
    df["earnings_surprise"] = sur.map(lambda s: s.get("surprise"))
    df["surprise_status"] = sur.map(lambda s: s.get("surprise_status"))

    items = df["disclosure"].map(extract_items)
    df["earnings_facts"] = items.map(lambda x: x.get("earnings-call-facts"))
    df["earnings_preview"] = items.map(lambda x: x.get("earnings-preview"))
    df["has_options"] = items.map(lambda x: not is_empty(x.get("option-implied-stats")))

    for model, col in BASELINES.items():
        df[col] = df.apply(extract_baseline, axis=1, model=model)

    return df.drop(columns=NESTED_COLS)


def clean_data(df):
    df = df[
        df["car1"].notna()
        & (df["asset_return_status"] == "ok")
        & ~df["earnings_facts"].map(is_empty)
    ].copy()

    df["earnings_surprise"] = df["earnings_surprise"].where(df["surprise_status"] == "ok")

    return (df.drop(columns=SERVICE_COLS + ["asset_return_status"], errors="ignore")
              .reset_index(drop=True))


def main():
    df = load_data()
    print(f"Raw events: {len(df)}")

    df = clean_data(extract_features(df))
    print(f"Clean events: {len(df)}")

    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved to: {OUTPUT_PATH}")
    return df


if __name__ == "__main__":
    main()