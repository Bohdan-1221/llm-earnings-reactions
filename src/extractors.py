import pandas as pd
import numpy as np

def as_dict(x):
    return x if isinstance(x, dict) else {}

def is_empty(value):
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, np.ndarray)):
        return len(value) == 0
    return value is None or pd.isna(value)


def extract_ticker(assets):
    if not isinstance(assets, list):
        return None
    for asset in assets:
        if asset.get("identifier_type") == "TICKER":
            return asset.get("identifier_value")
    return None


def extract_returns(row):
    returns = as_dict(row["event_returns"])
    ticker = row["ticker"]
    return as_dict(returns.get(ticker))


def extract_surprise(metrics):
    metrics = as_dict(metrics)
    return as_dict(metrics.get("earnings_surprise"))


def extract_items(disclosure):
    disclosure = as_dict(disclosure)
    items = {}
    for item in disclosure.get("items") or []:
        items[item.get("id")] = item.get("content")
    return items


def extract_baseline(row, model):
    predictions = as_dict(row["baseline_predictions"])
    model_predictions = as_dict(predictions.get(model))
    ticker = row["ticker"]

    return model_predictions.get(ticker)