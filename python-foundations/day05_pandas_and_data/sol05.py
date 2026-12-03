"""Solutions for Day 5: pandas for dplyr users, and JSONL datasets."""
import json

import pandas as pd


def load_runs(path):
    """Read the runs CSV, drop rows with a missing reward, sort by (run_id, step), reset the index.

    R: read_csv(path) |> filter(!is.na(reward)) |> arrange(run_id, step)
    """
    df = pd.read_csv(path)
    return df.dropna(subset=["reward"]).sort_values(["run_id", "step"]).reset_index(drop=True)


def final_reward(df):
    """One row per run: the row at that run's largest step. Columns unchanged, index reset.

    R: df |> group_by(run_id) |> slice_max(step) |> ungroup()
    """
    # Hint: df.loc[df.groupby("run_id")["step"].idxmax()]
    return df.loc[df.groupby("run_id")["step"].idxmax()].reset_index(drop=True)


def summarize(final):
    """Mean, std and count of final reward per (model, lr), best mean first.

    Return columns: model, lr, mean_reward, std_reward, n_runs (a flat DataFrame, no MultiIndex).
    R: final |> group_by(model, lr) |> summarise(mean_reward = mean(reward), ...) |> arrange(desc(mean_reward))
    """
    # Hint: named aggregation: .agg(mean_reward=("reward", "mean"), ...), then .reset_index()
    out = (
        final.groupby(["model", "lr"])
        .agg(mean_reward=("reward", "mean"), std_reward=("reward", "std"), n_runs=("reward", "size"))
        .reset_index()
        .sort_values("mean_reward", ascending=False)
        .reset_index(drop=True)
    )
    return out


def add_smoothed(df, window=3):
    """Return a copy of df with a new column reward_smooth: the trailing rolling mean of reward
    within each run (min_periods=1). Assumes df is sorted by (run_id, step).

    R: df |> group_by(run_id) |> mutate(reward_smooth = zoo::rollmeanr(reward, 3, fill = ...))
    """
    out = df.copy()
    out["reward_smooth"] = out.groupby("run_id")["reward"].transform(
        lambda s: s.rolling(window, min_periods=1).mean()
    )
    return out


def to_wide(df):
    """Pivot to one row per step and one column per run_id, values = reward.

    R: pivot_wider(df, id_cols = step, names_from = run_id, values_from = reward)
    """
    return df.pivot(index="step", columns="run_id", values="reward")


def load_sft_jsonl(path):
    """Read a JSONL file of {"prompt", "response"} records and clean it. Return a list of dicts.

    Cleaning: strip whitespace from both fields; drop records where either is empty;
    drop exact duplicates (keep the first). Keep the original order otherwise.
    """
    # Hint: one json.loads(line) per non-empty line; a set of (prompt, response) tuples for dedup.
    seen, out = set(), []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            p, r = rec["prompt"].strip(), rec["response"].strip()
            if not p or not r or (p, r) in seen:
                continue
            seen.add((p, r))
            out.append({"prompt": p, "response": r})
    return out


def to_messages(record, system=None):
    """Convert {"prompt", "response"} to the conversational format used by HF chat templates / TRL:

    [{"role": "system", "content": system},     # only if system is given
     {"role": "user", "content": prompt},
     {"role": "assistant", "content": response}]
    """
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [
        {"role": "user", "content": record["prompt"]},
        {"role": "assistant", "content": record["response"]},
    ]
