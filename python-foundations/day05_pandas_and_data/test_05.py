import pathlib

import pandas as pd
import pytest

HERE = pathlib.Path(__file__).parent


@pytest.fixture(scope="module")
def runs(m):
    return m.load_runs(HERE / "runs.csv")


def test_load_runs(runs):
    assert len(runs) == 117
    assert runs["reward"].notna().all()
    assert list(runs.index) == list(range(117))
    assert runs.iloc[0][["run_id", "step"]].tolist() == ["r01", 0]
    assert runs.groupby("run_id")["step"].apply(lambda s: s.is_monotonic_increasing).all()


def test_final_reward(m, runs):
    fin = m.final_reward(runs)
    assert len(fin) == 12 and fin["run_id"].is_unique
    assert set(fin.columns) == set(runs.columns)
    row = runs[runs.run_id == "r07"]
    assert fin.set_index("run_id").loc["r07", "step"] == row["step"].max()


def test_summarize(m, runs):
    s = m.summarize(m.final_reward(runs))
    assert list(s.columns) == ["model", "lr", "mean_reward", "std_reward", "n_runs"]
    assert len(s) == 4
    assert s["mean_reward"].is_monotonic_decreasing
    assert s.iloc[0][["model", "lr"]].tolist() == ["smollm-360m", 1e-4]
    assert s["n_runs"].sum() == 12


def test_add_smoothed(m, runs):
    out = m.add_smoothed(runs, window=2)
    assert "reward_smooth" not in runs.columns, "don't modify the input"
    r = out[out.run_id == "r01"].reset_index(drop=True)
    assert r.loc[0, "reward_smooth"] == pytest.approx(r.loc[0, "reward"])
    assert r.loc[3, "reward_smooth"] == pytest.approx(r.loc[2:3, "reward"].mean())
    # smoothing must not leak across runs
    r2 = out[out.run_id == "r02"].reset_index(drop=True)
    assert r2.loc[0, "reward_smooth"] == pytest.approx(r2.loc[0, "reward"])


def test_to_wide(m, runs):
    w = m.to_wide(runs)
    assert w.shape == (10, 12)
    assert w.isna().sum().sum() == 3  # the 3 dropped rewards come back as NaN


def test_load_sft_jsonl(m):
    recs = m.load_sft_jsonl(HERE / "sft_sample.jsonl")
    assert len(recs) == 5
    assert recs[0] == {"prompt": "What is 2+2?", "response": "4"}
    assert all(r["prompt"] and r["response"] for r in recs)


def test_to_messages(m):
    rec = {"prompt": "Hi", "response": "Hello!"}
    assert m.to_messages(rec) == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    assert m.to_messages(rec, system="Be brief.")[0] == {"role": "system", "content": "Be brief."}
