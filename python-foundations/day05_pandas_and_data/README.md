# Day 5 · pandas for dplyr users, and JSONL datasets

**Goal:** analyse experiment logs the way you would with the tidyverse, and prepare the prompt/response records that SFT datasets are made of.

**Plan (60 min):** 10 min notes · 40 min `ex05.py` · 10 min self-check + `python progress.py 5`.

Data in this folder: `runs.csv` (12 fake training runs: 2 models × 2 learning rates × 3 seeds, reward logged every 100 steps, shuffled, 3 missing values) and `sft_sample.jsonl` (8 messy prompt/response records).

## 1. dplyr → pandas

| tidyverse | pandas (`import pandas as pd`) |
|---|---|
| `read_csv("f.csv")` | `pd.read_csv("f.csv")` |
| `filter(df, x > 0, !is.na(y))` | `df[(df.x > 0) & df.y.notna()]` or `df.query("x > 0")` |
| `select(df, a, b)` | `df[["a", "b"]]` |
| `mutate(df, z = x / y)` | `df.assign(z=df.x / df.y)` or `df["z"] = ...` (in place!) |
| `arrange(df, a, desc(b))` | `df.sort_values(["a", "b"], ascending=[True, False])` |
| `group_by(g) \|> summarise(m = mean(x))` | `df.groupby("g").agg(m=("x", "mean")).reset_index()` |
| `group_by(g) \|> mutate(z = x - mean(x))` | `df["z"] = df.x - df.groupby("g").x.transform("mean")` |
| `slice_max(x)` per group | `df.loc[df.groupby("g").x.idxmax()]` |
| `pivot_wider` / `pivot_longer` | `df.pivot(...)` / `df.melt(...)` |
| `left_join(a, b, by = "k")` | `a.merge(b, on="k", how="left")` |
| `df \|> f() \|> g()` | method chaining in parentheses: `(df.f().g())` |
| `nrow`, `ncol`, `glimpse` | `len(df)`, `df.shape`, `df.info()`, `df.head()` |

## 2. Three pandas habits that differ from R

1. **The index.** Every DataFrame has a row index (row names on steroids). After `groupby` or filtering it can be a MultiIndex or have gaps. When in doubt, `.reset_index(drop=True)`.
2. **`&`, `|`, `~` with parentheses**, not `and`/`or`/`!`: `df[(df.a > 0) & (df.b < 1)]`.
3. **Copies vs views.** `sub = df[df.x > 0]; sub["y"] = 1` gives a `SettingWithCopyWarning` in older pandas. Use `.copy()` or `.assign`. Pandas 3 uses copy-on-write by default, which behaves like R.

## 3. JSONL: the format of LLM datasets

One JSON object per line. Every SFT/DPO dataset you'll touch is JSONL or Parquet with records like `{"prompt": ..., "response": ...}` (SFT), `{"prompt", "chosen", "rejected"}` (DPO), or `{"messages": [{"role": "user", "content": ...}, ...]}` (conversational). `json.loads` gives you a dict per line. HF `datasets` (Day 10+) wraps the same idea with `map`/`filter`.

Cleaning (trimming, dropping empties and duplicates) is unglamorous and matters a lot. Both reference books stress that data quality dominates post-training results.

## Exercises (`ex05.py`)

`load_runs`, `final_reward`, `summarize`, `add_smoothed` (grouped rolling mean), `to_wide`, `load_sft_jsonl`, `to_messages`.

**Optional (5 min):** plot reward curves with `to_wide(runs).plot()` (needs `matplotlib`). That's the pandas equivalent of a quick `ggplot(...) + geom_line()`.

## Self-check

1. Translate: `df |> group_by(model) |> summarise(best = max(reward), n = n())`.
2. Why did `test_to_wide` expect 3 NaNs even though `load_runs` dropped NaN rows?
3. What goes wrong if you compute the rolling mean *without* grouping by run?
4. Which record format would you use for a preference dataset, and what fields does it need?

**Connects to:** logging/analysing your own experiments; SFT data prep (Day 11); DPO data (Day 12).
