# Python Foundations for RL and LLM Post-Training (Phase 1)

A 12-session, one-hour-a-day course for someone who is fluent in R and research-level in RL/post-training, but new-ish to Python. It goes from "Python for R users" to writing SFT, DPO and GRPO losses yourself in PyTorch. Phase 2 will be generated from how this phase goes (see *Adaptivity* below).

## Schedule (2 weeks)

12 sessions plus 2 buffer days for catching up or repeating a day that felt shaky.

| Day | Topic | You'll build | Folder |
|---|---|---|---|
| 1 | Python for R users | indexing, dicts, comprehensions, reference semantics | `day01_python_for_r_users` |
| 2 | Functions, iteration, errors | generators, closures, `**kwargs` configs, discounted returns | `day02_functions_and_iteration` |
| 3 | Classes and dataclasses | `TrainConfig`, Welford stats, replay buffer, LR schedules | `day03_classes_and_dataclasses` |
| 4 | NumPy | stable softmax/logsumexp, broadcasting, gather, masked mean | `day04_numpy` |
| 5 | pandas and JSONL data | experiment-log analysis, SFT data cleaning, chat messages | `day05_pandas_and_data` |
| 6 | **Week-1 project:** bandits | ε-greedy, UCB, gradient bandit, regret | `day06_project_bandits` |
| 7 | PyTorch I: tensors, autograd | manual and `optim` linear regression, `detach`, log-prob/entropy | `day07_pytorch_tensors_autograd` |
| 8 | PyTorch II: training loop | `nn.Module`, `Dataset`/`DataLoader`, clipping, eval, checkpoints | `day08_pytorch_training_loop` |
| 9 | RL: env API + REINFORCE | Gymnasium-style env, policy net, baseline | `day09_rl_policy_gradient` |
| 10 | Tokens and log-probs | chat template, padding, causal shift, log π(y\|x), decoding | `day10_tokens_and_logprobs` |
| 11 | SFT from scratch | char tokenizer, prompt masking (−100), collate, train a tiny LM | `day11_sft_from_scratch` |
| 12 | DPO and GRPO | DPO loss, group advantages, PPO-clip, k3 KL, toy training | `day12_dpo_and_grpo` |

Suggested calendar: Days 1–6 in week 1, Days 7–12 in week 2, with a buffer day after Day 6 and after Day 12.

## Setup (once, ~10 min)

```bash
git clone https://github.com/tomishay/llm-course && cd llm-course/python-foundations
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # torch CPU is enough for the whole phase
```

Use VS Code (Python extension) or Jupyter for editing, and `ipython` as your "R console". `transformers` is only needed for the optional `try_it.py` on Day 10.

## How each day works (60 minutes)

1. **Read** the day's `README.md` (10–15 min). Try the snippets in ipython.
2. **Code** the stubs in `exNN.py` (35–40 min). Every function has a docstring saying what to return, and some have `# Hint:` lines. Run the tests as you go:
   ```bash
   pytest day04_numpy                 # all of today's tests
   pytest day04_numpy -k softmax      # just one
   ```
3. **Self-check and log** (10 min). Answer the README's self-check questions, then run
   ```bash
   python progress.py 4
   ```
   It runs the tests, records how many passed, and asks for minutes spent, confidence (1–5), whether you peeked, and one line on what was hard. Everything goes to `progress.json`.

Stuck for more than 10 minutes on one function? Read `solNN.py` for that function only, close it, and write it yourself. Then answer "y" to "peeked". That's useful signal, not a failure. `SOLUTIONS=1 pytest dayNN_*` runs the tests against the reference solutions.

## Adaptivity: how Phase 2 is generated

Commit `progress.json` (and push) at the end of each week. When you ask for Phase 2, it will be built from:

- **pass rates and failed test names** → which concepts need another round,
- **minutes vs. 60** → pacing and session size,
- **confidence and "peeked"** → where to add scaffolding or remove it,
- **your notes and the Day 6 / Day 12 self-assessments** → which track to take next (TRL with real models, RL environments + PPO, LLM application engineering, or research-code skills).

## Relation to the reference material

Terminology follows the two reference books in this project (Burtenshaw's *Post-Training AI*: SFT → preference learning → RL with verifiable rewards and environments; Chip Huyen's *AI Engineering*: datasets, evaluation, application building) and the [smol-course](https://github.com/huggingface/smol-course) units (instruction tuning, chat templates, DPO, evaluation), which are the natural next step.

## Maintainer notes

`exNN.py` files are generated from `solNN.py` by `python tools/make_exercises.py`: every function body is replaced by its docstring, its `# Hint:` lines and `raise NotImplementedError`, except functions marked `PROVIDED`. Edit the solution, then regenerate.
