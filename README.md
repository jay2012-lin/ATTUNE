# ATTUNE

Code for **"When Does Skill Evolution Help? Policy–Skill Compatibility in Self-Improving GUI Agents"**.

ATTUNE is a recursive self-improvement framework for small GUI agents (Qwen3.5-4B / 9B). Each round has three parts:

1. **Teacher-rescued verified experience.** The student collects trajectories. A frozen 27B teacher retries only the tasks the student failed. Only trajectories that the environment verifies as successful are kept.
2. **Skill re-distillation.** The 27B writer rewrites the whole skill library from all verified successes and failures collected so far. This covers contrastive skills, the mobile navigation graph and game rule cards.
3. **Compatibility-aware recursion.** The student is trained with the new library in every prompt: SFT plus replay, completion-claim calibration, calibrated on-policy distillation, 3 seeds and a LoRA soup. A validation gate decides whether the round is accepted.

At deployment, only the student and its frozen library are used.

## Layout

| Path | Content |
|---|---|
| `scripts/v6_chain.sh` | Main entry point: runs rounds `R0..R1` end to end |
| `scripts/v6.py` | Round steps: task sampling, student and teacher rollouts, scoring, claim calibration, training-set build |
| `scripts/veritas_lib.py`, `veritas_nav.py`, `veritas_struct.py` | Skill re-distillation: contrastive writer, navigation graph, game rule cards |
| `scripts/kto_worker.py`, `vc_opd.py`, `veritas_soup.py` | LoRA training (SFT / unlikelihood / OPD), OPD calibration, SVD LoRA soup |
| `scripts/prism8_eval.py`, `v6_test.sh`, `veritas_test_table.py` | Validation and test evaluation, result table |
| `scripts/run_skillrl.py`, `run_skillmaster.py` | Cold start of the initial policy `s0` |
| `scripts/*_pool.sh`, `web_env.sh`, `osworld_server.py` | Environment servers (AndroidWorld, OSWorld, WebArena, games, MobileWorld) |
| `rsigui/` | Agent, environments, skill retrieval, shared training loop |
| `splits/`, `configs/` | Task splits and run configurations |
| `docker/` | Dockerfiles of the environment images |

Internal names: `veritas` / `v6` refer to ATTUNE.

## Requirements

- Linux with 8 × 80 GB GPUs. The GPU ids are set inside the shell scripts; edit them for your machine.
- Docker, for AndroidWorld, MobileWorld, OSWorld and WebArena-Verified.
- The models `Qwen3.5-4B`, `Qwen3.5-9B` and `Qwen3.8-27B`, all in one directory.

The scripts expect these Python environments under `envs/`:

| Environment | Used for | Install |
|---|---|---|
| `envs/venv/train` (Python 3.12) | Rollouts, training, evaluation | `pip install -r requirements-train.txt` |
| `vllm` (any location) | Model serving | `pip install -r requirements-vllm.txt` |
| `envs/conda/balrog312` | BabaIsAI / Crafter / MiniHack servers | `pip install -r requirements-games.txt`, plus [BALROG](https://github.com/balrog-ai/BALROG) |
| `envs/venv/web` | WebArena browser servers | `pip install -r requirements-web.txt && playwright install chromium` |
| `envs/conda/osworld312` | OSWorld servers | see [OSWorld](https://github.com/xlang-ai/OSWorld) |

Set these environment variables before running anything:

```bash
export ATTUNE_ROOT=$PWD          # repository root
export MODEL_DIR=/path/to/models # contains Qwen3.5-4B, Qwen3.5-9B, Qwen3.8-27B
export VLLM=/path/to/vllm        # vllm executable
```

## Run

### 1. Start the environments

```bash
bash scripts/aw_pool.sh 0 21                          # AndroidWorld, ports 15000-15021
bash scripts/osworld_pool.sh start 0 19               # OSWorld, ports 18000-18019
bash scripts/games_pool.sh start crafter 20 16000
bash scripts/games_pool.sh start babaisai 20 16050
bash scripts/games_pool.sh start minihack 8 16100
bash scripts/web_env.sh all && bash scripts/web_pool.sh shopping 8   # WebArena sites + browsers
```

Build the images first from `docker/` on top of the official benchmark images.

### 2. Cold start (initial policy `s0`)

```bash
envs/venv/train/bin/python scripts/run_skillrl.py --config configs/coldstart_4b_skillrl.json \
    --run-dir runs/baselines_rsi_4b/skillrl --train-gpus 4,5
envs/venv/train/bin/python scripts/run_skillmaster.py --config configs/coldstart_4b_skillmaster.json \
    --run-dir runs/baselines_rsi_4b/skillmaster --train-gpus 4,5
```

You only need the cold-start adapter `runs/baselines_rsi_4b/skillmaster/adapters/sft_review/policy`. Stop the run once this adapter has been written.

### 3. Recursive self-improvement (4 rounds)

```bash
bash scripts/v6_chain.sh 1 4        # log: envs/logs/v6_chain.log, ends with V6_CHAIN_DONE
```

Outputs go to `runs/veritas6/`:

| Path | Content |
|---|---|
| `eps/` | Verified trajectories |
| `lib{r}f/` | Skill library of round r |
| `adapters/s{r}/` | Student of round r |
| `eval/` | Validation results |

The lines starting with `V6CURVE` in the log give the validation scores of each round.

### 4. Validation gate and test

The gate selects the last round whose IID and OOD validation scores are not lower than those of the previous round. Use that round for the single test run:

```bash
SEL=4 bash scripts/v6_test.sh       # test s4 with lib4f -> runs/veritas6/test/s4_lib4f/table.txt
```

### 9B student

Cold start with `configs/coldstart_9b_skillrl.json` and `configs/coldstart_9b_skillmaster.json`. Use the run directories `runs/baselines_rsi/skillrl` and `runs/baselines_rsi/skillmaster`. Then:

```bash
bash scripts/v6_9b_chain.sh 1 4     # runs/veritas6_9b
SEL=3 bash scripts/v6_9b_test.sh    # round chosen by the validation gate
```
