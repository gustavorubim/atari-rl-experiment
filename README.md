# Atari RL with Stable-Baselines3

A research experiment comparing CNN and lightweight ViT policy encoders with Stable-Baselines3 **PPO** on Atari. The scripts generate TensorBoard logs and diagnostic plots; they do not include an independently reproduced benchmark table.

## Environment setup (macOS, uv)

Create and activate a virtual environment with uv, then install dependencies:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install "stable-baselines3[extra]" "gymnasium[atari]" ale-py matplotlib
```

Note: Atari ROMs are required for most environments. If you run into ROM errors, use the `ale-py` ROM tooling or Gymnasium helpers. The script imports `ale-py` to register the `ALE/` namespace.

## Quick start

Use Python 3 and the environment above. To check the CLI without downloading Atari ROMs or running training:

```bash
python train_atari_sb3.py --help
python run_compare.py --help
```

Set the seed explicitly for comparable training runs (default 42); report games, timesteps, policy architecture, device and package versions. The comparison script can require substantial runtime.

## Usage

Train with defaults (Gymnasium ALE v5 ids):

```bash
python train_atari_sb3.py
```

Select a different game and timesteps:

```bash
python train_atari_sb3.py --game ALE/Breakout-v5 --timesteps 500000
```

Tune env count and plot smoothing:

```bash
python train_atari_sb3.py --n-envs 8 --plot-window 50
```

Compare default CNN vs ViT-style encoder:

```bash
python train_atari_sb3.py --arch cnn
python train_atari_sb3.py --arch vit
```

The ViT configuration is sized to roughly match the parameter count of the default CNN policy.

## CNN vs ViT sweep

Run both architectures for 5M timesteps each and generate extra plots:

```bash
python run_compare.py --timesteps 5000000
```

This creates per-run plots under each run directory plus a comparison plot in `runs/compare_<timestamp>/compare_rewards.png`.

Use multiprocessing vectorization and MPS (Apple GPU) acceleration:

```bash
python train_atari_sb3.py --vec-env subproc --n-envs 32 --device mps --arch cnn
python train_atari_sb3.py --vec-env subproc --n-envs 32 --device mps --arch vit
```

Notes:
- `--vec-env subproc` can speed up environment stepping but uses more CPU.
- MPS only accelerates the neural network; environment simulation stays on CPU.

## Outputs

Each run writes to a timestamped folder under `runs/`:

```
runs/
  <game>_<timestamp>/
    tb/        # TensorBoard logs
    monitor/   # Monitor CSVs
    plots/     # training_plots.png
    ppo_<arch>_atari.zip  # saved PPO model
```

## TensorBoard

```bash
tensorboard --logdir runs
```

Open the URL that TensorBoard prints in your browser.

## Data and reuse

Atari game ROMs and emulator components have their own licensing requirements; obtain ROMs through legitimate means. No repository-wide license is declared; contact the rights holders before reuse or redistribution.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
