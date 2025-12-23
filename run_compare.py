#!/usr/bin/env python3
import argparse
import os
import subprocess
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.monitor import load_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PPO training for CNN and ViT and generate diagnostic plots."
    )
    parser.add_argument("--game", default="ALE/Breakout-v5", help="Atari Gymnasium env id.")
    parser.add_argument("--timesteps", type=int, default=10_000_000, help="Timesteps per run.")
    parser.add_argument("--logdir", default="runs", help="Root directory for logs and plots.")
    parser.add_argument("--n-envs", type=int, default=128, help="Number of parallel environments.")
    parser.add_argument(
        "--vec-env",
        choices=["dummy", "subproc"],
        default="dummy",
        help="Vectorized env type (subproc uses multiprocessing).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device for SB3 (e.g., auto, cpu, mps).",
    )
    parser.add_argument("--plot-window", type=int, default=100, help="Rolling window for plots.")
    return parser.parse_args()


def rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    if len(x) < win:
        return np.array([])
    kernel = np.ones(win) / win
    return np.convolve(x, kernel, mode="valid")


def plot_run(monitor_dir: str, out_dir: str, window: int) -> dict:
    results = load_results(monitor_dir)
    if results.empty:
        raise RuntimeError(f"No monitor data found in {monitor_dir}")

    timesteps = results["l"].cumsum().to_numpy()
    rewards = results["r"].to_numpy()
    ep_lengths = results["l"].to_numpy()

    reward_ma = rolling_mean(rewards, window)
    length_ma = rolling_mean(ep_lengths, window)
    ts_ma = timesteps[window - 1 :] if len(reward_ma) else np.array([])

    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(timesteps, rewards, alpha=0.3, label="episode reward")
    if len(reward_ma):
        ax[0].plot(ts_ma, reward_ma, label=f"reward MA({window})", linewidth=2)
    ax[0].set_ylabel("reward")
    ax[0].legend()

    ax[1].plot(timesteps, ep_lengths, alpha=0.3, label="episode length")
    if len(length_ma):
        ax[1].plot(ts_ma, length_ma, label=f"length MA({window})", linewidth=2)
    ax[1].set_xlabel("timesteps")
    ax[1].set_ylabel("length")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_plots.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(rewards, bins=30, alpha=0.8)
    ax.set_title("Reward distribution")
    ax.set_xlabel("reward")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "reward_hist.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rewards, alpha=0.3, label="episode reward")
    if len(reward_ma):
        ax.plot(np.arange(window - 1, window - 1 + len(reward_ma)), reward_ma, label="reward MA")
    ax.set_xlabel("episode")
    ax.set_ylabel("reward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "reward_vs_episode.png"), dpi=150)
    plt.close(fig)

    if "t" in results.columns:
        times = results["t"].to_numpy()
        hours = times / 3600.0
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(hours, rewards, alpha=0.3, label="episode reward")
        ax.set_xlabel("hours")
        ax.set_ylabel("reward")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "reward_vs_time.png"), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(hours, ep_lengths, alpha=0.3, label="episode length")
        ax.set_xlabel("hours")
        ax.set_ylabel("length")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "length_vs_time.png"), dpi=150)
        plt.close(fig)

    return {
        "timesteps": timesteps,
        "rewards": rewards,
        "reward_ma": reward_ma,
        "ts_ma": ts_ma,
    }


def get_new_run_dir(logdir: str, before: set[str]) -> str:
    after = set(os.listdir(logdir)) if os.path.isdir(logdir) else set()
    new_dirs = [d for d in after - before if os.path.isdir(os.path.join(logdir, d))]
    if not new_dirs:
        raise RuntimeError("No new run directory found after training.")
    new_dirs.sort(key=lambda d: os.path.getmtime(os.path.join(logdir, d)))
    return os.path.join(logdir, new_dirs[-1])


def run_training(args: argparse.Namespace, arch: str) -> str:
    os.makedirs(args.logdir, exist_ok=True)
    before = set(os.listdir(args.logdir))
    cmd = [
        "python",
        "train_atari_sb3.py",
        "--game",
        args.game,
        "--timesteps",
        str(args.timesteps),
        "--logdir",
        args.logdir,
        "--n-envs",
        str(args.n_envs),
        "--vec-env",
        args.vec_env,
        "--device",
        args.device,
        "--arch",
        arch,
        "--plot-window",
        str(args.plot_window),
    ]
    subprocess.run(cmd, check=True)
    return get_new_run_dir(args.logdir, before)


def plot_comparison(compare_dir: str, curves: dict, window: int) -> None:
    os.makedirs(compare_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, data in curves.items():
        ts_ma = data["ts_ma"]
        reward_ma = data["reward_ma"]
        if len(reward_ma):
            ax.plot(ts_ma, reward_ma, label=f"{label} MA({window})")
        else:
            ax.plot(data["timesteps"], data["rewards"], alpha=0.3, label=label)
    ax.set_xlabel("timesteps")
    ax.set_ylabel("reward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(compare_dir, "compare_rewards.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    compare_dir = os.path.join(args.logdir, f"compare_{timestamp}")

    curves = {}
    for arch in ("cnn", "vit"):
        run_dir = run_training(args, arch)
        monitor_dir = os.path.join(run_dir, "monitor")
        plots_dir = os.path.join(run_dir, "plots")
        curves[arch] = plot_run(monitor_dir, plots_dir, args.plot_window)

    plot_comparison(compare_dir, curves, args.plot_window)
    print(f"Saved comparison plots to {compare_dir}")


if __name__ == "__main__":
    main()
