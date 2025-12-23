#!/usr/bin/env python3
import argparse
import os
from datetime import datetime

# Register ALE environments on import (needed for SubprocVecEnv spawn on macOS).
try:
    import ale_py  # noqa: F401
except ImportError:
    ale_py = None

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.monitor import load_results
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Stable-Baselines3 agent on an Atari game with plots and TensorBoard logging."
    )
    parser.add_argument("--game", default="ALE/Breakout-v5", help="Atari Gymnasium env id.")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total training timesteps.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument("--logdir", default="runs", help="Root directory for logs and plots.")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments.")
    parser.add_argument(
        "--vec-env",
        choices=["dummy", "subproc"],
        default="dummy",
        help="Vectorized env type (subproc uses multiprocessing).",
    )
    parser.add_argument(
        "--arch",
        choices=["cnn", "vit"],
        default="cnn",
        help="Policy architecture: default CNN or a lightweight ViT.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device for SB3 (e.g., auto, cpu, mps).",
    )
    parser.add_argument("--plot-window", type=int, default=100, help="Rolling window for plots.")
    return parser.parse_args()


def plot_training(monitor_dir: str, out_dir: str, window: int) -> None:
    results = load_results(monitor_dir)
    if results.empty:
        raise RuntimeError(f"No monitor data found in {monitor_dir}")

    timesteps = results["l"].cumsum()
    rewards = results["r"]
    ep_lengths = results["l"]

    def rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
        if len(x) < win:
            return np.array([])
        kernel = np.ones(win) / win
        return np.convolve(x, kernel, mode="valid")

    reward_ma = rolling_mean(rewards.to_numpy(), window)
    len_ma = rolling_mean(ep_lengths.to_numpy(), window)
    ts_ma = timesteps.to_numpy()[window - 1 :] if len(reward_ma) else np.array([])

    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(timesteps, rewards, alpha=0.3, label="episode reward")
    if len(reward_ma):
        ax[0].plot(ts_ma, reward_ma, label=f"reward MA({window})", linewidth=2)
    ax[0].set_ylabel("reward")
    ax[0].legend()

    ax[1].plot(timesteps, ep_lengths, alpha=0.3, label="episode length")
    if len(len_ma):
        ax[1].plot(ts_ma, len_ma, label=f"length MA({window})", linewidth=2)
    ax[1].set_xlabel("timesteps")
    ax[1].set_ylabel("length")
    ax[1].legend()

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "training_plots.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plots to {out_path}")


def resolve_env_id(env_id: str) -> str:
    try:
        import gymnasium as gym
    except ImportError as exc:
        raise RuntimeError("Gymnasium is required to validate the environment id.") from exc
    if ale_py is None:
        raise RuntimeError(
            "ale-py is required for Atari environments. Install gymnasium[atari] and ale-py."
        )

    try:
        gym.spec(env_id)
        return env_id
    except Exception:
        # Map common legacy ids to Gymnasium v5 ALE ids.
        legacy_map = {
            "PongNoFrameskip-v4": "ALE/Pong-v5",
            "BreakoutNoFrameskip-v4": "ALE/Breakout-v5",
            "SpaceInvadersNoFrameskip-v4": "ALE/SpaceInvaders-v5",
        }
        if env_id in legacy_map:
            return legacy_map[env_id]
        raise


class SimpleViTFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space,
        features_dim: int = 512,
        patch_size: int = 7,
        embed_dim: int = 176,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(observation_space, features_dim)
        n_channels, height, width = observation_space.shape
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError("patch_size must evenly divide the observation height and width.")

        self.patch_embed = nn.Conv2d(
            n_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        num_patches = (height // patch_size) * (width // patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, features_dim)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.dtype == torch.uint8:
            observations = observations.float() / 255.0
        x = self.patch_embed(observations)
        x = x.flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.transformer(x)
        x = self.norm(x[:, 0])
        return self.proj(x)


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_game = args.game.replace("/", "_")
    run_dir = os.path.join(args.logdir, f"{safe_game}_{timestamp}")
    tb_dir = os.path.join(run_dir, "tb")
    monitor_dir = os.path.join(run_dir, "monitor")
    plots_dir = os.path.join(run_dir, "plots")

    os.makedirs(monitor_dir, exist_ok=True)

    env_id = resolve_env_id(args.game)
    vec_env_cls = SubprocVecEnv if args.vec_env == "subproc" else None
    vec_env_kwargs = {"start_method": "spawn"} if args.vec_env == "subproc" else None
    env = make_atari_env(
        env_id,
        n_envs=args.n_envs,
        seed=args.seed,
        monitor_dir=monitor_dir,
        vec_env_cls=vec_env_cls,
        vec_env_kwargs=vec_env_kwargs,
    )
    env = VecFrameStack(env, n_stack=4)

    policy_kwargs = None
    if args.arch == "vit":
        policy_kwargs = {
            "features_extractor_class": SimpleViTFeaturesExtractor,
            "features_extractor_kwargs": {
                "features_dim": 512,
                "embed_dim": 176,
                "depth": 4,
                "num_heads": 4,
                "patch_size": 7,
            },
        }

    model = PPO(
        "CnnPolicy",
        env,
        learning_rate=2.5e-4,
        n_steps=128,
        batch_size=256,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.01,
        tensorboard_log=tb_dir,
        device=args.device,
        verbose=1,
        seed=args.seed,
        policy_kwargs=policy_kwargs,
    )

    model.learn(total_timesteps=args.timesteps, tb_log_name=f"ppo_{args.arch}")
    model.save(os.path.join(run_dir, f"ppo_{args.arch}_atari"))
    env.close()

    plot_training(monitor_dir, plots_dir, args.plot_window)


if __name__ == "__main__":
    main()
