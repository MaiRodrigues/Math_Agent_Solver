"""
Unified training script.

Usage:
  python train.py --phase 1 [--timesteps 200000] [--save-path models/phase1]
  python train.py --phase 2 [--timesteps 500000]
  python train.py --phase 3 [--timesteps 1000000]

Phase 1: PPO  + MlpEmbeddingPolicy
Phase 2: MaskablePPO + MlpEmbeddingPolicy  (action masking)
Phase 3: MaskablePPO + TransformerPolicy   (action masking + transformer)
"""

from __future__ import annotations
import argparse
import os
import sys
import logging
from datetime import datetime

# Add project dir to path so imports work when called from elsewhere
sys.path.insert(0, os.path.dirname(__file__))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

try:
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.utils import get_action_masks
    _HAS_MASKABLE = True
except ImportError:
    _HAS_MASKABLE = False

from envs.phase1 import ArithmeticEnv
from envs.phase2 import AlgebraEnv
from envs.phase3 import CalculusEnv
from agents.networks import MlpEmbeddingPolicy, TransformerPolicy


def _check_maskable():
    if not _HAS_MASKABLE:
        raise ImportError(
            "sb3-contrib is required for phases 2 & 3.\n"
            "Install with:  pip install sb3-contrib"
        )


def train_phase1(timesteps: int, save_path: str, n_envs: int = 4):
    env = make_vec_env(ArithmeticEnv, n_envs=n_envs)
    eval_env = ArithmeticEnv()

    model = PPO(
        MlpEmbeddingPolicy,
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,
        tensorboard_log=os.path.join(save_path, "tb_logs"),
    )

    callbacks = [
        EvalCallback(eval_env, best_model_save_path=save_path,
                     log_path=save_path, eval_freq=5000,
                     deterministic=True, render=False),
        CheckpointCallback(save_freq=20000, save_path=save_path,
                           name_prefix="phase1_ckpt"),
    ]

    model.learn(total_timesteps=timesteps, callback=callbacks)
    model.save(os.path.join(save_path, "phase1_final"))
    print(f"[Phase 1] Saved to {save_path}/phase1_final")
    return model


def train_phase2(timesteps: int, save_path: str, n_envs: int = 4):
    _check_maskable()
    env = make_vec_env(AlgebraEnv, n_envs=n_envs)
    eval_env = AlgebraEnv()

    model = MaskablePPO(
        MlpEmbeddingPolicy,
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,
        tensorboard_log=os.path.join(save_path, "tb_logs"),
    )

    callbacks = [
        CheckpointCallback(save_freq=20000, save_path=save_path,
                           name_prefix="phase2_ckpt"),
    ]

    model.learn(total_timesteps=timesteps, callback=callbacks)
    model.save(os.path.join(save_path, "phase2_final"))
    print(f"[Phase 2] Saved to {save_path}/phase2_final")
    return model


def train_phase3(timesteps: int, save_path: str, n_envs: int = 2):
    _check_maskable()
    env = make_vec_env(CalculusEnv, n_envs=n_envs)
    eval_env = CalculusEnv()

    model = MaskablePPO(
        TransformerPolicy,
        env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=256,
        batch_size=32,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.02,
        tensorboard_log=os.path.join(save_path, "tb_logs"),
    )

    callbacks = [
        CheckpointCallback(save_freq=20000, save_path=save_path,
                           name_prefix="phase3_ckpt"),
    ]

    model.learn(total_timesteps=timesteps, callback=callbacks)
    model.save(os.path.join(save_path, "phase3_final"))
    print(f"[Phase 3] Saved to {save_path}/phase3_final")
    return model


def evaluate(model, env_class, n_episodes: int = 20):
    """Quick evaluation loop — returns mean reward and solve rate."""
    from stable_baselines3.common.evaluation import evaluate_policy
    env = env_class()
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=n_episodes)
    print(f"Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
    return mean_reward, std_reward


def _setup_eval_logger(log_path: str) -> logging.Logger:
    os.makedirs(log_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = os.path.join(log_path, f"eval_phase1_{timestamp}.log")

    logger = logging.getLogger("eval_phase1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # file handler — full detail
    fh = logging.FileHandler(log_file)
    fh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)

    # console handler — same output
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    print(f"[Eval] Logging to {log_file}")
    return logger


def evaluate_phase1(model, n_episodes: int = 20, log_path: str = "models/phase1"):
    """
    Detailed evaluation for Phase 1.
    Prints step-by-step agent moves to stdout and saves them to a timestamped log file.
    """
    env    = ArithmeticEnv()
    logger = _setup_eval_logger(log_path)
    solved = 0
    total_steps   = []
    total_rewards = []

    logger.info("\n" + "=" * 60)
    logger.info("PHASE 1 EVALUATION")
    logger.info(f"Date     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Episodes : {n_episodes}")
    logger.info("=" * 60)

    for ep in range(n_episodes):
        obs, _ = env.reset()
        initial_tokens = list(env._tokens)
        target_tokens  = list(env._target)
        steps_log = []
        ep_reward = 0.0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            prev_tokens = list(env._tokens)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            steps_log.append((prev_tokens, action.tolist(), list(env._tokens), reward))
            done = terminated or truncated

        ep_solved = terminated and reward > 5.0
        if ep_solved:
            solved += 1
        total_steps.append(len(steps_log))
        total_rewards.append(ep_reward)

        status = "SOLVED ✓" if ep_solved else "FAILED ✗"
        logger.info(f"\nEpisode {ep + 1:2d} [{status}]")
        logger.info(f"  Problem : {' '.join(initial_tokens)}")
        logger.info(f"  Target  : {' '.join(target_tokens)}")
        for i, (before, act, after, r) in enumerate(steps_log):
            logger.info(
                f"  Step {i+1:2d} | idx={act[0]:2d} rule={act[1]} | "
                f"{' '.join(before):30s} -> {' '.join(after):30s} | r={r:+.1f}"
            )
        logger.info(f"  Total reward: {ep_reward:.2f}  |  Steps: {len(steps_log)}")

    solve_rate = solved / n_episodes
    logger.info("\n" + "=" * 60)
    logger.info(f"Solve rate   : {solved}/{n_episodes} ({100*solve_rate:.0f}%)")
    logger.info(f"Mean reward  : {sum(total_rewards)/n_episodes:.2f}")
    logger.info(f"Mean steps   : {sum(total_steps)/n_episodes:.1f}")
    logger.info("=" * 60 + "\n")
    return solve_rate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase",      type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--timesteps",  type=int, default=200_000)
    parser.add_argument("--save-path",  type=str, default=None)
    parser.add_argument("--n-envs",     type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()

    base = args.save_path or f"models/phase{args.phase}"
    os.makedirs(base, exist_ok=True)

    dispatch = {
        1: (train_phase1, ArithmeticEnv),
        2: (train_phase2, AlgebraEnv),
        3: (train_phase3, CalculusEnv),
    }
    train_fn, env_class = dispatch[args.phase]

    if args.phase == 3:
        model = train_fn(args.timesteps, base, n_envs=min(args.n_envs, 2))
    else:
        model = train_fn(args.timesteps, base, n_envs=args.n_envs)

    if args.phase == 1:
        evaluate_phase1(model, n_episodes=args.eval_episodes, log_path=base)
    else:
        evaluate(model, env_class, n_episodes=args.eval_episodes)
