"""
Validation script for Phase 1.

Loads a saved model and tests it against fresh arithmetic problems.

Usage:
  python3 validate.py --model models/phase1/phase1_final
  python3 validate.py --model models/phase1/best_model --episodes 50
"""

from __future__ import annotations
import argparse
import logging
import os
import sys
from datetime import datetime

from stable_baselines3 import PPO

from envs.phase1 import ArithmeticEnv

LOG_DIR = "models/phase1/validation"


def _setup_logger(log_path: str) -> logging.Logger:
    os.makedirs(log_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = os.path.join(log_path, f"validation_{timestamp}.log")

    logger = logging.getLogger("validation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_file)
    fh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    logger.info(f"[Validation] Log saved to {log_file}\n")
    return logger


def validate(model_path: str, n_episodes: int = 50, max_depth: int = 3):
    logger = _setup_logger(LOG_DIR)

    logger.info("=" * 60)
    logger.info("PHASE 1 — AGENT VALIDATION")
    logger.info(f"Date      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Model     : {model_path}")
    logger.info(f"Episodes  : {n_episodes}")
    logger.info(f"Max depth : {max_depth}")
    logger.info("=" * 60)

    model = PPO.load(model_path)
    env   = ArithmeticEnv(max_depth=max_depth)

    solved       = 0
    failed       = 0
    total_steps  = []
    total_rewards = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        initial_tokens = list(env._tokens)
        target_tokens  = list(env._target)
        steps_log      = []
        ep_reward      = 0.0
        done           = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            prev_tokens = list(env._tokens)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            steps_log.append((prev_tokens, action.tolist(), list(env._tokens), reward, info))
            done = terminated or truncated

        ep_solved = terminated and reward > 5.0
        if ep_solved:
            solved += 1
        else:
            failed += 1
        total_steps.append(len(steps_log))
        total_rewards.append(ep_reward)

        status = "SOLVED ✓" if ep_solved else "FAILED ✗"
        logger.info(f"\nEpisode {ep + 1:3d} [{status}]")
        logger.info(f"  Problem : {' '.join(initial_tokens)}")
        logger.info(f"  Target  : {' '.join(target_tokens)}")
        for i, (before, act, after, r, info) in enumerate(steps_log):
            reason = f"  <- {info['reason']}" if r < 0 and "reason" in info else ""
            logger.info(
                f"  Step {i+1:2d} | idx={act[0]:2d} rule={act[1]} | "
                f"{' '.join(before):35s} -> {' '.join(after):35s} | "
                f"r={r:+.1f}{reason}"
            )
        logger.info(f"  Reward: {ep_reward:.2f}  |  Steps: {len(steps_log)}")

    # ── summary ──────────────────────────────────────────────────────────────
    solve_rate  = solved / n_episodes
    mean_reward = sum(total_rewards) / n_episodes
    mean_steps  = sum(total_steps) / n_episodes
    mean_steps_solved = (
        sum(s for s, r in zip(total_steps, total_rewards) if r > 5.0) / solved
        if solved > 0 else float("nan")
    )

    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Solve rate          : {solved}/{n_episodes} ({100*solve_rate:.1f}%)")
    logger.info(f"Mean reward         : {mean_reward:.2f}")
    logger.info(f"Mean steps (all)    : {mean_steps:.1f}")
    logger.info(f"Mean steps (solved) : {mean_steps_solved:.1f}")
    logger.info("=" * 60 + "\n")

    return solve_rate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    type=str, required=True,
                        help="Path to saved model (without .zip)")
    parser.add_argument("--episodes", type=int, default=50,
                        help="Number of validation episodes")
    parser.add_argument("--depth",    type=int, default=3,
                        help="Max expression depth (1=easy, 3=full)")
    args = parser.parse_args()

    validate(args.model, n_episodes=args.episodes, max_depth=args.depth)
