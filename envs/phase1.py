"""
Phase 1: Arithmetic Simplification Environment
-----------------------------------------------
State:  fixed-length padded prefix token-id array
Action: MultiDiscrete([MAX_LEN, NUM_RULES])

Rules:
  0 – EVALUATE: replace a binary op whose both children are integer literals
      with its computed integer result.

Reward:
  -0.1 per step | -1.0 illegal action (episode ends) | +0.3*tokens_removed
  +10.0 solved  | -5.0 timeout
"""

from __future__ import annotations
import numpy as np
import sympy as sp
import gymnasium as gym
from gymnasium import spaces

from core.vocab import VOCAB_SIZE, TOKEN2ID, PAD, BINARY_OPS, encode
from core.prefix_utils import arity, count_tokens_in_subtree, tokens_to_sympy
from core.problem_gen import generate_arithmetic

MAX_LEN   = 32
NUM_RULES = 1
RULE_EVAL = 0
PAD_ID    = TOKEN2ID[PAD]


class ArithmeticEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, max_steps: int = 30, max_depth: int = 3):
        super().__init__()
        self.max_steps = max_steps
        self.max_depth = max_depth

        self.observation_space = spaces.Box(
            low=0, high=VOCAB_SIZE - 1, shape=(MAX_LEN,), dtype=np.int32,
        )
        self.action_space = spaces.MultiDiscrete([MAX_LEN, NUM_RULES])

        self._tokens: list[str] = []
        self._target: list[str] = []
        self._steps:  int = 0

    def _obs(self) -> np.ndarray:
        ids = encode(self._tokens)[:MAX_LEN]
        ids += [PAD_ID] * (MAX_LEN - len(ids))
        return np.array(ids, dtype=np.int32)

    def _is_solved(self) -> bool:
        try:
            current = tokens_to_sympy(self._tokens)
            target  = tokens_to_sympy(self._target)
            return sp.simplify(current - target) == 0
        except Exception:
            return False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._tokens, self._target = generate_arithmetic(self.max_depth)
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        idx, rule = int(action[0]), int(action[1])
        self._steps += 1
        reward = -0.1

        if idx >= len(self._tokens):
            return self._obs(), -1.0, True, False, {"reason": "index_oob"}

        tok = self._tokens[idx]

        if rule == RULE_EVAL:
            if tok not in BINARY_OPS:
                return self._obs(), -1.0, True, False, {"reason": "eval_on_non_op"}
            try:
                child1_len   = count_tokens_in_subtree(self._tokens, idx + 1)
                child2_start = idx + 1 + child1_len
                child2_len   = count_tokens_in_subtree(self._tokens, child2_start)
            except (IndexError, ValueError):
                return self._obs(), -1.0, True, False, {"reason": "malformed_tree"}

            child1_toks = self._tokens[idx + 1: idx + 1 + child1_len]
            child2_toks = self._tokens[child2_start: child2_start + child2_len]

            if arity(child1_toks[0]) != 0 or arity(child2_toks[0]) != 0:
                return self._obs(), -1.0, True, False, {"reason": "children_not_terminals"}

            try:
                c1, c2 = int(child1_toks[0]), int(child2_toks[0])
            except ValueError:
                return self._obs(), -1.0, True, False, {"reason": "children_not_integers"}

            result = {"+": c1 + c2, "-": c1 - c2, "*": c1 * c2}.get(tok)
            if result is None or not (-9 <= result <= 9):
                return self._obs(), -1.0, True, False, {"reason": "out_of_range_result"}

            subtree_len = 1 + child1_len + child2_len
            old_len = len(self._tokens)
            self._tokens = self._tokens[:idx] + [str(result)] + self._tokens[idx + subtree_len:]
            reward += 0.3 * (old_len - len(self._tokens))
        else:
            return self._obs(), -1.0, True, False, {"reason": "unknown_rule"}

        if self._is_solved():
            return self._obs(), reward + 10.0, True, False, {}
        if self._steps >= self.max_steps:
            return self._obs(), reward - 5.0, False, True, {}
        return self._obs(), reward, False, False, {}

    def render(self):
        print(f"Tokens : {' '.join(self._tokens)}")
        print(f"Target : {' '.join(self._target)}")
        print(f"Steps  : {self._steps}")
