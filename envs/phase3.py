"""
Phase 3: Symbolic Differentiation
-----------------------------------
State:  fixed-length padded prefix token-id array starting with "d/dx"
Action: MultiDiscrete([MAX_LEN, NUM_RULES])

Rules (9 total):
  0 POWER_RULE | 1 CONST_RULE | 2 LINEAR_RULE | 3 SIN_RULE | 4 COS_RULE
  5 EXP_RULE   | 6 SUM_RULE   | 7 PRODUCT_RULE | 8 SIMPLIFY

Action masking via action_masks() — used by MaskablePPO (sb3-contrib).
"""

from __future__ import annotations
import numpy as np
import sympy as sp
import gymnasium as gym
from gymnasium import spaces

from core.vocab import (
    VOCAB_SIZE, TOKEN2ID, PAD, X, DIFF,
    ADD, MUL, POW, SIN, COS, EXP, SUB,
    UNARY_OPS, BINARY_OPS, encode,
)
from core.prefix_utils import tokens_to_sympy, sympy_to_prefix, subtree_at
from core.problem_gen import generate_calculus

MAX_LEN   = 64
NUM_RULES = 9

(RULE_POWER, RULE_CONST, RULE_LINEAR, RULE_SIN,
 RULE_COS, RULE_EXP, RULE_SUM, RULE_PRODUCT, RULE_SIMPLIFY) = range(9)

PAD_ID = TOKEN2ID[PAD]
_x     = sp.Symbol("x")


def _is_int_tok(t: str) -> bool:
    try:
        int(t); return True
    except ValueError:
        return False


def _applicable_rules(tokens: list[str], diff_idx: int) -> set[int]:
    applicable = {RULE_SIMPLIFY}
    if diff_idx + 1 >= len(tokens):
        return applicable
    child_tok      = tokens[diff_idx + 1]
    child_subtree  = subtree_at(tokens, diff_idx + 1)

    if child_tok == X and len(child_subtree) == 1:
        applicable.add(RULE_LINEAR)
    if _is_int_tok(child_tok) and len(child_subtree) == 1:
        applicable.add(RULE_CONST)
    if child_tok == POW:
        try:
            base_sub  = subtree_at(child_subtree, 1)
            exp_sub   = child_subtree[1 + len(base_sub):]
            if base_sub == [X] and len(exp_sub) == 1 and _is_int_tok(exp_sub[0]):
                applicable.add(RULE_POWER)
        except Exception:
            pass
    if child_tok == SIN: applicable.add(RULE_SIN)
    if child_tok == COS: applicable.add(RULE_COS)
    if child_tok == EXP: applicable.add(RULE_EXP)
    if child_tok == ADD: applicable.add(RULE_SUM)
    if child_tok == MUL: applicable.add(RULE_PRODUCT)
    return applicable


def _apply_diff_rule(tokens: list[str], diff_idx: int, rule: int) -> list[str] | None:
    if diff_idx + 1 >= len(tokens):
        return None
    child_sub = subtree_at(tokens, diff_idx + 1)
    child_tok = tokens[diff_idx + 1]

    def wrap_diff(sub: list[str]) -> list[str]:
        return [DIFF] + sub

    if rule == RULE_LINEAR and child_sub == [X]:
        replacement = ["1"]

    elif rule == RULE_CONST and _is_int_tok(child_tok) and len(child_sub) == 1:
        replacement = ["0"]

    elif rule == RULE_POWER and child_tok == POW:
        base_sub = subtree_at(child_sub, 1)
        exp_sub  = child_sub[1 + len(base_sub):]
        if base_sub != [X] or not _is_int_tok(exp_sub[0]):
            return None
        n = int(exp_sub[0])
        replacement = ([str(n)] if n - 1 == 0
                       else [MUL, str(n), X] if n - 1 == 1
                       else [MUL, str(n), POW, X, str(n - 1)])

    elif rule == RULE_SIN and child_tok == SIN:
        u = subtree_at(child_sub, 1)
        replacement = [MUL, COS] + u + wrap_diff(u)

    elif rule == RULE_COS and child_tok == COS:
        u = subtree_at(child_sub, 1)
        replacement = [MUL, MUL, "-1", SIN] + u + wrap_diff(u)

    elif rule == RULE_EXP and child_tok == EXP:
        u = subtree_at(child_sub, 1)
        replacement = [MUL, EXP] + u + wrap_diff(u)

    elif rule == RULE_SUM and child_tok == ADD:
        f_sub = subtree_at(child_sub, 1)
        g_sub = child_sub[1 + len(f_sub):]
        replacement = [ADD] + wrap_diff(f_sub) + wrap_diff(g_sub)

    elif rule == RULE_PRODUCT and child_tok == MUL:
        f_sub = subtree_at(child_sub, 1)
        g_sub = child_sub[1 + len(f_sub):]
        replacement = ([ADD]
                       + [MUL] + f_sub + wrap_diff(g_sub)
                       + [MUL] + g_sub + wrap_diff(f_sub))

    elif rule == RULE_SIMPLIFY:
        try:
            return sympy_to_prefix(sp.simplify(tokens_to_sympy(tokens)))
        except Exception:
            return None

    else:
        return None

    subtree_len = 1 + len(child_sub)
    return tokens[:diff_idx] + replacement + tokens[diff_idx + subtree_len:]


class CalculusEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, max_steps: int = 50):
        super().__init__()
        self.max_steps = max_steps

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
        if DIFF in self._tokens:
            return False
        try:
            return sp.simplify(tokens_to_sympy(self._tokens) - tokens_to_sympy(self._target)) == 0
        except Exception:
            return False

    def _diff_positions(self) -> list[int]:
        return [i for i, t in enumerate(self._tokens) if t == DIFF]

    def action_masks(self) -> np.ndarray:
        mask = np.zeros((MAX_LEN, NUM_RULES), dtype=bool)
        for pos in self._diff_positions():
            if pos < MAX_LEN:
                for r in _applicable_rules(self._tokens, pos):
                    mask[pos, r] = True
        if not self._diff_positions():
            mask[:, RULE_SIMPLIFY] = True
        return mask.flatten()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._tokens, self._target = generate_calculus()
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        idx, rule = int(action[0]), int(action[1])
        self._steps += 1
        reward = -0.1

        if idx >= len(self._tokens) or self._tokens[idx] != DIFF:
            return self._obs(), -1.0, True, False, {"reason": "not_diff_token"}

        old_len        = len(self._tokens)
        old_diff_count = self._tokens.count(DIFF)
        new_tokens     = _apply_diff_rule(self._tokens, idx, rule)

        if new_tokens is None:
            return self._obs(), -1.0, True, False, {"reason": "rule_inapplicable"}

        self._tokens = new_tokens
        reward += 1.0 * max(0, old_diff_count - self._tokens.count(DIFF))
        reward += 0.2 * max(0, old_len - len(self._tokens))

        if self._is_solved():
            return self._obs(), reward + 10.0, True, False, {}
        if self._steps >= self.max_steps:
            return self._obs(), reward - 5.0, False, True, {}
        return self._obs(), reward, False, False, {}

    def render(self):
        print(f"Expression: {' '.join(self._tokens)}")
        print(f"Target    : {' '.join(self._target)}")
        print(f"Steps     : {self._steps}")
