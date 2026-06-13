"""
Phase 2: Algebraic Equation Solving
-------------------------------------
State:  fixed-length padded prefix token-id array encoding  lhs = rhs
Action: MultiDiscrete([MAX_LEN, NUM_RULES])

Rules:
  0 – ADD_CONST      | 1 – SUB_CONST | 2 – MUL_CONST
  3 – DIV_CONST      | 4 – SIMPLIFY_SIDE

Action masking via action_masks() — used by MaskablePPO (sb3-contrib).
"""

from __future__ import annotations
import numpy as np
import sympy as sp
import gymnasium as gym
from gymnasium import spaces

from core.vocab import VOCAB_SIZE, TOKEN2ID, PAD, EQ, X, ADD, SUB, MUL, DIV, encode
from core.prefix_utils import tokens_to_sympy, sympy_to_prefix
from core.problem_gen import generate_algebra

MAX_LEN  = 48
NUM_RULES = 5

RULE_ADD_CONST, RULE_SUB_CONST, RULE_MUL_CONST, RULE_DIV_CONST, RULE_SIMPLIFY_SIDE = range(5)

PAD_ID = TOKEN2ID[PAD]
_x     = sp.Symbol("x")


class AlgebraEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, max_steps: int = 40, num_ops: int = 2, const_range: int = 5):
        super().__init__()
        self.max_steps   = max_steps
        self.num_ops     = num_ops
        self.const_range = const_range

        self.observation_space = spaces.Box(
            low=0, high=VOCAB_SIZE - 1, shape=(MAX_LEN,), dtype=np.int32,
        )
        self.action_space = spaces.MultiDiscrete([MAX_LEN, NUM_RULES])

        self._tokens: list[str] = []
        self._target: list[str] = []
        self._steps:  int = 0

    def _eq_split(self) -> tuple[list[str], list[str]]:
        eq_pos = self._tokens.index(EQ)
        return self._tokens[:eq_pos], self._tokens[eq_pos + 1:]

    def _obs(self) -> np.ndarray:
        ids = encode(self._tokens)[:MAX_LEN]
        ids += [PAD_ID] * (MAX_LEN - len(ids))
        return np.array(ids, dtype=np.int32)

    def _is_solved(self) -> bool:
        try:
            lhs_tok, rhs_tok = self._eq_split()
            sol = sp.solve(tokens_to_sympy(lhs_tok) - tokens_to_sympy(rhs_tok), _x)
            return bool(sol) and sp.simplify(sol[0] - tokens_to_sympy(self._target[2:])) == 0
        except Exception:
            return False

    def _apply_to_both_sides(self, op_tok: str, val: int):
        lhs_tok, rhs_tok = self._eq_split()
        lhs, rhs, v = tokens_to_sympy(lhs_tok), tokens_to_sympy(rhs_tok), sp.Integer(val)
        ops = {ADD: (lhs + v, rhs + v), SUB: (lhs - v, rhs - v),
               MUL: (lhs * v, rhs * v), DIV: (lhs / v, rhs / v)}
        new_lhs, new_rhs = ops[op_tok]
        self._tokens = (sympy_to_prefix(sp.expand(new_lhs)) + [EQ]
                        + sympy_to_prefix(sp.simplify(new_rhs)))

    def _simplify_side(self, side: str):
        lhs_tok, rhs_tok = self._eq_split()
        if side == "lhs":
            self._tokens = sympy_to_prefix(sp.expand(tokens_to_sympy(lhs_tok))) + [EQ] + rhs_tok
        else:
            self._tokens = lhs_tok + [EQ] + sympy_to_prefix(sp.simplify(tokens_to_sympy(rhs_tok)))

    def action_masks(self) -> np.ndarray:
        mask = np.ones((MAX_LEN, NUM_RULES), dtype=bool)
        try:
            eq_pos = self._tokens.index(EQ)
        except ValueError:
            return mask.flatten()
        for i in range(MAX_LEN):
            for r in range(NUM_RULES):
                if r == RULE_SIMPLIFY_SIDE:
                    mask[i, r] = (i == eq_pos)
                else:
                    mask[i, r] = (i < len(self._tokens) and i != eq_pos)
        return mask.flatten()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._tokens, self._target = generate_algebra(self.num_ops)
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        idx, rule = int(action[0]), int(action[1])
        self._steps += 1
        reward  = -0.1
        old_len = len(self._tokens)

        try:
            eq_pos = self._tokens.index(EQ)
        except ValueError:
            return self._obs(), -1.0, True, False, {"reason": "no_eq_token"}

        try:
            if rule == RULE_SIMPLIFY_SIDE:
                if idx != eq_pos:
                    return self._obs(), -1.0, True, False, {"reason": "simplify_wrong_pos"}
                lhs_tok, rhs_tok = self._eq_split()
                self._simplify_side("lhs" if len(lhs_tok) >= len(rhs_tok) else "rhs")
            elif rule in (RULE_ADD_CONST, RULE_SUB_CONST, RULE_MUL_CONST, RULE_DIV_CONST):
                val = (idx % self.const_range) + 1
                op  = {RULE_ADD_CONST: ADD, RULE_SUB_CONST: SUB,
                       RULE_MUL_CONST: MUL, RULE_DIV_CONST: DIV}[rule]
                if op == DIV:
                    _, rhs_tok = self._eq_split()
                    rhs_val = tokens_to_sympy(rhs_tok)
                    if not isinstance(rhs_val, sp.Integer) or int(rhs_val) % val != 0:
                        return self._obs(), -1.0, True, False, {"reason": "indivisible"}
                self._apply_to_both_sides(op, val)
            else:
                return self._obs(), -1.0, True, False, {"reason": "unknown_rule"}
        except Exception as e:
            return self._obs(), -1.0, True, False, {"reason": str(e)}

        new_len = len(self._tokens)
        if new_len < old_len:
            reward += 0.3 * (old_len - new_len)

        if self._is_solved():
            return self._obs(), reward + 10.0, True, False, {}
        if self._steps >= self.max_steps:
            return self._obs(), reward - 5.0, False, True, {}
        return self._obs(), reward, False, False, {}

    def render(self):
        print(f"Equation: {' '.join(self._tokens)}")
        print(f"Target  : {' '.join(self._target)}")
        print(f"Steps   : {self._steps}")
