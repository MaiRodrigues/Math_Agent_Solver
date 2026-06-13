"""
Problem generators for all three phases.

Phase 1 – Arithmetic:   forward random binary trees over integers.
Phase 2 – Algebra:      backward generation (answer first, then build equation).
Phase 3 – Calculus:     SymPy random function + sympy.diff() ground truth.
"""

from __future__ import annotations
import random
import sympy as sp
from core.prefix_utils import sympy_to_prefix, tokens_to_sympy
from core.vocab import ADD, SUB, MUL, DIV, POW, SIN, COS, EXP, LOG, X, EQ

_x   = sp.Symbol("x")
_rng = random.Random()


# ─── Phase 1 ─────────────────────────────────────────────────────────────────

_ARITH_OPS = [ADD, SUB, MUL]


def _random_arith_tree(depth: int, max_depth: int) -> list[str]:
    if depth >= max_depth or (depth > 0 and _rng.random() < 0.4):
        return [str(_rng.randint(1, 9))]
    op = _rng.choice(_ARITH_OPS)
    return [op] + _random_arith_tree(depth + 1, max_depth) + _random_arith_tree(depth + 1, max_depth)


def generate_arithmetic(max_depth: int = 3) -> tuple[list[str], list[str]]:
    while True:
        tokens = _random_arith_tree(0, max_depth)
        try:
            result = int(sp.simplify(tokens_to_sympy(tokens)))
            if -9 <= result <= 9:
                return tokens, [str(result)]
        except Exception:
            pass


# ─── Phase 2 ─────────────────────────────────────────────────────────────────

def _build_equation(answer: int, ops: int = 2) -> tuple[list[str], list[str]]:
    lhs: sp.Expr = _x
    rhs: sp.Expr = sp.Integer(answer)

    for _ in range(ops):
        op  = _rng.choice([ADD, SUB, MUL])
        val = _rng.randint(1, 5)
        if op == ADD:
            lhs, rhs = lhs + val, rhs + val
        elif op == SUB:
            lhs, rhs = lhs - val, rhs - val
        elif op == MUL and val != 0:
            lhs, rhs = lhs * val, rhs * val

    return sympy_to_prefix(sp.expand(lhs)), sympy_to_prefix(sp.Integer(int(rhs)))


def generate_algebra(num_ops: int = 2) -> tuple[list[str], list[str]]:
    answer = _rng.randint(-5, 5)
    lhs_tok, rhs_tok = _build_equation(answer, ops=num_ops)
    return lhs_tok + [EQ] + rhs_tok, [X, EQ, str(answer)]


# ─── Phase 3 ─────────────────────────────────────────────────────────────────

_CALC_BUILDERS = [
    lambda: _x ** _rng.randint(2, 5),
    lambda: sp.sin(_x),
    lambda: sp.cos(_x),
    lambda: sp.exp(_x),
    lambda: sp.sin(_x ** 2),
    lambda: sp.cos(_x) * _x ** 2,
    lambda: sp.exp(_x) * sp.sin(_x),
    lambda: sp.log(_x + sp.Integer(_rng.randint(2, 4))),
]


def generate_calculus() -> tuple[list[str], list[str]]:
    while True:
        try:
            expr    = _rng.choice(_CALC_BUILDERS)()
            diff    = sp.simplify(sp.diff(expr, _x))
            problem = ["d/dx"] + sympy_to_prefix(expr)
            target  = sympy_to_prefix(diff)
            tokens_to_sympy(target)
            return problem, target
        except Exception:
            pass
