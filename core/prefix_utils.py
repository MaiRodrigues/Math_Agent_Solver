"""
Conversion between SymPy expressions and prefix (Polish) notation token lists.

Prefix form: operator comes before its operands.
  (2 + 3) * 4  ->  ["*", "+", "2", "3", "4"]
  d/dx sin(x)  ->  ["d/dx", "sin", "x"]
"""

from __future__ import annotations
import sympy as sp
from core.vocab import (
    ADD, SUB, MUL, DIV, POW, DIFF,
    SIN, COS, TAN, EXP, LOG, SQRT,
    X, INT_TOKENS, BINARY_OPS, UNARY_OPS,
)

_SYMPY_TO_TOKEN = {
    sp.Add:        ADD,
    sp.Mul:        MUL,
    sp.Pow:        POW,
    sp.sin:        SIN,
    sp.cos:        COS,
    sp.tan:        TAN,
    sp.exp:        EXP,
    sp.log:        LOG,
    sp.sqrt:       SQRT,
    sp.Derivative: DIFF,
}

_x = sp.Symbol("x")


# ─── SymPy → prefix tokens ────────────────────────────────────────────────────

def sympy_to_prefix(expr: sp.Expr) -> list[str]:
    """Recursively flatten a SymPy expression into prefix token list."""
    if expr == _x:
        return [X]

    if expr.is_Integer:
        val = int(expr)
        tok = str(val)
        if tok in INT_TOKENS:
            return [tok]
        return [tok]

    if expr.is_Rational:
        return [DIV] + sympy_to_prefix(expr.p) + sympy_to_prefix(expr.q)

    func_type = type(expr)

    if func_type is sp.Add:
        args = list(expr.args)
        tokens = sympy_to_prefix(args[0])
        for arg in args[1:]:
            tokens = [ADD] + tokens + sympy_to_prefix(arg)
        return tokens

    if func_type is sp.Mul:
        args = list(expr.args)
        if len(args) == 2 and args[0] == sp.Integer(-1):
            return [SUB, "0"] + sympy_to_prefix(args[1])
        tokens = sympy_to_prefix(args[0])
        for arg in args[1:]:
            tokens = [MUL] + tokens + sympy_to_prefix(arg)
        return tokens

    if func_type is sp.Pow:
        base, exp = expr.args
        if exp == sp.Integer(-1):
            return [DIV, "1"] + sympy_to_prefix(base)
        return [POW] + sympy_to_prefix(base) + sympy_to_prefix(exp)

    tok = _SYMPY_TO_TOKEN.get(func_type)
    if tok and tok in UNARY_OPS:
        return [tok] + sympy_to_prefix(expr.args[0])

    if func_type is sp.Derivative:
        return [DIFF] + sympy_to_prefix(expr.args[0])

    raise ValueError(f"Unsupported SymPy node: {func_type}  ({expr})")


# ─── prefix tokens → SymPy ────────────────────────────────────────────────────

_TOKEN_TO_OP = {
    ADD:  lambda a, b: a + b,
    SUB:  lambda a, b: a - b,
    MUL:  lambda a, b: a * b,
    DIV:  lambda a, b: a / b,
    POW:  lambda a, b: a ** b,
    SIN:  sp.sin,
    COS:  sp.cos,
    TAN:  sp.tan,
    EXP:  sp.exp,
    LOG:  sp.log,
    SQRT: sp.sqrt,
    DIFF: lambda f: sp.Derivative(f, _x),
}


def prefix_to_sympy(tokens: list[str], pos: int = 0) -> tuple[sp.Expr, int]:
    """Parse prefix token list starting at `pos`. Returns (sympy_expr, next_pos)."""
    tok = tokens[pos]

    if tok == X:
        return _x, pos + 1

    try:
        return sp.Integer(int(tok)), pos + 1
    except ValueError:
        pass

    if tok in BINARY_OPS:
        left, pos  = prefix_to_sympy(tokens, pos + 1)
        right, pos = prefix_to_sympy(tokens, pos)
        op = _TOKEN_TO_OP[tok]
        return op(left, right), pos

    if tok in UNARY_OPS or tok == DIFF:
        arg, pos = prefix_to_sympy(tokens, pos + 1)
        op = _TOKEN_TO_OP[tok]
        return op(arg), pos

    raise ValueError(f"Unknown token at pos {pos}: '{tok}'")


def tokens_to_sympy(tokens: list[str]) -> sp.Expr:
    expr, _ = prefix_to_sympy(tokens)
    return expr


# ─── helpers ─────────────────────────────────────────────────────────────────

def arity(token: str) -> int:
    """Return the number of children a token expects in a prefix tree."""
    if token in BINARY_OPS:
        return 2
    if token in UNARY_OPS or token == DIFF:
        return 1
    return 0


def count_tokens_in_subtree(tokens: list[str], pos: int) -> int:
    """Return how many tokens make up the subtree rooted at `pos`."""
    stack = 1
    length = 0
    while stack > 0:
        tok = tokens[pos + length]
        stack += arity(tok) - 1
        length += 1
    return length


def subtree_at(tokens: list[str], pos: int) -> list[str]:
    n = count_tokens_in_subtree(tokens, pos)
    return tokens[pos: pos + n]
