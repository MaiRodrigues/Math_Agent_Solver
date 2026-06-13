"""
Atomic vocabulary for symbolic math expressions.
All tokens are single strings; no sub-token splitting occurs.
"""

# Special / structural
PAD   = "<PAD>"
UNK   = "<UNK>"
EQ    = "="     # equation separator  (left = right)

# Arithmetic operators
ADD   = "+"
SUB   = "-"
MUL   = "*"
DIV   = "/"
POW   = "^"

# Calculus operators
DIFF  = "d/dx"

# Trig / elementary functions (unary, prefix)
SIN   = "sin"
COS   = "cos"
TAN   = "tan"
EXP   = "exp"
LOG   = "log"
SQRT  = "sqrt"

# Variable
X     = "x"

# Integer literals  -9 … 9  (enough for phase 1-2; extend if needed)
INT_TOKENS = [str(i) for i in range(-9, 10)]   # "-9", "-8", … "9"

# Ordered master list — position == token id
VOCAB = [
    PAD, UNK,
    ADD, SUB, MUL, DIV, POW,
    DIFF,
    SIN, COS, TAN, EXP, LOG, SQRT,
    EQ,
    X,
    *INT_TOKENS,
]

TOKEN2ID: dict[str, int] = {tok: i for i, tok in enumerate(VOCAB)}
ID2TOKEN: dict[int, str] = {i: tok for tok, i in TOKEN2ID.items()}

VOCAB_SIZE = len(VOCAB)

# Convenience sets
BINARY_OPS  = {ADD, SUB, MUL, DIV, POW}
UNARY_OPS   = {SIN, COS, TAN, EXP, LOG, SQRT, DIFF}
OPERATORS   = BINARY_OPS | UNARY_OPS
INTEGERS    = set(INT_TOKENS)
TERMINALS   = INTEGERS | {X}


def encode(tokens: list[str]) -> list[int]:
    return [TOKEN2ID.get(t, TOKEN2ID[UNK]) for t in tokens]


def decode(ids: list[int]) -> list[str]:
    return [ID2TOKEN.get(i, UNK) for i in ids]
