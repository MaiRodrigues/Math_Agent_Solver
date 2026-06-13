# Symbolic Math Reinforcement Learning Agent

An RL agent that learns to solve math problems step by step — from basic arithmetic to calculus — by applying symbolic transformation rules to expressions written in prefix notation.

---

## How it works

### Expression representation

All expressions are stored as **prefix (Polish) notation** token lists:

```
(2 + 3) * 4   →   ["*", "+", "2", "3", "4"]
d/dx sin(x²)  →   ["d/dx", "sin", "^", "x", "2"]
5x - 20 = -30 →   ["-", "*", "5", "x", "20", "=", "-30"]
```

This removes the need for parentheses and makes the tree structure explicit. Every token comes from a fixed atomic vocabulary (`vocab.py`) — no sub-token splitting — so operators like `d/dx` stay intact.

### What the agent does

At every step the agent outputs a tuple **(index, rule)**:

- **index** — which position in the prefix array to act on
- **rule** — which mathematical transformation to apply there

The environment applies that transformation, updates the token array, and returns a reward. The agent keeps acting until it reaches the correct answer or runs out of steps.

### Reward structure

| Event | Reward |
|---|---|
| Every step | −0.1 (efficiency pressure) |
| Illegal action | −1.0 + episode ends |
| Token array shrinks | +0.3 × tokens removed |
| Correct answer reached | +10.0 + episode ends |
| Step limit hit | −5.0 + episode ends |

[SymPy](https://www.sympy.org) runs under the hood to generate problems, verify correctness, and serve as ground truth for all three phases.

---

## The three phases

### Phase 1 — Arithmetic (`env_phase1.py`)

**Goal:** reduce an arithmetic expression to a single integer.  
**Example:** `["*", "+", "2", "3", "4"]` → `["20"]`

**Rules available:**
- `EVALUATE` — if a binary operator's two children are integer literals, replace the whole subtree with the computed result.

**Constraint:** pure reward. Illegal actions (wrong index, non-integer children) immediately terminate the episode with −1.

**Network:** MLP with embedding layer.

---

### Phase 2 — Algebra (`env_phase2.py`)

**Goal:** isolate `x` in a linear equation.  
**Example:** `5x − 20 = −30` → `x = −2`

Problems are generated **backwards**: pick the answer `x = k` first, then apply random operations to both sides to build the equation. This guarantees every problem is solvable.

**Rules available:**
| Rule | Operation |
|---|---|
| `ADD_CONST` | add integer to both sides |
| `SUB_CONST` | subtract integer from both sides |
| `MUL_CONST` | multiply both sides |
| `DIV_CONST` | divide both sides (only when RHS is divisible) |
| `SIMPLIFY_SIDE` | SymPy-simplify one side |

**Constraint:** action masking. Invalid actions get their logits set to −∞ before sampling, so the agent only ever picks mathematically legal moves. Requires `MaskablePPO` from `sb3-contrib`.

**Network:** MLP with embedding layer.

---

### Phase 3 — Calculus (`env_phase3.py`)

**Goal:** fully differentiate an expression until no `d/dx` tokens remain.  
**Example:** `d/dx sin(x²)` → `2x cos(x²)`

**Rules available:**
| Rule | Transformation |
|---|---|
| `POWER_RULE` | `d/dx xⁿ → n·xⁿ⁻¹` |
| `CONST_RULE` | `d/dx c → 0` |
| `LINEAR_RULE` | `d/dx x → 1` |
| `SIN_RULE` | `d/dx sin(u) → cos(u)·(d/dx u)` |
| `COS_RULE` | `d/dx cos(u) → −sin(u)·(d/dx u)` |
| `EXP_RULE` | `d/dx eᵘ → eᵘ·(d/dx u)` |
| `SUM_RULE` | `d/dx (f+g) → (d/dx f) + (d/dx g)` |
| `PRODUCT_RULE` | `d/dx (fg) → f·(d/dx g) + g·(d/dx f)` |
| `SIMPLIFY` | SymPy full simplification (fallback) |

The mask at each step is computed by scanning all `d/dx` positions and checking which rule applies to the subtree rooted there.

**Constraint:** action masking, same as Phase 2.

**Network:** Transformer encoder (sinusoidal positional encoding, mean pooling) — needed because derivative chains create deep nested dependencies that an MLP cannot track.

---

## Project structure

```
symbolic_math_rl/
├── train.py              # Entry point: training
├── validate.py           # Entry point: validation
├── core/                 # Math foundations (no ML dependencies)
│   ├── vocab.py          #   Token vocabulary, encode/decode, arity sets
│   ├── prefix_utils.py   #   SymPy ↔ prefix token list conversion, subtree helpers
│   └── problem_gen.py    #   Problem generators for all three phases
├── envs/                 # Gymnasium environments
│   ├── phase1.py         #   Arithmetic (pure reward)
│   ├── phase2.py         #   Algebra (action masking)
│   └── phase3.py         #   Calculus (action masking)
└── agents/               # Neural network architectures
    └── networks.py       #   MLP and Transformer policies for SB3
```

---

## Installation

```bash
pip install stable-baselines3 gymnasium sympy numpy tensorboard
pip install sb3-contrib   # required for phases 2 and 3 (MaskablePPO)
```

---

## Training

```bash
# Phase 1 — ~45 min on CPU
python3 train.py --phase 1 --timesteps 500000

# Phase 2 — ~90 min on CPU
python3 train.py --phase 2 --timesteps 1000000

# Phase 3 — GPU strongly recommended; quick CPU sanity check:
python3 train.py --phase 3 --timesteps 50000
```

Checkpoints and TensorBoard logs are saved under `models/phase{N}/`.

```bash
tensorboard --logdir models/
```

---

## Validation

After training, use `validate.py` to test the saved model against fresh problems. This is independent of training — it loads the model and runs it on new episodes, logging every step the agent takes.

```bash
# Validate the final model (default: 50 episodes)
python3 validate.py --model models/phase1/phase1_final

# Validate the best checkpoint seen during training
python3 validate.py --model models/phase1/best_model

# More episodes for a statistically stronger result
python3 validate.py --model models/phase1/phase1_final --episodes 100

# Test only on simple expressions (depth 1 = single operator)
python3 validate.py --model models/phase1/phase1_final --depth 1
```

Each run produces a timestamped log file at `models/phase1/validation/validation_YYYYMMDD_HHMMSS.log`.

### Reading the validation output

```
Episode   1 [SOLVED ✓]
  Problem : + 7 - 3 1
  Target  : 9
  Step  1 | idx= 2 rule=0 | + 7 - 3 1  ->  + 7 2  | r=+10.5
  Reward: 10.50  |  Steps: 1

Episode   2 [FAILED ✗]
  Problem : * 1 + 2 7
  Target  : 9
  Step  1 | idx=30 rule=0 | * 1 + 2 7  ->  * 1 + 2 7  | r=-1.0  <- index_oob
  Reward: -1.00  |  Steps: 1

============================================================
Solve rate          : 1/2 (50%)
Mean reward         : 4.75
Mean steps (all)    : 1.0
Mean steps (solved) : 1.0
============================================================
```

| Field | Meaning |
|---|---|
| `[SOLVED ✓]` / `[FAILED ✗]` | Whether the agent reached the correct answer |
| `Problem` | Initial expression in prefix notation |
| `Target` | Expected final answer |
| `idx` | Token position the agent acted on |
| `rule` | Rule applied (Phase 1: `0` = EVALUATE) |
| `->` | Expression before and after the action |
| `r=` | Reward received for that step |
| `<- reason` | Why the action was illegal (only shown on failures) |
| `Solve rate` | Fraction of episodes where the agent found the correct answer |
| `Mean steps (solved)` | Average steps needed when the agent succeeded |

### Common failure reasons

| Reason | What happened |
|---|---|
| `index_oob` | Agent picked an index beyond the actual token array length |
| `eval_on_non_op` | Agent tried to EVALUATE a token that is not an operator |
| `children_not_terminals` | Agent tried to EVALUATE an operator whose children are not yet integers |
| `out_of_range_result` | The computed result falls outside the vocabulary range (−9 to 9) |

---

## Expected training times (CPU)

| Phase | Recommended steps | Approx. time |
|---|---|---|
| 1 — Arithmetic (MLP) | 500k | ~45 min |
| 2 — Algebra (MLP) | 1M | ~90 min |
| 3 — Calculus (Transformer) | 2M | ~78 hrs ⚠️ use GPU |
