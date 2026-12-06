# 04 · Training follows the slope: numerical derivative + gradient descent

Step 4 of the backprop path. Step 3 gave a **loss** (one number for how wrong the model is). Training means changing each weight so the loss goes down, and the **slope** (derivative) says which way and how hard.

## What the code does

**`slope(f, w)`** measures the slope of any function at `w` **without knowing its formula**, by nudging:

```
slope ≈ ( f(w + h) − f(w − h) ) / (2h)      h = 0.0001
         └──── rise: change in loss ────┘   └ run ┘
```

**`descend(f, w, lr, steps)`** is gradient descent: measure the slope, step the opposite way, repeat.

```
new w = w − learning_rate × slope
```

The slope points **uphill**, so subtracting it walks **downhill** from either side of the valley.

## Results on loss(w) = (w − 3)², starting at w = 0

| Run | Result | What happened |
|---|---|---|
| `slope(loss, 0)` | −6.000000000013 | Matches the exact slope 2(w − 3) = −6, measured only by nudging |
| lr 0.1, 10 steps | 0.6 → 1.08 → 1.46 → … → **2.68** | Walking downhill; each step smaller than the last because the slope flattens near the bottom |
| lr 0.1, 100 steps | **2.9999999994** | Converged to the bottom at 3 |
| lr 0.5, 1 step | **3.0** | For this exact valley, 0.5 lands on the bottom in one step |
| lr 1.05, 10 steps | 6.3 → −0.63 → 6.99 → … → **−4.78** | Diverged: overshoots, bounces, and every bounce gets bigger |

**h vs. learning rate:** both small numbers, different jobs. **h measures** (how far you peek left and right; `w` doesn't move). **The learning rate moves** (how far `w` actually steps).

## Run it

```
python slope.py
```

## Bugs I hit

| Bug | Clue |
|---|---|
| `w - lr * slope` used the function's name instead of its result | `TypeError: unsupported operand type(s) for *: 'float' and 'function'`: a bare function name is the recipe, not a number. A call needs parentheses and arguments; parameters are never filled in automatically, even when the names match |
| Computed the new position into `new` but never put it back into `w` | Printed 0 ten times: every pass restarted from the same spot |

## Why this matters

A real network has millions of weights, each needing its own slope (together: **the gradient**). Nudging each one separately costs 2 runs per weight, far too slow. **Backprop** (step 5, the chain rule) gets every slope in one backward pass.
