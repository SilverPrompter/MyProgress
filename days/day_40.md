# Day 40 — Second Week Test

*December 26, 2026 (Saturday) · About 45 minutes · Score: 4.5 / 8 (2 fully right, 5 half, 1 wrong)*

---

Eight questions on the week, one at a time, no notes. From this week, half points are given and grading is stricter, so the score can't be compared directly with last week's 4 / 8.

| # | Topic | Result | What I missed |
|---|---|---|---|
| 1 | The steps of one training step | Half | Said the loss uses derivatives. It compares the prediction with the target. |
| 2 | One neuron by hand | Wrong | Treated each input as its own neuron |
| 3 | ln(0.05) = −3.0 as a power of e | Half | Mixed up e⁰ = 1 when explaining the minus sign |
| 4 | Weight update with a negative derivative | **Right** | |
| 5 | What the gradient is | Half | Right idea, wrong count: one derivative per weight |
| 6 | Find the bug in a training loop | Half | Found the missing reset, but wrote `x.grad` instead of `b.grad` |
| 7 | Derivative of a⁴ at a = 2 | Half | Right method, two number slips, and didn't recall the power rule |
| 8 | `apply_relu` from a blank file | **Right** | |

## Fixed on the spot

One neuron with three inputs: 2 · 3 + 5 · 1 + 4 · (−2) = 3, plus the bias 1 = 4, and ReLU(4) = 4.

## Rules to remember

- **One neuron = one sum, one bias, one ReLU, one output.**
- **w and b are learned. x is given.** Only w and b need their gradients reset.
- **The loss compares the prediction with the target.** The derivatives come after it.
- **e⁰ = 1,** so a result below 1 needs a negative exponent.
- **The power rule:** for y = aⁿ, dy/da = n · aⁿ⁻¹.

## Next

Sunday: rest. Monday: the "change one thing" lab with my own training loop.
