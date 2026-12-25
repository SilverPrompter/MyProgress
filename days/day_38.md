# Day 38 — My engine trained its first neuron

*December 24, 2026 (Thursday) · Slept well, coffee · About 4.5 hours, including a 20-minute break · Cards: 0 right, 7 shaky, 1 ungraded (stricter grading from today)*

---

## Build: training a neuron

One training step, first by hand and then in code:

1. **Predict:** w · x + b = 7
2. **Loss:** (7 − 10)² = 9
3. **Backward:** ∂L/∂w = −12, ∂L/∂b = −6
4. **Update:** w = 3.12, b = 1.06
5. **Repeat:** the next prediction is 7.3, closer to 10

My engine gave the same gradients I got by hand. After 20 steps the loss went from 9 to 0.16. [Code](../builds/06-autograd/train.py)

**Two bugs:**

- My computer still had the old `visit`, so w's gradient was −48 instead of −12. My hand calculation (7.29) showed the program's 3.46 was wrong.
- The loss kept swinging between 0.1 and 9 because gradients piled up between passes. Resetting them to 0 on each pass fixed it.

**Learning rate:** 0.01 is slow, 0.1 lands in one step, and 0.3 overshoots by more every time until it diverges.

**Why it stops moving at the target:** the gradient is proportional to the error. No error, no gradient, no change.

---

## Cards

All shaky: gradients by hand, logits, topological order, rows and columns, linear projection, logarithms, a reused node. The definition of a gradient was ungraded, because the ∂L/∂w notation was new.

**The main mix-up is a value versus the change in that value:** 99 (the new total) instead of 9 (the change), and `.data` instead of `.grad` in the code.

---

## Rules to remember

- **y = a · b:** each input's derivative is the *other* input.
- **y = a + b:** each input's derivative is 1.
- **A node used twice:** add the contributions.
- **∂y/∂a:** the bottom letter is what I change; the top letter is what I measure.
- **0 < p ≤ 1 means ln(p) ≤ 0,** so −ln(p) is never negative.

---

## Python

`tally(items)`, counting items into a dictionary, from a blank file. The function was right. One extra space before `print` stopped it from running.

## Clicked / fuzzy

**Clicked:** gradients and how the chain rule connects them.
**Fuzzy:** value versus gradient, recalling the rules without a prompt, and the five training steps in order.

## Next

Start by listing the five training steps from memory. Then exponents and logs, and LeetCode, which moved from today.
