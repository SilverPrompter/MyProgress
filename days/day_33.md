# Day 33

*December 17, 2026 · Slept, coffee, feeling fine · Cards 45% (up from 30%) · Three of yesterday's slips fixed · `backwards_grad()` written: real gradients, 2.0 / 3.0 / 1*

---

## Review: 12 cards

**5 right, 6 shaky, 1 mulligan.** Right: borrowing with `&`, shapes, **mean pooling (graduated after 5 sessions)**, **chain rule (divided by the nudge on my own)**, dangling reference.

**Yesterday's slips, fixed today:**
- **÷ the nudge:** L moved 1.0 for a 0.1 nudge → slope 10. Two paths → 13.
- **Multiply, then add** in a layer by hand. (One addition slip left: 1.5 + 2 = 3.5.)
- **Mean pooling's use:** sentences of different lengths become same-size fingerprints, so search can compare them.

**Still slipping:** pooling vs. projection (projection = W_Q/K/V and the output layer; pooling = search/RAG), a double negative (−5 − (−0.6) = −4.4), and my default phrase for the slope. The full sentence is: *how much the loss changes when you nudge one weight.*

**Card changes I asked for:** a different scenario every time, not just new numbers (yesterday's "5" leaked into today's slice card). And every card restates its definitions: the grad card didn't say I choose the nudge, so it became a mulligan.

---

## Grads by nudging, one cell at a time

The method, in my words: **for each value, apply the nudge, recompute z, then (z after − z before) ÷ the nudge.**

- **I choose the nudge** (0.1). It's not in the problem.
- **The nudge and the move are different things.** The nudge is how much I push the box; the move is how much z changes. They only match for z itself.
- **z's grad is always 1**, whatever z's value is.

Worked myself, z = m × n + k with m = 3, n = 4, k = −1 (z = 11):

| Box | z after nudge | moved | Grad |
|---|---|---|---|
| z | 11.1 | 0.1 | 1 |
| k | 11.1 | 0.1 | 1 |
| m | 11.4 | 0.4 | 4 (= n) |
| n | 11.3 | 0.3 | 3 (= m) |

---

## Step 6, part 2: `backwards_grad()` in code

```python
def backwards_grad(self):
    if self.op =="+":
        for p in self.parents:
            p.grad += self.grad
    elif self.op =="*":
        self.parents[0].grad += self.parents[1].data * self.grad
        self.parents[1].grad += self.parents[0].data * self.grad
```

- **Grads flow backward.** Values go parents → child; grads go child → parents. It's incident response: start at the alert and trace back to the root.
- `self` is the giver (the box before the dot); `p` is each receiver.
- Every `*` line has one shape: `RECEIVER.grad += OTHER.data * self.grad`.
- `+=`, because paths add.
- `elif`, because a box is made by exactly one op.
- `z.grad = 1` sets one slot; `z = 1` would throw the whole box away.

**Output: 2.0, 3.0, 1**, matching yesterday's hand table.

**Lesson from a mistake:** I accidentally deleted z's call and every grad came out 0. The middle box hadn't received its grad yet, so it handed down 0 × 3 and 0 × 2. A box can only pass its grad back after it gets its own. Next: make that order automatic.

---

## Rust

Doing 5.1 structs on my own later today.

---

## Next

Cards → automatic visit order (one `z.backward()` call) → train a neuron with it. **Saturday: first Week Test + AWS.**
