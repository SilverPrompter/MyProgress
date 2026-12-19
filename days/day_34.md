# Day 34 — Week Test #1

*December 19, 2026 (Saturday) · My office · Slept fine, coffee · Missed Friday · First cumulative Week Test: 50% (4/8) · Rust 5.1 structs read Thursday night*

---

## The Week Test

Eight questions covering Mon–Fri, each in a new scenario. Misses become learning cards.

| # | Topic | Scenario | Result |
|---|---|---|---|
| 1 | Slope + which way to move | — | shaky |
| 2 | Update rule | thermostat | **right** |
| 3 | Chain rule, two paths | new graph | shaky |
| 4 | Grads when the answer is negative | y = p × q + r = −7 | wrong → fixed myself |
| 5 | Mean pooling vs. linear projection | music app | **right** |
| 6 | Layer by hand + shapes | spam filter | **right** |
| 7 | `mean_pool()` from a blank file, run | song lyrics | **right** |
| 8 | Changing a struct field | `Player` | wrong |

**Right:** pooling and projection kept apart (they'd crossed three times before), a layer by hand with multiply-then-add, and a working `mean_pool` with NumPy:

```python
def mean_pool(vectors):
    result = np.sum(vectors, axis= 0)
    return result / len(vectors)
```

`axis=0` collapses the rows: one sum per column (position). `axis=1` would give one per word, which was my old "averaged within a word" mix-up.

---

## What the misses taught

- **Two different "downs."** When a weight goes 2 → 2.8, its **number goes up** while the loss goes **downhill**. I said "down" meaning downhill. From now on: "w increases, so the loss goes downhill."
- **Each chain link multiplies what the previous box handed it.** On a ×5 then ×1 path, the ×1 takes v's 0.5, not the original 0.1 nudge. Total 0.8 + 0.5 = 1.3 → slope 13.
- **Subtracting a negative.** y went from −7 to −6.9. Moved = −6.9 − (−7) = **+0.1**, so the grad is +1. I'd copied y's minus sign onto every grad. I found this one myself once asked where the minus came from. The full answer: y = 1, r = 1, p = −3, q = 4.
- **Rust: `mut` goes on the whole instance**, `let mut p = Player { ... }`. You can't mark one field `mut` inside the struct.

---

## Next

AWS practice (45 min) today. Sunday rest + weekly assessment. Monday: cards → automatic visit order for `backward()` → Rust 5.2–5.3.
