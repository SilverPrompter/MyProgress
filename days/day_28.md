# Day 28

*December 10, 2026 · Loss vs. slope held (3/3) · **Step 5 done: backprop by hand for one neuron, exactly 8.0** · Found a dead ReLU · Rust 4.3: slices*

---

## Check: did yesterday's rebuild stick?

**3 / 3.** Slopes at w = 1 and w = 5 are −4 and +4 (opposite sides of the valley). I can't get the slope from the altitude alone, since one reading has no direction in it. `chain_slope` computes the teal "which way?" box.

One word to watch: those are **nudges** (h, to measure), not **steps** (lr, to move).

---

## Review: 15 cards

**2 right (13%):** ReLU vs. on/off switch, and `()` vs. `[]`.

**Most misses had the same shape: the right procedure fed the wrong ingredient.**

| Card | The move I knew | The ingredient I swapped |
|---|---|---|
| Update rule | new_w = w − lr × slope | put the **loss** (9) where **w** (0) goes |
| Layer by hand | multiply, add, + bias, ReLU | multiplied **weight × weight**; the inputs never entered |
| Mean pooling | average | averaged **within a word** instead of each position **across words** |
| `dot()` | loop and add up | looped over **values**, not **positions** |

**Fix:** label each thing before using it. "w is where I stand: 0." Write **2×** and **3×** above each column.

**Cards fixed today because the wording was the problem:**
- C125 now says "your `slope()` function" instead of "numerical gradient."
- C131 lost a part that overlapped C125 (I caught that) and now shows the two-path drawing.
- C119 says softmax "move 1 / move 2" instead of "step," another look-alike.

**Reference: nudging vs. backprop vs. gradient descent**

| | What it does | Cost |
|---|---|---|
| **Nudging** (`slope()`) | **measures** slopes, one weight at a time | 2 runs per weight |
| **Backprop** (chain rule) | **computes** all slopes in one backward pass | ~1 pass total |
| **Gradient descent** | **uses** the slopes: w − lr × slope | cheap |

Nudging and backprop are two ways to **get** the gradient. Gradient descent is what you **do** with it.

---

## Build: `05-chain`, done

I wrote `chain_slope(w)` one line at a time, asking the questions myself. The chain:

```
w ──→ z = w × input + bias ──→ a = ReLU(z) ──→ L = (a − target)²
```

| Link | Local slope | My variable |
|---|---|---|
| z per w | the input | `dz_dw` |
| a per z | 1 if z > 0 else 0 | `x` |
| L per a | 2 × (a − target) | `dl_da` |

| w | Loss | Nudged | Chain rule |
|---|---|---|---|
| 1.5 | 4.0 | 7.9999999999968985 | **8.0** (exact) |
| −1 | 1.0 | 0.0 | −0.0 (= 0) |

**Bugs:**
- `2(r − TARGET)`: Python read that as calling 2. It needs `*`.
- Multiplied by `r` (the activation, a **value**) instead of `x` (ReLU's **slope**): the look-alike again, found from the hint "one factor isn't a slope."

**Dead ReLU:** at w = −1, z = −2, so ReLU is off. The loss is still 1, but the slope is 0, so gradient descent can't move. A different input (e.g. −3 makes z = +3) brings it back, and Leaky ReLU (or my idea, |z|) keeps the slope from ever hitting zero. The bias can't help, because its slope goes through the same ×0.

**Developer things I asked about:**
- Fixed values go at the top as UPPER_CASE constants, defined **once** (one source of truth).
- Things that change get passed in as parameters.
- Name lookup is **LEGB**: local → enclosing → global → built-in. A local with the same name **shadows** the global, silently.
- Hand-written backprop names each link `dz_dw`, `da_dz`, `dL_da`. PyTorch does this automatically: that's **autograd**, step 6.

Squared error is for predicting a **number**. Cross-entropy is for picking a **category**.

---

## Rust 4.3: slices

- **A number index goes stale.** `first_word` returning 5 compiles, and after `s.clear()` the 5 is still there, describing a string that's gone.
- **A slice is tied to its String.** `&s[0..5]` is an immutable borrow, so `s.clear()` (which needs `&mut`) while the slice is still used becomes a **compile error**. A silent bug becomes one that never builds.
- A slice stores a **pointer + a length**. The end of a range is excluded: `[..2]` is bytes 0 and 1.
- A string literal is a `&str` pointing at text baked into the compiled program, which is why it's immutable. `fn first_word(s: &str)` accepts both literals and Strings.

New cards: C132 (stale index vs. slice), C133 (slice basics and `&str`).

---

**Next:** cards (C123 is back, plus everything still in learning) → step 6 begins: the autograd engine → Rust 5.1 (structs).
