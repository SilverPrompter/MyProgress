# Day 32

*December 16, 2026 · Café, slept fine, no coffee, low motivation · Cards 30% right + 50% shaky · Short day: grad rules for `backward()` worked out by hand · New: a journey map at the start of every session*

---

## The journey map

Sessions now open with a color-coded map of the build: done (teal), today (amber), next (gray), with dashed arrows from today's piece back to the earlier steps it plugs into. Today: step 6 autograd (`backward()`) on the ML path, and 5.1 structs on the Rust track.

---

## Review: 10 cards

**3 right, 5 shaky, 2 wrong.** Right: shadowing vs. `mut` (finally held after flipping it three times), two `&mut` borrows, slices.

**Two slips to watch, both one step in a method I otherwise know:**
- **Movement vs. slope.** I get how far L moves, then forget to divide by the nudge. A 0.1 nudge moving L by 2.2 is a slope of **22** (÷ 0.1 = × 10).
- **Multiply, then add.** In a layer by hand I multiplied the two products together instead of adding them. Neuron A came out right by luck (2 × 2 = 2 + 2).

**Things that clicked:**
- **Stale index vs. slice: both versions have the same bug. The slice just makes it visible to the compiler.** A number is a file offset on a sticky note (nothing stops someone wiping the file); a slice is an open file handle (the system won't let the file be truncated while I hold it).
- **The slope is fuzzing:** tweak one parameter, watch how much the response changes. The slope is how much the loss changes when you nudge one weight.
- **Mean pooling turns a sentence into one fingerprint** so sentences of different lengths can be compared in search (RAG).

**Card changes I asked for:** test the concept, not my memory of past sessions; on tired days, show even the "obvious" pieces.

---

## Step 6: autograd, part 2a (grad rules, by hand)

Every box gets a **grad**: if I nudge this box, how much does **z** move? Grad = z's move ÷ the nudge.

For z = w × x + b with w = 3, x = 2, b = 1 (z = 7):

| Box | Its job | Nudge 0.1 → z moves | Grad | Rule |
|---|---|---|---|---|
| z | the answer | 0.1 | **1** | starting point of `backward()` |
| b | added | 0.1 | **1** | `+` passes straight through |
| w | multiplied by x | 0.2 | **2** | `*` → the other side's value |
| x | multiplied by w | 0.3 | **3** | `*` → the other side's value |

**Shortcut for `*`: whatever you're multiplied by is your grad.** No dividing: the division only appears in the nudge test that checks it. Next session: turn this table into code.

---

## Rust

No new section today (short day). 5.1 structs next.

---

## Next

Cards (shuffled, fresh numbers, a "÷ the nudge" line on every computing card) → code the grad rules → `backward()` → Rust 5.1 structs. **Saturday: first Week Test + AWS.** Book the AWS exam for mid-January if it isn't booked yet.
