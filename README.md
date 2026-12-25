# Zero to ML Engineer — A Learning Journey

> From penetration tester to AI/ML engineer. Goal: Anthropic. Timeline: 17 weeks.

---

## Progress Overview

| Phase | Focus | Progress |
|-------|-------|----------|
| Foundations | Python + CS vocabulary | 🟡 `██████░░░░` 65% |
| 0 | Python stdlib + KV diagnostic | ⬜ `░░░░░░░░░░` 0% |
| 1 | System building drills | ⬜ `░░░░░░░░░░` 0% |
| 2 | Public eval harness + blog | ⬜ `░░░░░░░░░░` 0% |
| 3 | System design + Kleppmann | ⬜ `░░░░░░░░░░` 0% |
| 4 | AI safety + STAR method | ⬜ `░░░░░░░░░░` 0% |
| 5 | Mock interviews + apply | ⬜ `░░░░░░░░░░` 0% |

**Parallel track:** ML systems and internals study throughout all phases.

---

## What I'm Using

**Courses**
- Harvard CS50P — Python + CS fundamentals
- Khan Academy — Mathematics (working up to linear algebra and calculus)

**Video**
- 3Blue1Brown — Neural networks, linear algebra, calculus series
- Computerphile — CS concepts

**Books**
| Title | Author | Status |
|-------|--------|--------|
| AI Engineering | Chip Huyen | ✅ Finished |
| Build a Large Language Model From Scratch | Sebastian Raschka | 🟡 In progress |
| LLM Engineer's Handbook | — | 🟡 In progress |
| 50 Algorithms Every Programmer Should Know | — | 🟡 In progress |
| Prompt Engineering for Generative AI | — | 🟡 In progress |
| Designing Machine Learning Systems | — | 🟡 In progress |
| Designing Data-Intensive Applications | Martin Kleppmann | 🟡 In progress |

**Practice**
- Daily LeetCode — learning-first workflow, one problem per day
- Papers implemented from scratch — full architectures in NumPy, every line written by hand

---

## Research Papers

| # | Paper | Authors | Read | Coded |
|---|-------|---------|------|-------|
| 1 | DataPerf: Benchmarks for Data-Centric AI | Mazumder et al. | ✅ | ⬜ |
| 2 | GPT-3: Language Models are Few-Shot Learners | Brown et al. | ✅ | ⬜ |
| 3 | Attention Is All You Need | Vaswani et al. | ✅ | ✅ |
| 4 | AdderNet: Do We Really Need Multiplications? | Chen et al. | ✅ | ⬜ |
| 5 | Small Language Models are the Future of Agentic AI | Belcak et al. | ✅ | ⬜ |

---

## Transformer From Scratch ✅

*Attention Is All You Need (Vaswani et al., 2017) — implemented end to end in pure NumPy. Both halves of the architecture plus a working training loop.*

| Session | File | Built |
|---------|------|-------|
| 1 | [`01_attention.py`](transformer/01_attention.py) | Scaled dot-product attention — Q/K/V, scores, softmax, weighted blend |
| 2 | [`02_multihead_attention.py`](transformer/02_multihead_attention.py) | Parallel heads, concatenation, output projection |
| 3 | [`03_positional_encoding.py`](transformer/03_positional_encoding.py) | Sin/cos position fingerprints |
| 4 | [`04_encoder_block.py`](transformer/04_encoder_block.py) | Attention + FFN + residual connections + layer norm |
| 5 | [`05_transformer_encoder.py`](transformer/05_transformer_encoder.py) | Stacked blocks with independent per-block weights |
| 6 | [`06_decoder.py`](transformer/06_decoder.py) | Masked self-attention + cross-attention + FFN |
| 7 | [`07_loss.py`](transformer/07_loss.py) · [`07_train_tiny.py`](transformer/07_train_tiny.py) | Cross-entropy loss, gradients, a model that learns |

**Results:** the tiny model trains from loss 1.45 → 0.001 and solves its task 4/4. Proved attention is order-blind (shuffled sentences gave byte-identical output), then proved positional encoding fixes it. Proved causal masking zeroes the upper triangle while rows still sum to 1.

---

## Certifications

| Certificate | Provider | Status |
|-------------|----------|--------|
| AWS Certified Machine Learning — Associate | Amazon | 🟡 In progress |
| AWS Certified Machine Learning — Specialty | Amazon | ⬜ Planned (~1 year) |

---

## Daily LeetCode Log

| Day | Problem | Pattern | Difficulty |
|-----|---------|---------|------------|
| 01 | Robot Return to Origin | Running counter balance | Easy |
| 02 | Check if Strings Can Be Made Equal | Group and compare | Easy |
| 03 | Matrix Cyclic Shift | Cyclic transformation | Medium |
| 04 | Grid Equal Sum Partition | Prefix sum | Medium |
| 05 | Flip Submatrix | Two pointer reversal | Medium |
| 06 | Biggest Rhombus Sums | Simulation + deduplication | Medium |
| 07 | Find Missing Binary String | Cantor's diagonal argument | Medium |
| 08 | Check if Array is Sorted and Rotated | Rotation point detection | Easy |
| 09 | Partition Array According to Given Pivot | Three-way partition | Medium |
| 10 | Matrix Rotation | Transpose + row reversal | Medium |
| 11 | Largest Submatrix with Rearrangements | Histogram heights + greedy sort | Medium |
| 12 | Number Complement | Bitmask XOR | Easy |
| 13 | Path Existence Queries in a Graph | Connected components via labeling | Medium |
| 14 | Destroying Asteroids | Greedy with sorting | Medium |

**Parked:** Maximum Total Value of K Distinct Subarrays (Hard) — explored at the intuition level, best-first search with a heap. Returning to it once heap mechanics are solid.

---

## Patterns Learned

- **Running counter balance** — initialize, modify in loop, check final state
- **Group and compare** — split into independent groups, check equivalence
- **Cyclic transformation** — use `k % n` for effective shift, slice to rotate
- **Prefix sum** — running total checked against a target at each step
- **Two pointer reversal** — one pointer each end, moving inward
- **Simulation + deduplication** — simulate every case, set handles duplicates
- **Cantor's diagonal argument** — construct a value guaranteed to differ from every item
- **Rotation point detection** — count drops, check the wrap
- **Three-way partition** — split into less, equal, greater buckets preserving order
- **Transpose + reverse** — rotate a matrix with `zip(*mat)` then reverse each row
- **Histogram heights + greedy sort** — build per-cell heights, sort descending per row, maximize `height × width`
- **Bitmask XOR** — flip all bits within a width by XOR against an all-ones mask
- **Connected components via labeling** — label reachable groups, then answer queries by comparing labels
- **Greedy with sorting** — sort ascending and consume in order, because each success expands what's reachable next

**Verification technique:** when a greedy strategy is *claimed* optimal, brute-force the full search space on tiny inputs. 3000 random trials vs. all orderings → 0 mismatches. Turns "I think this works" into evidence. This is differential testing.

---

## ML Systems & Internals Progress

**Transformer architecture**
- [x] Token and positional embeddings
- [x] Layer normalization
- [x] GELU activation
- [x] Multi-head attention — Query, Key, Value mechanics
- [x] Feedforward networks
- [x] Residual connections
- [x] Output head and text generation loop
- [x] Parameter counting
- [x] Causal masking and cross-attention
- [x] Loss functions and cross entropy
- [x] Training loop — forward, loss, gradient, update
- [ ] Backpropagation — gradients built numerically so far; real backprop still to come

**Deep learning foundations**
- [x] McCulloch–Pitts neuron (1943) and Rosenblatt's perceptron (1958)
- [x] Activation functions and why nonlinearity is required
- [x] CNN pipeline — convolution, max pooling, flatten, dropout, softmax

---

## Recent Activity

*Newest first — full session details in the [/logs](logs) folder.*

**Hours studied:** see the [hours log](HOURS.md). Logged from Day 38, estimated for Days 14–37.

- **Day 38** — autograd part 5: **my engine trained its first neuron**, loss 9 → 0.16. Worked the first step by hand, then fixed gradients piling up between passes. [Log](days/day_38.md)
- **Day 37** — short day: four cards (logs, reused boxes, length checks, activations). [Log](days/day_37.md)
- **Day 36** — autograd part 4: found my engine doubling grads when a box is reused (8 instead of 4), fixed it, 6 tests pass. Logs as "how many steps and a bit." LeetCode 387. [Log](days/day_36.md)
- **Day 35** — autograd part 3: `visit()` (recursion, topological sort) + one `backwards()` call fills every grad, gradient-checked with 4 tests. Best card day yet: 55%. Rust moved to my OS project. [Log](days/day_35.md)
- **Day 34** — first Saturday Week Test: 50% (4/8). Pooling vs. projection finally kept apart; `mean_pool()` written from blank with NumPy. Misses: subtracting negatives in grads, and `mut` on a struct instance. [Log](days/day_34.md)
- **Day 33** — cards 45% (three of yesterday's slips fixed). Wrote `backwards_grad()` with the `+` and `*` rules: my autograd engine computed real gradients (2.0, 3.0, 1). Learned grads flow backward, and order matters. [Log](days/day_33.md)
- **Day 32** — short, low-energy day (no coffee). Cards 30% right + 50% shaky; slices and shadowing held. Worked out every box's grad by hand for `backward()` (`+` passes through, `*` → the other side's value). Sessions now open with a journey map. [Log](days/day_32.md)
- **Day 31** — cards 43% (dot() graduated). Step 6 started: my own `Value` class records how every number was made (magic methods `__add__`/`__mul__`). Rust slices re-taught. Confirmed I learn best one idea at a time. [Log](days/day_31.md)
- **Day 30** — several long-running card errors fixed (derivative definition, update rule, softmax, shapes). New teaching rules: open questions, clarify before grading, intuition-first what-if conversations. Found that the input does double duty in the slope (×2 input → ×5 slope). [Log](days/day_30.md)
- **Day 29** — light day (cards) after missing Fri + Sat. Progress inside the misses (layer by hand 2/3, W shape right, &mut rule right). New plan: a cumulative Saturday Week Test, starting Dec 19. [Log](days/day_29.md)
- **Day 28** — loss vs. slope held (3/3). Finished backprop by hand for one neuron: `chain_slope` gives exactly 8.0 (vs. 7.99999… nudged), and w = −1 shows a dead ReLU (loss 1, slope 0). [Build](builds/05-chain/) · [Log](days/day_28.md). Rust 4.3: slices.
- **Day 27** — short day: stopped the cards to master loss vs. slope (altitude vs. tilt). Rebuilt with an interactive graph, the look-alikes table (plus cross-entropy), a training-loop diagram and a formula sheet. [Log](days/day_27.md)
- **Day 26** — step 5: the chain rule (multiply along a path, add across paths), proved numerically with my own `slope()` (whole chain = product of links). Started backprop by hand for one neuron. Dec 9 checkpoint: keep learning the math on the fly. [Log](days/day_26.md)
- **Day 25** — short late session after a full day of AWS practice questions. Step 5 begins: the chain rule (slopes multiply along a chain, which is why backprop gets every slope in one backward pass). [Log](days/day_25.md)
- **Day 24** — fourth build, [`builds/04-slope`](builds/04-slope): a numerical derivative and gradient descent from scratch (converges at lr 0.1, diverges at 1.05). First solo `dot()` from a blank file. Rust ch. 4.2: borrowing, one `&mut` at a time, no dangling references. Rebuilt the review system (one concept per card, explicit questions). [Log](days/day_24.md)
- **Day 23** — step 4: training follows the slope. Gradient descent on a toy valley (why the update subtracts, why steps shrink, what too big a learning rate does). Found the deeper root of the row/column mix-up. Build `04-slope` in progress. [Log](days/day_23.md)
- **Day 22** — step 3: the loss. Third build, [`builds/03-loss`](builds/03-loss): `softmax()` + `cross_entropy()` from scratch, matching the hand calculation; found 3 bugs from the output alone. Found two root causes behind repeated card misses ("layer" = transformer block; `W[0]` read as a column). AI Talk #2: temperature → RLHF → reward hacking → red-teaming Constitutional AI. [Log](days/day_22.md)
- **Day 21** — Saturday light day. First "AI Talk": a 12-line bigram language model → why counting can't scale → Othello-GPT world models → why deception is a safety problem. Rust ch. 4.1 ownership (moves, Copy, clone, and why a double free is what ownership prevents). [Log](days/day_21.md)
- **Day 20** — step 2: a layer is a matrix multiply. Second build, [`builds/02-layer`](builds/02-layer): `column()` + `layer()` on top of my own `dot()`/`relu()`, matching the hand calculation; debugged a return-inside-the-loop bug from the wrong outputs. Rust ch. 3.3–3.5
- **Day 19** — step 1 of the backprop path: a neuron is a dot product. First portfolio build, [`builds/01-neuron`](builds/01-neuron): loop and NumPy versions, cross-checked, with input validation. Rust ch. 3.1–3.2
- **Day 18** — back after 26 days; new plan: build backprop from scratch, learning each piece of math (vectors → matrices → logs → derivatives → chain rule) when the build needs it. Fixed the dot product for good; Rust ch. 2 guessing game (`mut`, `Result`/`match`)
- **Day 17** — cross-attention, convergence, numerical gradients vs. backprop, logarithms, dot vs. element-wise vs. outer products; first Rust program. Decision: next stretch is backprop-driven, learning the math (vectors → matrices → logs → derivatives → chain rule) on the fly
- **Day 16** — review day that found the real bottleneck: math foundations (matrix multiplication, exponents, fractions), not ML concepts. Learned matrix multiplication properly, which resolved the attention vs. feed-forward swap; why nonlinearity is needed (straight lines can't turn around)
- **Day 15** — first immersion day: deep dives on ReLU (hinges, folding, why depth needs nonlinearity), embeddings and the dot product, softmax stability, multi-head attention (why heads exist, who decides their jobs, the Bitter Lesson); previewed *Attention Residuals* (2026). Program now includes daily Rust, math-first paper primers, and spaced-repetition learning steps
- **Day 14** — re-entry after 29 days: rebuilt the Transformer from memory (~half recalled cold), fixed five mix-ups (backprop vs. forward pass, softmax vs. feed-forward, order-blindness, where values blend, where positional encoding lives), new "transformer as a building" map. Sessions now run as a structured program: spaced review, paper roadmap, math track, LeetCode ladder, systems drills
- **Day 13** — index-expression drill (5/6, the recurring bug is closing out), Destroying Asteroids via greedy-with-sorting, **completed *Attention Is All You Need* from scratch** — decoder with masked + cross-attention, cross-entropy loss, and a training run that actually learns (7/7 sessions)
- **Day 12** — deep learning foundations: McCulloch–Pitts neuron (1943), Rosenblatt's perceptron (1958), activation functions, full CNN pipeline; spaced-retrieval re-attempt of Check if Array Is Sorted and Rotated (pattern not retained — logged honestly)
- **Day 11** — Transformer session 6: causal masking built and proven; deep dives on Q/K/V separation, the feed-forward's purpose, cross-attention, and why decoder-only architectures won
- **Day 10** — Path Existence Queries in a Graph: sorted values split into islands, answered by connected-component labels
- **Day 09** — Transformer session 5: stacked encoder blocks into a full encoder with independent per-block weights
- **Day 08** — Transformer sessions 3 & 4: positional encoding (sin/cos "clock dials"), full encoder block with residuals and layer norm
- **Day 07** — CS50P libraries; Transformer session 2: multi-head attention
- **Day 06** — Heaps (concept level); Transformer session 1: scaled dot-product attention
- **Day 05** — CS50P exceptions, dict/tuple/set practice, finished *AI Engineering* (Chip Huyen), hard LeetCode explored at intuition level
- **Day 04** — Kleppmann Ch.2 continued, three-way partition LeetCode
- **Day 03** — AWS Glue ETL, Kleppmann Ch.2, transformer paper — vectors and embeddings
- **Day 02** — GPT-2 internals, transformer components
- **Day 01** — CS50P, first LeetCode problems

---

## Up Next

- **Stage 1: Learning machinery.** *Learning representations by back-propagating errors* (Rumelhart, Hinton & Williams, 1986): build a scalar autograd engine, then replace the numerical gradients in the training loop with real backpropagation.
- Then Adam (Kingma & Ba, 2014) and ResNet (He et al., 2015), each built and ablated.

---

## About

Penetration tester making a deliberate career pivot into AI/ML engineering. No formal math background, some Python experience, strong systems-thinking instinct from security work.

Every commit is a real session. Every problem log shows the actual mistakes.

**GitHub:** [Silverprompter](https://github.com/Silverprompter) | **Goal:** Anthropic AI/ML Engineer
