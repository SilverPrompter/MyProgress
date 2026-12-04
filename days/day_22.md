# Day 22

*December 3, 2026 · Back after a busy week (missed Mon–Wed) · Step 3 of the backprop path: the loss · Third portfolio build*

---

## Review: 15 cards

**3 right, 12 missed or shaky (20%)**, after 5 days away. The low score mattered less than what the misses showed. Asking *what I was picturing* found two real root causes:

1. **"Layer" means two things.** Every time I explained a layer, I was picturing the **transformer block** (the "N×" box with attention, feed-forward, and normalization). On the backprop path, a layer is the small thing: **many neurons sharing one input, each with its own weights and bias**, `ReLU(x @ W + b)`. The small one sits inside the big one.
2. **I was reading `W[0]` as a column.** Python stores a list of lists **row by row**: `W[0]` is the first *row*, and `W[0][1]` is row 0, item 1. Getting a column means walking the rows, which is why I needed `column()` on Day 20.

Also:
- The matrix picture was leaking into flat two-list problems. A dot product is just `for i in range(len(a)): total += a[i] * b[i]`: one position, one bracket each.
- **Neighbor pairs: `range(len(nums) - 1)`, unaided for the first time** (5th try).
- Compile error vs. panic: right. Rule of thumb: *if you can spot the problem by reading the code, so can the compiler.*
- Rust `1..4` starts at **1**. Read the left number before answering.

## Recap: a layer by hand

Checklist for every neuron, one line each: **column → products → sum + bias → ReLU.** My arithmetic was fine. The mistakes came from skipped steps (leaving out x, then the bias) and chaining operations on one line.

**ReLU is not 0-or-1.** ReLU(1.5) = 1.5: negatives become 0, positives pass through unchanged. The 0-or-1 version is the **step function** from Rosenblatt's 1958 perceptron. Its slope is 0 everywhere, so training can't learn through it.

---

## ML step: the loss

To train, a network needs **one number** for how wrong it was. Backprop starts from that number.

```
last layer → logits → softmax → probabilities → cross-entropy → loss
```

- **Logit:** the raw score for each possible answer (the s in eˢ).
- **Softmax:** exponentiate (everything becomes positive), then divide by the total (everything adds up to 1).
- **Cross-entropy:** loss = −ln(p of the correct answer).

| | cat | dog | bird |
|---|---|---|---|
| logits | 2 | 1 | 0 |
| softmax | 0.665 | 0.245 | 0.090 |
| loss if this is the truth | **0.41** | 1.41 | **2.41** |

The loss measures **how little probability the model gave the truth**. Certain and right costs 0, and confidently wrong is punished hardest. Training raises p for the truth, which lowers the loss.

---

## Python build: [`builds/03-loss/`](../builds/03-loss)

`softmax()` and `cross_entropy()` from a blank file, matching the hand calculation (the probabilities sum to 1.0). **No fill-in-the-blanks skeleton this time.** Three bugs, each found from the output:

| Bug | Clue |
|---|---|
| Returned `exps` instead of `probs` | The "probabilities" were 7.39, 2.72, 1: the eˢ values |
| `total =+ x` replaces instead of adding | 7.389 ÷ total = 7.389, so total must have been 1 |
| Extra `total += e/total` inside the second loop | First value right, later ones too small |

Getting the right answer's probability: `probs[correct]`, using the position, not `max(probs)`, which only works when the truth happens to be the top answer.

---

## AI Talk #2: from temperature to red-teaming Constitutional AI

A discussion only, getting harder each step:
- **Temperature** divides the logits before softmax. Low = sharp (near greedy), high = flat (more random).
- **Creativity vs. randomness:** the logits hold the knowledge (what's plausible). Temperature is just the adventurousness dial. Top-p sampling cuts off the nonsense tail.
- **Softmax only cares about differences** between logits, so subtracting the max prevents overflow (`math.exp(1000)` crashes) without changing the answer.
- **Perplexity:** how many options the model is effectively torn between. Lower perplexity = a better **imitator**, not necessarily a better **helper**.
- **InstructGPT / RLHF (Reinforcement Learning from Human Feedback):** a 1.3B model tuned on human ratings beat the 175B original. Post-training cost under 2% of pretraining.
- **Reward hacking (Goodhart's law):** a model trained on ratings learns sycophancy, a confident tone, and length. A **reward model** learns to predict the raters, so ~40 people can teach a judge that scores millions of answers.
- **Constitutional AI:** written principles, then critique → revise, then AI feedback instead of human feedback.
- **Red-teaming it:** my attacks were slang, symbols, and roundabout wording (matching *mismatched generalization*, Wei et al., 2023) and messing with sampling settings, which also matches published work. Plus: the AI judge shares the student's blind spots.

---

## Numbers

- Cards: 15 (3 ✅ 12 🟡/❌), 7 new (two root-cause cards, ReLU vs. step, 4 loss cards)
- Builds: 3 (`01-neuron`, `02-layer`, `03-loss`)
- Backprop path: steps 1–3 of 6 done
- AI Talks: 2

## Next: Day 23

- Cards: today's misses + the root-cause cards (C116, C117) first
- **Step 4: training follows the slope** (derivatives)
- Rust ch. 4.2: references and borrowing
- AWS: make time for practice questions this week
