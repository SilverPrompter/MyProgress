# 03 · The loss: softmax + cross-entropy

Step 3 of the backprop path. A network's last layer outputs raw scores (**logits**), one per possible answer. To train, the network needs **one number** that says how wrong it was. That number is the **loss**, and backprop starts from it.

```
last layer → logits → softmax → probabilities → cross-entropy → loss (one number)
```

## What the code does

**`softmax(logits)`** turns raw scores into probabilities:
1. Exponentiate every logit (`math.exp`): e^s is always positive, so negatives can't survive.
2. Add them up.
3. Divide each one by the total, so they add up to 1.

**`cross_entropy(probs, correct)`** returns `-ln(probs[correct])`, where `correct` is the **index** of the right answer. It only looks at the probability the model gave the truth.

## Results (match the hand calculation)

| | cat | dog | bird | sum |
|---|---|---|---|---|
| logits | 2 | 1 | 0 | |
| e^s | 7.39 | 2.72 | 1 | 11.11 |
| softmax | 0.665 | 0.245 | 0.090 | **1.0** |

| Truth | p given to the truth | Loss = −ln(p) |
|---|---|---|
| cat | 0.665 | **0.41** |
| bird | 0.090 | **2.41** |

The loss measures **how little probability the model gave the truth**. Certain and right: −ln(1) = 0. Confidently wrong: the loss shoots toward infinity as p goes to 0. Training nudges the weights to raise p for the truth, which lowers the loss.

## Run it

```
python loss.py
```

## Bugs I hit (and the clue that found each one)

| Bug | Clue in the output |
|---|---|
| Returned `exps` instead of `probs` | The "probabilities" were 7.39, 2.72, 1: the e^s values |
| `total =+ x` instead of `total += x` (replaces instead of adds) | 7.389 ÷ total = 7.389, so total had to be 1 (just the last value, e⁰) |
| An extra `total += e/total` inside the second loop | First probability right, later ones too small: total kept growing mid-loop |
| `min(probs)` / `max(probs)` to get the right answer's probability | `max` only works when the truth happens to be the biggest; `probs[correct]` uses the position |

I also returned the loss computed two ways (`-math.log(p)` and `math.log(p) * -1`) to check they agree. They do.

## Next

Step 4: training follows the slope (derivatives). The loss is the number we'll take the slope of.
