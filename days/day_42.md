# Day 42 — Training on more than one example

*December 31, 2026 – January 1, 2027 (Thursday into Friday) · About 4 hours, spread over two days · Cards: 1 right, 5 shaky of 6*

---

## Build: one neuron, three examples

My neuron had only ever trained on one example. Its loss was 0, and it still got every other input wrong. So I trained it on three. [Code and results](../builds/06-autograd)

- **It found the pattern on its own:** w = 2.001 and b = 5.997, and the rule behind the data was 2x + 6.
- **It works on an input it never saw:** x = 10 gives 26. The one-example version says 43.6.
- **Then I broke it:** a learning rate of 0.1 was perfect for one example, but on three the loss went 29 → 116 → 596 → 3,198.
- **And fixed it:** average the losses instead of adding them up. With the same learning rate, the loss settles.

## Rules to remember

- **One example fits many answers.** More examples rule out the wrong ones.
- **Each example adds to the gradient,** so a sum grows with the amount of data. An average doesn't. Averaged squared errors are the **mean squared error**.
- **Overshooting:** the step is so big that w jumps past the goal and lands further away.
- **Generalization:** getting inputs right that were never in the training data. A low loss alone doesn't prove it.
- **Wrap plain numbers once. Never wrap a node.**
- **`err` is the plain difference. The loss is that difference squared.** dL/dw = 2 · err · x.

## Python rep

Find the position of the first IP address that appears only once. I finished it with help. **A list is looked up by position, a dictionary by its key,** and `ip = ips[i]` is the bridge between them.

## Cards

- **Right:** rows and columns of a weight matrix (shaky the last two times)
- **Shaky:** what each training step does, the power rule, why ln(x) is negative below 1, what changes when the target changes, which way w moves

## Rust

- **`::` and `.`:** `::` reaches into a type or module (`String::from`), and `.` works on a value I already have (`name.len()`).
- **`Option` and `Result`:** `Option` says a value is there or it isn't. `Result` also carries the error, so it says why something failed.
- **`impl` and `trait`:** `impl` holds the working code for a type's methods. A `trait` lists what a type must be able to do.

## Fuzzy

Predicting what will happen when I change something, and going from a position to an item to its count.

## Next

The third Week Test, then a neuron with more than one input.
