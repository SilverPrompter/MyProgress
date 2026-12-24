# Day 37 — Short day: four cards

*December 23, 2026 (Wednesday) · Cafe · Slept okay, coffee · Stopped after four cards to take a break day*

## Cards (1 right, 3 shaky, 0 wrong)

- **ReLU vs. the on/off switch (right):** the switch's graph is flat, so its slope is 0 and a weight can't learn through it.
- **Logs (shaky):** a log counts the steps to a number, with the base as the step size. log₂(20) = ln(20) ÷ ln(2) = 4.32.
- **A box used twice (shaky):** being in the visit list means a box *gives* its grad. If it's listed twice it gives twice, so its parents get too much while its own grad stays correct.
- **Length check (shaky):** mismatched lists crash with an `IndexError` partway through. Check first, and use `raise ValueError(...)`, not `return`.

## Rust (Tuesday night, OS project)

Another test, and more functions in `impl` blocks. `:` means "has this type" (`text: String`). `::` calls something on the type itself (`String::from`).

## Next

Finish the cards, then train a first neuron with my autograd engine.
