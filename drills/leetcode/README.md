# LeetCode Log

Problems solved and the pattern behind each one. Earlier solutions are in [`code/`](../../code).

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
| 36 | First Unique Character in a String ([code](first_unique_char.py)) | Hash-map counting | Easy |

**Parked:** Maximum Total Value of K Distinct Subarrays (Hard) — explored at the intuition level, best-first search with a heap. Returning to it once heap mechanics are solid.

## Patterns learned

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
- **Hash-map counting** — one pass to count, a second pass to find the position

**Verification technique:** when a greedy strategy is *claimed* optimal, brute-force the full search space on tiny inputs. 3000 random trials vs. all orderings → 0 mismatches. Turns "I think this works" into evidence. This is differential testing.
