# csp-solver

A constraint solver, and a timetable built on it.

Scheduling problems are easy to state and awful to brute force. Ten lessons
across six slots and two rooms is 62 billion arrangements, almost all invalid
for reasons you could have noticed immediately.

```
$ python3 csp.py --timetable

  10 sessions, 6 slots, 2 rooms
  12 placements each, 61,917,364,224 raw combinations

  Mon        period 1
      3A maths (Rossi) in R1
      3B latin (Conti) in R2
  ...
  found in 10 nodes.
```

## Not a faster search — a smaller one

```
$ python3 csp.py --queens 8

  none (plain backtracking)                    113          113
  arc consistency only                          10           20
  most-constrained variable only               113          113
  least-constraining value only                128          128
  everything                                     9           14
```

**Arc consistency (AC-3).** Before searching, delete values that cannot appear
in any solution, and cascade. Often this alone solves the problem.

**Variable ordering.** Try the most constrained variable first — failing at
depth 40 means unwinding 40 decisions.

**Value ordering.** Try the value that rules out fewest options elsewhere.

**Conflict-directed backjumping.** On failure, return to the decision that
actually caused it.

Every heuristic can be switched off, which is how the tests show each earns its
place rather than asserting it.

## Two findings the tests now pin

**Choosing the most constrained variable does nothing on its own** — row three
above is identical to row one. Without propagation no domain ever shrinks, so
every variable looks equally constrained and the heuristic has nothing to
choose between. It only pays once something is pruning.

**Value ordering is the one heuristic that can make the search bigger.** Row
four is *worse* than plain backtracking: ordering values by how much they rule
out has a cost, and on a dense problem like n-queens the natural order is
already reasonable, so the cost is paid and not recovered. It is not free, and
the table says so rather than quietly leaving it out.

**Backjumping does nothing on n-queens.** Every pair of queens is constrained,
so every failure implicates every assigned variable and there is never a level
worth skipping. It is not useless — it is for sparse graphs:

```
$ python3 csp.py --backjump-demo

  'a' and 'z' cannot be satisfied together, with six irrelevant
  variables between them in the search order.

  plain backtracking         21,845        0
  with backjumping               29       24
```

Backjumping is forced **off** in `solve_all()`: it is sound for finding *a*
solution, but the same reasoning can skip branches holding other solutions.

## Correctness

The backbone is exhaustive n-queens. Solution counts for n = 1..8 are known
constants (1, 0, 0, 2, 10, 4, 40, 92), so enumerating them checks the entire
search against something that cannot be fudged. Every solution is then verified
independently, in case the constraints and the search share a mistake.

Also sudoku (solved and validated square by square), map colouring, and a
timetable whose output is checked against every constraint directly rather than
by trusting the model.

## Usage

```python
csp = CSP()
csp.add_variable("x", [1, 2, 3])
csp.add_variable("y", [1, 2, 3])
csp.add_constraints(different("x", "y"))
csp.solve()
```

Stdlib only. Tests: `python3 -m pytest test_csp.py` (48 tests)

## Not handled

Finite domains only — no intervals, no real-valued variables, no optimisation
(this finds *a* solution, not the best one). Arc consistency uses binary
constraints only; wider ones are still enforced, just later. No restarts, no
clause learning, no symmetry breaking.
