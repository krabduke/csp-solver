#!/usr/bin/env python3
"""A constraint solver, and a timetable built on it.

Scheduling problems are easy to state and awful to brute force. A week of
lessons with a handful of teachers and rooms has more arrangements than atoms
in anything you would care to count, and almost all of them are invalid for
reasons you could have noticed immediately.

The way through is not a faster search but a smaller one:

    Arc consistency   Before searching at all, delete values that cannot
                      possibly appear in any solution. If x must differ from y
                      and y can only be 3, then 3 leaves x's domain -- and that
                      deletion often cascades. Frequently this alone solves the
                      problem.

    Variable order    Try the most constrained variable first. Failing early is
                      cheap; failing at depth 40 means unwinding 40 decisions.
                      This one heuristic is usually worth more than everything
                      else combined.

    Value order       Within a variable, try the value that rules out fewest
                      options elsewhere, so the first branch is the likeliest
                      to work.

    Backjumping       When a dead end is reached, return to the decision that
                      actually caused it rather than the most recent one.

The solver is generic; `timetable.py` is one application of it. Every heuristic
can be switched off, which is how the tests show each one earns its place
rather than asserting it.
"""
from __future__ import annotations

import argparse
import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Hashable, Iterator, Sequence

Value = Hashable
Name = Hashable


class Unsatisfiable(Exception):
    """Raised when a problem is proven to have no solution."""


@dataclass
class Constraint:
    """A restriction over some variables.

    Binary constraints -- exactly two variables -- can additionally be used by
    arc consistency, which is where most of the pruning comes from. Anything
    wider is still enforced, just later.
    """

    variables: tuple[Name, ...]
    predicate: Callable[..., bool]
    name: str = ""

    @property
    def is_binary(self) -> bool:
        return len(self.variables) == 2

    def holds(self, assignment: dict[Name, Value]) -> bool:
        """True unless every variable is assigned and the predicate fails.

        A partial assignment cannot violate a constraint it does not yet cover,
        so the answer is True until the last variable lands.
        """
        if any(v not in assignment for v in self.variables):
            return True
        return self.predicate(*(assignment[v] for v in self.variables))

    def satisfied_by(self, *values: Value) -> bool:
        return self.predicate(*values)


def different(*names: Name) -> list[Constraint]:
    """All-different, decomposed into pairwise constraints.

    Kept binary on purpose: a single n-ary all-different could not participate
    in arc consistency, and the pruning matters more than the compactness.
    """
    return [
        Constraint((a, b), lambda x, y: x != y, name=f"{a} != {b}")
        for a, b in itertools.combinations(names, 2)
    ]


@dataclass
class Stats:
    nodes: int = 0
    backtracks: int = 0
    values_pruned: int = 0
    consistency_passes: int = 0
    jumps: int = 0

    def __str__(self) -> str:
        return (f"nodes {self.nodes:,}  backtracks {self.backtracks:,}  "
                f"pruned {self.values_pruned:,}  jumps {self.jumps:,}")


class CSP:
    def __init__(self) -> None:
        self.domains: dict[Name, list[Value]] = {}
        self.constraints: list[Constraint] = []
        self._by_variable: dict[Name, list[Constraint]] = {}
        self._neighbours: dict[Name, set[Name]] = {}

    # ---- building
    def add_variable(self, name: Name, domain: Sequence[Value]) -> None:
        if name in self.domains:
            raise ValueError(f"variable {name!r} already exists")
        if not domain:
            raise ValueError(f"variable {name!r} has an empty domain")
        self.domains[name] = list(domain)
        self._by_variable.setdefault(name, [])
        self._neighbours.setdefault(name, set())

    def add_constraint(self, constraint: Constraint) -> None:
        for variable in constraint.variables:
            if variable not in self.domains:
                raise ValueError(f"constraint refers to unknown variable {variable!r}")
        self.constraints.append(constraint)
        for variable in constraint.variables:
            self._by_variable[variable].append(constraint)
            self._neighbours[variable].update(
                v for v in constraint.variables if v != variable)

    def add_constraints(self, constraints: Sequence[Constraint]) -> None:
        for constraint in constraints:
            self.add_constraint(constraint)

    # ---- consistency
    def _binary_between(self, a: Name, b: Name) -> list[Constraint]:
        return [c for c in self._by_variable[a] if c.is_binary and b in c.variables]

    def _revise(self, domains: dict[Name, list[Value]], a: Name, b: Name,
                stats: Stats) -> bool:
        """Remove values of `a` with no partner in `b`. True if anything went."""
        removed = False
        surviving = []
        for value in domains[a]:
            supported = False
            for other in domains[b]:
                ok = True
                for constraint in self._binary_between(a, b):
                    args = (value, other) if constraint.variables[0] == a else (other, value)
                    if not constraint.satisfied_by(*args):
                        ok = False
                        break
                if ok:
                    supported = True
                    break
            if supported:
                surviving.append(value)
            else:
                removed = True
                stats.values_pruned += 1
        domains[a] = surviving
        return removed

    def arc_consistency(self, domains: dict[Name, list[Value]] | None = None,
                        stats: Stats | None = None,
                        queue: deque | None = None) -> bool:
        """AC-3. Returns False if some domain empties, which proves failure.

        Only arcs that could have been affected are re-queued, which is what
        separates AC-3 from repeatedly checking everything.
        """
        domains = self.domains if domains is None else domains
        stats = stats or Stats()
        stats.consistency_passes += 1

        if queue is None:
            queue = deque(
                (a, b) for a in domains for b in self._neighbours[a]
                if self._binary_between(a, b)
            )

        while queue:
            a, b = queue.popleft()
            if self._revise(domains, a, b, stats):
                if not domains[a]:
                    return False
                for c in self._neighbours[a]:
                    if c != b and self._binary_between(c, a):
                        queue.append((c, a))
        return True

    # ---- search
    def _select_variable(self, domains: dict[Name, list[Value]],
                         assignment: dict[Name, Value], use_mrv: bool) -> Name:
        unassigned = [v for v in domains if v not in assignment]
        if not use_mrv:
            return unassigned[0]
        # Fewest remaining values, breaking ties on degree: the variable
        # involved in most constraints with variables still unassigned.
        return min(unassigned, key=lambda v: (
            len(domains[v]),
            -sum(1 for n in self._neighbours[v] if n not in assignment),
        ))

    def _order_values(self, variable: Name, domains: dict[Name, list[Value]],
                      assignment: dict[Name, Value], use_lcv: bool) -> list[Value]:
        if not use_lcv:
            return list(domains[variable])

        def ruled_out(value: Value) -> int:
            total = 0
            for neighbour in self._neighbours[variable]:
                if neighbour in assignment:
                    continue
                for other in domains[neighbour]:
                    for constraint in self._binary_between(variable, neighbour):
                        args = ((value, other) if constraint.variables[0] == variable
                                else (other, value))
                        if not constraint.satisfied_by(*args):
                            total += 1
                            break
            return total

        return sorted(domains[variable], key=ruled_out)

    def _consistent(self, variable: Name, value: Value,
                    assignment: dict[Name, Value]) -> tuple[bool, set[Name]]:
        """Check every constraint touching `variable`.

        Also returns the variables involved in whichever constraint failed --
        the conflict set that backjumping needs to know where to return to.
        """
        trial = dict(assignment)
        trial[variable] = value
        for constraint in self._by_variable[variable]:
            if not constraint.holds(trial):
                return False, {v for v in constraint.variables if v != variable}
        return True, set()

    def solve(self, use_arc_consistency: bool = True, use_mrv: bool = True,
              use_lcv: bool = True, use_backjumping: bool = True,
              stats: Stats | None = None) -> dict[Name, Value] | None:
        """First solution, or None. Every heuristic can be disabled."""
        found = self._run(1, use_arc_consistency, use_mrv, use_lcv,
                          use_backjumping, stats)
        return found[0] if found else None

    def solve_all(self, limit: int | None = None,
                  stats: Stats | None = None) -> list[dict[Name, Value]]:
        """Every solution.

        Backjumping is forced off here. It is sound for finding *a* solution --
        it skips branches that cannot resolve the recorded conflict -- but that
        same reasoning can skip branches holding other solutions, so it has no
        place in an exhaustive enumeration.
        """
        return self._run(limit, True, True, True, False, stats)

    def solutions(self, **kwargs) -> Iterator[dict[Name, Value]]:
        yield from self._run(kwargs.pop("limit", None), **kwargs)

    def _run(self, limit: int | None, use_arc_consistency: bool = True,
             use_mrv: bool = True, use_lcv: bool = True,
             use_backjumping: bool = True,
             stats: Stats | None = None) -> list[dict[Name, Value]]:
        stats = stats if stats is not None else Stats()
        domains = {k: list(v) for k, v in self.domains.items()}
        out: list[dict[Name, Value]] = []

        if use_arc_consistency and not self.arc_consistency(domains, stats):
            return out

        self._search({}, domains, stats, use_arc_consistency, use_mrv, use_lcv,
                     use_backjumping, out, limit)
        return out

    def _search(self, assignment: dict[Name, Value],
                domains: dict[Name, list[Value]], stats: Stats,
                use_arc_consistency: bool, use_mrv: bool, use_lcv: bool,
                use_backjumping: bool, out: list[dict[Name, Value]],
                limit: int | None) -> set[Name]:
        """Depth-first search with conflict tracking.

        Returns the conflict set: the assigned variables implicated in every
        failure below this point. An empty set means the subtree was exhausted
        without any constraint pointing at an earlier decision.
        """
        if len(assignment) == len(self.domains):
            out.append(dict(assignment))
            return set()

        stats.nodes += 1
        variable = self._select_variable(domains, assignment, use_mrv)
        conflicts: set[Name] = set()

        for value in self._order_values(variable, domains, assignment, use_lcv):
            ok, culprits = self._consistent(variable, value, assignment)
            if not ok:
                # Blame the variables in the constraint that rejected this
                # value, not simply whichever variable was assigned last.
                conflicts |= culprits
                continue

            assignment[variable] = value
            trimmed = {k: list(v) for k, v in domains.items()}
            trimmed[variable] = [value]

            viable = True
            if use_arc_consistency:
                queue = deque(
                    (n, variable) for n in self._neighbours[variable]
                    if n not in assignment and self._binary_between(n, variable)
                )
                viable = self.arc_consistency(trimmed, stats, queue)

            if viable:
                below = self._search(assignment, trimmed, stats,
                                     use_arc_consistency, use_mrv, use_lcv,
                                     use_backjumping, out, limit)
                del assignment[variable]
                stats.backtracks += 1

                if limit is not None and len(out) >= limit:
                    return set()

                if use_backjumping and variable not in below and below:
                    # Nothing about this variable caused the failure below, so
                    # no other value of it can fix that failure. Return the
                    # conflict straight past this level instead of trying the
                    # rest of the domain.
                    stats.jumps += 1
                    return below
                conflicts |= below - {variable}
            else:
                del assignment[variable]
                stats.backtracks += 1
                conflicts |= {v for v in self._neighbours[variable]
                              if v in assignment}

        return conflicts


# ------------------------------------------------------------- applications

def n_queens(n: int) -> CSP:
    """One variable per column, its value the row. The standard benchmark.

    Chosen because the number of solutions for small n is a known constant, so
    an exhaustive run is a real correctness check rather than a smoke test.
    """
    csp = CSP()
    for column in range(n):
        csp.add_variable(column, list(range(n)))

    for a, b in itertools.combinations(range(n), 2):
        offset = b - a
        csp.add_constraint(Constraint(
            (a, b),
            lambda x, y, d=offset: x != y and abs(x - y) != d,
            name=f"queens {a},{b}",
        ))
    return csp


def map_colouring(adjacency: dict[Name, list[Name]], colours: Sequence[Value]) -> CSP:
    csp = CSP()
    for region in adjacency:
        csp.add_variable(region, list(colours))
    seen = set()
    for region, neighbours in adjacency.items():
        for neighbour in neighbours:
            pair = tuple(sorted((str(region), str(neighbour))))
            if pair in seen or neighbour not in adjacency:
                continue
            seen.add(pair)
            csp.add_constraint(Constraint(
                (region, neighbour), lambda x, y: x != y,
                name=f"{region} != {neighbour}"))
    return csp


def sudoku(grid: list[list[int]]) -> CSP:
    """Zero means empty. A good test of arc consistency: an easy puzzle is
    usually solved by propagation alone, before search begins."""
    csp = CSP()
    for r in range(9):
        for c in range(9):
            given = grid[r][c]
            csp.add_variable((r, c), [given] if given else list(range(1, 10)))

    for i in range(9):
        csp.add_constraints(different(*[(i, c) for c in range(9)]))
        csp.add_constraints(different(*[(r, i) for r in range(9)]))
    for box_r in range(0, 9, 3):
        for box_c in range(0, 9, 3):
            cells = [(box_r + r, box_c + c) for r in range(3) for c in range(3)]
            csp.add_constraints(different(*cells))
    return csp


def timetable(sessions: list[tuple[str, str, str]], slots: list[tuple[str, int]],
              rooms: list[str]) -> CSP:
    """Assign each session a (day, period, room).

    A session is (class, subject, teacher). The constraints are the obvious
    ones and they are all binary, so arc consistency can use every one of them:
    a teacher, a room, and a class can each be in only one place at a time.
    """
    csp = CSP()
    placements = [(day, period, room)
                  for day, period in slots for room in rooms]

    for i, session in enumerate(sessions):
        csp.add_variable((i, *session), list(placements))

    variables = list(csp.domains)
    for a, b in itertools.combinations(variables, 2):
        _, class_a, subject_a, teacher_a = a
        _, class_b, subject_b, teacher_b = b

        # Two sessions may never share a room at the same time.
        csp.add_constraint(Constraint(
            (a, b), lambda x, y: x != y, name="room clash"))

        if teacher_a == teacher_b or class_a == class_b:
            # One teacher, or one class, cannot be in two places at once --
            # regardless of which room each is in.
            csp.add_constraint(Constraint(
                (a, b), lambda x, y: (x[0], x[1]) != (y[0], y[1]),
                name="teacher or class clash"))

        if class_a == class_b and subject_a == subject_b:
            # Spread repeats of a subject across different days.
            csp.add_constraint(Constraint(
                (a, b), lambda x, y: x[0] != y[0], name="same subject same day"))

    return csp


def format_timetable(solution: dict[Name, Value], slots: list[tuple[str, int]]) -> str:
    by_slot: dict[tuple[str, int], list[str]] = {}
    for (_, class_name, subject, teacher), (day, period, room) in solution.items():
        by_slot.setdefault((day, period), []).append(
            f"{class_name} {subject} ({teacher}) in {room}")

    lines = []
    for slot in slots:
        entries = by_slot.get(slot, [])
        lines.append(f"  {slot[0]:<10} period {slot[1]}")
        for entry in sorted(entries) or ["   -"]:
            lines.append(f"      {entry}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="A constraint solver.")
    ap.add_argument("--queens", type=int, default=8)
    ap.add_argument("--all", action="store_true", help="count every solution")
    ap.add_argument("--timetable", action="store_true")
    ap.add_argument("--backjump-demo", action="store_true",
                    help="a sparse problem where backjumping is the whole story")
    args = ap.parse_args()

    if args.timetable:
        _timetable_demo()
        return
    if args.backjump_demo:
        _backjump_demo()
        return

    print(f"\n  {args.queens}-queens\n")

    if args.all:
        stats = Stats()
        solutions = n_queens(args.queens).solve_all(stats=stats)
        print(f"    {len(solutions):,} solutions    {stats}")
        return

    print(f"  {'heuristics':<38} {'nodes':>9} {'backtracks':>12}")
    print("  " + "-" * 62)

    configurations = [
        ("none (plain backtracking)", dict(use_arc_consistency=False, use_mrv=False,
                                           use_lcv=False, use_backjumping=False)),
        ("arc consistency only", dict(use_arc_consistency=True, use_mrv=False,
                                      use_lcv=False, use_backjumping=False)),
        ("most-constrained variable only", dict(use_arc_consistency=False, use_mrv=True,
                                                use_lcv=False, use_backjumping=False)),
        ("least-constraining value only", dict(use_arc_consistency=False, use_mrv=False,
                                               use_lcv=True, use_backjumping=False)),
        ("everything", dict(use_arc_consistency=True, use_mrv=True,
                            use_lcv=True, use_backjumping=True)),
    ]

    for label, options in configurations:
        stats = Stats()
        solution = n_queens(args.queens).solve(stats=stats, **options)
        assert solution is not None
        print(f"  {label:<38} {stats.nodes:>9,} {stats.backtracks:>12,}")

    print("\n  Same problem, same answer. The search is not faster; it is smaller,")
    print("  and the gap widens sharply with n -- try --queens 16.")
    print("\n  Note the third row: choosing the most constrained variable does")
    print("  nothing on its own. Without propagation no domain ever shrinks, so")
    print("  every variable looks equally constrained and the heuristic has")
    print("  nothing to choose between. It only pays once something is pruning.\n")


def _timetable_demo() -> None:
    sessions = [
        ("3A", "maths", "Rossi"), ("3A", "maths", "Rossi"),
        ("3A", "physics", "Bianchi"), ("3A", "latin", "Conti"),
        ("3B", "maths", "Rossi"), ("3B", "physics", "Bianchi"),
        ("3B", "latin", "Conti"), ("3B", "english", "Greco"),
        ("4A", "physics", "Bianchi"), ("4A", "english", "Greco"),
    ]
    slots = [(day, period) for day in ("Mon", "Tue", "Wed") for period in (1, 2)]
    rooms = ["R1", "R2"]

    stats = Stats()
    solution = timetable(sessions, slots, rooms).solve(stats=stats)

    print(f"\n  {len(sessions)} sessions, {len(slots)} slots, {len(rooms)} rooms")
    print(f"  {len(slots) * len(rooms)} placements each, "
          f"{(len(slots) * len(rooms)) ** len(sessions):,} raw combinations\n")

    if solution is None:
        print("  no valid timetable exists for this input\n")
        return

    print(format_timetable(solution, slots))
    print(f"\n  found in {stats.nodes} nodes.  {stats}\n")


def _backjump_demo() -> None:
    """Backjumping does nothing on n-queens and everything here.

    On a dense constraint graph every failure implicates every assigned
    variable, so there is never a level worth skipping. The benefit appears
    when a late variable conflicts with an early one and nothing in between
    is relevant.
    """
    csp = CSP()
    csp.add_variable("a", list(range(4)))
    for i in range(6):
        csp.add_variable(f"filler{i}", list(range(4)))
    csp.add_variable("z", list(range(4)))
    csp.add_constraint(Constraint(("a", "z"), lambda x, y: False,
                                  name="a and z can never agree"))

    print("\n  'a' and 'z' cannot be satisfied together. Six irrelevant variables")
    print("  sit between them in the search order.\n")
    print(f"  {'':<22} {'nodes':>10} {'jumps':>8}")
    print("  " + "-" * 42)

    for label, backjump in (("plain backtracking", False), ("with backjumping", True)):
        stats = Stats()
        csp.solve(use_arc_consistency=False, use_mrv=False, use_lcv=False,
                  use_backjumping=backjump, stats=stats)
        print(f"  {label:<22} {stats.nodes:>10,} {stats.jumps:>8,}")

    print("\n  Plain backtracking re-tries every combination of the six irrelevant")
    print("  variables before returning to 'a'. Backjumping goes straight there.\n")


if __name__ == "__main__":
    main()
