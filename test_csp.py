"""Tests for the constraint solver.

The exhaustive n-queens counts are the backbone: the number of solutions for
each small n is a known constant, so enumerating them checks the whole search
end to end against something that cannot be fudged.
"""
import itertools

import pytest

from csp import (
    CSP, Constraint, Stats, different, format_timetable, map_colouring,
    n_queens, sudoku, timetable,
)

# Known solution counts. These are properties of the problem, not of this code.
QUEENS_SOLUTIONS = {1: 1, 2: 0, 3: 0, 4: 2, 5: 10, 6: 4, 7: 40, 8: 92}


def trivial(n=3, domain=(1, 2, 3)):
    csp = CSP()
    for i in range(n):
        csp.add_variable(i, list(domain))
    return csp


# ------------------------------------------------------------------ building

def test_duplicate_variable_rejected():
    csp = trivial()
    with pytest.raises(ValueError, match="already exists"):
        csp.add_variable(0, [1])


def test_empty_domain_rejected():
    with pytest.raises(ValueError, match="empty domain"):
        CSP().add_variable("x", [])


def test_constraint_on_unknown_variable_rejected():
    csp = trivial()
    with pytest.raises(ValueError, match="unknown variable"):
        csp.add_constraint(Constraint((0, "ghost"), lambda x, y: True))


def test_all_different_decomposes_to_pairs():
    assert len(different("a", "b", "c")) == 3
    assert all(c.is_binary for c in different("a", "b", "c", "d"))


def test_partial_assignment_never_violates():
    constraint = Constraint(("a", "b"), lambda x, y: x == y)
    assert constraint.holds({"a": 1})           # b unassigned, nothing to judge
    assert not constraint.holds({"a": 1, "b": 2})


# ---------------------------------------------------------- arc consistency

def test_arc_consistency_prunes_impossible_values():
    csp = CSP()
    csp.add_variable("x", [1, 2, 3])
    csp.add_variable("y", [3])
    csp.add_constraint(Constraint(("x", "y"), lambda a, b: a != b))

    domains = {k: list(v) for k, v in csp.domains.items()}
    assert csp.arc_consistency(domains)
    assert domains["x"] == [1, 2]           # 3 has no partner in y


def test_arc_consistency_cascades():
    """A deletion in one domain forces deletions in others.

    An earlier version of this test used domains [1,2] for a and b, which makes
    the problem unsatisfiable -- both are forced to 1 and must differ -- and
    AC-3 correctly returned False. Three values leave room for a solution while
    still demonstrating the cascade.
    """
    csp = CSP()
    csp.add_variable("a", [1, 2, 3])
    csp.add_variable("b", [1, 2, 3])
    csp.add_variable("c", [2])
    csp.add_constraints(different("a", "b", "c"))

    domains = {k: list(v) for k, v in csp.domains.items()}
    assert csp.arc_consistency(domains)
    assert domains["c"] == [2]
    assert 2 not in domains["a"] and 2 not in domains["b"]


def test_arc_consistency_proves_a_forced_contradiction():
    """The same shape with one value fewer has no solution, and propagation
    alone is enough to establish that -- no search required."""
    csp = CSP()
    csp.add_variable("a", [1, 2])
    csp.add_variable("b", [1, 2])
    csp.add_variable("c", [2])
    csp.add_constraints(different("a", "b", "c"))

    assert not csp.arc_consistency({k: list(v) for k, v in csp.domains.items()})
    assert csp.solve() is None


def test_arc_consistency_detects_impossibility():
    csp = CSP()
    csp.add_variable("x", [1])
    csp.add_variable("y", [1])
    csp.add_constraint(Constraint(("x", "y"), lambda a, b: a != b))
    assert not csp.arc_consistency({k: list(v) for k, v in csp.domains.items()})


def test_arc_consistency_leaves_a_consistent_problem_alone():
    csp = CSP()
    csp.add_variable("x", [1, 2])
    csp.add_variable("y", [1, 2])
    csp.add_constraint(Constraint(("x", "y"), lambda a, b: a != b))
    domains = {k: list(v) for k, v in csp.domains.items()}
    assert csp.arc_consistency(domains)
    assert domains == {"x": [1, 2], "y": [1, 2]}


def test_pruning_is_counted():
    csp = CSP()
    csp.add_variable("x", list(range(10)))
    csp.add_variable("y", [0])
    csp.add_constraint(Constraint(("x", "y"), lambda a, b: a == b))
    stats = Stats()
    csp.arc_consistency({k: list(v) for k, v in csp.domains.items()}, stats)
    assert stats.values_pruned == 9


# ---------------------------------------------------------------- n-queens

@pytest.mark.parametrize("n,expected", sorted(QUEENS_SOLUTIONS.items()))
def test_queens_solution_counts_match_known_values(n, expected):
    assert len(n_queens(n).solve_all()) == expected


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8])
def test_every_queens_solution_is_actually_valid(n):
    """Verified independently of the solver, in case the constraints and the
    search share a mistake."""
    for solution in n_queens(n).solve_all():
        rows = [solution[c] for c in range(n)]
        assert len(set(rows)) == n                       # no shared row
        for a, b in itertools.combinations(range(n), 2):
            assert abs(rows[a] - rows[b]) != b - a       # no shared diagonal


def test_unsatisfiable_queens_return_none():
    assert n_queens(2).solve() is None
    assert n_queens(3).solve() is None


def test_large_queens_solvable():
    solution = n_queens(20).solve()
    assert solution is not None and len(solution) == 20


# ------------------------------------------------------------- heuristics

def _nodes(n, **options):
    stats = Stats()
    n_queens(n).solve(stats=stats, **options)
    return stats.nodes


def test_arc_consistency_shrinks_the_search():
    plain = _nodes(8, use_arc_consistency=False, use_mrv=False, use_lcv=False,
                   use_backjumping=False)
    propagating = _nodes(8, use_arc_consistency=True, use_mrv=False,
                         use_lcv=False, use_backjumping=False)
    assert propagating < plain / 5


def test_the_gap_widens_with_problem_size():
    def ratio(n):
        plain = _nodes(n, use_arc_consistency=False, use_mrv=False,
                       use_lcv=False, use_backjumping=False)
        full = _nodes(n, use_arc_consistency=True, use_mrv=True,
                      use_lcv=True, use_backjumping=True)
        return plain / max(full, 1)
    assert ratio(16) > ratio(8)


def test_mrv_alone_does_nothing_without_propagation():
    """A finding worth keeping a test for.

    Choosing the most constrained variable requires domains that shrink. With
    no propagation every domain stays full, every variable looks identical,
    and the heuristic has nothing to choose between.
    """
    without = _nodes(8, use_arc_consistency=False, use_mrv=False,
                     use_lcv=False, use_backjumping=False)
    with_mrv = _nodes(8, use_arc_consistency=False, use_mrv=True,
                      use_lcv=False, use_backjumping=False)
    assert with_mrv == without


def test_value_ordering_alone_costs_more_than_it_saves():
    """LCV is the one heuristic that makes the search bigger on its own.

    Ordering values by how much they rule out elsewhere has a cost, and on a
    dense problem like n-queens the natural order is already reasonable, so the
    ordering is paid for and not recovered. Pinning it stops anyone assuming
    every toggle in this file is a free win.
    """
    plain = _nodes(8, use_arc_consistency=False, use_mrv=False,
                   use_lcv=False, use_backjumping=False)
    with_lcv = _nodes(8, use_arc_consistency=False, use_mrv=False,
                      use_lcv=True, use_backjumping=False)
    assert with_lcv > plain


def test_value_ordering_changes_the_search_it_runs():
    assert (_nodes(8, use_arc_consistency=True, use_mrv=True, use_lcv=False,
                   use_backjumping=False)
            != _nodes(8, use_arc_consistency=True, use_mrv=True, use_lcv=True,
                      use_backjumping=False))


def test_value_ordering_never_changes_the_answer():
    for n in (6, 8, 10):
        without = n_queens(n).solve(use_lcv=False)
        with_lcv = n_queens(n).solve(use_lcv=True)
        assert without is not None and with_lcv is not None
        for solution in (without, with_lcv):
            rows = [solution[c] for c in range(n)]
            assert len(set(rows)) == n


def test_every_heuristic_combination_finds_a_valid_solution():
    for ac, mrv, lcv, bj in itertools.product([False, True], repeat=4):
        solution = n_queens(6).solve(use_arc_consistency=ac, use_mrv=mrv,
                                     use_lcv=lcv, use_backjumping=bj)
        assert solution is not None, (ac, mrv, lcv, bj)
        rows = [solution[c] for c in range(6)]
        assert len(set(rows)) == 6


# ------------------------------------------------------------ backjumping

def _sparse_conflict(filler=6, domain=4):
    """A late variable that conflicts only with a very early one."""
    csp = CSP()
    csp.add_variable("a", list(range(domain)))
    for i in range(filler):
        csp.add_variable(f"f{i}", list(range(domain)))
    csp.add_variable("z", list(range(domain)))
    csp.add_constraint(Constraint(("a", "z"), lambda x, y: False))
    return csp


def test_backjumping_collapses_a_sparse_conflict():
    plain, jumping = Stats(), Stats()
    options = dict(use_arc_consistency=False, use_mrv=False, use_lcv=False)
    _sparse_conflict().solve(use_backjumping=False, stats=plain, **options)
    _sparse_conflict().solve(use_backjumping=True, stats=jumping, **options)

    assert jumping.jumps > 0
    assert jumping.nodes < plain.nodes / 100


def test_backjumping_does_nothing_on_a_dense_problem():
    """Honest about where it does not help.

    Every pair of queens is constrained, so every failure implicates every
    assigned variable and there is never a level worth skipping.
    """
    stats = Stats()
    n_queens(8).solve(stats=stats)
    assert stats.jumps == 0


def test_backjumping_still_reaches_the_right_answer():
    for n in (4, 6, 8):
        solution = n_queens(n).solve(use_backjumping=True)
        assert solution is not None


def test_solve_all_ignores_backjumping():
    """Backjumping can skip branches containing other solutions, so an
    exhaustive enumeration must not use it. The counts prove it does not."""
    assert len(n_queens(6).solve_all()) == QUEENS_SOLUTIONS[6]
    assert len(n_queens(7).solve_all()) == QUEENS_SOLUTIONS[7]


def test_solve_all_respects_a_limit():
    assert len(n_queens(8).solve_all(limit=5)) == 5


# ------------------------------------------------------------ applications

def test_three_colouring_australia():
    australia = {
        "WA": ["NT", "SA"], "NT": ["WA", "SA", "Q"], "SA": ["WA", "NT", "Q", "NSW", "V"],
        "Q": ["NT", "SA", "NSW"], "NSW": ["SA", "Q", "V"], "V": ["SA", "NSW"], "T": [],
    }
    solution = map_colouring(australia, ["red", "green", "blue"])
    assert solution is not None
    result = solution.solve()
    for region, neighbours in australia.items():
        for neighbour in neighbours:
            assert result[region] != result[neighbour]


def test_a_complete_graph_needs_enough_colours():
    complete = {c: [o for o in "abcd" if o != c] for c in "abcd"}
    assert map_colouring(complete, [1, 2, 3]).solve() is None
    assert map_colouring(complete, [1, 2, 3, 4]).solve() is not None


def test_sudoku_solved_and_valid():
    puzzle = [
        [5, 3, 0, 0, 7, 0, 0, 0, 0],
        [6, 0, 0, 1, 9, 5, 0, 0, 0],
        [0, 9, 8, 0, 0, 0, 0, 6, 0],
        [8, 0, 0, 0, 6, 0, 0, 0, 3],
        [4, 0, 0, 8, 0, 3, 0, 0, 1],
        [7, 0, 0, 0, 2, 0, 0, 0, 6],
        [0, 6, 0, 0, 0, 0, 2, 8, 0],
        [0, 0, 0, 4, 1, 9, 0, 0, 5],
        [0, 0, 0, 0, 8, 0, 0, 7, 9],
    ]
    solution = sudoku(puzzle).solve()
    assert solution is not None

    grid = [[solution[(r, c)] for c in range(9)] for r in range(9)]
    for i in range(9):
        assert sorted(grid[i]) == list(range(1, 10))
        assert sorted(row[i] for row in grid) == list(range(1, 10))
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            box = [grid[br + r][bc + c] for r in range(3) for c in range(3)]
            assert sorted(box) == list(range(1, 10))

    # Every given must survive.
    for r in range(9):
        for c in range(9):
            if puzzle[r][c]:
                assert grid[r][c] == puzzle[r][c]


def test_contradictory_sudoku_is_rejected():
    puzzle = [[0] * 9 for _ in range(9)]
    puzzle[0][0] = 5
    puzzle[0][1] = 5           # same row, same value
    assert sudoku(puzzle).solve() is None


# -------------------------------------------------------------- timetable

SESSIONS = [
    ("3A", "maths", "Rossi"), ("3A", "maths", "Rossi"),
    ("3A", "physics", "Bianchi"), ("3B", "maths", "Rossi"),
    ("3B", "physics", "Bianchi"), ("3B", "latin", "Conti"),
]
SLOTS = [(d, p) for d in ("Mon", "Tue", "Wed") for p in (1, 2)]
ROOMS = ["R1", "R2"]


def test_timetable_solves():
    assert timetable(SESSIONS, SLOTS, ROOMS).solve() is not None


def test_timetable_respects_every_constraint():
    """Checked directly against the solution rather than trusting the model."""
    solution = timetable(SESSIONS, SLOTS, ROOMS).solve()
    assert solution is not None

    seen_rooms, seen_teachers, seen_classes = set(), set(), set()
    subject_days: dict[tuple[str, str], set[str]] = {}

    for (_, class_name, subject, teacher), (day, period, room) in solution.items():
        assert (day, period, room) not in seen_rooms
        seen_rooms.add((day, period, room))

        assert (day, period, teacher) not in seen_teachers
        seen_teachers.add((day, period, teacher))

        assert (day, period, class_name) not in seen_classes
        seen_classes.add((day, period, class_name))

        days = subject_days.setdefault((class_name, subject), set())
        assert day not in days, f"{class_name} has {subject} twice on {day}"
        days.add(day)


def test_timetable_with_too_few_slots_is_unsatisfiable():
    tight = [("3A", "maths", "Rossi")] * 3
    assert timetable(tight, [("Mon", 1)], ["R1"]).solve() is None


def test_timetable_is_found_in_few_nodes():
    stats = Stats()
    timetable(SESSIONS, SLOTS, ROOMS).solve(stats=stats)
    assert stats.nodes < 200          # against 12 ** 6 raw combinations


def test_format_timetable_covers_every_slot():
    solution = timetable(SESSIONS, SLOTS, ROOMS).solve()
    text = format_timetable(solution, SLOTS)
    for day, period in SLOTS:
        assert f"{day:<10} period {period}" in text


def test_stats_string():
    stats = Stats(nodes=5, backtracks=2)
    assert "nodes 5" in str(stats)
