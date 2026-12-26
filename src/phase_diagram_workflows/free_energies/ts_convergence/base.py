"""The decisions of the bracket convergence, without any jobs: the criterion, the tolerance and the next bracket."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def ts_overlap_criterion(
    forward_energy_diff: Sequence[float],
    backward_energy_diff: Sequence[float],
) -> float:
    """Compute the forward/backward hysteresis of a reversible-scaling pair.

    Compares the first point of the forward integration path against the
    last point of the backward integration path. This is the only one of
    calphy's two hysteresis criteria that is actually used to decide
    convergence. Kept separate from `check_ts_overlap` so the raw value can
    be computed once and judged against different tolerances later, e.g.
    when building a criterion table to plot and tune the threshold on.

    Parameters
    ----------
    forward_energy_diff : Sequence[float]
        Energy difference array for one forward TI repetition (e.g.
        ``df["forward_energy_diff"].iloc[0][0]``).
    backward_energy_diff : Sequence[float]
        Energy difference array for the corresponding backward TI repetition.

    Returns
    -------
    float
        Absolute mismatch, in the same units as the energy difference arrays.
    """
    return abs(backward_energy_diff[-1] - forward_energy_diff[0])


def bracket_criterion(result_row: Any) -> Optional[float]:
    """The number a bracket is judged by: calphy's ``ts_dissipation`` of the finished sweep, in eV/atom.

    calphy integrates the work of the forward and of the backward leg of the reversible-scaling sweep from the
    low-temperature end, ``W_f(lambda)`` and ``W_b(lambda)``, takes the free energy from their mean, and reports
    ``max over lambda of |W_f - W_b| / (2 lambda)``: the largest error that the irreversibility of the path puts on
    the free energy at any temperature. It is 0 for a reversible path and grows when the crystal changes along the
    way. calphy converts it to a temperature as ``value / (1.2 k_B)``, about 10 K per meV/atom at a melting point,
    and flags a sweep above ``tolerance.dissipation`` (default 1 meV/atom).

    It replaces the closure ``ts_overlap_criterion`` (the mismatch of the two 300 K ends), which cannot see a loop
    that opens near the top temperature and closes again on cooling.

    Parameters
    ----------
    result_row : Series or dict
        One row of ``gather_calphy_results_detailed`` (a ts calculation).

    Returns
    -------
    Optional[float]
        The dissipation, or ``None`` if the row has none (sweep still running, or an older calphy that does not write it).
    """
    try:
        value = result_row.get("ts_dissipation")
    except AttributeError:
        return None
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def check_ts_overlap(
    forward_energy_diff: Sequence[float],
    backward_energy_diff: Sequence[float],
    tolerance: float,
) -> bool:
    """Check whether a reversible-scaling forward/backward pair overlaps.

    Parameters
    ----------
    forward_energy_diff : Sequence[float]
        Energy difference array for one forward TI repetition (e.g.
        ``df["forward_energy_diff"].iloc[0][0]``).
    backward_energy_diff : Sequence[float]
        Energy difference array for the corresponding backward TI repetition.
    tolerance : float
        Maximum allowed absolute mismatch, in the same units as the energy
        difference arrays.

    Returns
    -------
    bool
        True if the forward/backward paths overlap within tolerance.
    """
    return bool(ts_overlap_criterion(forward_energy_diff, backward_energy_diff) <= tolerance)


def discover_tolerance(
    criteria: Sequence[float],
    min_gap_ratio: float = 3.0,
    noise_floor: float = 2e-4,
) -> float:
    """Find the convergence tolerance in a set of criteria, from the gap between good and bad ones.

    Brackets that stay within the stable range of the crystal give a criterion at the noise level, and
    brackets that reach into a transformation or melting of the crystal give one that is much larger, with
    little in between. Given the criteria of many brackets (say the first bracket of every concentration of
    one phase, or every bracket of a sweep), this puts the tolerance in the middle of the widest gap
    between two neighbouring values, in log space, i.e. at the geometric mean of the two values.

    The gap has to be clear: if the widest one is narrower than `min_gap_ratio` (upper value / lower
    value), the criteria do not fall into a low and a high group and there is nothing to discover, which
    is reported instead of guessed. This also happens when all brackets are good or all are bad, so look at the
    criteria (e.g. with ``plot_criteria_vs_concentration``) before relying on the result.

    Values below `noise_floor` are treated as equal to it: a criterion of 1e-5 and one of 1e-4 are both zero
    for practical purposes, and a "gap" between them would only mean that some structures happened to land
    closer to zero than others.

    Parameters
    ----------
    criteria : Sequence[float]
        Values of `ts_overlap_criterion`, at least four; NaN and None (brackets without a result) are
        ignored.
    min_gap_ratio : float, optional
        Smallest ratio between the two values around the widest gap for it to count as a gap (default 3).
    noise_floor : float, optional
        Criteria below this are indistinguishable from zero, in the units of the criterion (default 2e-4 eV/atom).

    Returns
    -------
    float
        The tolerance: criteria below it count as converged, criteria above it do not.

    Raises
    ------
    ValueError
        If there are fewer than four criteria, or no gap of at least `min_gap_ratio`.
    """
    values = np.array([c for c in criteria if c is not None], dtype=float)
    values = np.sort(values[np.isfinite(values)])
    if len(values) < 4:
        raise ValueError(f"Need at least 4 criteria to look for a gap, got {len(values)}.")

    values = np.maximum(values, noise_floor)
    ratios = values[1:] / values[:-1]
    widest = int(np.argmax(ratios))
    if ratios[widest] < min_gap_ratio:
        raise ValueError(
            f"No clear gap in the criteria: the widest one is a factor {ratios[widest]:.2f} "
            f"(between {values[widest]:.2g} and {values[widest + 1]:.2g}), below min_gap_ratio={min_gap_ratio}. "
            f"Range {values[0]:.2g} to {values[-1]:.2g}."
        )
    return float(np.sqrt(values[widest] * values[widest + 1]))


def scale_steps_to_bracket_width(
    n_steps: int,
    reference_bracket: Tuple[float, float],
    bracket: Tuple[float, float],
) -> int:
    """Scale a step count so steps-per-degree stays constant as a bracket narrows.

    `n_steps` is read as the count appropriate for `reference_bracket`'s own
    width (e.g. the initial bracket a sweep started from); the returned
    count is `n_steps` scaled by `bracket`'s width relative to that
    reference, rounded to the nearest integer. A bracket exactly as wide as
    `reference_bracket` (including `bracket == reference_bracket`) is always
    a no-op.

    Parameters
    ----------
    n_steps : int
        The step count appropriate for `reference_bracket`'s width.
    reference_bracket : Tuple[float, float]
        The `(t_low, t_high)` bracket `n_steps` was calibrated for -- e.g.
        the initial bracket a sweep started from.
    bracket : Tuple[float, float]
        The `(t_low, t_high)` bracket to scale `n_steps` for.

    Returns
    -------
    int
        `n_steps` scaled to `bracket`'s width, rounded to the nearest integer.
    """
    reference_width = reference_bracket[1] - reference_bracket[0]
    width = bracket[1] - bracket[0]
    return round(n_steps * width / reference_width)


def step_bracket(
    t_low: float,
    t_high: float,
    step_lower: Optional[float] = None,
    step_upper: Optional[float] = None,
) -> Tuple[float, float]:
    """Narrow a temperature bracket by independently stepping either bound.

    Parameters
    ----------
    t_low : float
        Current lower temperature bound.
    t_high : float
        Current upper temperature bound.
    step_lower : Optional[float], optional
        If given, raise the lower bound by this amount.
    step_upper : Optional[float], optional
        If given, lower the upper bound by this amount.

    Returns
    -------
    Tuple[float, float]
        The narrowed ``(t_low, t_high)`` bracket.

    Raises
    ------
    ValueError
        If neither step is given, or if the resulting bracket is empty or
        inverted.
    """
    if step_lower is None and step_upper is None:
        raise ValueError("At least one of step_lower or step_upper must be given.")

    new_t_low = t_low + step_lower if step_lower is not None else t_low
    new_t_high = t_high - step_upper if step_upper is not None else t_high

    if new_t_low >= new_t_high:
        raise ValueError(
            f"Stepping the bracket collapsed it: ({t_low}, {t_high}) -> "
            f"({new_t_low}, {new_t_high})"
        )

    return new_t_low, new_t_high


def resolve_current_bracket(
    initial_bracket: Tuple[float, float],
    tried_brackets: List[Tuple[float, float]],
) -> Tuple[float, float]:
    """Recompute the current temperature bracket from prior attempts.

    Stateless by design: rather than storing which bound has been narrowed,
    the current bracket is always the most restrictive lower bound and the
    most restrictive upper bound seen across the initial bracket and every
    previously tried bracket. A bound that has never been stepped simply
    never appears more restrictive than the initial value.

    Parameters
    ----------
    initial_bracket : Tuple[float, float]
        The ``(t_low, t_high)`` bracket a sweep started from.
    tried_brackets : List[Tuple[float, float]]
        Every ``(t_low, t_high)`` bracket already attempted, in any order,
        however they were discovered (e.g. by scanning working directory
        names for a matching prefix).

    Returns
    -------
    Tuple[float, float]
        The current ``(t_low, t_high)`` bracket.

    Raises
    ------
    ValueError
        If the lower and upper bounds were narrowed independently, in
        separate attempts, far enough that combining their most restrictive
        values produces an inverted/empty bracket that no single attempt
        actually ran. Raised here rather than silently returned, since the
        caller (`refine_temperature_bracket`) submits this bracket for real.
    """
    lows = [initial_bracket[0]] + [b[0] for b in tried_brackets]
    highs = [initial_bracket[1]] + [b[1] for b in tried_brackets]
    t_low, t_high = max(lows), min(highs)

    if t_low >= t_high:
        raise ValueError(
            f"Combining independently narrowed bounds produced an invalid "
            f"bracket ({t_low}, {t_high}); the lower and upper bounds were "
            f"narrowed past each other across different attempts: {tried_brackets}"
        )

    return t_low, t_high


def decide_next_bracket(
    current_bracket: Tuple[float, float],
    criterion: Optional[float],
    tolerance: float,
    step_lower: Optional[float] = None,
    step_upper: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Decide what to do about a bracket, given its criterion (if known).

    Pure decision logic: no executor, no I/O, no submission -- just this
    tolerance judged against an already-known number. Safe to call as many
    times as you like with as many different `tolerance` values as you
    like; it can never trigger, affect, or even see any computation.

    Parameters
    ----------
    current_bracket : Tuple[float, float]
        The `(t_low, t_high)` bracket this decision is about (typically
        from `resolve_current_bracket`).
    criterion : Optional[float]
        The bracket's criterion (see `bracket_criterion`), or
        `None` if it hasn't been computed yet (not yet submitted, or still
        running).
    tolerance : float
        Maximum allowed criterion for `current_bracket` to count as converged.
    step_lower : Optional[float], optional
        If given, narrowing raises the lower bound by this amount.
    step_upper : Optional[float], optional
        If given, narrowing lowers the upper bound by this amount.

    Returns
    -------
    Optional[Tuple[float, float]]
        `None` if `criterion` is known and within `tolerance` (converged,
        nothing more to do). Otherwise, the bracket that should be
        submitted/checked next: `current_bracket` itself if `criterion` is
        `None` (nothing known about it yet), or a narrower bracket (via
        `step_bracket`) if `criterion` exceeds `tolerance`.
    """
    if criterion is None:
        return current_bracket

    if criterion <= tolerance:
        return None

    return step_bracket(current_bracket[0], current_bracket[1], step_lower=step_lower, step_upper=step_upper)


def pick_best_converged_bracket(
    criteria_by_bracket: Dict[Tuple[float, float], float],
    tolerance: float,
) -> Optional[Tuple[float, float]]:
    """Pick the widest already-tried bracket whose criterion satisfies tolerance.

    Narrowing only ever moves in one direction once started, driven by
    whatever `tolerance` was checked against at each step. If an earlier,
    wider bracket already satisfied the tolerance currently in effect, there
    is no reason to trust (or keep narrowing past) a later, narrower one --
    that later narrowing only happened because of what an earlier check
    decided, and re-deciding from a stale or re-run result is exactly how a
    bracket that already converged ends up narrowed past anyway. Checking
    every tried bracket against the current tolerance directly, rather than
    just the narrowest one, is what actually prevents that.

    Parameters
    ----------
    criteria_by_bracket : Dict[Tuple[float, float], float]
        Every already-tried bracket that has a known criterion, mapped to
        that criterion.
    tolerance : float
        Maximum allowed criterion to count as converged.

    Returns
    -------
    Optional[Tuple[float, float]]
        The widest bracket among those satisfying `tolerance`, or `None` if
        none do.
    """
    candidates = [
        bracket for bracket, criterion in criteria_by_bracket.items()
        if criterion is not None and criterion <= tolerance
    ]
    if not candidates:
        return None

    return max(candidates, key=lambda bracket: bracket[1] - bracket[0])
