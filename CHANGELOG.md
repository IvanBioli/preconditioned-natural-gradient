# Changelog

## 0.2.0

Added (needed by the experiments of the IGAQINNs paper):

- `Gramian.from_jacobian_and_innerfun(J, innerfun, weight, mode)`: the Gramian
  `weight * J^T B J` with the inner operator `B` applied by a function, e.g. the
  dual-norm metric `B = A^T M^{-1} A` applied with a sparse factorisation of `M`.
  `mode="cached"` forms `B J` once per step, `mode="lazy"` applies `B` in every product.
- `randngd.optx.BacktrackingArmijo(growth=...)`: warm start. After a step of size `s` is
  accepted, the next search starts at `min(step_init, growth * s)` instead of
  `step_init`. `growth=None` (the default) keeps the previous behaviour.

No change to existing behaviour: with the default arguments every method produces the
same iterates as in 0.1.1.

Tests: the golden trajectories (`tests/golden`) were regenerated on 2026-12-09, and on
the machine that wrote them the losses are now compared at `rtol=1e-12` instead of bit
for bit: the same code and library versions gave results differing in the last digits
between runs (up to 1.3e-14 relative).

## 0.1.1

PyPI release; Zenodo DOIs.

## 0.1.0

First release.
