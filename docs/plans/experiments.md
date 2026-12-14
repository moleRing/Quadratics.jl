# Plan: experiments the audit of 2026-12-07 suggests

The audit of 2026-12-07 read the solvers from the bottom up and ran them on
randomized instances against exact references (developer notes §9, "The
audit"; the campaigns are `test/test_stress.jl`). What it found broken is
fixed and tested. This file lists what it found that a change of method
might make faster or more precise, not built because each needs a
measurement first: what to try, why (with what was measured), and how to
measure it. An item leaves this file when it is tried; what was decided, and
the numbers, then go into the developer notes.

The harnesses are subSetSum-playground's (`experiments/`: `bitIdentity.jl
moves` for what a change moves, `benchmarks.jl` and `abFrom.sh` for times,
`gpuCounts.jl` for launches and transfers); the stress campaigns say whether
a change keeps the certificates. Related lists: `review.md` (the review of
2026-11-28), `rules.md` and `barrierModel.md`.

## The Davidson methods

9. **Carrying the verification pair across points: the slot's start.**
   `TwoPathDavidson` returns the verification's vector
   (`details.ruleVector`, 2026-12-13, §11), and on the photonic toy with a
   decoupled auxiliary block at its bottom a start [w ruleVector] from the
   last point took 0.39 of the solves of the start from w alone (the
   verification 6.1 steps for 18.9). A Lagrangian's slot starts the
   Davidson methods from its last wall direction alone
   (`definiteCheck!(L, k)`'s `warmStart = :auto`, `_automaticStart`), and
   drops the check that holds the vector when the multipliers move
   (`_invalidate!`): keeping `ruleVector` with the slot and starting from
   both changes that default, the group's call. *Measure*: a dual loop's
   checks with and without it, where the slot's eigenvector is the
   package's own.
