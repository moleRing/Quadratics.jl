# Plan: what the review before the split left open

The review of 2026-11-28 read every file of the package, measured it from the
ground up and counted its GPU costs (developer notes §9, "The review before
the split", "From the ground up" and "The GPU's cost model"). Its correctness
fixes are built and tested (the last four on 2026-12-12: faer's `solveLU` of
an empty right-hand side, `weightedSum!` into a narrower type, `embed` of a
Lagrangian in another type, and the solve-based `HessianReport`); this file
keeps what it found and did not build,
each item with its evidence and the fix it proposes, until the item is built
(its decisions then move into the notes and it leaves this file).
"Pure refactor" means bit for bit by the harness (`experiments/bitIdentity.jl
compare`); the other items move results within rounding and record their
moves (§9).

## Performance

Measured by the review; the GPU items from `experiments/gpuCounts.jl`.

- **faer or BLAS by product shape**: faer is 1.0 to 2.3 times faster for UᴴV
  and BLAS 1.0 to 2.2 times faster for out += UW (§9); choosing per shape
  splits the CPU pipeline, a decision for the group.
