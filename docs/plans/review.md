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
- **Smaller ones**: the Krylov buffers double to 64 columns for a
  `krylovDimension` of 40 and regrow four times per call; the quadrature's
  `_columnAbsDots(Z, G)` forms an n × m(1 + K) array.

## Structure (pure refactors unless said)

- **Merge `_cgSolve!` into `_quadratureSolve!`**, the case without a node.
- **One `_explicitLinear!`** for `homogeneousMatrix` and
  `_stationaryRightHandSide!`, which repeat `_explicitConstant` and
  `_explicitLinear` (moves the rounding of Q̂[1, 1]).
- **The direct setups**: three paths into one (`_directSolves!`), and a
  struct for conjugate gradients' setup in place of a NamedTuple whose
  `rules = []` is a `Vector{Any}`.

## Tests

- **Independent references.** The dense references go through the package:
  `exactSystem = homogeneousMatrix(bigCopy(q))`, `denseLinear` calls
  `linearTerm`, the batteries of `test_quadratic.jl` check against
  `homogeneousMatrix` itself, and `bigCopy` and `denseHomogeneous` drop the
  offsets and the rule parts. Build the dense references from the parts by
  hand, as CLAUDE.md asks. `test_stress.jl` does (2026-12-07,
  `stressHomogeneous`: the homogeneous matrix from the stored parts by
  loops, offsets included), and checks every operation of a quadratic and
  `homogeneousMatrix` itself against it on random instances; the batteries
  could take that helper.
- **A helpers file.** The include order of the test files is load-bearing
  (shared helpers live in whichever file runs first; a file run alone lacks
  them); a `test/helpers.jl`, `runtests.jl` taking files as arguments, and a
  testset per file.
- **The default tier's time** (just under an hour since the two-pass tier of
  2026-12-08, mostly compilation): the A-only batteries over structures
  without a linear part only; `traceInner` over 22 pairs instead of 64; the
  BigFloat LUs of order 400 repeated per backend.
- **Coverage gaps**: Jacobi's default preconditioner from `operatorDiagonal`
  never runs; `hermitianInertia` on JLArrays; `liftedFactor` directly;
  `ruleWitnesses` and Davidson's witness start on the CPU only;
  `filteredCertificate` without rules in CPU Float64 only.
- **Duplicates**: a battery of `test_blocks.jl` appears twice, and smaller
  ones (helpers with two names, the auxiliary block built four times, a tier
  selected four ways).
- **Double64's `≈` on scalars** (found 2026-12-03): DoubleFloats defines
  `isapprox(x, y; rtol)` for two Double64s as `HI(x) === HI(y) || …`, so two
  numbers whose high parts are equal pass whatever `rtol` asks, and its
  absolute floor is `1e-32` whatever the scale. A scalar test held to
  `rtol = 1e3 * eps(Double64)` checks only Float64 agreement whenever the
  high parts happen to agree (arrays are not affected: `≈` on arrays compares
  norms). A helper for the tests that compares `abs(x - y)` with the
  tolerance itself, used wherever a Double64 scalar is compared, would make
  the claims mean what they say; some may then fail, which is the point.
