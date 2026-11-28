# Plan: what the review before the split left open

The review of 2026-11-28 read every file of the package, measured it from the
ground up and counted its GPU costs (developer notes §9, "The review before
the split", "From the ground up" and "The GPU's cost model"). Its correctness
fixes are built and tested; this file keeps what it found and did not build,
each item with its evidence and the fix it proposes, until the item is built
(its decisions then move into the notes and it leaves this file).
"Pure refactor" means bit for bit by the harness (`experiments/bitIdentity.jl
compare`); the other items move results within rounding and record their
moves (§9).

## Correctness and interface

- **A rule with a parameter of its own** (the third way of §11, documented
  and broken). The norm estimate, the coupled system's buffers and
  `checkRule` take their device and element type from a built-in parameter's
  array (`_parameterArray`), which such a parameter lacks: `normBound` fails
  in the power estimate (`float(Any)`), and with a `ruleNormBound` of the
  rule's own `solve` fails in `_coupledSystem` (`_scratch` with `nothing`);
  `checkRule` refuses it, while `TwoPathDavidson` runs. Fix: the device and
  element type from the quadratic (an array of it) wherever a rule's
  parameter supplied them, a `like` argument for the norm estimate, and an
  optional protocol for a parameter's arrays (empty by default); a test with
  a rule whose parameter is a struct of its own (the review's `MyParam`:
  R(ϑ) = s·R₀ + Diagonal(d)).
- **`TwoPathDavidson`'s restart in deflated mode** keeps the eigenvectors of
  the projected T without its border [(CV)ᴴq₁; λ_Q − σ], so it can drop the
  Ritz vector; Newton then starts left of the root and the method hands over
  to Lanczos. Fix: restart from the eigenvectors of the bordered T̃(θ), of
  order k + 1, keeping their first k rows, reorthogonalized (a replay of the
  review converged at its 27th iteration, without the handover). Test: force
  a restart in deflated mode with a small `basisSize` and `restartSize`.
- **An empty right-hand side**: faer's `solveLU` returns before it factors
  (no `SingularException` for a singular A), where LAPACK and the reference
  throw. One generic CPU solve for faer and LAPACK, with the shared checks
  first, would make them agree.
- **`weightedSum!` into a narrower element type** rounds once only for
  **b**, D's entries and the couplings; the parts with offsets
  (`_sumOffsetPart!`), the merged cores (`_fillGroup!`) and the rule
  parameters (`combineParameters!`) accumulate in the destination's type, at
  every term (notes §4). One predicate for every part (fresh, then rounded
  once, whenever the destination's type differs from the sum's) moves only
  such sums.
- **`normBound` and the compression's ‖A‖** compute the factored part's norm
  by different decompositions (`hermitianEigen` against
  `_coreDecomposition`), equal only to rounding: 51 of 300 random quadratics
  differ in the last bits. One helper for both moves results by rounding.
- **`embed` of a Lagrangian with a Float32 objective** leaves the compressed
  constraints in Float64, and the wall directions are copied across devices
  without conversion (found by the review, not yet reproduced in a test).
- **Hard-coded constants in the rules**: the Newton caps (200 and 100
  steps), 1e-8 and 1e-6 in `davidson.jl`, and the conformance kit's
  `TwoPathDavidson` tolerance 1e-9 against its threshold 1e-7, with which,
  the review found, a Float32 `DenseRule` fails `checkRule`. Each becomes a
  parameter or a documented precision constant (with §9's list of constants
  in `src/`).
- `show(::HessianReport)` prints NaN fields for the form `:solve`.

## Performance

Measured by the review; the GPU items from `experiments/gpuCounts.jl`.

- **`adapt` rebuilds the structures**: moving a quadratic builds its
  pointwise and rule structures again from the patterns, through the
  constructor (208 ms against `copy`'s 1.5 ms on L1random with 10⁵
  coordinates). `Adapt.adapt_structure` methods for `PointwiseStructure` and
  the rule structure, moving their index arrays, and an internal constructor
  that takes them; a pure refactor.
- **`weightedSum` copies its parts two or three times**: 313 MiB allocated
  for a result of 107 MiB, 160 to 190 ms against 26 ms for `weightedSum!`
  with a plan. Build the destination's arrays once and sum into them.
- **Level two's shape** (K = 301 blocks, L2mock): every operation scans the
  K² labels for rule terms (`_checkRules`, with `_firstRule` and
  `_firstUndefinedRule` near duplicates: 26 of `applyA!`'s 26.5 µs), where
  the answer is fixed at construction; the block indices are built by a
  quadratic fold (`reduce(vcat, generator; init)` in `blockOf` and
  `_globalRows`: 8.7 ms and 105 MiB against 0.09 ms). Both pure refactors.
- **The pointwise factorization on a device** moves every coupling's values
  and D's sparse rows to the host at every shift (`_factorPointwise`), where
  once per call would do; `_groupInFactorBasis` zero-fills an nₛ × r host
  block and sweeps the whole sparse factor per group per shift; `_fillGroup!`
  merges with one launch per merged column and a transfer per member core at
  every `weightedSum!`; `_accumulate!` and `_sumOffsetPart!` copy per block.
- **The rule's norm is estimated at every call site** that needs a scale:
  of `solve(q)`'s 141 rule products, 90 are three identical power-iteration
  estimates; of `TwoPathDavidson`'s 296, 180 (an operator rule of 40 pixels
  without a norm bound). Estimate once per call, kept with the shifted
  systems (`davidson.jl` can take `systems.normA`).
- **Rule products allocate**: `applyA!` with a two-port `DensePortRule`
  allocates 37 times (34 kB) per call, 67 times (62 kB) with a coupling on a
  port. `_portCouplingGroups` builds a dictionary per call (precompute the
  groups with the rule structure), `_portEntries` conjugates ξ per product,
  `Z = Any[X]` is type-unstable, `_pixelSums` gathers per column, and
  `_minres!` makes seven transfers per iteration.
- **Conjugate gradients' transfers**: two or three column reductions per
  iteration go to the host. Batching them into one transfer cost more
  launches than it saved (§9); a fused kernel reducing several columns in
  one launch is what would save, to be measured on a GPU.
- **Fewer counts on a GPU**: the accelerated bisection (6 or 7 counts where
  the bisection takes 14 to 31) did not pay on the CPU (§9) but saves
  transfers; measure on a GPU.
- **faer or BLAS by product shape**: faer is 1.0 to 2.3 times faster for UᴴV
  and BLAS 1.0 to 2.2 times faster for out += UW (§9); choosing per shape
  splits the CPU pipeline, a decision for the group.
- **Smaller ones**: the Krylov buffers double to 64 columns for a
  `krylovDimension` of 40 and regrow four times per call; `_hMul!` with
  offsets allocates 2nm temporaries; `traceInner` allocates `d₁ .* d₂`, as
  `_explicitConstant` does; the quadrature's `_columnAbsDots(Z, G)` forms an
  n × m(1 + K) array.

## Structure (pure refactors unless said)

- **Split `src/solve.jl`** (2962 lines) into `src/solve/`: the methods and
  results, the interface, the compression, the bordered systems, the direct
  methods, the iterative methods and the Hessian's solves; moves only.
- **Merge `_cgSolve!` into `_quadratureSolve!`**, the case without a node.
- **One `_explicitLinear!`** for `homogeneousMatrix` and
  `_stationaryRightHandSide!`, which repeat `_explicitConstant` and
  `_explicitLinear` (moves the rounding of Q̂[1, 1]).
- **One element-type helper** for `_lowRankEltype`, `_couplingEltype`,
  `_rulesEltype` and `_eltype`.
- **The direct setups**: three paths into one (`_directSolves!`), and a
  struct for conjugate gradients' setup in place of a NamedTuple whose
  `rules = []` is a `Vector{Any}`.
- **Rules**: `_productWithoutRules!` repeats `applyA!`'s body (one
  `_applyStored!`); `davidson.jl` writes the package's solve at a shift three
  times and the Newton resolution twice; `_WithoutFactorization` is a struct
  outside `types.jl`; some functions lack return types; the wrapper does not
  forward `ruleWitnesses`.
- **Placement**: the lead rule term found three times, the combine call and
  the constant's sum twice, the `SumPlan` rebuilt positionally twice, and
  `_weightedSum!`'s 40 lines of checks (one `_checkDestination`).
- **Devices**: two vocabularies for the same copies (`_onDeviceOf` and
  `_readableOn` against `_copyToDeviceOf` and `_movedTo`;
  `_familyOnDeviceOf` repeats `_movedTo`).
- **The Lagrangian**: `assemble!` and `hessianTimes!` run the same loop (one
  `_assembleInto!`); `L.representatives` and `L.into` are redundant fields;
  `_slotSetup` rebuilds a `DirectSolve` positionally (a
  `_withoutStatusCounts`).

## Tests

- **Independent references.** The dense references go through the package:
  `exactSystem = homogeneousMatrix(bigCopy(q))`, `denseLinear` calls
  `linearTerm`, the batteries of `test_quadratic.jl` check against
  `homogeneousMatrix` itself, and `bigCopy` and `denseHomogeneous` drop the
  offsets and the rule parts. Build the dense references from the parts by
  hand, as CLAUDE.md asks.
- **A helpers file.** The include order of the test files is load-bearing
  (shared helpers live in whichever file runs first; a file run alone lacks
  them); a `test/helpers.jl`, `runtests.jl` taking files as arguments, and a
  testset per file.
- **The default tier's time** (about 50 minutes on this machine, mostly
  compilation): the A-only batteries over structures without a linear part
  only; `traceInner` over 22 pairs instead of 64; (JLArray, ComplexF64) for
  the ten Lagrangian batteries in the extended tier only; the BigFloat LUs of
  order 400 repeated per backend.
- **Coverage gaps**: Jacobi's default preconditioner from `operatorDiagonal`
  never runs; `hermitianInertia` on JLArrays; `liftedFactor` directly;
  `ruleWitnesses` and Davidson's witness start on the CPU only;
  `filteredCertificate` without rules in CPU Float64 only.
- **Duplicates**: a battery of `test_blocks.jl` appears twice, and smaller
  ones (helpers with two names, the auxiliary block built four times, a tier
  selected four ways).
