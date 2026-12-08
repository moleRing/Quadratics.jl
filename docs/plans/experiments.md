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

## The bordered system and its counts

1. **One factorization for the count and the solve.** Wherever a shift is
   both counted and solved with, the bordered matrix B is factored twice:
   Bunch–Kaufman for the inertia (`hermitianInertia`) and LU for the solve
   (`solveLU`). That is every step of the accelerated bisection, every
   Newton step of `TwoPathDavidson`'s root (a count and k solves with the
   package at each σ), `ShiftInvertDavidson`'s shifts, and a `DirectSolve`
   with its status count. An LBLᴴ that also solves (faer's `Lblt`, LAPACK's
   `hetrf`/`hetrs`) would halve the factorizations there.
   *Risk*: Bunch–Kaufman's L is not bounded as partial pivoting's is, so the
   solves' backward error must be measured (rook pivoting bounds it:
   `hetrf_rook`). *Measure*: the stress campaigns' solve errors; times on
   graded L0 at n = 10⁶, where |S| ≈ 1000 and a factorization takes 15.9 ms
   (developer notes §9, the plumbing review); `moves` for the size of the
   moves.
2. **A factor–solve pair for the LU** is the smaller step, already in the
   notes' open list (§9): B is factored again for every right-hand side.
   Bit for bit.
   For a dual program's matrix-free Newton step it is the cost that is
   left. On Max-Cut's form at n = 800 (an n × n factor for the objective)
   `hessianTimes!` takes 18 ms, nearly all of it the bordered matrix
   factored twice, for the split and for its refinement, where `hessian!`,
   which factors it once, takes 10 ms for the whole Hessian; and
   `solve!(Z, L, k, G)` pays the same two factorizations (21 ms for 12
   columns). A factorization kept with the slot's setup would leave each
   of them a pair of triangular solves.
3. **Rook pivoting for the counts.** The counts trust the signs of
   Bunch–Kaufman's pivots; on the audit's 1500 random and 520 near-wall
   instances none was wrong beyond 10³ε·d_max once the equilibration scaled
   the core on its own (§6). Rook pivoting would bound the growth that
   partial pivoting leaves open. *Measure*: the near-wall campaign at
   targets below 3 × 10⁻¹⁴ d_max, where counts start to disagree with the
   exact sign, with both pivotings.
4. **The scale without a diagonal.** With D = 0 the solves and
   `InertiaCount` take `normBound(q)` for d_max: the bisection's floor, the
   small set's threshold and the singular window are then relative to a
   bound that can exceed ‖A‖ by the columns' grading (10³⁰ against 10¹² in
   the example of §6). `DirectEigen` no longer goes that way (a zero
   diagonal takes the factored eigenproblem). Candidates for the scale:
   max|diag(UΛUᴴ)|, which the bracket computes anyway, or the sharper norm
   of item 5. *Measure*: the stress campaign without diagonals, graded.
5. **A sharper `normBound` for the factored part.** ‖C‖‖U‖² pairs the
   largest core value with the longest column; λ_max(|Λ|^½ UᴴU |Λ|^½) is
   ‖U|Λ|Uᴴ‖, exact for a definite core, from the Gram matrix the
   compression forms anyway. Every relative residual is measured against
   `normBound`, so this moves every certificate's scale (they tighten):
   a decision for the group, with `moves` on the whole harness.
6. **A hyperbolic Jacobi method for A = UΛUᴴ.** The factored eigenproblem
   goes through the Gram matrix of the balanced columns, which squares
   their condition number: nearly parallel columns with graded cores lose
   the small eigenvalues (the bracket says so since the audit, §6). One-sided
   J-orthogonal Jacobi on G = Û|Λ̃|^½ with J = sign(Λ̃) (Veselić, Slapničar)
   gives every eigenvalue to its own relative accuracy. Worth it only if
   quadratics without a diagonal matter near their wall.
7. **Rescaling q before the direct methods.** The direct methods hold
   scales of about 10^±150 in Float64 (squares of D, U and Λ must stay in
   range), and throw beyond since the audit (§6). One power of two for D, U
   and Λ each, chosen in the compression and undone in the results, is exact
   and would extend that to nearly the whole exponent range.
   Until then the two backends differ beyond a type's range: in Float32,
   with weights of 30 bits, the compression's squares overflow, and
   conjugate gradients return a status on faer (`:unresolvedCurvature`,
   from an eigendecomposition of NaNs) where LAPACK's refuses the matrix
   with an `ArgumentError`. One answer for both, a refusal as for the
   bordered system (§6) or `:singular`, belongs with the rescaling.

## The Davidson methods

8. **The verification from bounds.** A package's own vector is accepted once
   the rule side is verified by iteration (§11): a few expansions where the
   margin above θ is plain, a Davidson run on the rule blocks where it is
   not (8 to 50 products on the audit's instances, built to be hard, where
   there had been 4). A rule that bounds its own spectrum below (a new
   optional `ruleLowerBound(rule, ϑ)`, as `ruleNormBound` bounds the norm)
   answers it without a product for a vector the couplings annihilate,
   whenever λ_min(R(ϑ)) + min dᵢ − θ exceeds ‖C P⊥(Q̃ − θ)⁻¹P⊥ Cᴴ‖, the
   last norm from the package's own solves.
   The rule that ends the verification, `marginResolution` with its count
   of expansions, rests on an argument about how fast an expansion brings a
   hidden eigenvector into the basis (§11); on real Green functions,
   measure it against the verification carried to the tolerance
   (`marginResolution = 0`), in misses and in products.
9. **Carrying the verification pair across points.** In a dual loop the
   start is the last point's eigenvector; when that is the package's own,
   the verification starts cold at every point. Returning the verification
   vector (in `details`, or as a second column of the slot's wall direction)
   and starting from it should cut the verification as the warm start cuts
   the main iteration (0.55 to 0.82 of the cold solves, §11). *Measure*: the
   photonic toy with a decoupled auxiliary block.
10. **A confirming pair for every convergence.** Lanczos confirms every
    fixed point (§7); `TwoPathDavidson` verifies only a package's own
    vector. In the audit's 240 random and 2160 designed instances no run
    converged above λ_min with weight on the rule rows, so the general
    confirmation would have bought nothing there; clustered and graded rule
    spectra (a Green function's) are the place to look before paying for it
    (about one more pair's convergence per call).
11. **A block of deflated package vectors.** A cluster at the bottom of the
    package (equal blocks, a symmetry) still hands over to Lanczos, at about
    ten times the products (9775 against 896 per 120 instances in the
    audit). Deflating q₁, …, q_r borders the projected problem by r columns
    instead of one; the package's `DirectEigen` gives the cluster.
12. **The Newton steps of the root.** Each step refactors the package at a
    new σ and solves k right-hand sides. Count the steps per outer iteration
    on the photonic toy first; if they are many, a secant between the
    last two Z = (Q − σ)⁻¹CV (dZ/dσ = (Q − σ)⁻¹Z costs one more solve per
    column) or a frozen factorization with a few Richardson steps may
    replace factorizations by solves.
13. **One norm estimate per call for `ShiftInvertDavidson`.** It estimates a
    rule's norm in its start method's systems, in its own and in
    `_ruleSolveError` (three times thirty products of 161 on the audit's
    40-pixel rule): hand the start its systems, and take the solve error's
    scale from them (the last is at the reduced parameter, so it moves
    `factorizationError` within its meaning).
14. **Rule norms kept by a Lagrangian.** `certificates`, the recombinations
    and the pair-error bounds estimate the rules' norms at every call. The
    operator's norm ‖R₀‖ does not change with the multipliers: estimate once
    per rule and keep it with the Lagrangian (an explicit object, as the
    notes' ground rules ask), thirty products saved per call and rule.

## The barrier model

15. **What a refresh should span.** `refreshWalls!` takes the memory and the
    fields (§10). Variants to compare on the dual policy tests: a candidate
    block larger than K, the surplus kept in the memory; the memory's
    products reused from the last `consolidateMemory!` when nothing changed
    since (the refresh then costs K products); and repeated refreshes
    against solves (three refreshes brought the bottom Ritz value from 0.59
    to 0.50000003 for λ_min = 0.5 on the tests' Max-Cut instance, each
    n_E + K products and no solve).
16. **The back-off.** After `setBarrierBudget!` raises the budget: equal
    shares again by `recentreWalls!`, a `refreshWalls!`, or the old shares
    scaled. Which recovers in the fewest solves is the harness's question.
17. **How many instances and stores pay.** With m_f instances and s_f
    stores a family costs m_f + s_f pairings per gradient and the Hessian
    (M + M_ν)² entries, against the outer iterations they save. The policy
    tests decide m_f and s_f.

19. **The cross Grams by one product.** `_termCrossGrams` forms
    Hλ = Σⱼ mⱼ YᴴA_jY with one product per active term and field (the
    deflation and packing reports, `slotCrossGram`), and the terms multiply
    with instances and stores, m_f + s_f per family. Their sum Q(m) without
    the objective is assembled cheaply since 2026-12-08 (`_termSum!`, as
    for `hessianTimes!`), and YᴴA_{Q(m)}Y is one product per field; the
    objective stays apart, which is what forming the terms apart is for
    (§10). It moves Hλ by rounding: measure the reports' entries, and the
    time at level one with two instances and two stores (21 active terms).

## Compile time

18. **An inference barrier in the keyword constructor.** On Julia 1.10
    CI's default tier takes 4 h 20 min, where the current release takes
    1 h 36 min, and the nightly extended tier has taken 5 h 30 min of the
    hosted runners' six hours. Of the 176 minutes between the two, 115 are
    in 25 testsets, the worst of them over a hundred times slower than on
    the current release ("applyA! and normBound: CPU, Float64": 16.7 min
    against 8 s).
    The cause is one inference. `Quadratic{T}(n; …)` called where the
    compiler knows neither T nor the types of b and D (a helper that takes
    T as an argument, a T promoted from the terms of a vector of
    quadratics) is inferred in 70 s per call signature on Julia 1.10, and
    in 0.15 s on 1.13; with T known it takes under half a second on both.
    Its pieces are fast there too (`_quadraticParts` 2 s,
    `_completeSquares` none), which leaves the type of
    `new{T, RealT, typeof(b), …}`: eight parameters that are not known,
    with bounds that refer to T.
    *Tried in a scratch copy*: the constructor's body in a positional inner
    constructor that the keyword one calls through `Base.inferencebarrier`,
    so that it is compiled for the types that arrive and never inferred for
    a caller's. The 70 s become none, and on Julia 1.10, each section run
    alone on this machine, the five testsets "applyA! and normBound" take
    1 min 30 s where they took 17 min 34 s (13 min 18 s of it the first),
    and the five "weighted sums" 1 min 38 s where they took 13 min 24 s,
    every assertion passing either way.
    A caller then sees `Quadratic{T}` for the result. It sees little more
    today: the type is abstract in the parts' parameters for concrete
    arguments too, the parts being copied and merged before their types
    are known. *Before adopting*: the harness (bit for bit), the tests that
    count allocations, the benchmarks, and CI's time on Julia 1.10. The
    internal constructor from a like quadratic (`copy`, `scale`, `adapt`,
    a slot's storage) infers concretely for concrete arguments and should
    stay as it is unless a measurement says otherwise. The other remedy is
    a floor of Julia 1.11, where the inference is fast.

## Constants that are not yet options

Budgets and thresholds written into the code, each to become a documented
option or a named precision constant once an experiment shows it matters:
`_powerEstimate`'s thirty iterations and factor 1.1; the five attempts to
fill a start block with random vectors; `_orthonormalAgainst`'s two further
passes; `_reduceGroup`'s candidate filter max(1 − 5nε, ½);
`_preconditionedBound`'s fractions (7/8, 3/4, ¼) and five counts;
`_transformMemory!`'s row block of 4096; `_RELAXED_COLUMNS` and
`_CHUNK_VARIABLES`; and the fixed seeds (0, 17, 23, 29).
