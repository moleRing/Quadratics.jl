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
   Bunch–Kaufman for the inertia (`hermitianInertia`) and LU for the solves
   (`factorLU`, once per system since 2026-12-08; developer notes §6). That
   is every step of the accelerated bisection, every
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
2. **Rook pivoting for the counts.** The counts trust the signs of
   Bunch–Kaufman's pivots; on the audit's 1500 random and 520 near-wall
   instances none was wrong beyond 10³ε·d_max once the equilibration scaled
   the core on its own (§6). Rook pivoting would bound the growth that
   partial pivoting leaves open. *Measure*: the near-wall campaign at
   targets below 3 × 10⁻¹⁴ d_max, where counts start to disagree with the
   exact sign, with both pivotings.
4. **A sharper `normBound` for the factored part.** ‖C‖‖U‖² pairs the
   largest core value with the longest column; λ_max(|Λ|^½ UᴴU |Λ|^½) is
   ‖U|Λ|Uᴴ‖, exact for a definite core, from the Gram matrix the
   compression forms anyway (`_factoredScale`, the direct methods' d_max
   without a diagonal since 2026-12-12; developer notes §6, "The scale
   without a diagonal"). Every relative residual is measured against
   `normBound`, so this moves every certificate's scale (they tighten):
   a decision for the group, with `moves` on the whole harness.
   *Measured* (2026-12-12, the harness's instances in Float64): the bound
   would tighten by factors of 1.0 to 2.1 on the random instances (5.1 on
   "blocks, three groups") and not at all on the graded subset-sum
   Lagrangians, whose one rank-one group with a core of ±1 it already
   gives exactly; every certificate scaled by it would move by that
   factor. The cost is that of the norm now, one largest eigenvalue of
   the Gram matrix scaled by |C|^½, with the core's eigenvectors where it
   is not diagonal. *Recommended*: take it, so that the certificates are
   relative to ‖A‖'s scale rather than to a pairing of its largest
   pieces, and d_max without a diagonal and `normBound` are one number
   again.
5. **The Gram matrix of a wide factored part, kept with the slot.**
   `normBound`'s factored term is ‖C‖‖U‖², ‖U‖² the largest eigenvalue of
   the Gram matrix UᴴU, which every setup of a direct method forms
   (`_compress`; the core's norm is read off a diagonal core since
   2026-12-12, developer notes §9). With as many columns as coordinates the
   Gram matrix and its eigenvalues are most of the setup: on Max-Cut's form
   (an n × n factor for the objective, a diagonal core) the slot's solve
   takes 98 ms at n = 800 and 1.35 s at n = 2000, of which forming UᴴU and
   its eigenvalues are about two thirds. Both depend on U alone, which a
   Lagrangian's slot keeps between solves while only multipliers change:
   kept with the slot (and dropped with whatever rewrites its columns,
   `updateRepresentative!`, `compress!`), neither would be formed again, bit
   for bit. Eigenvalues without eigenvectors are the same bits below order
   128 and no faster on these matrices, whose tridiagonalization is the
   work. *Measure*: the slot's solve on Max-Cut's form at n = 800 and 2000.
6. **A hyperbolic Jacobi method for A = UΛUᴴ.** The factored eigenproblem
   goes through the Gram matrix of the balanced columns, which squares
   their condition number: nearly parallel columns with graded cores lose
   the small eigenvalues (the bracket says so since the audit, §6). One-sided
   J-orthogonal Jacobi on G = Û|Λ̃|^½ with J = sign(Λ̃) (Veselić, Slapničar)
   gives every eigenvalue to its own relative accuracy. Worth it only if
   quadratics without a diagonal matter near their wall.
   *Measured* (2026-12-12; two unit columns at an angle θ with
   Λ = diag(ρ, −1), n = 5, against BigFloat): `DirectEigen`'s λ_min is off
   by 4 × 10⁻⁷ relative at θ = 10⁻², ρ = 10⁶, by 0.83 at ρ = 10¹², by a
   factor of 6100 at θ = 10⁻⁴, ρ = 10¹², and is 0 at θ = 10⁻⁶ (exactly
   −10⁻¹²), each inside its bracket (relative widths 4 × 10⁻⁴ to
   4 × 10¹⁰) with the count exact; a prototype of the one-sided method
   (cyclic sweeps of trigonometric and hyperbolic rotations on G, 40
   lines) gets each to 3 × 10⁻¹⁵ to 6 × 10⁻¹¹, about ε/θ, at the Gram
   path's O(nr²) a sweep. *For the group*: no Lagrangian measured meets
   its wall without a diagonal (its multipliers put one wherever its
   constraints have one), so build it when one does, the Shor hierarchy's
   perhaps.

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

18. **The cross Grams by one product.** `_termCrossGrams` forms
    Hλ = Σⱼ mⱼ YᴴA_jY with one product per active term and field (the
    deflation and packing reports, `slotCrossGram`), and the terms multiply
    with instances and stores, m_f + s_f per family. Their sum Q(m) without
    the objective is assembled cheaply since 2026-12-08 (`_termSum!`, as
    for `hessianTimes!`), and YᴴA_{Q(m)}Y is one product per field; the
    objective stays apart, which is what forming the terms apart is for
    (§10). It moves Hλ by rounding: measure the reports' entries, and the
    time at level one with two instances and two stores (21 active terms).

## Constants that are not yet options

Budgets and thresholds written into the code, each to become a documented
option or a named precision constant once an experiment shows it matters:
`_powerEstimate`'s thirty iterations and factor 1.1; the five attempts to
fill a start block with random vectors; `_orthonormalAgainst`'s two further
passes; `_reduceGroup`'s candidate filter max(1 − 5nε, ½);
`_preconditionedBound`'s fractions (7/8, 3/4, ¼) and five counts;
`_transformMemory!`'s row block of 4096; `_RELAXED_COLUMNS` and
`_CHUNK_VARIABLES`; and the fixed seeds (0, 17, 23, 29).
