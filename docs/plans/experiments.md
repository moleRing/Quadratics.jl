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
5. **The Gram matrix of a wide factored part, kept with the slot.**
   `normBound`'s factored term is ‖U|C|Uᴴ‖ = λ_max(S UᴴU S), S the
   block-diagonal |C_g|^½, from the Gram matrix UᴴU that every setup of a
   direct method forms (`_compress`, `_factoredScale`; developer notes §2,
   "The norm bound"). With as many columns as coordinates the Gram matrix
   and that eigenvalue are most of the setup: on Max-Cut's form (an n × n
   factor for the objective, a diagonal core) the slot's solve takes 98 ms
   at n = 800 and 1.35 s at n = 2000, about two thirds of it theirs. UᴴU
   depends on U alone, which a Lagrangian's slot keeps between solves
   while only multipliers change, and S on the cores, which the
   multipliers scale family by family: the Gram matrix kept with the slot
   (and dropped with whatever rewrites its columns,
   `updateRepresentative!`, `compress!`) would not be formed again, bit for
   bit, and the eigenvalue only where a core moved (on Max-Cut's form
   never: its one group is the objective's). *Measure*: the slot's solve
   on Max-Cut's form at n = 800 and 2000.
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

## Constants that are not yet options

Budgets and thresholds written into the code, each to become a documented
option or a named precision constant once an experiment shows it matters:
`_RELAXED_COLUMNS` and `_CHUNK_VARIABLES`; and the fixed seed 0
(`_sparseBackwardError`). The solve's constants (Lanczos's start block's
five attempts, `_reduceGroup`'s candidate filter, `_preconditionedBound`'s
fractions and counts, `_congruenceNorm`'s twenty steps) were measured on
2026-12-12 and stay (developer notes §9), and so do the rules'
(`_powerEstimate`'s thirty iterations and factor 1.1, the Davidson
methods' five attempts, `_orthonormalAgainst`'s two further passes, the
seeds 17, 23 and 29; §11); `_transformMemory!`'s row block is a named
constant since the same day (`_MEMORY_ROW_BLOCK`, §10).
