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
10. **A confirming pair for every convergence.** Lanczos confirms every
    fixed point (§7); `TwoPathDavidson` verifies only a package's own
    vector. In the audit's 240 random and 2160 designed instances no run
    converged above λ_min with weight on the rule rows, so the general
    confirmation would have bought nothing there; clustered and graded rule
    spectra (a Green function's) are the place to look before paying for it
    (about one more pair's convergence per call).
12. **The Newton steps of the root.** Each step refactors the package at a
    new σ and solves k right-hand sides. Count the steps per outer iteration
    on the photonic toy first; if they are many, a secant between the
    last two Z = (Q − σ)⁻¹CV (dZ/dσ = (Q − σ)⁻¹Z costs one more solve per
    column) or a frozen factorization with a few Richardson steps may
    replace factorizations by solves.
