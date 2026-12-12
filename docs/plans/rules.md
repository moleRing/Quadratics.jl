# Plan: rule parts, what is not built yet

The first steps of the plan "Rule blocks coupled to the package's parts" (discussions of 2026-11-24 and 2026-11-25) are built and documented in the developer notes, §11: the interface with its traits, rule terms in quadratics, ports on pointwise couplings, the closure check, the elimination solve with the generalized bordered system and its Haynsworth count, MINRES in place of a missing factorization, the two-path Davidson method, the reference rules, the conformance kit, and the Lagrangian with rule families.
This file keeps the rest of the plan, and what building the first steps turned up, until each item is built; its decisions then move into §11 and the item leaves this file.
The review of 2026-11-28 found more on the rules, kept with its other findings in `docs/plans/review.md`: rule products allocate, and the rule's norm, estimated once per solver call since 2026-12-07 (developer notes §11, "Norms and preconditioners formed once"), is still estimated three times per call by `ShiftInvertDavidson` and again by a Lagrangian's `certificates` and recombination; a rule with a parameter of its own, and `TwoPathDavidson`'s restart in deflated mode, were fixed on 2026-11-29 (developer notes §11).

## Certificates without a factorization

`TwoPathDavidson` certifies a negative eigenvalue only, and leaves a definite slot `:unverified`. Lanczos's confirming run and the split certificate do verify a slot whose rules are known by their products (§7 and §11 of the developer notes; subSetSum-playground's T7, where the split certifies such an objective as it certifies a factored one), on their premise of a Krylov space carried to invariance from random directions; the routes below certify otherwise, with a stated probability or from bounds.
The plan's four routes, in its order:

- **The filtered one-sided certificate**, built 2026-11-26 without a preconditioner (`filteredCertificate`, developer notes §11). What remains:
  - **A preconditioned filter.** On $\mathbf{A}\mathbf{M}^{-1}$, self-adjoint in the $\mathbf{M}^{-1}$ inner product, the filter's degree would follow $\sqrt{\kappa}$ of the preconditioned spectrum rather than of $\mathbf{A}$'s; but Kuczyński and Woźniakowski's bound needs a start uniform in that inner product, $\mathbf{M}^{1/2}\mathbf{g}$, which `ldiv!` alone cannot give, and a Gaussian start in the plain inner product weakens the bound by a factor tied to $\mathrm{cond}(\mathbf{M})$.
  - **The label.** The certificate is probabilistic: on a Lagrangian's slot it needs a label of its own (`:verifiedProbably`?) or a field beside `:verified`, the group's decision; today it is a separate call with its own report and labels nothing.
- **The capped count**, the **Frobenius budget** and **propagation** of a certificate from one multiplier point to nearby ones (Weyl, with the change of $`\mathbf{A}_{\boldsymbol{\lambda}}`$ bounded through the rules' norm bounds): as in the plan, after the filtered certificate, whose machinery they share.
- The filtered certificate needs no trusted norm: its filter exceeds its threshold on all of $(-\infty, 0]$ whatever its interval, so a wrong `upper` makes it inconclusive, never false. The capped count, the budget and propagation do trust `portNormBound` and `operatorNormBound`, which an estimate (power iteration, with its safety factor) must never replace; a rule's author supplies them (the norm of $`\mathbf{G}_{0}`$ from the symbol of its circulant embedding is not planned: dropped 2026-11-26, below).

## Preconditioners and their policies

- **Decoupling preconditioner builders.** The first one is built (2026-11-26): Jacobi's for a port rule from `portDiagonal` and `portColumnNorms`, which one probe gives for a Green function and which on the photonic toy matched Jacobi with the exact diagonal. Left: the plan's sparse approximate inverses of the reduced rule block (path 1) and of the rule at its own parameter with the coupling correction (path 2), built from a rule's sparse model (the FDFD stencil and the absorbing closure of §12 of the developer notes) rather than by each rule's author; the toy's spectral preconditioner, at about two thirds of Jacobi's solves, bounds what they can gain there.
- **Rebuild policies.** When the dual loop moves the multipliers, the preconditioner (and a rule factorization) at the old parameter may serve again: the lazy refactorization measured in the experiments of §12 of the developer notes is the candidate. `TwoPathDavidson` rebuilds the path-1 preconditioner at $`\boldsymbol{\vartheta}_{\text{eff}}(\theta)`$ at every iteration; keeping it while $\theta$ moves by less than a fraction of the gap is the first saving to measure.
- **The default path.** On the 2D toy (developer notes §11) `:both` took about 1.6 times the solves of `:reduced` on every instance: `:reduced` is the better default on that evidence, a change left to the group with the plan's path-1 decision.

## Rules and parameters

- **Symbol witnesses for the photonic rules**: the hook is built (`ruleWitnesses`, 2026-11-26); what is left is a Green rule's own witnesses, plane waves at the extremes of the symbol of a block-Toeplitz Green function, for the bottom of the spectrum. On the photonic toy `TwoPathDavidson` takes 15 to 35 iterations from random starts, which bounds what a witness start can save there; with graded multipliers the low modes are local, not plane waves, so the gain is likely below that bound.
  Not $`\lVert\mathbf{G}_{0}\rVert`$ from the circulant symbol: dropped 2026-11-26 at the group's direction, since it helps only in cases of little interest to the group.
- **The realified $4\times 4$ model** for real densities: the port parameter of the realified form, for which $\mathbf{A}\succeq 0$ is sufficient but not necessary (§12 of the developer notes).
- **Rule offsets**, taken as the diagonal takes them (§2): $-(\mathbf{x} - \mathbf{o})^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})(\mathbf{x} - \mathbf{o})$, so that a rule's square need not be expanded.
- **Many-to-one (Kronecker) couplings** as rules (§3's postponed list).

## Solvers

- **The energy split of the coupled bordered system** for the Lagrangian's Hessian (§10): with rule parts the direct method takes the solve-based form (`:solve`), which can lose digits along dominant factored directions where the energy split does not; the split needs the rule block's energy $`\mathbf{x}^{\dagger}(\mathbf{R}(\boldsymbol{\vartheta}_{\text{eff}}) - \sigma)\mathbf{x}`$ from the rule's solves, and its cancellation report.
- **Counts from factorizations that perturb pivots.** Today they solve but give no count; a recount with a stricter pivot threshold, or the filtered certificate above, would give one.
- **Defaults by structure** (raised in review on 2026-12-11). The defaults are `DirectSolve` and `DirectEigen` whatever the structure, a method the caller passes is never replaced, and with a rule known only by its products the default check refuses (`RuleUnsupportedError`, naming the routes). The review proposed defaults chosen by the structure where the caller passes none: the direct methods for direct constraints (diagonals, pointwise couplings and factor groups); with rules, the elimination solve (the package side eliminated exactly, the rule block by its factorization or by MINRES with the rule's preconditioner, as `DirectSolve` does now) and a check from the rules' products and preconditioners; for rule parts alone, conjugate gradients with the rule's preconditioner and Lanczos. To decide: which check by products, since the dual is certified only by one that bounds $\lambda_{\min}$ below (`SplitLanczos`, `PreconditionedLanczos`), which `TwoPathDavidson`, the review's proposal for the mixed case, does not; Lanczos's rule rows, scaled by a constant today rather than by the rule's preconditioner (§11); and the default for rules of both kinds in one Lagrangian.
- **A cluster at the bottom of the package in `TwoPathDavidson`.** The root near the package's pole is bracketed and the pole itself deflated (§11, built 2026-11-26), one eigenvector deep: a package whose bottom eigenvalues cluster (λ₂(Q) next to λ₁(Q)) needs a block of them deflated, and until then hands over to Lanczos.

## Shift-and-invert Davidson: what is left

Built 2026-11-28 from the group's plan of that day (`ShiftInvertDavidson`, developer notes §11, "Shift-and-invert Davidson", with the measurements and the plan's decision); left:

- **Prune or keep** (the group's call of 2026-11-29: kept until it meets real problems, a candidate for pruning; `TwoPathDavidson` stays the products-only method). The test that decides is the factored regime on a real problem: two factorizations against `DirectEigen`'s 4 to 25 on the toy, where the two-path method certifies nothing, with the augmented system's sparse factorization of §12. If it does not hold there, the method goes, with its measurements kept in the notes as LOBPCG's are in §7.
- **Across a dual loop.** The previous wall direction as the start, and the shift's factorization (or border) kept while the multipliers move by less than a fraction of the gap: §12's lazy refactorization, which the counts here guard; to measure with the dual policies.
- **The start's tolerance** is relative to $\lVert\mathbf{A}\rVert$, loose for graded spectra (at $10^{-4}$ graded instances took up to 21 factorizations, at $10^{-6}$ every instance two); a tolerance relative to the bottom of the spectrum, or a start that stops once the lowest pair is resolved, would follow the spectrum rather than the norm.
- **On a GPU**: MINRES makes seven transfers per iteration (the review), and the inner effort pays them; fused reductions of its column dots would cut them (`gpuCounts.jl`, developer notes §9).
- **Clusters at the bottom of A** (not of the package): one direction per step, the cluster's members resolved by Rayleigh–Ritz; a block expansion if a cluster is slow.

## Experiments

- **The 2D toy**, built 2026-11-26 (`experiments/photonicToy.jl`, first results in §11 of the developer notes): what is left is a sparse factorization with inertia of the augmented system (for counts in production; the toy prices one by UMFPACK's LU and counts with the dense rule), preconditioner policies across dual iterations, an integral-equation $`\mathbf{G}_{0}`$, and larger regions.
- **Gila**: a `PortRule` around GilaElectromagnetics' Green-function operator (its products and adjoint, and a `portNormBound`), checked with `checkRule` on the GPU, is the integration test the students start from.

## GPU and allocation follow-ups found while building

- Rule products allocate their temporaries per call (the `similar(X)` handed to `_applied`, and the port values and combinations of `applyRule!` for a `PortRule`); move them into the workspaces as the package's own products do (§9), measured by the harness's allocation counts.
- `_portCouplingGroups` builds a `Dict` in every product with port couplings; build it once with the rule structure.
- `checkRule`'s coupled checks and the reference rules' factorizations run on the host by design (dense, for tests); a rule for production factors on its own device or not at all.
