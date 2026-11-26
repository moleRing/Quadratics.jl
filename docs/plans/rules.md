# Plan: rule parts, what is not built yet

The first steps of the plan "Rule blocks coupled to the package's parts" (discussions of 2026-11-24 and 2026-11-25) are built and documented in the developer notes, §11: the interface with its traits, rule terms in quadratics, ports on pointwise couplings, the closure check, the elimination solve with the generalized bordered system and its Haynsworth count, MINRES in place of a missing factorization, the two-path Davidson method, the reference rules, the conformance kit, and the Lagrangian with rule families.
This file keeps the rest of the plan, and what building the first steps turned up, until each item is built; its decisions then move into §11 and the item leaves this file.

## Certificates without a factorization

Products cannot show that nothing lies below a Rayleigh quotient, so a rule known only by its products verifies no definite check today (`TwoPathDavidson` leaves the slot `:unverified`).
The plan's four routes, in its order:

- **The filtered one-sided certificate.**
  A polynomial filter $h$ that maps $(-\infty, 0]$ above 2 and the rest of the preconditioned spectrum into $[-1, 1]$, and Lanczos from a random start on $h(\mathbf{X}_{C})$: by Kuczyński and Woźniakowski, $P[\text{estimate}\leq(1-\varepsilon)\lambda_{\max}]\leq 1.648\sqrt{n}\thinspace e^{-\sqrt{\varepsilon}(2k-1)}$, so with $\varepsilon = 1/2$ an estimate below 2 certifies, with probability $1-\delta$, that no eigenvalue lies at or below 0.
  For $n = 10^{7}$ and $\delta = 10^{-10}$ that needs $2k - 1\geq\ln(1.648\sqrt{n}/\delta)/\sqrt{1/2} = 44.7$, so $k = 23$ steps (the plan said 22), $46\deg h$ products.
  The certificate is probabilistic: the report must say so, and the label it gives needs a name of its own (`:verifiedProbably`?) or a field beside the label.
- **The capped count**, the **Frobenius budget** and **propagation** of a certificate from one multiplier point to nearby ones (Weyl, with the change of $\mathbf{A}_{\boldsymbol{\lambda}}$ bounded through the rules' norm bounds): as in the plan, after the filtered certificate, whose machinery they share.
- `portNormBound` and `operatorNormBound` are trusted as bounds by these certificates; an estimate (power iteration, with its safety factor) must never enter one. The bounds of a block-Toeplitz Green function come from the largest norm of the symbol of its circulant embedding (below).

## Preconditioners and their policies

- **Decoupling preconditioner builders.** The plan's sparse approximate inverses of the reduced rule block (path 1) and of the rule at its own parameter with the coupling correction (path 2), built from a rule's sparse model (the FDFD stencil of §12 of the developer notes) rather than by each rule's author; with them `rulePreconditioner` becomes one line for a student.
- **Rebuild policies.** When the dual loop moves the multipliers, the preconditioner (and a rule factorization) at the old parameter may serve again: the lazy-drift rule measured on the photonic toy (§12 of the developer notes) is the candidate. `TwoPathDavidson` rebuilds the path-1 preconditioner at $\boldsymbol{\vartheta}_{\text{eff}}(\theta)$ at every iteration; keeping it while $\theta$ moves by less than a fraction of the gap is the first saving to measure.
- **Which path carries the convergence** on a real Green function, and whether `:both` is worth its second preconditioner application: the 2D toy below.

## Rules and parameters

- **Symbol witnesses and $\lVert\mathbf{G}_{0}\rVert$ from the circulant symbol**: `portNormBound` for block-Toeplitz Green functions in closed form from the symbol, and witness vectors (plane waves at the symbol's extremes) for the norm and the bottom of the spectrum.
- **The realified $4\times 4$ model** for real densities: the port parameter of the realified form, for which $\mathbf{A}\succeq 0$ is sufficient but not necessary (§12 of the developer notes).
- **Rule offsets**, taken as the diagonal takes them (§2): $-(\mathbf{x} - \mathbf{o})^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})(\mathbf{x} - \mathbf{o})$, so that a rule's square need not be expanded.
- **Many-to-one (Kronecker) couplings** as rules (§3's postponed list).

## Solvers

- **The energy split of the coupled bordered system** for the Lagrangian's Hessian (§10): with rule parts the direct method takes the solve-based form (`:solve`), which can lose digits along dominant factored directions where the energy split does not; the split needs the rule block's energy $\mathbf{x}^{\dagger}(\mathbf{R}(\boldsymbol{\vartheta}_{\text{eff}}) - \sigma)\mathbf{x}$ from the rule's solves, and its cancellation report.
- **Counts from factorizations that perturb pivots.** Today they solve but give no count; a recount with a stricter pivot threshold, or the filtered certificate above, would give one.
- **The package's spectrum in `TwoPathDavidson`.** An iterate that reaches it hands over to `PreconditionedLanczos`, losing the basis; a linear Rayleigh–Ritz step on $\mathbf{A}$ over the current basis and the package's eigenvectors below it would keep the products.

## Experiments

- **The 2D toy** (FDFD, the photonic toy of §12 of the developer notes, with a Green-function port rule): the costs that decide the design, products against factorizations, the two paths, the preconditioner policies, `TwoPathDavidson` against `PreconditionedLanczos` and `DirectEigen` with a sparse factorization, with graded multipliers near dual convergence.
- **Gila**: a `PortRule` around GilaElectromagnetics' Green-function operator (its products and adjoint, `portNormBound` from its symbol), checked with `checkRule` on the GPU, is the integration test the students start from.

## GPU and allocation follow-ups found while building

- Rule products allocate their temporaries per call (the `similar(X)` handed to `_applied`, and the port values and combinations of `applyRule!` for a `PortRule`); move them into the workspaces as the package's own products do (§9), measured by the harness's allocation counts.
- `_portCouplingGroups` builds a `Dict` in every product with port couplings; build it once with the rule structure.
- `checkRule`'s coupled checks and the reference rules' factorizations run on the host by design (dense, for tests); a rule for production factors on its own device or not at all.
