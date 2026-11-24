# Plan: the Hessian by conjugate gradients with quadrature bounds

Proposed on 2026-11-23 as the third step of the plan for cheaper Hessians of the dual; nothing here is built.
Its first two steps were built on 2026-11-24, and their decisions are in the developer notes (§10, "The Hessian"): the evaluation slot keeps its solve's setup, and the direct methods read $\mathbf{A}_{\boldsymbol{\lambda}}^{-1}$ through the energy split of the bordered system instead of solving for every column.
Once this step is built, its decisions move into the developer notes (§7, §10) and the plan is deleted.

## The problem

With an iterative method, `hessian!(H, L, evalSlot; method = ConjugateGradient(…))` still solves $\mathbf{Z} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{G}$ for its $m(1 + K)$ columns to the solve's tolerance and forms $\mathbf{H} = 2\,\mathrm{Re}\sum_{k}\mathbf{G}_{k}^{\dagger}\mathbf{Z}_{k}$, and `hessianTimes!` solves with $1 + K$ columns.
That is the route for problems without a direct factorization (the photonic Hessians of §11), and it is as expensive as the direct route was: at $n = 10^{6}$, 0.18 s (level zero, four wall sources) to 2.1 s (level one's five families, folded, four sources), 60% of a Newton step (`experiments/results/hessian-step-44cbc38.txt`).

Two observations of the original plan make most of the accuracy of those solves unnecessary:

1. **No certificate depends on the Hessian.** It only chooses the next multipliers; the dual value and its certificates are recomputed wherever the step lands.
   A less accurate Hessian can cost iterations, never a wrong bound.
2. **Newton tolerates an inexact Hessian.** Inexact Newton methods keep their local convergence when the step is accurate to a relative tolerance $\eta_{k}$ (Dembo, Eisenstat and Steihaug 1982), and superlinear convergence when $\eta_{k}\to 0$ with the gradient (Eisenstat and Walker 1996): the Hessian can be loose far from the optimum and tight near it.

## Conjugate gradients with quadrature bounds

The compression can be computed to a tolerance, and conjugate gradients give it with bounds.
The point is to project what is read, not the system: $\mathbf{A}\mathbf{P}\mathbf{x} = \mathbf{P}\mathbf{s}$, with $\mathbf{P}$ the projector onto the columns of $\mathbf{G}$, has in general no solution, since $\mathbf{A}^{-1}\mathbf{P}\mathbf{s}$ need not lie in the range of $\mathbf{P}$ ($\mathbf{A}$ and $\mathbf{P}$ do not commute).
Instead, solve $\mathbf{A}\mathbf{Z} = \mathbf{G}$ with full, unprojected residuals, and stop when $\mathbf{G}^{\dagger}\mathbf{Z}$, the projected quantity, has converged.

- **The quadratic form converges at twice the rate.** For conjugate gradients started at $\mathbf{z}_{0} = \mathbf{0}$, Galerkin orthogonality gives exactly $\mathbf{g}^{\dagger}\mathbf{A}^{-1}\mathbf{g} - \mathbf{g}^{\dagger}\mathbf{z}_{j} = \lVert\mathbf{e}_{j}\rVert_{\mathbf{A}}^{2}$: the error in a Hessian entry is the square of the solve's error in the energy norm, and it decreases monotonically.
  A relative tolerance $\tau$ on the Hessian needs only about $\sqrt{\tau}$ on the solves, roughly half the iterations; preconditioned conjugate gradients keep the identity.
  Block conjugate gradients started from $\mathbf{G}$ give the whole compression, $\mathbf{G}^{\dagger}\mathbf{A}^{-1}\mathbf{G} - \mathbf{G}^{\dagger}\mathbf{Z}_{j} = \mathbf{E}_{j}^{\dagger}\mathbf{A}\mathbf{E}_{j}\succeq 0$.
- **Bounds, not estimates.** In Golub and Meurant's view (Matrices, Moments and Quadrature, 2010) the iterates are Gauss quadrature rules for the quadratic form: $\mathbf{g}^{\dagger}\mathbf{z}_{j}$ is a lower bound, and the Gauss–Radau rule with a prescribed node below the spectrum is an upper bound.
  The node needs a lower bound on $\lambda_{\min}$ of the preconditioned operator, which the slot's certified bracket from its definite check provides only weakly: through a diagonal preconditioner $\lvert\mathbf{D}\rvert$ the bound on $\mathbf{A}_{\boldsymbol{\lambda}}$'s spectrum is divided by $\max_{i}\lvert d_{i}\rvert$, which for graded multipliers (six orders apart) would make the Gauss–Radau bound loose; a bound on the preconditioned operator itself is part of this step.
  So the Hessian's entries come with two-sided bounds (off-diagonal ones by polarization, or from the block rules), in keeping with the rest of the package; where no lower bound is at hand, the delayed error estimate of Strakoš and Tichý (2002) stops the iteration, as an estimate.
- **The stopping rule.** The gap between the bounds, relative to the Hessian, below an explicit tolerance that the caller sets, by default a forcing term that tightens with the gradient (Eisenstat and Walker's second choice, for instance): loose far from the optimum, tight near it.
- **Where it applies.** It needs $\mathbf{A}_{\boldsymbol{\lambda}}\succ 0$, which holds wherever Newton steps are taken; near the wall the iteration slows, and the gap shows it.
  Estimate: about half the iterations of today's solve for the same Hessian accuracy, and fewer with loose forcing terms early on.
- **Precision.** The solves' columns along the dominant factored directions are where the direct solve's form $\mathbf{g}^{\dagger}\mathbf{x}$ cancelled (developer notes §10); conjugate gradients' $\mathbf{g}^{\dagger}\mathbf{z}_{j}$ is a sum of positive terms in exact arithmetic, but its rounding along those directions is to be measured with the precision suite of `experiments/hessian.jl` before adoption.

## Interface (to settle when it is built)

- `hessian!(H, L, evalSlot; workspace, method)` keeps its signature; with conjugate gradients it takes a tolerance (an explicit keyword, defaulting to today's accuracy).
- The bounds join the `HessianReport` that `hessianReport(L, evalSlot)` returns (its `form` `:solve` today), or a function of their own (`hessianBounds!`) if they are matrices.

Not in this plan: the Hessian in the underlying multipliers (postponed, developer notes §10), and Newton–CG in the multipliers (matrix-free steps from `hessianTimes!`), which becomes the better route once the families are many.
