# Plan: cheaper Hessians of the dual

Proposed on 2026-11-23, in the review of the split into a package; nothing here is built.
Once a step is built, its decisions move into the developer notes (§6, §7, §10) and it leaves this plan.

## The problem

`hessian!(H, L, evalSlot)` forms the Hessian of the penalized dual in the $2F$ global multipliers,

```math
H_{ij} = 2\,\mathrm{Re}\sum_{k=0}^{K}\hat{\mathbf{g}}_{i,k}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\hat{\mathbf{g}}_{j,k},
```

from one `solve!(Z, q, G)` with $m(1 + K)$ right-hand sides, the columns $\hat{\mathbf{g}}_{j,k}$ of $\mathbf{G}$ (half-gradients of the $m$ active terms at $\mathbf{x}_{\circledast}$, and their products with the fields), followed by the products $\mathbf{G}_{k}^{\dagger}\mathbf{Z}_{k}$.
That solve is a full one: it rebuilds the slot's setup (the compression, the factorization of the pointwise part, the partition), solves every column through the bordered system, forms each column's residual with a product with $\mathbf{A}$, refines where the residual asks for it, and, with couplings, brings every column back with $\mathbf{T}^{-\dagger}$.
It is $m$ times the work of the slot's own solve of $\mathbf{x}_{\circledast}$ and its fields, so the Hessian is the largest part of a Newton step as soon as there are a few families.

Three observations make most of that work unnecessary:

1. **The Hessian reads only a compression.** $\mathbf{H}$ depends on $\mathbf{A}_{\boldsymbol{\lambda}}^{-1}$ only through the $m(1+K)$-dimensional compression $\mathbf{G}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{G}$, never through the solutions $\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{G}$ themselves.
2. **No certificate depends on the Hessian.** It only chooses the next multipliers; the dual value and its certificates are recomputed wherever the step lands.
   A less accurate Hessian can cost iterations, never a wrong bound; that is the difference from $\mathbf{x}_{\circledast}$, whose point errors decide which constraints to try next and so must be accurate.
3. **Newton tolerates an inexact Hessian.** Inexact Newton methods keep their local convergence when the step is accurate to a relative tolerance $\eta_{k}$ (Dembo, Eisenstat and Steihaug 1982), and superlinear convergence when $\eta_{k}\to 0$ with the gradient (Eisenstat and Walker 1996): the Hessian can be loose far from the optimum and tight near it.

A note on the scope: the subspace is small because these are the Hessians in the global multipliers, what `hessian!` and `hessianTimes!` compute.
For the Hessian in the underlying multipliers (postponed, developer notes §10) the "subspace" of a diagonal family is the whole space, and the lever there is the diagonal-plus-low-rank structure instead.

## Step 0: measure

Before building anything, a harness in `experiments/` (`hessian.jl`) times a Newton step on the slot API (`assemble!`, `solve!`, `certificates`, `gradient!`, `hessian!`), with the Hessian broken down into its setup, its per-column solves, residuals and refinement, its transforms, and the products $\mathbf{G}_{k}^{\dagger}\mathbf{Z}_{k}$.
Instances: L0 at $n = 10^{4}$ and $10^{6}$ with $F = 1$ and 5 families and $K = 0$ and 4 wall sources; L1pairs; L1chains; both `DirectSolve` and `ConjugateGradient`.
This fixes the payoff of each step below, and the baseline of its A/B.

## Step 1: keep the slot's factorization

The slot's `solve!` builds a `_ShiftedSystems` at $\sigma = 0$ (the compression, the scales, with couplings the factorization of the pointwise part and the groups in its factor basis) and the factorization of its bordered system, then discards them.
Kept with the slot, valid while its stage is `:solved`, they serve `hessian!`, `hessianTimes!` and a count at zero (`InertiaCount`), which today each build them again.
This is the "factorization object per evaluation slot" that the developer notes (§10) postponed; it is numerical state owned by the slot, never by a `Quadratic`, so it respects the rule against numerical caches inside quadratics.
It changes no number (the setup is deterministic), so the Hessian stays bit for bit; with couplings it saves the most, since the pairs' eigendecompositions and the compression take tens of milliseconds at $10^{6}$ pairs.

## Step 2: the Schur-complement form (direct methods)

With the partition of the direct solve into the small set $S$ and the rest $\bar{S}$ (developer notes §6), and its bordered system $\mathbf{B}$ at $\sigma = 0$,

```math
\mathbf{B} = \begin{bmatrix} \mathbf{D}_{S} & \mathbf{U}_{S} \\ \mathbf{U}_{S}^{\dagger} & -\left(\boldsymbol{\Lambda}^{-1} + \mathbf{U}_{\bar{S}}^{\dagger}\mathbf{D}_{\bar{S}}^{-1}\mathbf{U}_{\bar{S}}\right) \end{bmatrix},
```

eliminating $\mathbf{z}_{\bar{S}} = \mathbf{D}_{\bar{S}}^{-1}(\mathbf{g}_{\bar{S}} - \mathbf{U}_{\bar{S}}\boldsymbol{\eta})$ from $\mathbf{A}\mathbf{z} = \mathbf{g}$ gives $\mathbf{B}[\mathbf{z}_{S}; \boldsymbol{\eta}] = \mathbf{h}$ with $\mathbf{h} = [\mathbf{g}_{S}; -\mathbf{U}_{\bar{S}}^{\dagger}\mathbf{D}_{\bar{S}}^{-1}\mathbf{g}_{\bar{S}}]$, and then $\mathbf{g}^{\dagger}\mathbf{z} = \mathbf{g}_{\bar{S}}^{\dagger}\mathbf{D}_{\bar{S}}^{-1}\mathbf{g}_{\bar{S}} + \mathbf{h}^{\dagger}\mathbf{B}^{-1}\mathbf{h}$.
For each block $\mathbf{G}_{k}$ ($n\times m$):

```math
\mathbf{G}_{k}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{G}_{k} = \mathbf{G}_{k,\bar{S}}^{\dagger}\mathbf{D}_{\bar{S}}^{-1}\mathbf{G}_{k,\bar{S}} + \mathbf{H}_{k}^{\dagger}\mathbf{B}^{-1}\mathbf{H}_{k}, \qquad \mathbf{H}_{k} = \begin{bmatrix} \mathbf{G}_{k,S} \\ -\mathbf{U}_{\bar{S}}^{\dagger}\mathbf{D}_{\bar{S}}^{-1}\mathbf{G}_{k,\bar{S}} \end{bmatrix}.
```

This is exact, not an approximation: the same $\mathbf{A}^{-1}$ the solve applies, read only where the Hessian reads it.

- **Cost.** Per block, a weighted Gram product $O(nm^{2})$, the products with the directions $O(npm)$ ($p$ the compressed rank), and small dense solves with the factorization of $\mathbf{B}$ that Step 1 keeps.
  Nothing of size $n\times m(1+K)$ is solved for or stored, no residual is formed, nothing is refined; the result is Hermitian by construction.
  With couplings the columns go into the factor basis once ($\mathbf{T}^{-1}\mathbf{G}$, with $\mathbf{D}_{T}$ and the groups in that basis), and nothing comes back.
  Estimate: 2 to 4 times cheaper than today's `hessian!` at levels zero and one, more with couplings; Step 0 measures it.
- **`hessianTimes!`.** The same form with one combined column per $k$, $\mathbf{c}_{k} = \mathbf{G}_{k}\mathbf{v}$: $O(n(m + p))$ per product instead of a full solve with $1 + K$ columns.
- **The precision gate.** The form inherits Woodbury's one weakness (developer notes §6): a column along a dominant factored direction (graded problems, $\mathbf{g}\parallel\mathbf{s}$ at $\kappa = 1$) makes the two terms nearly cancel, like $1 - v_{\boldsymbol{\lambda}}/(1 + v_{\boldsymbol{\lambda}})$, and unlike the refined solve the form reports no residual.
  Before adoption, the Hessian is compared with BigFloat on the precision suite (graded subset sum at $\kappa = 0.5$ and 1, with and without an auxiliary block; coupled components) and on level one's families.
  The cancellation factor, the size of the larger term over the size of the result, bounds the loss (about that factor times $\varepsilon$), so it can be reported with the Hessian; where it exceeds a threshold (an explicit parameter), the affected columns fall back to today's refined solve, or to the dense bordered solve (`smallDiagonal = Inf`).
- **Under the promise of certificates to rounding** the Hessian may move within rounding against today's; the existing tests (central differences in Double64 and BigFloat, positive semidefiniteness where $\mathbf{A}_{\boldsymbol{\lambda}}\succ 0$, the damped Newton descent) stay as they are, and a new test compares the form with today's solve-based Hessian.

## Step 3: conjugate gradients with quadrature bounds (iterative methods)

The compression can be computed to a tolerance, and conjugate gradients give it with bounds.
The point is to project what is read, not the system: $\mathbf{A}\mathbf{P}\mathbf{x} = \mathbf{P}\mathbf{s}$, with $\mathbf{P}$ the projector onto the columns of $\mathbf{G}$, has in general no solution, since $\mathbf{A}^{-1}\mathbf{P}\mathbf{s}$ need not lie in the range of $\mathbf{P}$ ($\mathbf{A}$ and $\mathbf{P}$ do not commute).
Instead, solve $\mathbf{A}\mathbf{Z} = \mathbf{G}$ with full, unprojected residuals, and stop when $\mathbf{G}^{\dagger}\mathbf{Z}$, the projected quantity, has converged.

- **The quadratic form converges at twice the rate.** For conjugate gradients started at $\mathbf{z}_{0} = \mathbf{0}$, Galerkin orthogonality gives exactly $\mathbf{g}^{\dagger}\mathbf{A}^{-1}\mathbf{g} - \mathbf{g}^{\dagger}\mathbf{z}_{j} = \lVert\mathbf{e}_{j}\rVert_{\mathbf{A}}^{2}$: the error in a Hessian entry is the square of the solve's error in the energy norm, and it decreases monotonically.
  A relative tolerance $\tau$ on the Hessian needs only about $\sqrt{\tau}$ on the solves, roughly half the iterations; preconditioned conjugate gradients keep the identity.
  Block conjugate gradients started from $\mathbf{G}$ give the whole compression, $\mathbf{G}^{\dagger}\mathbf{A}^{-1}\mathbf{G} - \mathbf{G}^{\dagger}\mathbf{Z}_{j} = \mathbf{E}_{j}^{\dagger}\mathbf{A}\mathbf{E}_{j}\succeq 0$.
- **Bounds, not estimates.** In Golub and Meurant's view (Matrices, Moments and Quadrature, 2010) the iterates are Gauss quadrature rules for the quadratic form: $\mathbf{g}^{\dagger}\mathbf{z}_{j}$ is a lower bound, and the Gauss–Radau rule with a prescribed node below the spectrum is an upper bound.
  The node needs a lower bound on $\lambda_{\min}(\mathbf{A}_{\boldsymbol{\lambda}})$ (of the preconditioned operator, with a preconditioner), which the slot's certified bracket from its definite check provides.
  So the Hessian's entries come with two-sided bounds (off-diagonal ones by polarization, or from the block rules), in keeping with the rest of the package; where no lower bound is at hand, the delayed error estimate of Strakoš and Tichý (2002) stops the iteration, as an estimate.
- **The stopping rule.** The gap between the bounds, relative to the Hessian, below an explicit tolerance that the caller sets, by default a forcing term that tightens with the gradient (Eisenstat and Walker's second choice, for instance): loose far from the optimum, tight near it.
- **Where it applies.** It needs $\mathbf{A}_{\boldsymbol{\lambda}}\succ 0$, which holds wherever Newton steps are taken; near the wall the iteration slows, and the gap shows it.
  Estimate: about half the iterations of today's solve for the same Hessian accuracy, and fewer with loose forcing terms early on.

## Interface (to settle in the first pull request)

- `hessian!(H, L, evalSlot; workspace, method)` keeps its signature. With a direct method it uses the Schur form, exact to rounding, with its cancellation factor available as a diagnostic; with conjugate gradients it takes a tolerance (an explicit keyword, defaulting to today's accuracy).
- The bounds and the diagnostic need a home: a small result type returned by a new function (`hessianBounds!`), or fields of the slot that the certificates read. Either way `hessian!` keeps returning `H`.

## Order

Three pull requests, each with the Step 0 harness's before and after:

1. Step 0 and Step 1: the measurements and the slot's kept factorization (no number moves).
2. Step 2: the Schur form, behind the BigFloat gate, with the fallback.
3. Step 3: conjugate gradients with quadrature bounds and forcing terms.

Not in this plan: the Hessian in the underlying multipliers (postponed, developer notes §10), and Newton–CG in the multipliers (matrix-free steps from `hessianTimes!`), which becomes the better route once the families are many; Step 2 makes each of its products cheap too.
