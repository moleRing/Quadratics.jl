# Quadratics: developer notes

The plumbing of Quadratics: how its parts work together, why they are built the way they are, and the measurements behind the choices.
The interface is documented in the manual (`docs/manual.md`), and the proofs that the definiteness checks rest on are in `docs/supportingMaterial.tex`.
These notes grew out of the design notes of the subSetSum-playground repository (first design discussion 2026-11-10), where subset sum was the model problem; dated entries keep their dates, and subset sum still supplies most of the examples and measurements.
The package was developed in that repository until its review of 2026-11-28, and its harnesses and experiments still live there: the scripts `experiments/…`, their outputs `experiments/results/…` and the commit hashes cited below are that repository's.
Read them before changing a solver, and keep them in step with the code.

Maximization convention throughout: the primal is maximized and the dual minimized.
The formulas are written for real data; for complex data read $\mathbf{b}^{\intercal}\mathbf{x}$ in $q$ as $\mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x})$ and every transpose as a conjugate transpose (Quadratics supports both).

1. The dual and its wall sources
2. The quadratic type
3. Blocks
4. Placement and weighted sums
5. The pointwise part
6. Direct methods: solves, counts and the minimum eigenvalue
7. Iterative methods: conjugate gradients and preconditioned Lanczos
8. Linear algebra pipelines
9. Performance, devices and reproducibility
10. The Lagrangian
11. Rule parts
12. Planned: dense parts, lifting and the photonic Hessian

## 1. The dual and its wall sources

A quadratically constrained program (QCQP) maximizes a quadratic $q_{0}$ subject to quadratic constraints,

```math
  \max_{\mathbf{x}}\; q_{0}\left(\mathbf{x}\right) \quad\text{s.t.}\quad q_{j}\left(\mathbf{x}\right) \geq 0 \;\text{(or} = 0\text{)}, \qquad q_{j}\left(\mathbf{x}\right) = c_{j} + 2\,\mathbf{b}_{j}^{\intercal}\mathbf{x} - \mathbf{x}^{\intercal}\mathbf{A}_{j}\mathbf{x},
```

where the equality case occurs frequently.
With one multiplier per constraint the Lagrangian is the quadratic $q_{\boldsymbol{\lambda}} = q_{0} + \sum_{j}\lambda_{j}q_{j}$, with parts $c_{\boldsymbol{\lambda}}$, $\mathbf{b}_{\boldsymbol{\lambda}}$ and $\mathbf{A}_{\boldsymbol{\lambda}}$ the same weighted sums of the parts.
For $\mathbf{A}_{\boldsymbol{\lambda}}\succ 0$ (and $\lambda_{j}\geq 0$ for the inequalities), noting the negative quadratic convention, the dual function is

```math
  \mathtt{D}\left(\boldsymbol{\lambda}\right) = \max_{\mathbf{x}} q_{\boldsymbol{\lambda}}\left(\mathbf{x}\right) = c_{\boldsymbol{\lambda}} + \mathbf{b}_{\boldsymbol{\lambda}}^{\intercal}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{b}_{\boldsymbol{\lambda}},
```

attained at the stationary point $\mathbf{x}_{\circledast} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{b}_{\boldsymbol{\lambda}}$; it bounds the primal from above and is minimized over $\boldsymbol{\lambda}$, and $\partial\mathtt{D}/\partial\lambda_{j} = q_{j}\left(\mathbf{x}_{\circledast}\right)$.
Everything in Quadratics serves this function and its certificates: forming $\mathbf{A}_{\boldsymbol{\lambda}}$ from structured parts (§2 to §5), solving with it and deciding whether $\mathbf{A}_{\boldsymbol{\lambda}}\succ 0$ (§6 and §7), and the Lagrangian type that holds them together (§10).

### Wall sources: the identity that separates their two roles

Take wall sources $\mathbf{w}_{1},\dots,\mathbf{w}_{K}$, their fields $\mathbf{y}_{k} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{k}$, and the penalized dual

```math
  \breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right) = \mathtt{D}\left(\boldsymbol{\lambda}\right) + \sum_{k} \mathbf{w}_{k}^{\intercal}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{k}.
```

Then, with $\mathbf{X} = \mathbf{x}\mathbf{x}^{\intercal} + \sum_{k}\mathbf{y}_{k}\mathbf{y}_{k}^{\intercal}$ and $\breve{\mathtt{P}}$ the Shor primal objective $c_{0} + 2\mathbf{b}_{0}^{\intercal}\mathbf{x} - \mathrm{Tr}\left(\mathbf{A}_{0}\mathbf{X}\right)$:

```math
  \frac{\partial\breve{\mathtt{D}}}{\partial\lambda_j} = e_{j}\left(\mathbf{X}\right) := c_{j} + 2\,\mathbf{b}_{j}^{\intercal}\mathbf{x}_{\circledast} - \mathrm{Tr}\left(\mathbf{A}_{j}\mathbf{X}\right),
```

```math
  \breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right) - \breve{\mathtt{P}}\left(\mathbf{X}\right) = \boldsymbol{\lambda}^{\intercal}\mathbf{e}\left(\mathbf{X}\right) + 2\,\mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right), \qquad \mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right) := \sum_{k} \mathbf{w}^{\intercal}_{k}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{k} = \mathrm{Tr}\!\left[\mathbf{A}_{\boldsymbol{\lambda}}\left(\mathbf{X} -\mathbf{x}_{\circledast}\mathbf{x}_{\circledast}^{\intercal}\right)\right].
```

Consequences:

- The gradient of the penalized dual is exactly the vector of Shor point errors of a rank-$(1+K)$ primal matrix.
  A solve that ends with large errors has simply stopped before $\nabla\breve{\mathtt{D}} = 0$.
  For the binary constraints $x_{i}(1 - x_{i}) = 0$, $e_{i} = x_{i} - x_{i}^{2} - \sum_{k} y_{k,i}^{2}$.
- When $\mathbf{e}\left(\mathbf{X}\right) = \mathbf{0}$, the Shor optimum is bracketed: $\breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right) - 2\thinspace \mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right)\le p^{\circledast}_{\text{Shor}} \le \breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right)$.
- $\mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right)$ is the SDP's complementary-slackness residual: the wall-source energy plays the role of an interior-point barrier parameter.
- **The division of roles.** The source magnitude $\lVert\mathbf{w}_{k}\rVert$ is the barrier (the wall) and should go to zero.
  The field $\mathbf{y}_{k}$ is the rank and should persist: since $\mathbf{A}_{\boldsymbol{\lambda}}\succeq 0$, $\mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right)\to 0$ with $\mathbf{y}_{k}$ bounded forces $\mathbf{A}_{\boldsymbol{\lambda}}\mathbf{y}_k \to \mathbf{0}$, so the fields settle into the null space of $\mathbf{A}_{\boldsymbol{\lambda}_{\circledast}}$.
- $K$ copies amount to a Burer–Monteiro factorization $\mathbf{X} - \mathbf{x}_{\circledast}\mathbf{x}_{\circledast}^{\intercal} = \mathbf{Y}\mathbf{Y}^{\intercal}$.
  By Barvinok–Pataki, some optimal Shor solution has moment-matrix rank $r$ with $r(r+1)/2 \le m + 1$ for $m$ constraints (real case), so $K = r - 1 \lesssim \sqrt{2m}$ wall sources always suffice ($\sqrt{m}$ in the complex case).

**In the code.**
The division of roles is the storage: a `Lagrangian` keeps its wall sources as unit directions $\hat{\mathbf{W}}$ with magnitudes $\boldsymbol{\mu}$ ($\mathbf{w}_{k} = \mu_{k}\hat{\mathbf{w}}_{k}$), an evaluation slot holds the fields of the unit sources, $\hat{\mathbf{Y}} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\hat{\mathbf{W}}$, and every pairing uses $\mathbf{Y} = \hat{\mathbf{Y}}\mathrm{diag}(\boldsymbol{\mu})$, so shrinking the barrier (`setWallMagnitudes!`) solves nothing again (§10).
`pair(q, x, Y)` is $c + 2\mathbf{b}^{\intercal}\mathbf{x} - \mathrm{Tr}(\mathbf{A}\mathbf{X})$ with $\mathbf{X} = \mathbf{x}\mathbf{x}^{\intercal} + \mathbf{Y}\mathbf{Y}^{\intercal}$: for a constraint the point error $e_{j}(\mathbf{X})$, for the objective the Shor value $\breve{\mathtt{P}}(\mathbf{X})$ (§2).
`certificates` reports $\mathtt{D}$ (the certified upper end of a bracket whose lower end is the raw dual, "Rounding and residuals" below), $\mathbf{R} = \sum_{k}\mu_{k}^{2}\hat{\mathbf{w}}_{k}^{\intercal}\hat{\mathbf{y}}_{k}$, $\breve{\mathtt{D}}$, $\breve{\mathtt{P}}$, $\boldsymbol{\lambda}^{\intercal}\mathbf{e}$, $\lVert\mathbf{e}\rVert_{\infty}$ and the defect $\lvert\breve{\mathtt{D}} - \breve{\mathtt{P}} - \boldsymbol{\lambda}^{\intercal}\mathbf{e} - 2\mathbf{R}\rvert$ of the identity above, zero in exact arithmetic: one number that checks the rounding of the whole evaluation.

### The linear form, and the verlan question (open)

Adding the wall source to the objective's own linear term ($\mathbf{b}_{0}\to\mathbf{b}_{0} + \mathbf{w}$) cannot build rank.
Stationarity of the modified dual means $\mathbf{z} = \mathbf{A}^{-1}_{\boldsymbol{\lambda}}\left(\mathbf{b}_{\boldsymbol{\lambda}} + \mathbf{w}\right)$ satisfies every original constraint, so $\mathbf{z}$ is a feasible rank-one point, and

```math
  \mathtt{D}\left(\boldsymbol{\lambda}\right) - q_{0}\left(\mathbf{z}\right) = \mathbf{w}^{\intercal}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}.
```

So the objective-modification budget is exactly the duality gap between a realizable rank-one point and the bound, while the copy form spends the same budget on rank.
The verlan question becomes: what is the smallest $\mathbf{R}$ for which a rank-one stationary point still exists, and past which one must rank up?
This is the open question of the repository: how far a linear wall-source budget goes before rank is needed.

### Tolerances of a dual solver (proposed)

The dual programs that will drive a `Lagrangian` (§10 keeps their policy out of the type) are expected to stop on these, each an explicit parameter:

- **μ, the wall-source magnitude.** Shrink on a schedule, rescaling rather than resetting.
  Stop the outer loop when $\mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right)\le \varepsilon_{\text{gap}} \lvert\mathtt{D}\rvert$.
- **ε_feas.** The inner solve stops on $\lVert\mathbf{e}\rVert_\infty \le \varepsilon_{\text{feas}}$, unweighted, and also requires $\lvert\boldsymbol{\lambda}^{\intercal}\mathbf{e}\rvert \le \varepsilon_{\text{gap}} \lvert \mathtt{D}\rvert$ so that errors cannot contaminate the gap.
- **The rank subspace** $\mathop{\mathrm{span}}\lbrace \mathbf{w}_{k}\rbrace$.
  Kept across iterations, grown from new minimum eigenvectors at the PSD wall, capped at the Barvinok–Pataki bound (in practice, hopefully, much smaller).
- **Lock-in.** With the directions fixed, solve the small problem in $\mathop{\mathrm{span}}\lbrace \mathbf{x}_{\circledast}, \mathbf{y}_{1}, \dots, \mathbf{y}_{K}\rbrace$ that zeroes $\mathbf{e}$ exactly, then report the certified bracket $[\thinspace \breve{\mathtt{P}}\left(\mathbf{X}\right), \breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right)\thinspace ]$.

### Rounding and residuals: how accurately a dual is evaluated (2026-11-29)

Every number above comes from a solve that is not exact and from arithmetic that rounds.
This section works out what each does to the certificates; `certificates` reports the bounds that follow, and `experiments/dualAccuracy.jl` in subSetSum-playground measures them against BigFloat (`results/dualAccuracy-3be4ce8.txt`, with Quadratics at 6192bd5; the first measurement, at $n = 60$, is the one that found the problem).

**The identity.**
For any point $\tilde{\mathbf{x}}$, with its residual $\mathbf{r} = \mathbf{b}_{\boldsymbol{\lambda}} - \mathbf{A}_{\boldsymbol{\lambda}}\tilde{\mathbf{x}}$, since $q_{\boldsymbol{\lambda}}(\mathbf{x}) = \mathtt{D}(\boldsymbol{\lambda}) - (\mathbf{x} - \mathbf{x}_{\circledast})^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}(\mathbf{x} - \mathbf{x}_{\circledast})$ and $\mathbf{x}_{\circledast} - \tilde{\mathbf{x}} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{r}$,

```math
  \mathtt{D}\left(\boldsymbol{\lambda}\right) = q_{\boldsymbol{\lambda}}\left(\tilde{\mathbf{x}}\right) + \mathbf{r}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{r}, \qquad q_{\boldsymbol{\lambda}}\left(\tilde{\mathbf{x}}\right) \leq \mathtt{D}\left(\boldsymbol{\lambda}\right) \leq q_{\boldsymbol{\lambda}}\left(\tilde{\mathbf{x}}\right) + \frac{\lVert\mathbf{r}\rVert^{2}}{\lambda_{\text{lower}}}
```

for any $\lambda_{\text{lower}}\leq\lambda_{\min}(\mathbf{A}_{\boldsymbol{\lambda}})$.

- **The raw dual is a lower bound on the dual function, not an upper bound.** A dual evaluated at the point of an inexact solve is optimistic: as a bound on the primal it may be invalid, and it errs toward invalid.
  The error is second order in the residual (the dual is stationary in $\mathbf{x}$), but weighted by $\mathbf{A}_{\boldsymbol{\lambda}}^{-1}$.
- **How tight the correction is** depends on where the residual lies: $\mathbf{r}^{\dagger}\mathbf{A}^{-1}\mathbf{r}$ and $\lVert\mathbf{r}\rVert^{2}/\lambda_{\min}$ agree for a residual along the bottom eigenvector, and differ by up to $\kappa(\mathbf{A})$ for one spread over the spectrum.
  Conjugate gradients leave much of theirs at the bottom: the correction overstated the raw dual's error by 1.4 times on the first instance (level zero, $n = 60$, multipliers $10^{-4}$), 2 times with 40-bit weights and with level one's folds, and 160 to 210 times on the negative branch at $n = 200$ ($3.5\times 10^{5}$ at $\delta = -10^{-9}$, where $\lambda_{\text{lower}}$ is far below the eigenvalues that carry the residual).
  A residual of rounding spreads over the spectrum, where the bound is loose (below).
- **The normwise residual does not control it.** `SolveResult.residual` is $\rho = \lVert\mathbf{r}\rVert/(\lVert\mathbf{A}\rVert\lVert\tilde{\mathbf{x}}\rVert + \lVert\mathbf{b}\rVert)$, so the dual's error can reach $\rho^{2}(\lVert\mathbf{A}\rVert\lVert\tilde{\mathbf{x}}\rVert + \lVert\mathbf{b}\rVert)^{2}/\lambda_{\min}$, $\kappa(\mathbf{A})$ times larger than $\rho^{2}$ times the scale.
  In relative terms, $(\mathtt{D} - q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}}))/\lvert\mathtt{D}\rvert = \eta^{2}(\mathtt{D} - c_{\boldsymbol{\lambda}})/\lvert\mathtt{D}\rvert$, with $\eta = \lVert\mathbf{r}\rVert_{\mathbf{A}^{-1}}/\lVert\mathbf{b}\rVert_{\mathbf{A}^{-1}}$ the relative residual in the energy norm (the error conjugate gradients minimize) and $(\mathtt{D} - c_{\boldsymbol{\lambda}})/\lvert\mathtt{D}\rvert = \mathbf{b}^{\dagger}\mathbf{A}^{-1}\mathbf{b}/\lvert\mathtt{D}\rvert$ the cancellation between the constant and the quadratic's maximum.
  For subset sum $c_{\boldsymbol{\lambda}} = -v^{2}$ against a small $\mathtt{D}$, so $\eta$ must be far smaller than the dual's tolerance.
- **The formula matters.** The textbook evaluation $\mathtt{D} = c + \mathbf{b}^{\dagger}\tilde{\mathbf{x}}$ (from $c + \mathbf{b}^{\dagger}\mathbf{A}^{-1}\mathbf{b}$) is first order, $c + \mathbf{b}^{\dagger}\tilde{\mathbf{x}} = \mathtt{D} - \mathbf{x}_{\circledast}^{\dagger}\mathbf{r}$, of either sign, and it rounds at $\varepsilon(\lvert c\rvert + \lvert\mathbf{b}\rvert^{\intercal}\lvert\tilde{\mathbf{x}}\rvert)$, which for subset sum is $\varepsilon v^{2}$.
  The package evaluates $q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}})$ in the factored form, second order and free of that cancellation.

**Derivatives are first order.**
With $\boldsymbol{\delta} = \mathbf{x}_{\circledast} - \tilde{\mathbf{x}} = \mathbf{A}^{-1}\mathbf{r}$, $\lVert\boldsymbol{\delta}\rVert\leq\lVert\mathbf{r}\rVert/\lambda_{\text{lower}}$, and for any constraint $q_{j}$ with parts $(c_{j}, \mathbf{b}_{j}, \mathbf{A}_{j})$,

```math
  q_{j}\left(\mathbf{x}_{\circledast}\right) - q_{j}\left(\tilde{\mathbf{x}}\right) = 2\,\mathrm{Re}\left[\left(\mathbf{b}_{j} - \mathbf{A}_{j}\tilde{\mathbf{x}}\right)^{\dagger}\boldsymbol{\delta}\right] - \boldsymbol{\delta}^{\dagger}\mathbf{A}_{j}\boldsymbol{\delta}, \qquad \left\lvert q_{j}\left(\mathbf{x}_{\circledast}\right) - q_{j}\left(\tilde{\mathbf{x}}\right)\right\rvert \leq 2\lVert\mathbf{b}_{j} - \mathbf{A}_{j}\tilde{\mathbf{x}}\rVert\lVert\boldsymbol{\delta}\rVert + \lVert\mathbf{A}_{j}\rVert\lVert\boldsymbol{\delta}\rVert^{2}.
```

The fields' displacements are $\mathbf{y}_{k} - \tilde{\mathbf{y}}_{k} = \mu_{k}\mathbf{A}^{-1}\mathbf{r}_{k}$ with $\mathbf{r}_{k} = \hat{\mathbf{w}}_{k} - \mathbf{A}\tilde{\hat{\mathbf{y}}}_{k}$, and each pairing term $\mathbf{y}_{k}^{\dagger}\mathbf{A}_{j}\mathbf{y}_{k}$ errs as above; the energy computed as $\mathrm{Re}(\hat{\mathbf{w}}_{k}^{\dagger}\tilde{\hat{\mathbf{y}}}_{k})$ errs by $\hat{\mathbf{w}}_{k}^{\dagger}\mathbf{A}^{-1}\mathbf{r}_{k}$, at most $\lVert\mathbf{r}_{k}\rVert/\lambda_{\text{lower}}$.
So the gradient, the point errors, the gap term and $\mathbf{R}$ all carry first-order errors, $\lVert\mathbf{r}\rVert/\lambda_{\min}$ against the dual's $\lVert\mathbf{r}\rVert^{2}/\lambda_{\min}$.
Near the wall the dual stays accurate long after its derivatives have not: on the negative branch at $n = 200$ and $\delta = -10^{-5}$ conjugate gradients left $\tilde{\mathbf{x}}$ off by 76 in norm and the raw dual off by $1.7\times 10^{-6}$ of itself, while with two wall sources their fields were off by $4.3\times 10^{5}$ and the gradient by $3.7\times 10^{3}$.
The direct solve there kept $\tilde{\mathbf{x}}$ to $2.5\times 10^{-16}$, but its fields only to $1.4\times 10^{-5}$ and its gradient to $1.1\times 10^{-7}$, the fields' error growing like $1/\lambda_{\min}$ toward the wall ($8\times 10^{2}$ at $\delta = -10^{-9}$, fields of norm about $\mu/\lambda_{\min}$).
The energy in the form $2\mathrm{Re}(\hat{\mathbf{w}}^{\dagger}\tilde{\hat{\mathbf{y}}}) - \tilde{\hat{\mathbf{y}}}^{\dagger}\mathbf{A}\tilde{\hat{\mathbf{y}}}$ would be second order, as the dual is (it is the maximum of a concave quadratic too): one product per source more, not adopted yet.

**Rounding.**
Evaluating $q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}})$, and assembling $c_{\boldsymbol{\lambda}}$, $\mathbf{b}_{\boldsymbol{\lambda}}$ and $\mathbf{A}_{\boldsymbol{\lambda}}$ from the parts, perturb the dual to first order with no $1/\lambda_{\min}$, again because it is stationary: $\delta\mathtt{D}\approx\delta c + 2\mathrm{Re}(\delta\mathbf{b}^{\dagger}\mathbf{x}_{\circledast}) - \mathbf{x}_{\circledast}^{\dagger}\delta\mathbf{A}\mathbf{x}_{\circledast}$.
Each perturbation is at most a small multiple of $\varepsilon$ times its terms, so the dual's rounding is a small multiple of $\varepsilon$ times `dualScale`, the sum of the magnitudes of the terms of $q_{0}(\tilde{\mathbf{x}})$ and of each $\lvert\lambda_{f}\rvert R_{f}(\tilde{\mathbf{x}})$ and $\lvert\nu_{f}\rvert Q_{f}(\tilde{\mathbf{x}})$ (`_evaluationScale`, part by part, with a factor group's $2\mathbf{z}^{\intercal}\lvert\mathbf{C}\boldsymbol{\zeta}\rvert + \lvert\boldsymbol{\zeta}\rvert^{\intercal}\lvert\mathbf{C}\rvert\lvert\boldsymbol{\zeta}\rvert$ for $\boldsymbol{\zeta} = \mathbf{U}^{\dagger}\tilde{\mathbf{x}} + \boldsymbol{\beta}$ and $\mathbf{z} = \lvert\mathbf{U}\rvert^{\dagger}\lvert\tilde{\mathbf{x}}\rvert + \lvert\boldsymbol{\beta}\rvert$, the scale of $\boldsymbol{\zeta}$'s rounding).
The factored form is what keeps it small: $-\lvert\mathbf{s}^{\intercal}\mathbf{x} - v\rvert^{2}$ near the optimum has terms of size $4v\lvert\mathbf{s}^{\intercal}\mathbf{x} - v\rvert$ where the expanded form's are $v^{2}$, and `dualScale`/$\lvert\mathtt{D}\rvert$ was 2 to 4 on the subset-sum instances at an accurate $\tilde{\mathbf{x}}$, 40-bit weights included.
An inaccurate $\tilde{\mathbf{x}}$ brings the cancellation back ($10^{10}$ at the conjugate gradients' points with 40-bit weights), and so does a formulation whose dual is a small difference of large parts: level one's coupled pairs, $1.9\times 10^{10}$, where the raw dual of the direct solve was good to $8.7\times 10^{-7}$ of itself and no better; and level zero with 40-bit weights at multipliers of $10^{-8}$, where the dual nearly vanishes against its terms ($3.5\times 10^{18}$) and no solve in double precision gets a digit of it (the direct solve's raw dual was off by 120 times itself), which the rounding allowance, $2.5\times 10^{4}$ times the dual, says.
`dual` includes an allowance of `roundingUnits`·ε·`dualScale` (32 units by default, eight times the rms rounding of the pairwise sums at their worst measured length, §9).

**The rounding of the residual: the floor of the certificate.**
The correction is computed from $\hat{\mathbf{r}}$, the residual in working precision, and its rounding sets the floor of every bound that divides by $\lambda_{\text{lower}}$.
After a direct solve $\hat{\mathbf{r}}$ is mostly that rounding (4 to 59 times the true residual, in the BigFloat comparisons), spread over the spectrum, so $\lVert\hat{\mathbf{r}}\rVert^{2}/\lambda_{\text{lower}}$ overstates $\mathbf{r}^{\dagger}\mathbf{A}^{-1}\mathbf{r}$ by up to $\kappa(\mathbf{A})$.
Where the factored form computes the residual from small parts (level zero) the floor stayed below $10^{-27}$ of the dual even at $\kappa(\mathbf{A})\approx 2\times 10^{26}$; with level one's folded product families it was $5.6\times 10^{-3}$, and with coupled pairs $6\times 10^{20}$, at raw duals good to $1.2\times 10^{-16}$ and $8.7\times 10^{-7}$.
The way down, measured as a prototype in `dualAccuracy.jl` (`refinedCorrection`): the residual in Double64, one more solve $\tilde{\mathbf{z}}\approx\mathbf{A}^{-1}\mathbf{r}$, and its residual $\mathbf{r}_{2} = \mathbf{r} - \mathbf{A}\tilde{\mathbf{z}}$ in Double64; then $a = \lVert\mathbf{r}\rVert_{\mathbf{A}^{-1}}$ satisfies $a^{2}\leq\mathrm{Re}(\mathbf{r}^{\dagger}\tilde{\mathbf{z}}) + a\beta$ with $\beta = \lVert\mathbf{r}_{2}\rVert/\sqrt{\lambda_{\text{lower}}}$, and $\lVert\boldsymbol{\delta}\rVert\leq\lVert\tilde{\mathbf{z}}\rVert + \lVert\mathbf{r}_{2}\rVert/\lambda_{\text{lower}}$.
It certifies to about $\varepsilon\sqrt{\kappa}$ of the correction where $\varepsilon\kappa(\mathbf{A}) < 1$ and the second solve is accurate: on the negative branch the direct solve's displacement bound fell from $2.1\times 10^{-8}$ to $2.8\times 10^{-16}$ (the actual displacement, $2.5\times 10^{-16}$), and a conjugate-gradient correction from $4.9\times 10^{-7}$ to $1.3\times 10^{-16}$ of the dual; with conjugate gradients nearer the wall, whose second solve is as inaccurate as the first, it was worse than the plain bound.
Where $\varepsilon\kappa(\mathbf{A})\gtrsim 1$ (40-bit weights) the second solve's own backward error $\varepsilon\lVert\mathbf{A}\rVert\lVert\tilde{\mathbf{z}}\rVert$ swamps it and it is worse than the plain bound; there the second solve must itself be in Double64 (the pure-Julia pipeline, §8), or the formulation must have a smaller $\kappa(\mathbf{A})$.
Both bounds are valid, so a built version would report the smaller.

**The photonic toy** (part C of the experiment: the rule parts with a linear term, against the dense operator): the solve by MINRES in the rule's place, with products only, and the factored one both gave the dual to $5\times 10^{-16}$ at $\lambda_{\min}/\lVert\mathbf{A}\rVert = 10^{-1}$, $10^{-13}$ at $10^{-3}$ and $7\times 10^{-12}$ at $10^{-5}$ (sides 8 and 12), the loss following the cancellation (`dualScale`/$\lvert\mathtt{D}\rvert$ from 7 to $3\times 10^{5}$), not the solve: there the residual correction was $4\times 10^{-21}$ of the dual or less.
With products only, though, nothing bounds $\lambda_{\min}$ below (the two-path method bounds it above, §11), so none of this is certified: `dual` is `Inf`.

**What `certificates` reports** (`DualCertificates`): `dual` $= q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}})$ + `dualCorrection` + `dualRounding`, the certified upper end, with $\lambda_{\text{lower}}$ the lower end of the slot's last definite check's bracket and `Inf` without a positive one; `rawDual` $= q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}})$, the value a program minimizes (smooth, second-order accurate); `dualCorrection` $= \lVert\hat{\mathbf{r}}\rVert^{2}/\lambda_{\text{lower}}$; `dualRounding` and `dualScale`; `displacement` and `fieldDisplacement`, the bounds on $\lVert\boldsymbol{\delta}\rVert$ and $\max_{k}\lVert\mathbf{y}_{k} - \tilde{\mathbf{y}}_{k}\rVert$; `gradientError`, the largest bound over the gradient's entries with $\lVert\mathbf{b}_{j} - \mathbf{A}_{j}\tilde{\mathbf{x}}\rVert\leq\lVert\mathbf{b}_{j}\rVert + \lVert\mathbf{A}_{j}\rVert\lVert\tilde{\mathbf{x}}\rVert$ (norms only, no product); and `energyError`.
`penalizedDual` stays $q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}}) + \mathbf{R}$, so the identity's defect is unchanged.
In every row of the experiment the raw and certified duals bracketed $\mathtt{D}(\boldsymbol{\lambda})$ and every actual error lay below its bound (144 bounds).

**For dual programs, and for dolphindes.**

1. Report $q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}}) + \lVert\mathbf{r}\rVert^{2}/\lambda_{\text{lower}}$ as the bound, with $\lambda_{\text{lower}}$ certified; the raw dual of an inexact solve can be below the dual function, and with conjugate gradients near the wall it was, by 23% to 29% at normwise residuals of $10^{-12}$ to $10^{-17}$.
2. Evaluate the dual as $q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}})$ in a factored form, never as $c + \mathbf{b}^{\dagger}\tilde{\mathbf{x}}$, which is first order in the residual and cancels at $\varepsilon v^{2}$.
3. Stop a solve on what the dual program needs, not on a relative residual: $\lVert\mathbf{r}\rVert^{2}\leq\tau_{\mathtt{D}}\lambda_{\text{lower}}\lvert\mathtt{D}\rvert$ for the dual, and $\lVert\mathbf{r}\rVert\leq\tau_{g}\lambda_{\text{lower}}/(2\lVert\mathbf{b}_{j} - \mathbf{A}_{j}\tilde{\mathbf{x}}\rVert)$ for the gradient that drives the next step, which is the stricter near the wall.
   Tightening conjugate gradients from their default tolerance to $10^{-10}$ changed nothing on the negative branch: they stagnate at their attainable accuracy, and only a structured (direct) solve or extended precision goes further.
4. A line search or a Newton step near the wall works with a gradient whose error is $\lVert\mathbf{r}\rVert/\lambda_{\min}$: `gradientError` says when the step's direction is noise.
5. Where $\varepsilon\kappa(\mathbf{A}_{\boldsymbol{\lambda}})\gtrsim 1$, double precision cannot certify the correction, the displacements or the derivatives beyond what the structure happens to give; a formulation whose multipliers are scale free should lower $\kappa$ and with it every bound here, and the experiment's columns `scale/|D|` and `λlow/‖A‖` compare formulations directly.

Open: the refinement above in the package (Double64 residuals, the second solve, the smaller of the two bounds); the energy in its second-order form; per-constraint bounds on the point errors (`displacement` bounds each through its constraint's gradient); a tighter correction for conjugate gradients from their own Gauss–Radau bound on the energy-norm error, given $\lambda_{\text{lower}}$ (§10's quadrature machinery); and carrying a certified $\lambda_{\text{lower}}$ from one multiplier point to the next by Weyl's inequality, so that a check need not run at every point.

### Wall sources in dolphindes (commit `74b744f`)

The ideas here are ported to dolphindes, whose dual solver motivated them:

- Wall sources are its "penalty vectors" (`cvxopt/optimization.py`, `_add_penalty`; `cvxopt/_base_qcqp.py`, `get_dual`).
  One is added when a line search is stopped entirely by the PSD wall.
  It is the minimum eigenvector of $\mathbf{A}_{\boldsymbol{\lambda}}$ at the wall (`_get_PSD_penalty`) and enters as $\sum \mathbf{w}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}$, the copy form above.
- The same eigenvector seeds new constraints in `cvxopt/gcd.py` (near line 717), so one vector serves as barrier, rank direction and hierarchy step at once.
- Penalty vectors are cleared at every outer iteration, so rank built up is discarded and rebuilt.
- Default stopping is relative with `opttol = 1e-2`.
  The inner test bounds $\sum_j \lvert \lambda_j \rvert \lvert \partial_j \breve{\mathtt{D}}\rvert$ (the λ-weighted error, the $\boldsymbol{\lambda}^{\intercal}\mathbf{e}$ term of the identity); the outer test checks only the change in objective.
  With `gradConverge` off (the default), neither unweighted errors nor $\mathbf{R}$ are tested.
- Each wall source's scale is set from `optfunc(...)[0]`, the dual plus the penalty, rather than the penalty term alone, so the inserted energy is `penalty_ratio·|q|·R_v/(D + R_v)` rather than `penalty_ratio·|q|`.
  This may be intentional; worth checking.
- The reported bound is the raw dual (penalties excluded) at a PSD-feasible $\boldsymbol{\lambda}$.
  That keeps the bound valid only for an exact solve: the raw dual of an inexact one lies *below* the dual function, by $\mathbf{r}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{r}$, which near the wall can be a large share of it ("Rounding and residuals", above).
  Worth checking in dolphindes: which formula `get_dual` evaluates ($c + \mathbf{b}^{\dagger}\mathbf{x}$ is first order in the residual), the solver's stopping rule against the bounds above, and whether its precision problems are of this kind.

## 2. The quadratic type

Decisions of the second and third design discussions (2026-11-16 and 2026-11-17), with later additions dated.
The code is `src/quadratic.jl`; every struct is in `src/types.jl`.

Every quadratic stores its parts separately,

```math
  q\left(\mathbf{x}\right) = c + 2\,\mathrm{Re}\left(\mathbf{b}^{\dagger}\mathbf{x}\right) - \sum_{t}\left(\mathbf{x} - \mathbf{o}_{t}\right)^{\dagger}\mathbf{D}_{t}\left(\mathbf{x} - \mathbf{o}_{t}\right) - \sum_{g}\boldsymbol{\zeta}_{g}^{\dagger}\mathbf{C}_{g}\boldsymbol{\zeta}_{g} - \mathbf{x}^{\dagger}\boldsymbol{\Xi}\mathbf{x}, \qquad \boldsymbol{\zeta}_{g} = \mathbf{U}_{g}^{\dagger}\mathbf{x} + \boldsymbol{\beta}_{g},
```

so that the quadratic part is $-\mathbf{x}^{\dagger}\mathbf{A}\mathbf{x}$ with $\mathbf{A} = \mathbf{D} + \boldsymbol{\Xi} + \sum_{g}\mathbf{U}_{g}\mathbf{C}_{g}\mathbf{U}_{g}^{\dagger}$ and $\mathbf{D} = \sum_{t}\mathbf{D}_{t}$, as in §1 and in dolphindes.
$\mathbf{D}$ is real diagonal, with offsets $\mathbf{o}_{t}$ by part (below); each factor group $g$ has an $n\times r_{g}$ matrix of directions $\mathbf{U}_{g}$ (on the rows of its support, §3), one offset per direction in $\boldsymbol{\beta}_{g}$ and a Hermitian $r_{g}\times r_{g}$ core $\mathbf{C}_{g}$, and $\boldsymbol{\zeta}_{g}$ are its measurements; $\boldsymbol{\Xi}$ holds the pointwise couplings between blocks (§3, §5).
With one block, one group and no offsets or couplings this is the original form $c$, $\mathbf{b}$, $\mathbf{D}$, $(\mathbf{U}, \boldsymbol{\beta}, \mathbf{C})$.
Any part may be absent.
The variable may be real or complex (`ComplexQuadratic`): for complex $\mathbf{x}$ the form is Hermitian and $q$ is real-valued, which is what the real and imaginary parts of the complex constraints of photonic design reduce to.
Rule parts (§11) are a further part, $-\mathbf{x}_{b}^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})\mathbf{x}_{b}$ on one block, known only through the rule's own code; a block with one is labelled `:rule`, and a `:rule` label without one is refused by every operation.

- **The offset $\boldsymbol{\beta}$ is a centre, stored along its own directions.**
  The subset-sum objective $-\left|\mathbf{s}^{\intercal}\mathbf{x} - v\right|^{2}$ is $\mathbf{U} = \mathbf{s}$, $\boldsymbol{\beta} = -v$, $\mathbf{C} = 1$.
  Expanding it instead puts $-v^{2}$ into $c$ and $v\thinspace \mathbf{s}$ into $\mathbf{b}$.
  For $n = 40$ and weights up to $2^{40}$, $v\approx 2^{43}$, so Float64 rounds $v^{2}$ by up to $2^{33}$ when it is stored, before any arithmetic.
  At a random $\boldsymbol{\lambda} > 0$ the dual value computed from expanded storage has relative error above 1 for weights above $2^{30}$, even with exact arithmetic on the stored numbers at $2^{40}$; the factored computation stays at machine precision.
- **Completed squares at construction** (since the second review of the Lagrangian, 2026-11-23).
  A user who expands a square by hand gets the expanded storage above, so the keyword constructor completes squares itself: a constant and linear part that complete a factor group's square move into its offsets.
  For each group in turn, with $\mathbf{t}$ the shift for which $\mathbf{U}\mathbf{C}\mathbf{t}$ is the least-squares projection of $\mathbf{b}$ onto the group's columns, $c + 2\mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \boldsymbol{\zeta}^{\dagger}\mathbf{C}\boldsymbol{\zeta} = c' + 2\mathrm{Re}(\mathbf{b}'^{\dagger}\mathbf{x}) - \boldsymbol{\zeta}'^{\dagger}\mathbf{C}\boldsymbol{\zeta}'$ with $\boldsymbol{\zeta}' = \mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta} - \mathbf{t}$, $\mathbf{b}' = \mathbf{b} - \mathbf{U}\mathbf{C}\mathbf{t}$ and $c' = c + \mathbf{t}^{\dagger}\mathbf{C}\mathbf{t} - 2\mathrm{Re}(\mathbf{t}^{\dagger}\mathbf{C}\boldsymbol{\beta})$, the same quadratic for any $\mathbf{t}$.
  The shift is taken when $|c'|\leq|c|$, which needs no tolerance: the constant and linear part were then completing the square.
  Always taking it would be wrong for a weak core: $\mathbf{C} = \delta$ small puts the centre at $\mathbf{t}\sim 1/\delta$, and the offsets would then cancel against a constant of size $1/\delta$.
  What cancels is formed so that each result is rounded once, at its own size: $c'$, $\mathbf{C}\mathbf{t}$ and $\boldsymbol{\beta} - \mathbf{t}$ in BigFloat, $\mathbf{b} - \mathbf{U}\mathbf{C}\mathbf{t}$ with fused multiply-adds, so $\mathbf{b}'$ keeps what the input $\mathbf{b}$ holds beyond $\mathbf{U}\mathbf{C}\mathbf{t}$, its rounding included.
  With exact expanded data the factored form comes back exactly (a review's $n = 32$ instance in Float32: $c = 0$, $\mathbf{b} = 0$, $\beta = -v$).
  With rounded data, as $-v^{2}$ for $v\approx 5\times 10^{4}$ in Float32, the rewritten form evaluates the rounded input to the accuracy of its small terms (159.0 for 159.0 where the true value is $-1$; the expanded storage gives $\pm 256$): what the input lost before the constructor saw it is lost, and only the factored input avoids that.
  Lifting does not help either, since the lifted matrix $\hat{\mathbf{Q}}$ holds the same expanded coefficients (its dense evaluation from a correctly factored $q$ misses $-1$ by up to 300 in Float32).
  So `q.c` and `q.b` are the stored parts, and `constantTerm(q)` and `linearTerm(q)` report the quadratic's own, $c - \sum_{g}\boldsymbol{\beta}_{g}^{\dagger}\mathbf{C}_{g}\boldsymbol{\beta}_{g}$ and $\mathbf{b} - \sum_{g}\mathbf{U}_{g}\mathbf{C}_{g}\boldsymbol{\beta}_{g}$ (with the diagonal's offsets expanded too).
  The operations that build quadratics from others (`weightedSum`, `adapt`, `copy`, the Lagrangian's conversions) never rewrite, so their numbers stay bit for bit; `completeSquares = false` keeps a user's parts as given.
  The couplings have no offsets, and the constructor does not complete squares of the diagonal, which takes offsets as given (next item); the docstring warns.
  The bit-identity harness (§9) moved 274 of its 3519 results when this was introduced, all from instances built with a linear part and a factored part, now stored in offset form; with the rewrite off, all 3519 were the previous version's.
  Of the 274, 142 are stored quadratics (the stored form, by design); the solves' x moved by at most $7.6\times 10^{-7}$ relative (Float32, conjugate gradients) and the scalar results by $2.3\times 10^{-7}$, rounding; no status, inertia count or eigenvalue moved, since the definite checks see only $\mathbf{A}$.
- **Diagonal offsets** (since the third review of the Lagrangian, 2026-11-23).
  Pointwise terms are naturally squares about a centre: the box $(x_{i} - l)(u - x_{i}) = \left(\tfrac{u - l}{2}\right)^{2} - \left(x_{i} - \tfrac{l + u}{2}\right)^{2}$, and a fit $-\sum_{i} d_{i}(x_{i} - a_{i})^{2}$.
  The diagonal therefore takes offsets: `D = OffsetDiagonal(d, o)`, or a vector of such parts, stores $-\sum_{t}(\mathbf{x} - \mathbf{o}_{t})^{\dagger}\mathbf{D}_{t}(\mathbf{x} - \mathbf{o}_{t})$.
  `q.D` stays the diagonal of $\mathbf{A}$, $\sum_{t}\mathbf{D}_{t}$, so the factorizations, `applyA`, the preconditioners and the definite checks are unchanged.
  `q.offsets` holds the parts: `nothing` when every offset is zero, so a quadratic without offsets takes exactly the old code paths.
  The constant and linear part see the offsets in two ways:
    - Centred, from $\mathbf{x} - \mathbf{o}_{t}$: `evaluate`, `hPair`, the lifted product `hMul` (whose top row gains $\mathbf{o}_{t}^{\dagger}\mathbf{D}_{t}(\mathbf{f} - \mathbf{o}_{t}\tau)$ and body $-\mathbf{D}_{t}(\mathbf{f} - \mathbf{o}_{t}\tau)$ for $\hat{\mathbf{f}} = (\tau, \mathbf{f})$), and the solve's residual $-\mathbf{D}_{t}(\mathbf{x} - \mathbf{o}_{t})$.
    - Expanded, as $c - \sum_{t}\mathbf{o}_{t}^{\dagger}\mathbf{D}_{t}\mathbf{o}_{t}$ and $\mathbf{b} + \sum_{t}\mathbf{D}_{t}\mathbf{o}_{t}$: the dense lifted matrix, `traceInner`'s border, `constantTerm`, `linearTerm`, and the solve's right-hand side, which no structure keeps apart.
  Merging mirrors a sum plan's fixed columns (§4): parts whose offsets agree entry for entry wherever their supports overlap merge, and parts on disjoint blocks always do; parts that differ stay apart, since merging them would divide by $\sum_{t}\alpha_{t}d_{t}$, which in a Lagrangian is the diagonal of $\mathbf{A}_{\boldsymbol{\lambda}}$ and can vanish near the wall.
  The constructor merges what it is given, and a sum plan merges its terms' parts once, when it is built, copying the offsets at every sum.
  Centred far from the origin, $-\sum_{i}d_{i}(x_{i} - a_{i})^{2}$ with $a_{i}\approx 2^{40}$ evaluates to $-\sum_{i}d_{i}$ exactly at $\mathbf{x} = \mathbf{a} + 1$, and the solve returns $\mathbf{a}$ to the last bit.
  Rule parts take no offsets yet (`docs/plans/rules.md`).
- **Outer products.** The constructor `LowRank(pairs; weights, blockSizes)` converts $\sum_{k}\alpha_{k}\thinspace \tfrac{1}{2}\left(\hat{\mathbf{u}}_{k}\hat{\mathbf{v}}_{k}^{\dagger} + \hat{\mathbf{v}}_{k}\hat{\mathbf{u}}_{k}^{\dagger}\right)$, given as pairs of linear or affine forms, to $\left(\mathbf{U},\boldsymbol{\beta},\mathbf{C}\right)$.
  Sides that are the same array share a column, so products with a common factor, such as $(\mathbf{r}^{\intercal}\mathbf{x})(\mathbf{1}^{\intercal}\mathbf{x} - l)$, cost one column each plus one shared.
- **The generic factored solve reproduces closed forms.**
  Maximizing $c + 2\thinspace \mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \mathbf{x}^{\dagger}\mathbf{D}\mathbf{x} - \boldsymbol{\zeta}^{\dagger}\mathbf{C}\boldsymbol{\zeta}$ gives $\left(\mathbf{I} + \mathbf{U}^{\dagger}\mathbf{D}^{-1}\mathbf{U}\mathbf{C}\right)\boldsymbol{\zeta} = \mathbf{U}^{\dagger}\mathbf{D}^{-1}\mathbf{b} + \boldsymbol{\beta}$ and $\mathbf{x} = \mathbf{D}^{-1}\left(\mathbf{b} - \mathbf{U}\mathbf{C}\boldsymbol{\zeta}\right)$.
  For subset sum ($\mathbf{D} = \mathrm{diag}(\boldsymbol{\lambda})$, $\mathbf{b} = \boldsymbol{\lambda}/2$) this is the closed form of `subsetSum.tex`, $\left(1 + v_{\boldsymbol{\lambda}}\right)\zeta = h - v$: the gap between the centre of the constraint part and the centre of the objective, with no $v^{2}$.
  Near small entries of $\mathbf{D}$ the factor $\mathbf{D}^{-1}$ needs the regular forms, which the direct solve provides (§6).
- **The homogeneous form exists only in evaluation methods.**
  $q\left(\mathbf{x}\right) = \hat{\mathbf{x}}^{\dagger}\hat{\mathbf{Q}}\hat{\mathbf{x}}$ with $\hat{\mathbf{x}} = (1, \mathbf{x})$, $\hat{\mathbf{Q}} = \left[\thinspace c,\ \mathbf{b}^{\dagger};\ \mathbf{b},\ -\mathbf{D}\thinspace \right] - \hat{\mathbf{U}}\mathbf{C}\hat{\mathbf{U}}^{\dagger}$ and $\hat{\mathbf{U}} = \left[\boldsymbol{\beta}^{\dagger};\ \mathbf{U}\right]$.
  Lifted arrays are stored as a pair (`Lifted`: the homogeneous row, the body); `homogeneousMatrix` forms $\hat{\mathbf{Q}}$ densely, for tests only.
- **Pairing with moment matrices is the primary operation.**
  `pair(q, x, Y)` is $\mathrm{Tr}(\hat{\mathbf{Q}}\hat{\mathbf{X}}) = c + 2\thinspace \mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \mathrm{Tr}(\mathbf{A}\mathbf{X})$ with $\mathbf{X} = \mathbf{x}\mathbf{x}^{\dagger} + \sum_{k}\mathbf{y}_{k}\mathbf{y}_{k}^{\dagger}$: the point error $e_{j}\left(\mathbf{X}\right)$ of §1 for a constraint, and $\breve{\mathtt{P}}\left(\mathbf{X}\right)$ for the objective.
  It is computed part by part, a factor group as $\boldsymbol{\zeta}^{\dagger}\mathbf{C}\boldsymbol{\zeta}$ from its measurements.
  `hMul!` ($\hat{\mathbf{Q}}\hat{\mathbf{f}}$) is the Lagrangian's primitive (the Hessian's columns, §10), and its body at $\hat{\mathbf{f}} = (1,\mathbf{x})$ is half the gradient; the iterative methods use `applyA!` ($\mathbf{A}\mathbf{V}$, §7).
- **The trace inner product reduces to pairings** whenever one side is factored, $\mathrm{Tr}(\hat{\mathbf{Q}}\thinspace \hat{\mathbf{U}}\mathbf{C}\hat{\mathbf{U}}^{\dagger}) = \mathrm{Tr}(\mathbf{C}\thinspace \hat{\mathbf{U}}^{\dagger}\hat{\mathbf{Q}}\hat{\mathbf{U}})$; the constant, linear and diagonal parts pair in closed form.
  Unlike the pairing it depends on coordinates: under $\hat{\mathbf{x}} = \mathbf{T}\hat{\mathbf{z}}$ it is preserved only for unitary $\mathbf{T}$, so the orthogonality of constraints differs between coordinate systems (for subset sum, between $\mathbf{x}$ and $\mathbf{z} = 2\mathbf{x} - \mathbf{1}$).
  With rule parts it throws (`RuleUnsupportedError`) rather than estimate, since a rule gives products, not entries.
- **Arithmetic.** Products and inner products go through the linear algebra pipelines of §8; elementwise work (diagonal scalings, weighted sums) stays as broadcasts.
  Every type and operation supports GPU arrays, and all arrays of a quadratic live on one device (§9).

**How the parts fit.**
The keyword constructor `Quadratic{T}(n; c, b, D, lowRank, couplings, blockSizes, labels, rules, completeSquares)` builds a quadratic in stages.
`_quadraticParts` checks the parts against each other and copies them as T (`_copyAs`, which also materializes wrappers such as `Hermitian`) onto one device, the meeting device of §9.
`_diagonalParts` places each `OffsetDiagonal` part, zero outside its support (a support beyond the blocks is refused, and an empty vector of parts is no diagonal), and merges it into an earlier part whose offsets agree (`_mergeOffsets!`); `q.D` is the sum of the parts' entries (`_sumEntries`).
`_resolveGroups` resolves the supports of the factor groups (`nothing` is every block), converts each group, drops groups without columns and merges groups on equal supports (`_concatenateGroups`: columns side by side, offsets stacked, cores joined block-diagonally, copies only).
`_resolveCouplings` places each coupling (`_placeCoupling`, §3) and merges equal patterns in order of first appearance.
`_resolveRules` checks the rule terms and converts their parameters (§11); with rule terms, `_ruleStructure` and `_packagePointwise` take the place of `_pointwiseStructure` below.
Then `_completeSquares` rewrites the constant and linear part into the groups' offsets where they complete a square (`_squareShift` for $\mathbf{t}$, `_subtractFactorProduct!` and `_fusedSubtract` for $\mathbf{b} - \mathbf{U}\mathbf{C}\mathbf{t}$), and `_pointwiseStructure` builds the structure of the pointwise part (§5).
A quadratic's arrays may be overwritten later (by `weightedSum!`, or a Lagrangian's combine rules), but its structure (layout, supports, ranks, coupling patterns, labels, rule terms) is fixed at construction, and its pointwise structure with it.

Every operation then starts with `_checkRules` (a `:rule` label without a rule term throws), brings its arguments to the quadratic's device (`_matchDevice`, §9) and works part by part.
The explicit part ($c$, $\mathbf{b}$, $\mathbf{D}$ and the offsets) is broadcasts, read centred or expanded as above (`_explicitConstant`, `_explicitLinear` form the expanded ones); the pairings sum theirs, and the couplings', without forming them (`_sumOf`, §9).
A factor group enters through its measurements, `_measure` ($\mathbf{U}_{g}^{\dagger}\mathbf{X}$ over the rows it shares with the operand, §3) and `_measurements` ($\hat{\mathbf{U}}^{\dagger}\hat{\mathbf{f}}$ for lifted arrays), and adds into outputs with `_addFactorProduct!` ($\mathbf{U}_{g}\mathbf{W}$ on the shared rows).
The couplings enter by gathers and scatters, one coupling after another (`_applyCouplings!` for $\boldsymbol{\Xi}\mathbf{V}$, `_couplingEnergy` for $\sum_{j}\mathbf{f}_{j}^{\dagger}\boldsymbol{\Xi}\mathbf{f}_{j}$).
`normBound` bounds $\lVert\mathbf{A}\rVert_{2}$ by $\lVert\mathbf{D} + \boldsymbol{\Xi}\rVert$ from row sums (`_pointwiseNorm`) plus $\max_{g}\lVert\mathbf{C}_{g}\rVert_{2}$ times $\lambda_{\max}$ of the Gram matrix of the stacked $\mathbf{U}$ (`_factorNorms`, from `_stackedGram`, which assembles the blocks $\mathbf{U}_{g}^{\dagger}\mathbf{U}_{h}$ over shared supports with `_crossGram` on the quadratic's device and brings the matrix to the host once), and with rule parts each rule's norm (§11).
`traceInner` pairs one side's factor groups through the other's lifted product restricted to a support (`_gram`, `_hMul!`), the explicit parts in closed form, and couplings on the same entries through `_matchingPairs`.

## 3. Blocks

Decisions of the eighth design discussion (2026-11-19), revised in the ninth (2026-11-20) to factor the pointwise part instead of storing its eigenbasis (§5).
The code is `src/blocks.jl` (layouts, labels, couplings and the row helpers), with every operation in `src/quadratic.jl` working by group and coupling.

The variable splits into blocks, one per optimization variable: the design variable and its auxiliaries, which is the lever for adding moment auxiliaries to a Lagrangian (§10, `embed`).

- **The layout.** $K$ blocks (default 1) with sizes $n_{k}$ and offsets $o_{k}$, $\mathbf{x}_{k} = \mathbf{x}[o_{k}+1 : o_{k}+n_{k}]$, held on the host; $\mathbf{x}$, $\mathbf{b}$ and $\mathbf{D}$ stay flat, so Lanczos, conjugate gradients and the GPU rules need no change.
  With $K = 1$, or with any layout that has no couplings and the factored part on every block, every result is bit for bit what it was before blocks: checked on 312 results (every operation, `solve`, `definiteCheck`, conjugate gradients and Lanczos, in four precisions), and kept since by the harness (§9).
- **One logical factored part, stored in factor groups with block support.** Group $g$ keeps $\mathbf{U}_{g}$ only on the rows of its support $\mathrm{supp}(g)$, a sorted list of blocks stacked in that order, with its own offsets $\boldsymbol{\beta}_{g}$ and core $\mathbf{C}_{g}$; the stacked core is $\mathrm{blockdiag}(\mathbf{C}_{g})$, and block $(k, l)$ of $\mathbf{A}$ receives $\sum_{g}\mathbf{U}_{g,k}\mathbf{C}_{g}\mathbf{U}_{g,l}^{\dagger}$ over the groups whose support holds both.
  Each group keeps the offset form, so every block is Hermitian by construction and no square is expanded.
  Groups with equal supports merge, so there are at most as many groups as distinct supports.
  Every product with a group runs over the rows it shares with the other operand, one product per run of consecutive shared blocks; a group on every block against the flat $\mathbf{x}$ is the single product of before.
  Low rank per block pair was rejected: it would need Hermiticity enforced across $(k, l)$ and $(l, k)$, and an off-diagonal block would lose the offset form.
- **Pointwise couplings** $\boldsymbol{\Xi}$ are the only other storage: between two blocks $k\neq l$, one-to-one (partial) index maps set $\mathbf{A}_{kl}[r_{i}, c_{i}] = \xi_{i}$ and the mirror $\overline{\xi_{i}}$.
  Examples are an $\mathbf{x}\leftrightarrow\mathbf{y}$ auxiliary pairing (the identity map), lifting's symmetric duplicates and idempotence.
  A coupling has rank up to its length, so it cannot go into the factored part; many-to-one (Kronecker) couplings will be rules, and there are no couplings inside a block.
  Couplings are stored with $k < l$ and their pattern $(k, l, \text{rows}, \text{cols})$ is compared by value (`_pattern`); equal patterns merge.
  They are applied as gathers and collision-free scatters, one coupling after another, so a target shared by two couplings is safe.
  The components they form have no size limit: past pairs, the solvers factor them as one sparse matrix (§5), at the cost of its fill.
  Checking the maps once took most of the time to build a million-entry coupling (`allunique` hashes); `_noRepeats` checks with one pass over a mask instead.
- **Rule labels are additive.** A symmetric $K\times K$ matrix of `:matrix` or `:rule`, where `:rule` means a rule part *in addition to* the stored parts (photonics needs $\mathbf{D}_{p}$ plus a Green-function rule).
  A block with a rule term (§11) is labelled `:rule`; every operation on a quadratic with a `:rule` label that has no rule term, or one off the diagonal (a rule lives on one block, and other blocks couple to its ports), throws `RuleUndefinedError`, naming the block and the fix; constructors, accessors, `copy`, `adapt` and `show` do not.
- **Couplings on ports.** A coupling's sides may attach to ports (`ports = (p_k, p_l)`, §11): port 1 is a block's own coordinates, port $j\geq 2$ the output $\mathbf{L}_{j}\mathbf{x}$ of the port rule on that block. The ports are part of the pattern, mirrored with it when a coupling is stored with $k < l$.
  The internal constructor `_coupling` takes them without a default, so that no rebuild of a coupling can drop them: one that moved a coupling's values to the quadratic's device did, until 2026-11-28, and stored a port coupling as a plain one.

**The row helpers.**
A support's stacking places its blocks one after another: `_supportSize` is its number of rows and `_stackingStarts` where each block starts in it.
`_sharedRuns(layout, a, b)` lists the rows two supports share as pairs (rows in the stacking of $a$, rows in the stacking of $b$), one pair per maximal run of consecutive blocks present in both, and every product between a group and an operand (another group, the flat $\mathbf{x}$, a block of fields) is one product per run.
`_coversAll` recognizes the single run that covers both stackings entirely: the operation is then the plain one on the whole arrays, which is the code path, and the rounding, of a quadratic with one block, and this is how the bit-identity of §9 is kept.
`_supportRows` gives the rows of $\mathbf{X}$ that a support stacks: $\mathbf{X}$ itself for every block, a view for one run, a gather otherwise.
`_rowView` and `_gather` take rows of a vector or matrix alike, and `_denseRows` gathers scattered rows that will be read more than once, since every read through an index view is a scattered load (the pairs' eigendecompositions read $\mathbf{D}$'s rows twice: 3.3 ms through views, 1.9 ms gathered, on 43116 scattered pairs).

**Postponed.**
Mixed real and complex blocks; many-to-one (Kronecker) couplings, as rules (§11); block names for placement by name; extracting a sub-quadratic, and fixing or Schur-eliminating a block of auxiliaries.

## 4. Placement and weighted sums

The code is `src/placement.jl`; `SumPlan` and `PlacedQuadratic` are in `src/types.jl`.

- **Weighted sums.** `weightedSum(α, qs)` forms $\sum_{k}\alpha_{k}q_{k}$ in one pass, and `weightedSum!(dest, α, qs)` overwrites a destination of matching structure, for reassembling a Lagrangian at new multipliers.
  Weights are real and act on the cores only, so $\mathbf{U}$ and $\boldsymbol{\beta}$ are never rounded; factor groups on the same support concatenate, so ranks add.
  `scale` and `scale!` are the one-term case; `+`, `-` and `*` keep one layout and point to `place` and `weightedSum` otherwise.
- **Placement.** `place(q, into)` is a lazy term: block $k$ of $q$ becomes block `into[k]` of the container (injective, possibly reordering).
  `weightedSum(α, terms; blockSizes)` accepts plain and placed terms; the container is `blockSizes` if given, and otherwise the common layout of the plain terms.
  Its structure comes from the structures of the terms alone, which `weightedSum!` checks before writing anything (including that a real destination does not receive a complex sum): $\mathbf{b}$ and $\mathbf{D}$ add block by block into their target ranges; a group's support maps through `into` and its row blocks are re-sorted by copying, so $\mathbf{U}$ and $\boldsymbol{\beta}$ stay exact and nothing is padded (a term on one auxiliary block costs only that block's rows); equal supports and equal patterns merge in order of first appearance, and a coupling whose blocks placement reverses swaps its maps and conjugates $\boldsymbol{\xi}$.
  A sum of many constraints that share a pattern stores one coupling.
  `embed(q, blockSizes, into)` is the exact one-term case.
- **Sum plans** (2026-11-22). `sumPlan(terms; blockSizes, fixedColumns)` builds the structure of a sum once, as a `SumPlan`; `weightedSum(α, plan)` and `weightedSum!(dest, α, plan)` use it, so reassembling at new weights rebuilds nothing and the destination's structure stays fixed (a Lagrangian's evaluation slot holds one plan for its whole life, §10).
  The terms are referred to, not copied: a sum reads the values they hold at the call.
- **Exact merging of fixed columns.** A term may declare columns of its factor groups fixed: columns that are never written after the plan is built (the objective's, a product family's fixed side, a scalar constraint's, §10).
  Fixed columns that are equal entry for entry in the stacking of the container support, offsets included, merge into one, in the place of the first, with the cores combined as $\mathbf{C} = \mathbf{P}^{\intercal}\mathrm{blockdiag}(\alpha_{t}\mathbf{C}_{t})\mathbf{P}$ ($\mathbf{P}$ the merging matrix), accumulated on the host in term order; $\mathbf{U}$ and $\boldsymbol{\beta}$ are copied, never rounded, and cancelling weights cancel exactly in the core.
  The comparison is made once, when the plan is built: a merge decided by the values of columns written later would break.
  At level one of subset sum the objective, four product families and a scalar constraint come to 7 columns; combined but unmerged they would be 11, and with neither merging nor combine rules 19.
  The diagonal's parts with offsets merge the same way (§2): equal offsets merge exactly, different ones stay apart.

**How a sum is formed.**
`_sumPlan` builds the plan without merges: `_containerLayout` fixes the container (unplaced terms must already be on it), and for each group `_placedRows` maps its support into the container, sorted, with the row copies that re-sort its row blocks (one per run of blocks that stay adjacent and in order); the plan holds, per group of the sum, its members and their columns, and per coupling pattern its members and whether placement reversed them.
`sumPlan` then adds the merges: `_fixedColumns` reads each term's declaration, and `_columnMerge` compares the declared columns of one group of the sum (each read in the container's stacking by `_containerColumn`); `_planRank` counts a group's columns, merged ones once.
`_offsetPlan` plans the diagonal's parts with offsets when some term has them (part 0 of a term being its whole diagonal without offsets), merged as the constructor merges them.
Forming the sum is then copying and weighted adding, part by part: `_sumVectors` for $\mathbf{b}$ and the entries of $\mathbf{D}$, `_sumOffsetPart` for each part with offsets, `_sumGroups` and `_fillGroup!` for the groups, `_sumCouplingValues` for each coupling's $\boldsymbol{\xi}$ (conjugated where placement reversed the blocks).
The in-place versions write into the destination's storage directly, unless the destination shares storage with a term or has another element type than the sum: then $\mathbf{b}$, the entries of $\mathbf{D}$ and the couplings' values go through a fresh array, copied over (rounded once at the end), and the new cores are built before anything is written, since a core of `dest` may be one of the terms'.
The parts with offsets, the merged cores and the rule parameters accumulate in the destination's element type instead, so a sum into a narrower type rounds them at every term (found on 2026-11-28; one predicate for all parts is in `docs/plans/review.md`).
Terms on another device than the destination are moved there first, with a warning (`_termsOnDeviceOf`, §9).

## 5. The pointwise part

Decided in the ninth design discussion (2026-11-20).
The code is `src/pointwise.jl`.

The solvers need $\mathbf{P} - \sigma$, $\mathbf{P} = \mathbf{D} + \boldsymbol{\Xi}$, through a factorization $\mathbf{P} - \sigma = \mathbf{T}\mathbf{D}_{T}\mathbf{T}^{\dagger}$ with $\mathbf{D}_{T}$ real diagonal: Bunch–Kaufman's $\mathbf{L}\mathbf{B}\mathbf{L}^{\dagger}$, with every $2\times 2$ pivot, and every block left over at a root, diagonalized, so that by Sylvester's law $\mathbf{D}_{T}$ has the inertia of $\mathbf{P} - \sigma$.
In the coordinates $\mathbf{z} = \mathbf{T}^{\dagger}\mathbf{x}$, the factor basis, the quadratic is diagonal plus factored again ($\mathbf{D}_{T}$ for $\mathbf{D} - \sigma$, $\mathbf{T}^{-1}\mathbf{U}$ for $\mathbf{U}$), so the direct methods apply unchanged (§6).

- **The structure is kept, not the factorization.** `PointwiseStructure` (the field `q.pointwise`) is built from the patterns with the quadratic: the components, the pairs as a device index matrix, and for larger components an approximate minimum degree ordering (faer, through the bridge, or SuiteSparse's AMD on the LAPACK route), the postordered elimination tree, fundamental supernodes merged into their parents up to 16 columns, and each front's assembly maps; and each factor group's closure (below).
  It holds no numbers, so `copy` and `scale` share it; `adapt` builds it again on the new device from the patterns, through the constructor (208 ms against `copy`'s 1.5 ms on L1random with $10^{5}$ coordinates; moving its index arrays instead is in `docs/plans/review.md`).
  The first design cached the eigenbasis of $\mathbf{D} + \boldsymbol{\Xi}$ with change detection; in a dual iteration the multipliers move every component at every step, so the cache saved nothing, its refresh cost more than the solve, its memory grew like $\sum m^{2}$ over component sizes $m$, and four of the five bugs an independent review found were in it. Hence no numerical caches inside a `Quadratic` (§9).
- **Pairs** are one $2\times 2$ pivot each, diagonalized in closed form (the rotation of the Jacobi method, §8, with Rutishauser's formulas), batched along the pairs on the device.
  The coupling's phase $\xi/\lvert\xi\rvert$ is taken by `_unitPhase` where $\lvert\xi\rvert$ is subnormal (`_eigen2`): the quotient loses its unit modulus there, and until 2026-11-28 it made $\mathbf{T}^{-1} = \mathbf{Q}^{\dagger}$ wrong (a solve 6% off with status `:converged`) while the pairs' residual, which the backward error reads, stayed small.
  That factorization holds for every $\sigma$ ($\mathbf{D}_{T} = \boldsymbol{\mu} - \sigma$, $\mathbf{T} = \mathbf{Q}$ unitary on the pair), so a quadratic whose components are all pairs is factored once per call for every shift, $\mathbf{T}$ is perfectly conditioned there, and the Lanczos congruence is the spectral one.
- **Larger components** go through a multifrontal $\mathbf{L}\mathbf{B}\mathbf{L}^{\dagger}$ on the host.
  Each front eliminates its fully summed variables with threshold pivoting: a $1\times 1$ pivot $p$ when $\lvert p\rvert\geq u\gamma$ ($\gamma$ the largest other entry of its column in the front), a $2\times 2$ pivot $\mathbf{P}$ when $\lvert\mathbf{P}^{-1}\rvert(\gamma_{1}, \gamma_{2})^{\intercal}\leq 1/u$ (Duff and Reid), so every multiplier is at most $1/u$.
  Pivots that fail move to the parent (delayed pivots), and those still delayed at a root form a dense block, diagonalized by an eigendecomposition (faer for machine floats, Jacobi for the high-precision tiers).
  The threshold sets the precision: every error made in the factor basis is amplified by $\mathrm{cond}(\mathbf{T})$, which reached $10^{7}$ at the usual sparse $u = 0.1$ on random components of about 100 coordinates (shifts across the spectrum) and stayed at most 160 for $u\geq 0.5$, with almost no delays.
  The default is Bunch–Kaufman's $\alpha = (1 + \sqrt{17})/8$.
- **faer's own sparse $\mathbf{L}\mathbf{B}\mathbf{L}^{\intercal}$** (0.24.4) pivots only within supernodes, has no delayed pivots, and runs an unpivoted $\mathbf{L}\mathbf{D}\mathbf{L}^{\intercal}$ when its symbolic analysis picks the simplicial form (`factorize_numeric_intranode_lblt`), so it cannot certify the inertia of an indefinite $\mathbf{P} - \sigma$.
  faer supplies the ordering, the dense eigendecompositions and large products instead (§12 for the open question this leaves for photonics).
- **Certificates.** Every factorization carries its backward error $\lVert(\mathbf{P} - \sigma) - \mathbf{T}\mathbf{D}_{T}\mathbf{T}^{\dagger}\rVert/\lVert\mathbf{P} - \sigma\rVert$: exact (entrywise) for the pairs, and estimated from a product with one random vector for the sparse part.
  The results report the largest as `factorizationError`.
  Measured: $10^{-16}$ to $6\times 10^{-16}$ on every structure tested, including shifts within $10^{-9}$ of eigenvalues, with the exact inertia at every shift farther than $100\varepsilon\lVert\mathbf{P}\rVert$ from an eigenvalue (and, for pairs, the same misses as the eigenbasis closer than that).
- **Cost** (Float64, one core): the closed form takes 40 to 80 ms per call at $10^{6}$ pairs; the sparse factorization of $10^{5}$ components of 4 coordinates takes 17 to 28 ms per shift (flat storage without explicit zeros, one reused front workspace), and building its structure 1.5 s (0.4 s for $3\times 10^{5}$ coordinates of random maps, components up to 22).

**How it works.**
`_pointwiseStructure` names each coupled coordinate's component by its smallest coordinate (`_componentRoots`): when no coordinate is in two entries the entries are the components, all pairs, and otherwise union-find merges them (`_findRoot!`, halving paths; merging by the minimum, so the result does not depend on the order of the entries).
Pairs become the device index matrix; larger components go to `_sparseStructure`, which orders each component (`_amdOrder` of the backend, §8), computes the column structures of $\mathbf{L}$ and the elimination tree (`_symbolicFactorization`), postorders it (`_postorder`), forms the fronts (`_fronts`, with `_RELAXED_COLUMNS` = 16) and attaches every off-diagonal entry to the front that eliminates the earlier of its two variables (`_attachEntries!`).
`_chunks` groups whole components into runs of at least `_CHUNK_VARIABLES` variables, the unit of work for threads, and `_groupClosure` records, for each factor group, the blocks that share a component with its support and how its rows reach the factor basis there.

At a shift, `_factorPointwise` assembles the factorization (`PointwiseFactorization`): the pairs' eigendecompositions from `_pairEigen` (one batched closed form on the device, with its largest residual from `_pairResidual`), which do not depend on $\sigma$ and are passed in again for later shifts of the same call; and the sparse part from `_sparseFactor`, chunk by chunk on Julia's threads (`_forEachChunk`), each front assembled in a reused matrix from its original entries and its children's contribution blocks (`_factorFronts!`) and eliminated by `_eliminateFront!` (threshold pivoting with `_columnMax` and `_partner`, symmetric swaps by `_swapSymmetric!`), all in workspace storage.
`_inertia` reads $(i_{+}, i_{-}, i_{0})$ off $\mathbf{D}_{T}$, and `_shiftInvariant` says whether the factorization holds for every shift (pairs only).
`_transform` applies $\mathbf{T}^{-1}$, $\mathbf{T}^{-\dagger}$, $\mathbf{T}$ or $\mathbf{T}^{\dagger}$ to blocks over the flat $\mathbf{x}$: uncoupled rows are copied exactly, pairs rotated on the device (`_rotatePairs!`), and the sparse rows brought to the host (`_hostRows`) and solved chunk by chunk (`_sparseForward!`, `_sparseBackward!`, `_sparseMultiply!`, `_sparseMultiplyAdjoint!` over `_eachChunk`, each chunk owning its rows).
A factor group enters the factor basis in two steps: `_groupOnPairs`, independent of the shift, copies its rows into place and rotates them on the pairs, and `_groupInFactorBasis` applies the sparse part of $\mathbf{T}^{-1}$ on its closure, at each shift.

## 6. Direct methods: solves, counts and the minimum eigenvalue

Decisions of the fifth design discussion (2026-11-17), with the later changes dated.
The code is `src/solve.jl`, with the iterative methods of §7.

Two functions, each with direct and iterative methods.
`solve(q)` is the stationary point $\mathbf{x}_{\circledast} = \mathbf{A}^{-1}\left(\mathbf{b} - \sum_{g}\mathbf{U}_{g}\mathbf{C}_{g}\boldsymbol{\beta}_{g}\right)$, the maximizer when $\mathbf{A}\succ 0$, and `solve(q, W)` is $\mathbf{A}^{-1}\mathbf{W}$, the fields $\mathbf{y}_{k}$ of the wall sources $\mathbf{w}_{k}$; `definiteCheck(q)` is the minimum eigenvalue of $\mathbf{A}$ and its eigenvector, the wall direction and candidate wall source ($q$ is concave exactly when $\mathbf{A}\succeq 0$).
The direct methods (`DirectSolve`, `DirectEigen`, `InertiaCount`) work through the structure and count eigenvalues exactly; they are the ground truth against which the iterative ones (§7) are tuned, the bridge to the large photonics problems.
Methods are objects whose fields are the tolerances, with defaults that scale with the precision of the element type (`DirectSolve(eltype(q))`).
Every result carries its certificates.
A `SolveResult` has the residual (the normwise backward error $\lVert\mathbf{e}\rVert / (\lVert\mathbf{A}\rVert\lVert\mathbf{x}\rVert + \lVert\text{rhs}\rVert)$ of the error $\mathbf{e} = \text{rhs} - \mathbf{A}\mathbf{x}$), a status, the iteration count, the number of products of $\mathbf{A}$ with a vector (the cost measure that the methods are compared by), with couplings the backward error of the pointwise factorization (§5), and for the direct methods the number of negative eigenvalues of $\mathbf{A}$ and the rank of the compressed core.
An `EigenResult` has the eigenvalue, the vector, the residual $\lVert\mathbf{A}\mathbf{w} - \lambda\mathbf{w}\rVert/\lVert\mathbf{A}\rVert$, the same counts, and `bracket` (2026-11-22), the bounds on $\lambda_{\min}$ that the method certifies: `DirectEigen`'s bisection bracket (count 0 below, at least 1 above), `PreconditionedLanczos`'s confirming shift below ($-\infty$ without a confirmed fixed point) and its Rayleigh quotient above, `InertiaCount`'s window.
Both ends are in the problem's real type (a Float32 problem confirmed in Float64 and returned its quotient there until 2026-11-28, §7).
`definiteCheck!(w, q)` writes the eigenvector into the caller's vector.
$\lVert\mathbf{A}\rVert$ is `normBound(q)` (§2); the compression computes its own from the compressed parts, equal to rounding (§9's open findings).

**One Hermitian system solves and counts.**
The core is compressed first: $\mathbf{C} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^{\dagger}$, eigenvalues with $\lvert\Lambda_{i}\rvert\leq\mathtt{coreTolerance}\cdot\lVert\mathbf{C}\rVert$ dropped (`weightedSum` keeps zero-weight columns, so $\mathbf{C}$ can be singular), $\mathbf{U}\leftarrow\mathbf{U}\mathbf{Q}_{+}$, $\boldsymbol{\beta}\leftarrow\mathbf{Q}_{+}^{\dagger}\boldsymbol{\beta}$; this is exact.
The compression is per factor group and, within a group, per connected component of the core's pattern (2026-11-22): a column alone is copied exactly, so the objective's column in a Lagrangian's group keeps its stored entries, and a core that is already diagonal is not rotated at all.

**Parallel columns collapse into one** (2026-11-25), within a group, before its core is decomposed.
With $\mathbf{U} = \mathbf{U}'\mathbf{P}$, where $\mathbf{P}$ holds the ratios of the parallel columns to the one kept (0 for a zero column), the core becomes $\mathbf{C}' = \mathbf{P}\mathbf{C}\mathbf{P}^{\dagger}$ and the offsets solve $\mathbf{C}'\boldsymbol{\beta}' = \mathbf{P}\mathbf{C}\boldsymbol{\beta}$, which completes the square: $(\mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta})^{\dagger}\mathbf{C}(\mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta})$ changes by a constant only, $\mathbf{A}$ and the stationary point not at all, and the norm and scale stay those of the groups as given.
Candidates pass the Gram test $\lvert G_{ab}\rvert^{2}\geq\max(1 - 5n\varepsilon, \tfrac{1}{2})\thinspace G_{aa}G_{bb}$, which parallel columns meet within the Gram matrix's rounding, and are confirmed by the residual $\lVert\mathbf{u}_{b} - \alpha\mathbf{u}_{a}\rVert\leq\mathtt{coreTolerance}\cdot\lVert\mathbf{u}_{b}\rVert$; a group whose collapsed core has an eigenvalue at or below $\mathtt{coreTolerance}\cdot\lVert\mathbf{C}\rVert$ stays as it is, since its offsets would need $\mathbf{P}\mathbf{C}\boldsymbol{\beta}$ in the range of a singular $\mathbf{C}'$.
Equal stiff columns with different offsets, in different components of the core, had made the bordered system singular to within $\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s}$ (§10, "What the factor does not see"); collapsed, its condition number is about 1.
The objective $-(\mathbf{s}^{\intercal}\mathbf{x} - v)^{2}$ beside a scalar constraint $-(\mathbf{s}^{\intercal}\mathbf{x} + 1)^{2}$ ($n = 12$): $\mathbf{x}$ to $2.7\times 10^{-6}$ before and $4.8\times 10^{-17}$ after at 20 bits, and at 30 bits a singular solve before and $9.3\times 10^{-17}$ after; beside an interval $(\mathbf{s}^{\intercal}\mathbf{x} - l)(u - \mathbf{s}^{\intercal}\mathbf{x})\geq 0$, whose sides $\mathbf{s}$ and $-\mathbf{s}$ collapse too, $2.5\times 10^{-7}$ to $2.7\times 10^{-16}$ at 20 bits and $0.22$ to $2.2\times 10^{-16}$ at 30 bits, with the Hessian from NaN to $2.6\times 10^{-16}$ (tested in Float64 and Double64, `test_lagrangian.jl`, and on the CPU and JLArrays with exact compressed columns, `test_lagrangianNeeds.jl`).
What remains is the conditioning of the columns themselves: a column along $\mathbf{s}$ moves its own diagonal entry of the Hessian by $\varepsilon^{2}\lambda\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s}$ under perturbations of size $\varepsilon$ ($1.5\times 10^{3}\varepsilon$ at 30 bits), and the entry between a column along $\mathbf{s}$ and one across it by $\varepsilon(\lambda\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s})^{1/2}$, as for any backward stable method.
Level one's interval families do not collapse. Their fixed sides $\mathbf{1}$ and $-\mathbf{1}$ are parallel, but their offsets $-l$ and $u$ differ: folding $-\mathbf{1}$ into $\mathbf{1}$ leaves the linear term $(u - l)\sum_{f}\lambda_{f}\mathbf{r}_{f}^{\intercal}\mathbf{x}$, over the families on the side $-\mathbf{1}$, which no offset of the merged column carries, so $\mathbf{P}\mathbf{C}\boldsymbol{\beta}$ is not in the range of the collapsed core (by about $u - l$; the residual of $6\times 10^{-13}$ first reported here was relative to the objective's offset, about $10^{13}$).
They stay apart, and since the balanced rotation (below) they cost no precision: what had made level one's bordered system ill-conditioned was the rotation of each product core, not the two sides.

**Considered and not built**: collapsing such columns anyway, with the offsets by least squares on the collapsed core's range, $\boldsymbol{\beta}' = \mathbf{C}'^{+}\mathbf{P}\mathbf{C}\boldsymbol{\beta}$, and the remainder, in the null space of $\mathbf{C}'$, moved into the right-hand side of `solve(q)` (the only place offsets enter).
Level one would go from seven columns to five, three after compression; but it saves columns, not digits, and gives up the factored form for the remainder, the form that keeps $\mathbf{x}_{\circledast}$ precise when offsets are large, so it waits for a case where the bordered system's order matters.

**Components rotate in a balanced basis** (2026-11-25).
A component of several columns is rotated by the eigenvectors of $\mathbf{N}\mathbf{C}\mathbf{N}$, its core with the columns scaled to unit norm by powers of two $\mathbf{N}$ (exactly), and its columns by $\mathbf{N}^{-1}\tilde{\mathbf{V}}$, no longer orthogonal (`_balancedDecomposition`, `_columnScales`).
The core's own eigenvectors mix columns of any scale: a product family's core $[0\ -\tfrac{1}{2};\ -\tfrac{1}{2}\ 0]$ joining its written side (of norm about $10^{-3}$ at level one) to its fixed side $\mathbf{1}$ (of norm $\sqrt{n}$) gave $(\mathbf{u}\pm\mathbf{1})/\sqrt{2}$, two columns nearly parallel ($\lvert\cos\rvert$ of $1 - 10^{-6}$ at $n = 40$ and $1 - 10^{-12}$ beyond $10^{5}$).
The bordered system's condition number grew like $n^{2}$ with them (level one at $\kappa = 1$: $1.5\times 10^{14}$ at $n = 40$, $1.6\times 10^{16}$ at 400, $10^{23}$ at $10^{6}$), and the solves lost digits (at $n = 400$, `solve(q)` $1.8\times 10^{-12}$, `solve(q, W)` $1.2\times 10^{-12}$, the energy split's Hessian $4.9\times 10^{-14}$ with its cancellation factor at 130).
In the balanced basis the largest $\lvert\cos\rvert$ is 0.81 to 0.89 and the condition number $6\times 10^{5}$ to $1.3\times 10^{7}$ at $\kappa = 0.5$ and $6\times 10^{11}$ to $1.4\times 10^{13}$ at $\kappa = 1$, from $n = 40$ to $10^{6}$ ($10^{8}$ to $10^{17}$ and $10^{14}$ to $10^{23}$ before; what remains at $\kappa = 1$ is the stiff objective column's), the solves are at $10^{-16}$ and the Hessian at $1.2\times 10^{-15}$ with the factor at 1.04 (`experiments/levelOnePrecision.jl` before and after, `results/levelOne-balanced-b1c13bf.txt`; tested at $n = 400$ in `test_lagrangian.jl`).
By Ostrowski's theorem the $k$-th eigenvalue of $\mathbf{N}\mathbf{C}\mathbf{N}$ is the $k$-th of $\mathbf{C}$ times a positive factor, so a compression keeps the same positions of either decomposition: the rank and the signs, and with them `coreRank` and $i_{+}(\boldsymbol{\Lambda})$ in the counts, are those decided on $\mathbf{C}$, and `coreTolerance` keeps its meaning.
Scaling every column instead, the lone objective column included, set the core's scale to $\lVert\mathbf{s}\rVert^{2}\approx 10^{25}$ at $\kappa = 1$, and the rule relative to it dropped the product terms altogether.
A column alone is still copied exactly.
The coordinates split into a small set $S$, $\lvert d_{i} - \sigma\rvert\leq\mathtt{smallDiagonal}\cdot d_{\max}$ for a shift $\sigma$, and the rest $\bar{S}$, eliminated through the diagonal.
With $\boldsymbol{\eta} = \boldsymbol{\Lambda}\boldsymbol{\zeta}$ the Woodbury system becomes the Hermitian bordered system

```math
  \mathbf{B}(\sigma) = \begin{bmatrix} \mathbf{D}_{S} - \sigma & \mathbf{U}_{S} \\ \mathbf{U}_{S}^{\dagger} & -\left(\boldsymbol{\Lambda}^{-1} + \mathbf{U}_{\bar{S}}^{\dagger}(\mathbf{D}_{\bar{S}} - \sigma)^{-1}\mathbf{U}_{\bar{S}}\right)\end{bmatrix},
  \qquad \mathbf{x}_{\bar{S}} = (\mathbf{D}_{\bar{S}} - \sigma)^{-1}(\text{rhs}_{\bar{S}} - \mathbf{U}_{\bar{S}}\boldsymbol{\eta}),
```

and no division by a small $d_{i} - \sigma$ ever happens.
$\mathbf{B}$ is the Schur complement onto $(S, \text{core})$ of $\mathbf{H} = [\mathbf{D} - \sigma,\ \mathbf{U};\ \mathbf{U}^{\dagger},\ -\boldsymbol{\Lambda}^{-1}]$, whose other Schur complement is $\mathbf{A} - \sigma$, so Haynsworth's inertia additivity (`supportingMaterial.tex`) gives

```math
  \#\{\text{eigenvalues of }\mathbf{A}\text{ below }\sigma\} = \#\{i\in\bar{S}: d_{i} < \sigma\} + i_{-}\left(\mathbf{B}(\sigma)\right) - i_{+}\left(\boldsymbol{\Lambda}\right).
```

The same matrix is solved (`solveLU`) and counted (`hermitianInertia`, the inertia of a Bunch–Kaufman factorization by Sylvester's law), after an equilibration by a congruence with powers of two, which is exact and preserves the inertia.
The counts came from full eigendecompositions until 2026-11-20 (§9): the pivots resolve a small Schur complement relative to itself, where an eigensolver resolves eigenvalues only normwise, so the counts are at least as reliable, at about a ninth of the work.
`solve` reports `negativeCount` $=\mathrm{count}(0)$, and its status from one more count, since counts grow with the shift (2026-11-28; it took two before): with a negative eigenvalue, the count at $-\mathtt{singularTolerance}\cdot d_{\max}$ says whether one lies below the window (`:notConcave`) or all lie in it (`:singular`); without, the count at $+\mathtt{singularTolerance}\cdot d_{\max}$ says whether one lies in the window (`:singular`).
$\mathbf{x}$ is bit for bit that of two counts, and a status could differ only where rounding made the counts non-monotone.
Timed alternately on one core (subSetSum-playground's `abStatusCount.jl` under `abFrom.sh`, minima of three rounds, `results/ab-statusCount-9d4acd4.txt`), `solve(q)` went from 39.6 to 36.3 ms on L0 and from 38.3 to 34.1 ms on graded L0, about the one bordered system saved; on L1pairs (78.8 against 85.8 ms) and for `solve(q, W)` (0.99 to 1.11 times as fast) the change stayed within the run's noise, whose rounds varied by up to 1.5 times. The GPU's counts (§9) measure it more firmly: 4 launches and 2 transfers fewer per call.
`DirectSolve(T; statusCounts = false)` (2026-11-22) skips that count, a further bordered system (or factorization of the pointwise part), and reports the count at zero only, with $\mathbf{x}$ bit for bit; a Lagrangian's evaluation slots solve this way, since the definite check is a separate decision there (§10).

**The scale is the diagonal, not $\lVert\mathbf{A}\rVert$.**
The thresholds use $d_{\max} = \max_{i}\lvert d_{i}\rvert = \lVert\mathbf{D}\rVert$ (with couplings, the row-sum bound on $\lVert\mathbf{D} + \boldsymbol{\Xi}\rVert$).
Subset sum at $\kappa = 1$ has $\lVert\mathbf{s}\mathbf{s}^{\intercal}\rVert\approx 2^{84}$ against multipliers of order one; relative to $\lVert\mathbf{A}\rVert$ every coordinate would be small (a dense $O(n^{3})$ solve), every $\mathbf{A}_{\boldsymbol{\lambda}}$ singular to the tolerance, and a bisection stopping at $\mathrm{tolerance}\cdot\lVert\mathbf{A}\rVert$ would locate $\lambda_{\min}$ only to about $10^{10}$.
Relative to $d_{\max}$, $S$ is empty, the solve is the closed form in $O(n)$, and $\mathbf{x}_{\circledast}$ agrees with the closed form evaluated in BigFloat to the last bit, for multipliers from $10^{-6}$ to $10^{6}$.
$S$ then holds the removable singularities: entries of $\mathbf{D}$ that tend to zero relative to the others.

**Refinement.** Eliminating a coordinate through $d_{i}$ amplifies rounding by up to about $d_{\max}/\lvert d_{i}\rvert$.
The default threshold $\sqrt{\varepsilon}$ caps this at $\varepsilon^{-1/2}$, and one step of iterative refinement removes it; the errors are computed from the parts of $q$ in the factored form, $\mathbf{e} = \mathbf{b} - \mathbf{D}\mathbf{x} - \mathbf{U}\mathbf{C}(\mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta})$ (half the gradient of $q$), so $\boldsymbol{\beta}$ is never expanded.
Measured with $d_{1} = 10^{-6}$ next to entries of order one: $1.4\times 10^{-11}$ before and $9\times 10^{-16}$ after one step.
With the threshold at zero (pure Woodbury) the error grows like $\varepsilon/d_{i}$; refinement recovers it while $\varepsilon/d_{i}\ll 1$, slowly near the limit ($d_{i} = 10^{-15}$: $2\times 10^{-8}$ after three steps), and $d_{i} = 10^{-300}$ breaks it (exact zeros always join $S$).
Refinement runs only while the residual is above $\varepsilon$, which is rare.
The remaining weakness of Woodbury: a right-hand side along a dominant factored direction of a graded problem ($\mathbf{w}\parallel\mathbf{s}$ at $\kappa = 1$) cancels in $1 - v_{\boldsymbol{\lambda}}/(1 + v_{\boldsymbol{\lambda}})$; the residual shows it, and `smallDiagonal = Inf` gives the dense bordered solve.
Wall sources near the wall are nearly orthogonal to $\mathbf{s}$, and $\mathbf{x}_{\circledast}$ is protected by the factored offset.
The Hessian of a Lagrangian meets it systematically, since stationarity puts the binary family's half-gradient along $\mathbf{s}$, and reads $\mathbf{A}^{-1}$ through the energy split of the bordered system instead, which does not cancel (§10, 2026-11-24).

**Work in the factor basis of the pointwise part.**
With couplings the pointwise part is $\mathbf{P} = \mathbf{D} + \boldsymbol{\Xi}$, and the direct methods work in the factor basis of $\mathbf{P} - \sigma = \mathbf{T}\mathbf{D}_{T}\mathbf{T}^{\dagger}$ (§5) for each shift they need.
In $\mathbf{z} = \mathbf{T}^{\dagger}\mathbf{x}$, $q$ is an ordinary diagonal-plus-factored quadratic: $\mathbf{D}_{T}$ for $\mathbf{D} - \sigma$, and each group moved to $\mathbf{T}^{-1}\mathbf{E}_{g}\mathbf{U}_{g}$ on the closure of its support, the blocks that share a component with it ($\boldsymbol{\beta}_{g}$, $\mathbf{C}_{g}$ and $c$ unchanged; rows on uncoupled coordinates are copied exactly, and an $\mathbf{x}\leftrightarrow\mathbf{y}$ pairing at most doubles a group's rows).
Everything above applies unchanged: compression per group, the small set by $\lvert d_{T,i}\rvert$ (the tiny pivots, kept out of every division; the bounded multipliers keep the elimination of the rest accurate), the bordered system from the pairs of groups that share blocks, and the Haynsworth counts.
Right-hand sides go in by $\mathbf{T}^{-1}$ and results come back by $\mathbf{x} = \mathbf{T}^{-\dagger}\mathbf{z}$; errors, residuals and refinement use the raw $q$ in $\mathbf{x}$, so they cover any error in $\mathbf{T}$.
When the components are all pairs the factorization holds for every $\sigma$, and the direct methods run exactly as without couplings, in that basis; otherwise every count factors $\mathbf{P} - \sigma$ again (reusing the pairs), and `DirectSolve`'s status counts take one more factorization.
Measured against BigFloat, the precision is that of the stored eigenbasis this replaced:

- Graded subset sum with an auxiliary block ($\kappa = 1$, $n = 40$, $\lVert\mathbf{A}\rVert\approx 1.6\times 10^{25}$; $\mathbf{y}$ coupled entrywise to $\mathbf{x}$ with $\lvert\xi_{i}\rvert/\sqrt{\lambda_{i}\mu_{i}}$ = 0.1, 0.9 and 0.999, multipliers of order 1 and $10^{-6}$): $\lambda_{\min}$ to $5.6\times 10^{-16}$ to $1.8\times 10^{-14}$ relative, and $2.4\times 10^{-13}$ where the pairs are nearly singular (0.999 at $10^{-6}$); $\mathbf{x}_{\circledast}$ componentwise to $1.5\times 10^{-15}$ to $1.9\times 10^{-14}$, and $1.1\times 10^{-11}$ at 0.999.
- Components whose diagonals differ by $10^{12}$, with $\xi$ from $10^{-6}$ to $0.999\cdot 10^{6}$: solves to $10^{-16}$ normwise and $10^{-15}$ componentwise.
  $\lambda_{\min}$ came out only to $2\times 10^{-4}$ relative, but that is the bisection's floor ($\mathrm{tolerance}\cdot d_{\max}$ with $d_{\max} = 2\times 10^{12}$), the same without couplings: with the tolerance at $10^{-30}$ the counts resolve it to $8\times 10^{-17}$.
  Whether to lower the floor is open.
- Near-degenerate pairs (equal diagonals, $\xi\approx 10^{-14}$): everything to $10^{-16}$.
  Random sparse components with $\mathbf{D}$ graded over $10^{6}$: solves to $1.6\times 10^{-16}$ normwise, $\lambda_{\min}$ again at the bisection floor.

**In-place and combined solves** (2026-11-22). `solve!(x, q)`, `solve!(Y, q, W)` and `solve!(x, Y, q, W)`, the last from one setup (the shifted systems, the compression, the factorization of the pointwise part, the partition, the bordered system and the counts), each right-hand side with its own refinement; conjugate gradients share the preconditioner and its factorization.
The results are bit for bit those of `solve(q)` and `solve(q, W)` in every field, tested on every structure (uncoupled, pairs only, sparse components definite and not, no diagonal, $\mathbf{A} = 0$), both methods, the CPU in three precisions and JLArrays, and with views of one matrix as the outputs, as a Lagrangian's evaluation slot holds them; `solve` is `solve!` into new arrays.
An output on another device receives a copy, with a warning (§9).
Measured at $n = 10^{6}$: the combined solve 1.11 to 1.63 times faster than two calls, the more where it factors the pointwise part (chains); without the two status counts of then the solve was 1.2 to 1.67 times faster (§10's table).

**Bisection and inverse iteration (`DirectEigen`).**
The bracket is Weyl's lower bound $\min_{i} d_{i} - \max(0, -\min\Lambda)\lVert\mathbf{U}\rVert^{2}$ (with couplings, Gershgorin for $\mathbf{D} + \boldsymbol{\Xi}$ in place of $\min_{i} d_{i}$ where $\mathbf{P}$ is factored at each shift) and, above, the smaller of the best coordinate Rayleigh quotient $d_{i} + (\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\dagger})_{ii}$ and, by interlacing, the $(1 + p_{+})$-th smallest $d_{i}$ ($p_{+}$ the number of positive $\Lambda_{i}$; for subset sum on the positive orthant this is $[\lambda_{(1)}, \lambda_{(2)}]$).
Bisection on the counts of §6 tests $\sigma = 0$ first when the bracket contains it (the sign of $\lambda_{\min}$ is what matters most), takes geometric midpoints while the bracket spans more than a factor of two, and stops at $\mathrm{tolerance}\cdot\max(\lvert\lambda\rvert, d_{\max})$: relative accuracy, with the diagonal scale as the floor near zero.
It takes 28 to 50 steps in all our tests.
On the graded subset-sum problems the counts give $\lambda_{\min}$ to a relative $10^{-16}$, and inverse iteration through the shifted bordered system gives the eigenvector componentwise to $3\times 10^{-16}$ (checked against the secular form $(\mathbf{D} - \lambda)^{-1}\mathbf{s}$), where a dense eigensolver resolves $\lambda_{\min}$ only to $\varepsilon\lVert\mathbf{A}\rVert\approx 10^{9}$.
At the wall of subset sum's negative branch, $(1 + v_{\boldsymbol{\lambda}}^{(k)})\lambda_{k} + s_{k}^{2} = 0$ with $v_{\boldsymbol{\lambda}}^{(k)} = \sum_{j\neq k}s_{j}^{2}/\lambda_{j}$, the count changes exactly between $\lambda_{1} = \lambda_{1}^{\ast}(1\mp 10^{-11})$.
Inverse iteration keeps its last iterate: its residuals sit at the $\varepsilon\lVert\mathbf{A}\rVert$ floor of `applyA` on graded problems and cannot rank the iterates, and choosing by residual once cost four digits.
Two trivial structures are separate: no factored part ($\lambda = \min_{i} d_{i}$, $\mathbf{w} = \boldsymbol{\delta}_{i}$; with pairs only, the minimum of $\mathbf{D}_{T}$ with $\mathbf{T}^{-\dagger}\boldsymbol{\delta}_{i}$) and no diagonal ($\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\dagger}$ through the thin decomposition of $\mathbf{U}$ from its Gram matrix; zero is an eigenvalue when the rank is below $n$).

**Accelerated bisection where every count refactors** (2026-11-20).
Where $\mathbf{P} - \sigma$ must be factored at every shift (components larger than pairs), bisection is accelerated by Rayleigh quotient iteration: every factorization serves twice, its count moving the bracket and a solve with it, $\mathbf{y} = (\mathbf{A} - \sigma)^{-1}\mathbf{w}$, giving the next vector and the next shift, the Rayleigh quotient $\rho = \sigma + \mathrm{Re}(\mathbf{y}^{\dagger}\mathbf{w})/\lVert\mathbf{y}\rVert^{2}$ of $\mathbf{y}$, which comes from the structured solve since $(\mathbf{A} - \sigma)\mathbf{y} = \mathbf{w}$, never from a product with $\mathbf{A}$.
$\rho$ is the next shift when it lies inside the bracket, the bisection point otherwise; once it settles, two counts at $\rho\mp\delta$, $2\delta$ within the resolution, close the bracket, and if either disagrees the search goes on from the bracket they leave.
The certificate is bisection's, and no new solver or shift policy is needed.
Measured: 13 to 17 factorizations instead of 54 (chains and random maps, $m = 10^{4}$), with $\lambda_{\min}$ within $10^{-16}\lVert\mathbf{A}\rVert$ of the exact value on 72 sparse-coupled instances (real and complex, three shifts each); near $\lambda_{\min}$ the shifts converge cubically ($10^{-3}$, $3\times 10^{-6}$, $10^{-14}$, then the two counts).
On the shift-invariant paths the same acceleration was measured and not adopted: it cuts the counts from 14 to 46 to 6 or 7, but a count there is a bordered system of $O(nr^{2})$, about the cost of the solve it adds, so the time barely moves (226 against 177 ms on L0 at $10^{6}$, 815 against 822 ms on $10^{6}$ pairs), and it moved results where bit-identity was then promised; measured again under certificates to rounding on 2026-11-28, it ran 0.84 to 1.73 times as fast as the bisection, and stays unadopted on the CPU (§9's levers).
This replaced the plan of the 2026-11-20 discussion, block shift-invert Lanczos with one factorization certified below $\lambda_{\min}$ (§12 keeps it for the photonic problems).

**`InertiaCount`** (2026-11-22): the definite check by counts alone, one or two counts at $\pm\mathtt{singularTolerance}\cdot d_{\max}$, with the status `:definite`, `:singular` or `:notConcave` and no eigenvector: the cheaper check when no wall direction is needed (a Lagrangian's evaluation slot that only needs its label, §10).
Its verdicts agree with `DirectEigen`'s on the precision suite (graded subset sum at $\kappa = 0.5$ and 1 with multipliers 1 and $10^{-6}$, with and without an auxiliary block; the wall of the negative branch at $\delta = \pm 10^{-3}$, $\pm 10^{-9}$ and 0; coupled components, definite and not) wherever $\lambda_{\min}$ is clear of the window by more than `DirectEigen`'s resolution.
Measured at $n = 10^{6}$: 6.5 to 72 times faster than `DirectEigen` (§10's table).

**Cost.** $O(np^{2})$ for each bordered system ($p$ the compressed rank) plus $(\lvert S\rvert + p)^{3}$ on the host.
At $n = 10^{6}$, $r = 3$, Float64 (2026-11-17): `solve` 0.1 s, `solve` with four wall sources 0.2 s, against 6 ms for one product with $\mathbf{A}$; all of it scales linearly in $n$.
The direct `definiteCheck` takes about 0.5 s on graded subset-sum Lagrangians at $n = 10^{6}$ (4 to 8 s before the counts came from Bunch–Kaufman, §9); with $10^{6}$ pairs `solve` takes about 0.16 s and `definiteCheck` 0.53 s; with larger components, $4\times 10^{5}$ coordinates in chains of 4 solve in 0.10 s and check in 1.35 s, and $3\times 10^{5}$ coordinates of random maps in 0.08 s and 0.55 s.
§9 has the current numbers.

**How the code is organized.**
`solve`, `solve!` and the definite checks dispatch on the method; every entry point checks its outputs (`_checkSolution`, `_checkUnaliased`: the outputs must not share memory with each other, with $\mathbf{W}$, or with the parts of $q$ read as right-hand sides) and runs on the quadratic's device through `_intoCallerArrays`, which writes into the caller's arrays when they live there and otherwise into arrays on the quadratic's device, copied over afterwards with a warning.
The direct methods build one `_ShiftedSystems` per call: what does not depend on the shift is computed once (`_compress`: the diagonal as a real vector and the factored part with its parallel columns collapsed, `_collapseParallelColumns` and `_collapseGroup`, and its cores compressed, per group and per core component, `_coreDecomposition` and `_coreComponents`; the scales $\lVert\mathbf{A}\rVert$ and $d_{\max}$; with couplings the pairs' eigendecompositions and the groups' rows rotated on the pairs, §5), and `_shifted` gives the structure at a shift: the factorization of $\mathbf{P} - \sigma$ (nothing without couplings, the shift-invariant one for pairs only), the compression in its factor basis, and the shift its bordered systems take.
From a structure, `_borderedSystem` forms $\mathbf{B}$ (`_threshold` decides $S$, `_factorRows` and `_localRows` bring $\mathbf{U}_{S}$ to the host, `_weightedGram` forms $\mathbf{U}_{\bar{S}}^{\dagger}(\mathbf{D}_{\bar{S}} - \sigma)^{-1}\mathbf{U}_{\bar{S}}$ group pair by group pair, zero for disjoint supports), `_equilibration` scales it by powers of two, `_inertiaCount` counts, and `_borderedSolve!` solves, with the offsets $\boldsymbol{\beta}$ for `solve(q)`; `_shiftedSolve!` wraps it with the maps of the factor basis (`_transform!`, §5).
A direct solve is `_directSetup` (the shared part, at $\sigma = 0$: a `_DirectSetup` with the shifted systems, the factorization and compression, the partition and the bordered system) and `_directSolve!` per right-hand side, with refinement from `_solveErrors!`; `_solve!` runs one or both right-hand sides from one setup, and `_solveKeepingSetup!` hands the setup to a caller that keeps it (a Lagrangian's evaluation slot, §10).
`_ShiftedSystems(systems, method, workspace)` starts a later direct call at the same quadratic from an earlier call's systems (their pairs, groups on the pairs and scales, and the factorization and compression where they hold at every shift), with results bit for bit those of a fresh start.
`_energySplit!`, `_energyParts` and `_splitSolve!` read $\mathbf{A}^{-1}$ through given columns for the Hessian (§10).
`_definiteCheck` for `DirectEigen` takes the trivial structures first (`_diagonalEigen`, `_factoredEigen`), then the bracket (`_bracket`, with `_kthSmallest`, masked minima that run on the device), bisection on `_countBelow` (`_bisectionPoint`, or `_acceleratedBisection` where every count refactors, widening a bound that a count refutes with `_widen`), and `_inverseIteration` through the shifted bordered system just below the bracket; the iterates alternate between two workspace arrays (`_otherIterate`).
`InertiaCount` is one or two `_countBelow` calls on the same `_ShiftedSystems`; every path that builds one refuses non-finite data first (`_checkFinite`), since a NaN makes the counts meaningless and the bisection endless.
Every array of size $n$ a method fills comes from a `Workspace` (§9), and what a call returns is always a new array.

## 7. Iterative methods: conjugate gradients and preconditioned Lanczos

Decisions of the fifth and sixth design discussions (2026-11-17).
The code is `src/solve.jl`, with the direct methods of §6.

The iterative methods touch $\mathbf{A}$ only through `applyA!`, the hook for rule parts (§11), and use the structure only in their preconditioners.
They return the results of §6, without the direct methods' counts.

**Conjugate gradients** have three outcomes: `:converged` (not a certificate of definiteness: conjugate gradients can converge on an indefinite $\mathbf{A}$), `:negativeCurvature` with the direction, a free candidate wall source, and `:maxIterations` (ambiguous).
The columns of $\mathbf{W}$ run independently, with one product for the whole block per iteration.
With the $\lvert\mathbf{D}\rvert$ preconditioner and $\mathbf{D}\succ 0$, rank 2 converges in 3 iterations, as $r + 1$ predicts; with couplings the preconditioner is $\mathbf{T}^{-\dagger}\lvert\mathbf{D}_{T}\rvert^{-1}\mathbf{T}^{-1}$ at $\sigma = 0$ (the absolute-value preconditioner of Gill, Murray, Ponceleón and Saunders).
`solve(q)` by conjugate gradients forms $\mathbf{b} - \mathbf{U}\mathbf{C}\boldsymbol{\beta}$ explicitly and so loses the precision that the factored offset keeps at $\kappa\approx 1$; the reported residual is computed in the factored form.

**Preconditioned Lanczos: the reliable iterative definiteness check.**
Decision of the sixth design discussion (2026-11-17): the iterative check must be reliable, and the structure is enough to make preconditioned Lanczos so.
For a shift $\sigma$ and a preconditioner $\mathbf{M}_{\sigma}\succ 0$, block Lanczos with full reorthogonalization runs on

```math
  \mathbf{N}_{\sigma} = \mathbf{M}_{\sigma}^{-1/2}(\mathbf{A} - \sigma)\mathbf{M}_{\sigma}^{-1/2},
```

its lowest Ritz vector $\tilde{\mathbf{x}}$ gives $\mathbf{x} = \mathbf{M}_{\sigma}^{-1/2}\tilde{\mathbf{x}}$, the shift moves to the Rayleigh quotient of $\mathbf{A}$ at $\mathbf{x}$, which is $\sigma + \theta_{1}/\lVert\mathbf{x}\rVert^{2}$ since $\mathbf{x}^{\dagger}(\mathbf{A} - \sigma)\mathbf{x} = \tilde{\mathbf{x}}^{\dagger}\mathbf{N}_{\sigma}\tilde{\mathbf{x}} = \theta_{1}$, and Lanczos restarts from the lowest Ritz vectors (after Morgan and Scott 1993).
Its algorithm, with the proofs it rests on, is in `supportingMaterial.tex` (Sylvester's law of inertia and Haynsworth's inertia additivity).
Four facts make it reliable, and a fifth says what is reported:

- **The preconditioner changes the speed, never the answer.** By Sylvester's law of inertia, $\mathbf{N}_{\sigma}$ has as many negative eigenvalues as $\mathbf{A} - \sigma$ and the same null vectors (mapped by $\mathbf{M}_{\sigma}^{1/2}$), for any $\mathbf{M}_{\sigma}\succ 0$.
- **Monotone from above, with $\lambda_{\min}$ the only fixed point.** Outside the confirming runs, the restart block contains the previous $\mathbf{x}$, whose quotient is $\sigma$, so the next lowest Ritz value is $\leq 0$ and the shifts decrease; they stay $\geq\lambda_{\min}$ (Rayleigh quotients; computed through the Krylov basis they can undershoot it by their rounding, see the last point); a shift stops decreasing only where $\mathbf{N}_{\sigma}$ has no negative eigenvalue, which by the first fact is $\sigma = \lambda_{\min}$.
  Near it the update is like Rayleigh quotient iteration, quadratic.
- **Convergence is confirmed, not assumed.** A small residual $\lVert\mathbf{A}\mathbf{x} - \lambda\mathbf{x}\rVert$ proves only that $\mathbf{x}$ is *an* eigenvector.
  The first version stopped there and, on a decoupled bottom cluster, returned a higher member in 2 of 818 stress cases.
  Convergence now also requires a confirming run from the current vector and fresh random directions, carried to invariance (or the dimension cap), at $\sigma - \max(\tau, 100\varepsilon)\lVert\mathbf{A}\rVert$, that finds no negative eigenvalue of $\mathbf{N}$: by the first fact nothing then lies below that shift.
  A second version ran it at $\sigma$ and accepted any decrease below $\max(\tau, 100\varepsilon)\lVert\mathbf{A}\rVert$.
  Warm-started exactly on a higher eigenvector of a subset-sum Lagrangian, its run found $\theta_{1}\approx -1$, which the congruence mapped to such a decrease (the mapped vector sits where $\lvert d_{i} - \sigma\rvert$ is small), and it returned that eigenvalue in 9 of 540 such starts (eigenvectors 2 to 30 of 18 instances, block sizes 1 and 2).
  Run as an inertia test it returns $\lambda_{\min}$ in all 540, and in the stress and adversarial cases below, with the same or fewer products except one decoupled cluster (61 to 100).
  Invariance is detected explicitly (a new block that vanishes to the rounding level), since the SVQB normalization would otherwise turn rounding noise into unit vectors.
  The confirming shift and the run's other targets are in the problem's precision (2026-11-28): the tolerance fields are Float64, and a Float32 problem had confirmed in Float64, returning $\lambda$, $\mathbf{w}$ and the bracket in Float64, which on a GPU would run the longest run in double precision; its results move within Float32's rounding.
- **No stall below rounding.** In exact arithmetic a run that finds no decrease ($\theta_1 \geq 0$) is impossible: the start block contains $\mathbf{x}$, whose pencil quotient is $0$.
  In floating point it happens once the shift has reached what products with $\mathbf{A}$ resolve, and restarting would regenerate the same subspace; with a tolerance below that level (e.g. $10^{-18}$) the loop restarted, and moved the shift by rounding noise, until `maxIterations`.
  A run with $\lambda_{\text{next}} \geq \sigma$ therefore goes straight to the confirming run, which at $\sigma - \max(\tau, 100\varepsilon)\lVert\mathbf{A}\rVert$ finds nothing below; if the returned vector's final residual misses the tolerance the status is `:stagnated` ($\lambda_{\min}$ to rounding, tolerance out of reach).
  The rule is "no decrease", not "decrease below $\varepsilon\lVert\mathbf{A}\rVert$": on graded subset-sum Lagrangians the shift moves by less than $\varepsilon\lVert\mathbf{A}\rVert$ per run while the vector still improves (at $\kappa = 0.5$, $\tau = 10^{-16}$ is reached after 9 runs whose decreases are all below $100\varepsilon\lVert\mathbf{A}\rVert$).
- **The reported eigenvalue is the Rayleigh quotient of $\mathbf{w}$.** The shifts $\sigma + \theta_{1}/\lVert\mathbf{x}\rVert^{2}$ are the Rayleigh quotients of the iterates in exact arithmetic, but they are computed through the Krylov basis, whose vectors have large components along the factored directions, so they round at $\varepsilon\lVert\mathbf{A}\rVert$ (at most $4\thinspace \varepsilon\lVert\mathbf{A}\rVert$ measured on subset-sum Lagrangians, up to $124\thinspace \varepsilon\lVert\mathbf{A}\rVert$ on one clustered test matrix).
  They steer the iteration; $\lambda$ is reported as the quotient of the returned $\mathbf{w}$, from a product with $\mathbf{w}$, and the confirming residual of each candidate is measured against its own quotient.
  On one graded subset-sum Lagrangian at each of $\kappa = 0.5$ and $1$, for eigenvalues of order one, the reported shift had been off the quotient of its own vector by up to $4\times 10^{-4}$ and $3.5\times 10^{7}$ in absolute terms (about $0.1$ and $0.01\thinspace \varepsilon\lVert\mathbf{A}\rVert$, with $\lVert\mathbf{A}\rVert\approx 1.4\times 10^{13}$ and $1.9\times 10^{25}$).
  $\lambda$ is now that quotient to the rounding of one product: for unit $\mathbf{w}$, within a small multiple of $\varepsilon\left(\lvert\mathbf{w}\rvert^{\dagger}\lvert\mathbf{D}\rvert\lvert\mathbf{w}\rvert + \lVert\mathbf{C}\rVert\thinspace \lVert\lvert\mathbf{U}\rvert^{\dagger}\lvert\mathbf{w}\rvert\rVert\left(\lVert\mathbf{U}^{\dagger}\mathbf{w}\rVert + \varepsilon\lVert\lvert\mathbf{U}\rvert^{\dagger}\lvert\mathbf{w}\rvert\rVert\right)\right)$ (at most 1.8 on 90 graded subset-sum runs, and the test allows 10; it grows with the length of the sums in the worst case, up to 15 measured at $n = 10^{5}$ to $10^{6}$), which near the wall, where $\mathbf{U}^{\dagger}\mathbf{w}$ is small, is far below $\varepsilon\lVert\mathbf{A}\rVert$.
  At $\kappa = 0.5$ and $\tau = 10^{-16}$ it agrees with the direct method to $5\times 10^{-22}\lVert\mathbf{A}\rVert$ instead of $6\times 10^{-19}\lVert\mathbf{A}\rVert$; at the default tolerance both agree to $1.7\times 10^{-14}\lVert\mathbf{A}\rVert$, limited by the vector.
  For the same reason a confirmed fixed point whose final residual meets the tolerance is reported `:converged`: the in-loop residual, taken against the shift and through $\mathbf{M}_{\sigma}$, has its own rounding floor (at $\kappa = 1$ and $\tau = 10^{-18}$ it had reported `:stagnated` with a final residual of $1.7\times 10^{-26}$).
  Keeping the previous vector whenever a run finds no decrease was tried and dropped: at that level the quotients cannot rank two vectors, while the newer one comes from the larger space; on a diagonal-plus-rank-3 test matrix with outlying eigenvalues ($n = 60$) it had the residual $6\times 10^{-17}$ against $2\times 10^{-15}$, and the variant stagnated at $\tau = 10^{-16}$ where the loop converges.

The structure enters through $\mathbf{M}_{\sigma} = \lvert\mathbf{D} - \sigma\rvert$ (entries floored at $\sqrt{\varepsilon}\thinspace d_{\max}$): then $\mathbf{N}_{\sigma} = \mathrm{sign}(\mathbf{D} - \sigma) + (\text{rank } r)$ has at most $2r + 2$ distinct eigenvalues, and each Lanczos run terminates within $2r + 2$ steps whatever the shift.
For subset sum on the positive orthant $\mathbf{N}_{\sigma} = \mathbf{I} + \mathbf{s}_{\sigma}\mathbf{s}_{\sigma}^{\intercal}$, $\mathbf{s}_{\sigma} = \mathbf{M}_{\sigma}^{-1/2}\mathbf{s}$ (two steps), on the negative branch four.
With couplings the congruence is $\mathbf{F}_{\sigma} = \mathbf{T}^{-\dagger}\max(\lvert\mathbf{D}_{T}\rvert, \text{floor})^{-1/2}$ at every shift, with $\mathbf{N}_{\sigma} = \mathbf{F}_{\sigma}^{\dagger}(\mathbf{A} - \sigma)\mathbf{F}_{\sigma} = \mathrm{sign}(\mathbf{D}_{T}) + (\text{rank } r)$, so runs still terminate within $2r + 2$ products; on pairs it is spectral, and on larger components, wherever $\mathbf{P} - \sigma$ is indefinite, it differs from the spectral congruence $\mathbf{G}$ by a hyperbolic factor ($\mathbf{F}_{\sigma} = \mathbf{G}\mathbf{V}$ with $\mathbf{V}^{\dagger}\mathbf{J}\mathbf{V} = \mathbf{J}$, $\mathbf{J} = \mathrm{sign}(\mathbf{D}_{T})$; unitary only when $\mathbf{P} - \sigma\succ 0$), which costs 5 to 27% more products on chains of five coordinates and 34 to 63% on random sparse components, with the same $\lambda$; it never failed to converge.
Measured on subset-sum Lagrangians ($n = 40$, block size 2, including the confirming run): 11 to 13 products at $\kappa = 0.5$ and $1$, 30 to 50 at $\kappa = 0.25$ (where the multipliers and weights are closer in scale and the floor matters), on both sides of the wall.
With $\mathbf{M} = \mathbf{I}$ the pencil is $\mathbf{A} - \sigma$ itself and the method is restarted block Lanczos on $\mathbf{A}$: its Krylov space deflates isolated outliers, which a three-term recurrence cannot, but nothing helps a diagonal that spans eight orders.
Stress test: 818 cases (random, PSD wall, repeated, indefinite and Lagrangian families, complex versions, subset sum at three $\kappa$ on both branches and at the wall, zero diagonal entries, no diagonal, $n = 2$), 480 adversarial ones (warm starts exactly on an eigenvector of a higher eigenvalue with one column per block, exactly repeated minima, decoupled clusters $10^{-9}$ wide, unpreconditioned, Double64) and the 540 warm starts above: $\lambda_{\min}$ every time.
The limit it shares with every method built on products: on graded problems `applyA` is accurate only to $\varepsilon\lVert\mathbf{A}\rVert$ in norm, so the residual $\lVert\mathbf{A}\mathbf{w} - \lambda\mathbf{w}\rVert$, and with it the certified accuracy of the iterative $\lambda_{\min}$, is $\mathrm{tolerance}\cdot\lVert\mathbf{A}\rVert$ and no better.
The reported quotient is often far closer (above), but certified relative accuracy needs the structure inside the solve, as in the direct method, not just the preconditioner.

**Measured and dropped: LOBPCG and filtered subspace iteration** (2026-11-17).
Both were implemented and compared by the products with $\mathbf{A}$ needed to reach $\lVert\mathbf{A}\mathbf{w} - \lambda\mathbf{w}\rVert\leq 10^{-10}\lVert\mathbf{A}\rVert$ ($n = 200$; block size 2 for Lanczos, confirming run included, 4 for the others; m: not converged in 2000 outer iterations):

| family | Lanczos, $\lvert\mathbf{D} - \sigma\rvert$ | Lanczos | LOBPCG, $\lvert\mathbf{D}\rvert$ | LOBPCG | window, deg 8 | exp, 400/120 |
|---|---|---|---|---|---|---|
| random ($\lVert\mathbf{A}\rVert = 1960$, outliers) | **93** | 404 | m | m | m | m |
| PSD wall ($\lambda_{\min} = 10^{-8}$) | 93 | m | **25** | m | m | m |
| repeated | 21 | 22 | **17** | **17** | 1045 | 5325 |
| indefinite | 31 | 58 | 65 | **25** | 109 | 482 |
| $\mathbf{A}_{\boldsymbol{\lambda}}$ ($\lVert\mathbf{A}\rVert = 7\times 10^{7}$) | 48 | 76 | **25** | 73 | m | m |
| cluster of 4 within $10^{-6}$, cold / warm | **54 / 25** | 108 / 92 | 61 / 37 | 73 / 45 | 1837 / 1405 | 5809 / 3873 |

Preconditioned Lanczos with $\lvert\mathbf{D} - \sigma\rvert$ was the only method that converged everywhere.
Where LOBPCG converged it was 1.2 to 2 times cheaper, and 3.7 times at the PSD wall (25 against 93 products), which does not justify keeping a second, unreliable method; both were removed.
What was learned, for the photonics port:

- LOBPCG's three-term recurrence keeps no memory of isolated outliers, which the factored part creates; with a bottom gap $g$ and spread $\Delta$ it converges like $1 - 2\sqrt{g/\Delta}$ per iteration (checked: iterations $\approx 20\sqrt{\Delta/g}$ to $10^{-10}$), while a Krylov space deflates the outliers.
- Polynomial filters fail for the same reason: no moderate degree separates gaps of $10^{-3}$ on an interval of width $10^{3}$ to $10^{7}$.
  Between the two, the Chebyshev window (Zhou, Saad, Tiago and Chelikowsky 2006) beats $e^{-s\mathbf{A}}$: for degree $m$ the exponential damps by $e^{-\text{scale}\cdot g}$ with scale $\lesssim m^{2}/\ln(1/\varepsilon)$, the window grows like $e^{2m\sqrt{g}}$, and the window wins whenever $m\sqrt{g} < 2\ln(1/\varepsilon)$.
  The exponential filter's cautions held: Chebyshev series with Clenshaw (coefficients $(-1)^{k}\thinspace 2e^{-a}I_{k}(a)$ from Miller's recurrence), not Taylor with Horner; subspace iteration, not Jacobi–Davidson.
- A warm start from the cluster subspace saved 20 to 50% for every method.

**Cost.** Lanczos at $n = 10^{6}$: about 0.4 s uncoupled; with $10^{6}$ pairs 1.3 s; on chains of 4 at $4\times 10^{5}$ coordinates 4.1 s and on random maps at $3\times 10^{5}$ 2.7 s, where every outer iteration factors $\mathbf{P} - \sigma$ anew (§9).

**How the code is organized.**
Conjugate gradients share `_cgSetup` (the norm and the preconditioner, `_diagonalPreconditioner`) between the right-hand sides of `_solveBoth!`; their right-hand side (`_stationaryRightHandSide!`) forms $\mathbf{b} - \mathbf{U}\mathbf{C}\boldsymbol{\beta}$ explicitly, and `_residuals` measures the result against it.
`PreconditionedLanczos` builds its start (`_startBlock`: the warm start when given, filled with random vectors from `_randomBlock`, drawn in Float64 so that every precision sees the same numbers), its congruence (`_scaled`, a `_Congruence` struct: the diagonal $\mathbf{M}^{-1/2}$ without couplings, $\mathbf{F}_{\sigma}$ with them, `_fromTilde` for the maps), and runs `_lanczosRun` on `_applyN` (one product with $\mathbf{A}$ per column; `_shiftedInFactorBasis` in the coupled case) with SVQB orthonormalization (`_orthonormalize`, twice; `_dependenceThreshold` is a precision constant, not a tolerance) and `_rayleighRitz` on the host; the basis grows in a workspace buffer by doubling (`_appendColumns`), and an exhaustive (confirming) run forms its lowest Ritz pair once, at its return, where it had formed it at every step without reading it (`_lowestRitzPair`, 2026-11-28).
The certificates come from `_eigenResidual` and `_rayleighQuotient`, and the column norms and inner products from `_columnNorms` and `_columnDots`, one transfer to the host each.
The Hessian's conjugate gradients (`_quadratureSolve!`, §10) share `_cgSetup` and the preconditioner with `_cgSolve!` (`_precondition!`, `_preconditionedEltype`), multiply only the block of their active columns (`_leaveBlock!`, `_blockColumns`, and the `capacity` of `_precondition!` and `_transform!`), and take the Gauss–Radau node from `_preconditionedBound` (`_preconditionedEstimate`, `_generalizedCount`), which counts with the direct methods' compression and bordered system (§6).

## 8. Linear algebra pipelines

Decisions of the fourth design discussion (2026-11-17), with the LAPACK route of 2026-11-20.
The code is `src/linalg/` (`backends.jl` for the interface and its dispatch, one file per backend) and the Rust bridge in `rust/` (`rust/src/lib.rs`), built by `deps/build.jl`.

Structure comes first: the quadratic type keeps diagonal, factored and pointwise parts apart, so the dense work is $r\times n$ products and small factorizations.
That remaining work goes through one interface (`multiply!`, `innerProduct`, `solveLU`, `choleskySolve`, `isPositiveDefinite`, `hermitianEigen`, `hermitianInertia`, and the internal `_amdOrder` for the sparse orderings) with four implementations, chosen by `linearAlgebraBackend` from the array and element types:

- **`FaerBackend`**, the default for CPU arrays of Float32, Float64, ComplexF32 and ComplexF64.
  The Rust library wraps faer behind a C ABI: products (with conjugation flags), LU with partial pivoting, Cholesky, the self-adjoint eigendecomposition, the $\mathbf{L}\mathbf{B}\mathbf{L}^{\intercal}$ factorization with faer's default pivoting (`PartialDiag`: Bunch–Kaufman's partial pivoting that also searches the rest of the diagonal; only $\mathbf{B}$ is returned, for the inertia) and the approximate minimum degree ordering.
  Arrays and strided views pass as pointer, shape and strides, without copies; an adjoint is the same data with swapped strides and the conjugation flag.
  Only the products honour that flag: the factorizations read pointer and strides alone, so a complex adjoint is copied before it is factored (`_factorizable`; until 2026-11-28 it was factored as its transpose, and `solveLU(A', b)`, `choleskySolve` and `hermitianEigen` of a complex adjoint were wrong).
  faer runs sequentially (no thread pool), so results are reproducible run to run.
  Rust panics are caught and returned as status codes.
- **`LapackBackend`** (2026-11-20), the same routines for the same types through Julia's LinearAlgebra: BLAS for the products and LAPACK's `getrf`, `potrf`, `syevr`/`heevr` and `sytrf`/`hetrf`, behind libblastrampoline (OpenBLAS by default, MKL when MKL.jl is loaded), with SuiteSparse's AMD for the orderings (it returned faer's orderings on every pattern tried; faer's AMD is a port of it).
  It is a parallel route, chosen process-wide with `setCPUBackend!` or the environment variable `QUADRATICS_CPU_BACKEND=lapack`, kept for two reasons: to compare the full stack on real problems, and an install with nothing to build, which matters for students (install Julia, add the package).
- **`DeviceBackend`**: GPU arrays.
  Products go through `mul!`, which the GPU packages implement with the vendor libraries (CUBLAS for CUDA).
  Factorizations are only needed for small systems, so they are copied to the host, solved there with the backend that suits the element type, and copied back.
- **`JuliaBackend`**: everything else, in particular the two high-precision tiers, double-double (`Double64` from DoubleFloats.jl, about 32 digits) and BigFloat: plain loops, independent of faer and of LinearAlgebra's factorizations, so that it is a reference.
  Products are the triple loop, `solveLU` is LU with partial pivoting, `choleskySolve` is $\mathbf{L}\mathbf{L}^{\dagger}$ with substitution, `hermitianInertia` is Bunch–Kaufman with partial pivoting (Bunch and Kaufman 1977), and `hermitianEigen` is the cyclic Jacobi method: each rotation removes the phase of $a_{pq}$, then diagonalizes the real $2\times 2$ block with $t = \tan\theta$ the smaller root of $t^{2} + 2\tau t - 1 = 0$, $\tau = (a_{qq} - a_{pp})/(2|a_{pq}|)$, skipping pairs with $|a_{pq}|\leq\varepsilon\sqrt{|a_{pp}a_{qq}|}$ (Demmel and Veselić's relative criterion, which keeps small eigenvalues accurate relative to their own size, as needed near the PSD wall; the square roots are taken apart where the product overflows, which until 2026-11-28 made the test infinite and skipped every pair), and sweeping until a sweep makes no rotation.
  The phase is computed as $\mathrm{cis}(\arg a_{pq})$, so that it has unit modulus even when $a_{pq}$ is subnormal; computing it as $a_{pq}/|a_{pq}|$ lost orthogonality for $100\times 100$ ComplexF32 matrices at the PSD wall.

Conventions shared by all: Cholesky and the eigendecomposition read only the lower triangle; eigenvalues are returned in nondecreasing order, so the first eigenpair is the one needed at the PSD wall; an exactly zero pivot, a non-finite solution and an indefinite input throw `SingularException` and `PosDefException` (faer does not report singular LU factors, so its `solveLU` checks for non-finite entries; with an empty right-hand side it factors nothing and does not throw, where the others do, an inconsistency left in `docs/plans/review.md`); `multiply!(C, A, B, α, β)` copies an operand that aliases `C` before it writes anything (`_unaliased`, in every backend; faer scaled $\mathbf{C}$ by $\beta$ first until 2026-11-28).
Every backend also accepts an explicit first argument, `multiply(JuliaBackend(), A, B)`, so the pipelines can be compared on the same input; the tests do this for every routine, and use the BigFloat pipeline to check that Float64 solves are off by about $\mathrm{cond}(\mathbf{A})\thinspace \varepsilon$ and no more.

**Precision tiers.** Float64 (faer), double-double (pure Julia), BigFloat (pure Julia).
Double-double is the practical middle tier for grounding tests: at $n = 100$ a Jacobi eigendecomposition takes about 0.3 s (real) or 1.4 s (complex), against 10 s in BigFloat, and LU takes milliseconds.
On the $12\times 12$ Hilbert matrix (cond $\approx 1.7\times 10^{16}$), Float64 LU has relative error $3\times 10^{-2}$ and double-double $2\times 10^{-18}$.
faer's own double-double type (`fx128`) would have been the faster route, but it is unusable in faer 0.24.4: its matrix-multiply kernels `panic!()` for non-native types outside `cfg(test)` builds, so products, LU and eigendecompositions fail once they block.
With that guard removed, real `fx128` was accurate in our tests but `cx128` dropped to f64 accuracy.
Revisit when faer fixes this; until then double-double never takes the faer route.

**Two CPU routes, compared** (2026-11-20).
Measured (one thread, the sizes this code uses): the factorizations are within ±20% of each other from $k = 10$ to 1000; faer is 1.2 to 1.5 times faster on tall products with several columns ($\mathbf{U}^{\dagger}\mathbf{X}$ at $n = 10^{6}$) and OpenBLAS 1.3 to 1.6 times faster on matrix-vector products; the pure-Julia references are 3 to 20 times slower than either from $k\approx 40$.
Against BigFloat the two are indistinguishable: Bunch–Kaufman counts exact once an eigenvalue is $10^{-15}\lVert\mathbf{A}\rVert$ from zero (all three implementations); eigenvalues of graded matrices accurate to $2\times 10^{-13}$ relative with the large entries first and lost (10% relative) with the small entries first, for both, since both are QR-type methods (the Jacobi reference kept $10^{-3}$ to $2\times 10^{-2}$ there); LU backward errors of $10^{-16}$.
On the full stack (`experiments/backends.jl`, the two alternating call by call; `results/backends-openblas-7fba64d.txt` and `backends-mkl-7fba64d.txt`) the solver calls of level one took 0.91 to 1.30 times faer's time on OpenBLAS, mostly within 10%, the worst the direct `definiteCheck` on $10^{6}$ pairs, and 0.82 to 1.12 times on MKL, faster where dense factorizations dominate (graded L0's bordered systems of order ~1000, chains' `definiteCheck` and Lanczos).
They agree: the default test tier passes on either, and the results of the bit-identity harness agree to rounding (`bitIdentity.jl backends`, by element type; relative differences, eigenvectors up to phase): the quadratic operations and the direct methods within $8\times 10^{-15}$ in Float64 and $6\times 10^{-15}$ in ComplexF64 ($1.5\times 10^{-14}$ for one trace inner product) and $4\times 10^{-6}$ in Float32; conjugate gradients within $5\times 10^{-13}$, $3\times 10^{-11}$ unpreconditioned where the two stop an iteration apart, and $6\times 10^{-6}$ in Float32; Lanczos within $10^{-8}$, and $6\times 10^{-4}$ in Float32, where its tolerance on the residual is $\varepsilon^{2/3}\approx 2\times 10^{-5}$.
The rest is discrete, or not determined by the problem:

- counts: Lanczos's products, by 1 to 3 in most results and up to 12, and its outer iterations by one; one iteration more or fewer of conjugate gradients, or of refinement in `solve`; 14 steps of the accelerated bisection against 9 in one direct `definiteCheck` (the same $\lambda$ to two ulps); `negativeCount` of exactly singular matrices, which counts rounding noise either way;
- two statuses in Float32: `solve(q, W)` on graded $\kappa = 1$ with the auxiliary block ($\min\lvert\lambda\rvert/\lVert\mathbf{A}\rVert \approx 3\times 10^{-26}$) is `singular` on faer, after one refinement step, and `converged` on LAPACK (the same factorization error); a warm-started Lanczos run on `sparse coupled, shift 8` is `converged` on faer and `stagnated` on LAPACK;
- Lanczos's eigenpairs where products with $\mathbf{A}$ cannot resolve them, with the same status on both: graded $\kappa = 0.5$ and 1, whose two smallest eigenvalues lie within $4\times 10^{-14}\lVert\mathbf{A}\rVert$ of zero and at most $4.4\times 10^{-15}\lVert\mathbf{A}\rVert$ apart, and $\mathbf{A} = 0$, where every vector is an eigenvector.

The costs of keeping two: new routines are written for both, built on the shared primitives where possible; a nightly CI job runs the default tier on LAPACK; BLAS reads only matrices with unit stride down their columns, so other operands are copied (and counted: the solvers' own calls need none, which a test checks with LAPACK selected, along with no call to faer); and BLAS's thread count is process-wide, one thread when Julia threads run several computations.
Of these, the strides and the threads may decide in faer's favour in the long run; the route is parked until real problems are benchmarked.

**How the code is organized.**
`linearAlgebraBackend(A...)` picks the backend from the arrays and element types (`src/linalg/backends.jl`), and each public routine without a backend argument dispatches on it; the CPU choice is a process-wide setting (`setCPUBackend!`, read from the environment at load).
The checks every backend shares (`_checkProduct`, `_checkSquare`, `_checkRightHandSide`, `_checkSameSize`) and the small helpers (`_blockInertia`, which reads the inertia off a block diagonal with $1\times 1$ and $2\times 2$ blocks; `_hermitianFromLower`; `_bunchKaufmanα`) live there too.
`faer.jl` passes `_FaerView`s (pointer, shape, strides, conjugation) through `ccall`s generated for each of the four types and checks the status codes; `lapack.jl` copies non-strided operands for BLAS and counts the copies (`_blasCopies`, which the tests read); `device.jl` holds the device route and the copies between host and device (§9); `julia.jl` holds the reference algorithms, written for clarity over speed.

## 9. Performance, devices and reproducibility

Planned on 2026-11-20, once blocked quadratics and the factorization of the pointwise part were in place; three rounds of work followed the same day, the Lagrangian's needs on 2026-11-22, and the review of the split into a package on 2026-11-23.
The code is `src/workspace.jl` and `src/linalg/device.jl`; the harnesses are in the repository's `experiments/` (their README says how to run them), with their outputs in `experiments/results/`.
Evidence is marked as measured (Float64, one core, the best of several runs unless said), from the code (read, not timed), or estimate (to be checked).

**Ground rules.**

- **Precision before speed.** No change loosens a certificate or changes what a tolerance means.
  A change that moves results is checked against BigFloat on the precision suite (graded subset sum with and without an auxiliary block, diagonals $10^{12}$ apart, the factorization tests), and the size of the move is recorded.
- **Certificates to rounding** (decided 2026-11-23). A change may move results only within the precision of their element type: every certificate (the dual value, $\mathbf{R}$, $\lVert\mathbf{e}\rVert_{\infty}$, $\boldsymbol{\lambda}^{\intercal}\mathbf{e}$, residuals, eigenvalue brackets, factorization errors) stays within a small multiple of its type's $\varepsilon$ times its scale, and statuses and eigenvalue counts change only where the problem is within the method's resolution, the classification of §8's comparison of faer with LAPACK.
  Pure refactors stay bit for bit, which the bit-identity harness checks exactly, and a change that moves results records the size of its moves here.
  Until then the promise was bit-identity with `main` for quadratics with one block, or without couplings and with one factor group; the records below were made under it, and the levers it ruled out are open again (the end of this section).
- **No numerical caches inside a `Quadratic`**, the lesson of the stored eigenbasis (§5).
  Structure-only data (index plans, orderings, symbolic factorizations) may live with the structure; numerical reuse lives in explicit objects that a call or a dual step owns (`_ShiftedSystems`, workspaces, a Lagrangian's evaluation slots).
- **The GPU rules stay**: broadcasts, reductions and products, and JLArray tests with scalar indexing disabled.
  The host-only sparse engine (§5) is the one documented exception until there is a device factorization (cuDSS; the survey of engines at the end of this section).
- **The pure-Julia pipeline stays an independent reference** (§8): Double64 and BigFloat never take the machine-float path, nor faer, whose `fx128` is broken in 0.24.4.
- **Measure before and after**, with the harnesses below, and record the numbers here.

### Devices

Every array is a type parameter, and every operation is a broadcast, a reduction or a matrix product, with no scalar indexing; `adapt(CuArray, q)` moves a quadratic (Adapt.jl's `adapt`, reachable as `Quadratics.adapt`, with methods for every type here, a Lagrangian's families included).
The tests run every operation on JLArrays (GPUArrays' CPU-hosted reference backend) with scalar indexing disabled.
Products and inner products stay on the device; the small factorizations go to the host and back (§8).

**Arguments on another device** (2026-11-21).
All arrays of a quadratic live on one device, and an operation given an argument elsewhere copies it to the quadratic's device rather than failing: `evaluate`, `pair`, `hPair`, `hMul(!)`, `applyA(!)`, `solve` ($\mathbf{W}$), `definiteCheck` (the warm start) and `traceInner` (the second quadratic goes to the first's device).
Results live with the quadratic, and an in-place output elsewhere receives a copy.
The parts of something new meet on the GPU when some are there and others on the host: the parts of a `Quadratic` (couplings included), the $\mathbf{U}$, $\boldsymbol{\beta}$ and $\mathbf{C}$ of a `LowRank`, the sides of outer products, a `Lifted` array, the terms of `weightedSum`, a Lagrangian's families; `weightedSum!` brings its terms to the destination's device.
Each such copy crosses the bus on every call, so the operation warns the first time it makes one in a session (`maxlog = 1` per operation).
Before this, mismatches failed (an illegal pointer conversion, a kernel compilation error), or passed on JLArrays only because it is host memory underneath; the outer-product constructor, given a host side before a device side, broadcast device memory into a host array, which is scalar indexing on CUDA.
A Lagrangian copies the vectors its update functions and wall sources receive without a warning (`updateRepresentative!`, `addWallSource!`): small host vectors from a policy are the expected input there.

**How it works** (`src/linalg/device.jl`).
`_dataArray` finds the array that holds an array's data, through views, adjoints, reshapes and wrappers (and `Diagonal`, whose `parent` Julia 1.10 lacks); `_isOnDevice` asks whether it is a GPU array and `_sameDevice` whether two arrays live in the same place.
`_deviceArray(q)` is an array of a quadratic, which says where it lives (`nothing` for a quadratic without arrays, which works with any device).
`_matchDevice(like, X, operation, name)` is the entry check of the operations above: `X` itself when it is where `like` is, a copy there (`_copyToDeviceOf`, which moves host data as one `Array` and device data as one dense array, so views and wrappers move too) with a warning otherwise; for a quadratic the copy is `adapt` to `_adaptorOf(like)`, which rebuilds it there with its pointwise structure.
`_meetingArray(operation, parts...)` chooses where the parts of something new meet (the first part on a GPU, or the first of all), collecting the arrays of every part with `_collectArrays!`, and `_movedTo` moves a part there without a warning (the caller gives one).
`_warnDeviceCopy` is the single warning, with an id per operation so that `maxlog = 1` counts per operation.
`_onDeviceOf`, `_readableOn`, `_onHost` and `_indexSet` are the host–device copies of the small factorizations and of the sparse engine's index sets (a range when the indices are contiguous, so views through them are strided on any device).

### Workspaces

(2026-11-20, second and third rounds.) `solve`, `definiteCheck` and the operations on a Lagrangian's evaluation slots take a `workspace`, a fresh one by default, that holds every array of size $n$ the methods fill: the right-hand sides and solutions in the factor basis, the intermediates of the bordered solves, refinement's errors and candidates, the iterates of inverse iteration and of the accelerated bisection, the recurrence of conjugate gradients, the temporaries of the Lanczos product and its basis, the pairs' eigendecompositions, the sparse factor (its flat $\mathbf{L}$, pivots, rotations and root blocks, in vectors that keep their memory as they are resized), the backward-error probe, and the host blocks of the sparse maps.

- **What goes into one.** The workspace holds what a computation rewrites or keeps (outputs, and buffers reused across iterations, shifts or calls); temporaries that live and die inside one function stay ordinary arrays, which the collector frees as the call goes on.
  Measured the hard way: with the pairs' intermediates in the workspace too, a call without one was 25% slower on $10^{6}$ pairs, nothing being freed until it returned.
  A count made while the shift being solved with is still in use (`DirectSolve`'s status count) factors into a workspace of its own inside the caller's.
- **Nothing numerical carries over.** Arrays are kept by role, element type, size and device, so calls of different shapes share one workspace; what a call returns is always a new array, and every result is bit for bit that of a fresh workspace (tested on every method, structure and backend).
- **How it works** (`src/workspace.jl`). `workspaceArray(workspace, role, like, T, dims...)` returns the array kept under `role` with that element type, size and device, allocating it on first use with `similar` of the array that holds `like`'s data, so that a view and its parent share one (since 2026-11-25; before, views were keyed as views, and an indexed view of a device array met one of a host array under one key); the accessor asserts the type that `similar` returns, inferred at compile time, so the loops stay type-stable although the workspace stores arrays of any type.
  `_scratch` is the internal form, and growing buffers (`_appendColumns` for the Lanczos basis, the sparse factor's vectors) double their capacity when full.
  A Lagrangian keeps its own arrays under roles that start with `:lagrangian`, on the public accessor.
- **Measured.** A reused workspace against a fresh one: `solve(q, W)` on $10^{6}$ pairs 1.67 times faster with 16 sources and 1.45 with 4; conjugate gradients on L0 at $10^{6}$ 1.75; the dual step with `definiteCheck` 1.27; allocations 2 to 7 times smaller; elsewhere within the noise.
  A first A/B that ran each reused call right after a fresh one made reuse look slower: the fresh call's garbage was collected inside it.
- **Lanczos's basis.** $\mathbf{V}$ and $\mathbf{N}\mathbf{V}$ grow in buffers kept per element type, the run working on views of their leading columns; the first block is copied in at the first extension, promoted exactly as `hcat` promotes, so Float32 runs keep their results (an earlier attempt that preallocated once per call moved every Float32 result through the promotion below).

### Threads

(2026-11-20, third round.) The structure groups the sparse fronts into chunks, runs of whole components of at least `_CHUNK_VARIABLES` variables (§5); the sparse factorization and its four maps run chunk by chunk on Julia's threads (`_forEachChunk`, `_eachChunk`).
Every entry sees the same operations in the same order, so the results depend neither on the chunks nor on the number of threads: tests compare one chunk per component with a single chunk bit for bit, the harness ran with four threads, and large problems (20 and 6 chunks) gave the same results with one and four threads.
Several computations at once, in Julia tasks with a workspace each, give the results of the same calls in sequence (tested), and so do a Lagrangian's evaluation slots on distinct workspaces (§10).
Measured: the sparse factorization scales 2.4 (chains of 4) to 3.4 (random maps) on four threads, but within one call threads help little now (1.05 to 1.35 on the solver calls), since the rest of a call is serial on the CPU: broadcasts, products, bordered systems and the Krylov basis, which a GPU takes in production.
Across calls the scaling is better (four chains problems, solve, `definiteCheck` and conjugate gradients: 982 ms one after another on one thread, 299 ms at once on four), which is where interval splitting puts the parallelism.
faer's products stay sequential (`Par::Seq`), so they are reproducible; one large component is a single chunk, so it runs on one thread (parallelism over subtrees, with contributions summed in a fixed child order, would keep results independent of the thread count; estimate).
A lesson from CI: a test had asked a random instance for several components, and on Julia 1.10, whose random stream differs (`randperm`), the instance is a single component; Julia does not keep its random streams across versions, so a test that needs a structural property asks it only of instances that have it by construction.

### The harnesses

The repository's `experiments/` holds the harnesses, in their own environment with a committed Manifest, so results are reproducible.
Since 2026-11-28 that is subSetSum-playground's, with Quadratics a dependency from its own repository whose version the Manifest pins: a version under development is developed into the environment and compared with the pinned one (the experiments' README), and `referenceFrom.sh` and `abFrom.sh` set up a commit of any of the layouts (`worktree.sh`).
`instances.jl` builds the instances, with fixed seeds and the sizes as knobs: L0 (a subset-sum Lagrangian on one block, $n = 10^{4}$ to $10^{6}$, $\kappa = 0.5$ and 1, multipliers of order one and graded), L1pairs (L0 with an auxiliary block coupled entrywise, up to $10^{6}$ pairs), L1chains and L1random (sparse components: chains of 4 to 5 coordinates, random one-to-one maps with components up to about 22; $10^{5}$ to $4\times 10^{5}$ coordinates) and L2mock (the shape of level-2 lifting, §12: $K = n + 1$ blocks, symmetric-duplicate and idempotence couplings, groups on supports $\lbrace \mathbf{x}, \text{block } i\rbrace$, $n = 20$ to 300).
Subset sum at $\kappa$ draws weights from $\lbrace 1,\dots,2^{\kappa n}\rbrace$, which Float64 cannot hold past $n\approx 50$; the large instances keep the magnitudes of $n = 40$ (weights of $40\kappa$ bits).

- **`bitIdentity.jl`**: 3519 results (every public operation, both direct methods, conjugate gradients and Lanczos, on 25 instances, in Float64, ComplexF64, Float32, Double64 and BigFloat on the CPU and Float64 and ComplexF64 on JLArrays), recorded and compared exactly; each result is marked by whether bit-identity is promised for its instance.
  `referenceFrom.sh` records the reference of any commit (in a worktree, with that commit's own environment for old layouts); `bitIdentity.jl backends` compares faer with LAPACK (§8).
  Moves so far, each a recorded decision: the 24 results moved by the counts from Bunch–Kaufman (2026-11-20, `negativeCount` of exactly singular matrices and Float32 graded eigenvalues, now at rounding level); the 274 of completed squares (2026-11-23, §2), with the rewrite off by default for the harness's instances; the 40 of the lazy sums (2026-11-24, below), within $1.4\varepsilon$ of their terms' scale; the 85 of the balanced rotation (2026-11-25, §6); the 69 Float32 Lanczos results of the review of 2026-11-28 (the record below), within the method's resolution.
  The split into a package and the read-through of 2026-11-23 moved nothing: all 3519 results are bit for bit those of the commit before.
  Under the promise of certificates to rounding the exact comparison stays the check for pure refactors, and `bitIdentity.jl moves` is the tolerance mode for the rest (2026-11-24): every result that moved, by its difference in units of its type's $\varepsilon$ (numbers relative to the reference, eigenvectors up to phase, the certificates, already relative to $\lVert\mathbf{A}\rVert$, absolutely, as `backends` compares faer with LAPACK), with discrete changes (statuses, counts, exceptions) listed apart and the largest move by operation and element type; any discrete change, or a move above $10^{3}\varepsilon$, fails it for the developer to judge.
  Its first record is the lazy sums below; for eigenvalues it sizes $\lambda$ relative to itself, which an unresolvable $\lambda$ makes enormous, and `eigenMoves.jl` sizes the moved definite checks against $\lVert\mathbf{A}\rVert$ instead (2026-11-28).
- **`benchmarks.jl`** times the structure (constructors with couplings, `copy`, `adapt`, `weightedSum`, `weightedSum!`), the products, the factorization and its maps, the direct methods stage by stage, `solve` with 1, 4 and 16 wall sources, `definiteCheck` with its counts, the iterative methods, and a dual step, with allocations and GC time, and writes one CSV per commit; `compareBenchmarks.jl` compares two.
- **A/B runs** (`abFrom.sh` with `abFresh.jl`, `abLevelOne.jl`, `abLevelOneReused.jl`): the machine's speed drifts by 20 to 40% between sessions, so before-and-after numbers come from two commits run alternately, call by call, in one window.
  Ratios below about 1.3 between separate sessions are not attributable.
- **`roofline.jl`**, **`productShapes.jl`**, **`acceleratedBisection.jl`** and **`gpuCounts.jl`** for the measurements of 2026-11-28 below: the operations against their memory traffic, faer's products against BLAS's by shape, the two bisections, and the kernel launches and transfers on JLArrays.
- **`profile.jl`** for flat profiles of single calls, **`threads.jl`** for thread scaling, **`backends.jl`** and **`backendChoice.jl`** for faer against LAPACK, **`lagrangianNeeds.jl`** for the solver features of §10, **`lazySums.jl`** for the lazy sums below, and **`hessian.jl`** and **`abHessian.jl`** for the Hessian of §10 (a Newton step's calls, the Hessian's parts, the precision of its forms on a suite and on adversarial cases; before and after).

### The record

The work of 2026-11-20 in three rounds, with the bit-identity harness and the default test tier run on every commit (all 3519 results bit for bit, the 24 moves of the first round apart):

- **Inertia by Bunch–Kaufman** (first round; a decision).
  On graded L0 at $n = 10^{6}$ `definiteCheck` took 4.1 to 7.9 s, 89% of it in eigendecompositions, eigenvectors included, that only counted signs: graded multipliers put about a thousand coordinates within $\sqrt{\varepsilon}\thinspace d_{\max}$ of the shifts near $\lambda_{\min}$, so the bordered systems had order 1045, where faer's eigendecomposition took 0.21 s and a Bunch–Kaufman factorization 0.024 s.
  `hermitianInertia` now gives every count: 0.63 s instead of 7.9 s.
  The counts are also more accurate: on the Float32 graded Lagrangians of the harness $\lambda_{\min}$ was off by $10^{-3}$ relative and is now at the rounding level (near $\lambda_{\min}$ the equilibrated bordered system is about $[10^{-11},\ 1.6\times 10^{-4};\ 1.6\times 10^{-4},\ -1]$, whose small eigenvalue $2.6\times 10^{-8}$ lies below $\varepsilon\lVert\mathbf{B}\rVert$ in Float32, so an eigensolver returns its sign at random, while the pivot on $-1$ leaves the Schur complement $10^{-11} + 2.6\times 10^{-8}$, exact to rounding).
- **The pointwise structure in linear time, shared by copies** (first round): components named by their smallest coordinate, closures by masks, maps checked by a mask, contiguous index sets as ranges, `copy` (and so `scale` and unary minus) sharing the structure; `copy` at $10^{6}$ pairs 11 ms instead of 1.05 s, `weightedSum` 0.22 s instead of 1.0 s.
- **The shifted-system object** (`_ShiftedSystems`, first round), replacing three near-copies of the direct paths, and **the accelerated bisection** (§6).
- **`weightedSum!`** sums into the destination directly and matches its plan by dictionary: 3.3 ms instead of 6.7 ms at $n = 10^{6}$.
- **Workspaces** and **the flat sparse factor** without explicit zeros (second round): the maps walk one list of columns; $\mathbf{L}^{-1}$ on one column 2.8 → 0.9 ms on chains of 4, the numeric factorization about twice as fast; the solver calls 1.2 to 1.4 times faster.
- **The LAPACK backend**, **the caller's workspace through every factorization step**, **Lanczos's basis in the workspace** and **threads over components** (third round), and two slowdowns its final A/B found: counting a chunk's variables before factoring it (now kept as `chunkSizes`), and reading $\mathbf{D}$'s rows of the pairs through index views twice (now gathered once, `_denseRows`).
- **What the Lagrangian needs** (2026-11-22, §10): the combined and in-place solves, sum plans, compression per core component, `coreRank`, `statusCounts = false` and `InertiaCount`.
- **The Hessian** (2026-11-24, §10): the evaluation slot keeps its solve's setup (the factorization object per slot that was an open question here), and the direct methods read $\mathbf{A}_{\boldsymbol{\lambda}}^{-1}$ through the energy split of the bordered system, which also removed a loss of precision of the solve-based form along the dominant factored directions.
- **Lazy sums** (2026-11-24, below): `evaluate`, `pair` and `hPair` sum their broadcasts without forming them, 1.3 to 3 times faster at $n = 10^{6}$ and allocating nothing (up to 195 MiB before).
- **The Hessian's columns lifted once per placement** (2026-11-25, §10): `hessian!`'s columns are bit for bit those before; `hessianTimes!` sums its products with $\mathbf{Z}$ by `_sumOf`, which moves them within the pairwise sums' rounding (the lazy sums' bounds, below).
- **Parallel factored columns collapse** (2026-11-25, §6): the compressed columns, offsets and core change only where a group has parallel or zero columns, and with them the direct methods' results there: within rounding where the bordered system was well conditioned, and from a singular solve or $\mathbf{x}$ off by 22% to $10^{-16}$ where dependent stiff columns had made it singular (§6). No instance of the harness has such a group: its 3519 results are bit for bit those of the commit before, with this round's other changes (`results/moves-0335c11-89b46bd.txt`).
- **Core components rotate in a balanced basis** (2026-11-25, §6): 85 of the harness's 3519 results moved against 0335c11 (`results/moves-0335c11-c65c40c.txt`), every number within $9\varepsilon$ in Float64 and $26\varepsilon$ in Float32 (`definiteCheck`; the solves within $6.5\varepsilon$). The discrete parts that changed are the counts at zero of quadratics without a diagonal, $\mathbf{A} = \mathbf{U}\mathbf{C}\mathbf{U}^{\dagger}$ singular with all but two of its eigenvalues at zero, whose status stays `:singular` (a count there is within the method's resolution), and refinement steps, products and bisection iterations.
- **The Hessian by conjugate gradients with quadrature bounds** (2026-11-25, §10): a new algorithm for `hessian!` with conjugate gradients, which stops at its own tolerance, so its Hessians differ from the solve-based form's within that tolerance, and where `solve!`'s curvature test had stopped the solve-based form it now returns one; `_cgSolve!` takes its preconditioner from the shared `_precondition!`, bit for bit (the harness above).
- **Lazy device sums** (2026-11-25, below): the device inner product is bit for bit (JLArrays); the column sums of the iterative methods move within rounding on a device where AcceleratedKernels' order along `dims` differs for a broadcast and an array, which none of the harness's shapes does (its JLArrays results are bit for bit, above); nothing moves on the host.
- **Only the quadrature's active columns are multiplied** (2026-11-25, §10): the quadrature's loop 1.5 to 3.6 times faster where its columns stop at different iterations (three families, level one, one family of rank 50, at $n = 10^{5}$) and 1.0 to 1.2 times where they stop together, its results bit for bit those of every column multiplied, a last column multiplied beside a stale one (`results/hessian-block-93bbba3.txt`); `hessian!`'s Hessians bit for bit those of 5eab298 (`results/ab-quadrature-5eab298-93bbba3.txt`). The harness, which has no Hessian, is bit for bit (all 3519 results against 5eab298), with `_scratch` keyed by the array that holds the data (above).
- **Rule parts** (2026-11-26, §11): every hook dispatches on `q.rules === nothing` first, so a quadratic without rule terms runs the code of before: all 3519 results of the harness bit for bit those of `e720df4`, `main` before the rules.
- **The review before the split** (2026-11-28): a read of every file, the measurements from the ground up and the GPU's cost model below, and fixes, each with a regression test.
  The bugs: a port coupling whose values moved to the quadratic's device lost its ports; faer's factorizations read a complex adjoint as its transpose (§8); `multiply!` scaled $\mathbf{C}$ before copying an operand that aliases it (§8); the pairs' phase lost unit modulus for a subnormal coupling (§5); the Jacobi reference stopped rotating once $\lvert a_{pp}a_{qq}\rvert$ overflowed (§8); the filtered certificate's degree was too small near the wall (§11); a NaN in the data made `DirectEigen` widen its bracket forever (non-finite data are refused now, `_checkFinite`); the evaluation slots kept a stale check, Hessian report and fields' result (§10); `TwoPathDavidson`'s error report missed the package's own checks and the deflated package, and its label depended on its status (§11); MINRES's element type and convergence test (§11); an `OffsetDiagonal` beyond the blocks, an empty vector of diagonal parts, and a tuple of array-less terms in a sum.
  The changes that move results: Lanczos and Davidson take their tolerances in the problem's precision (§7), and `DirectSolve` decides its status with one count (§6).
  The harness (`results/moves-9d4acd4-57bdde5.txt`, sized against $\lVert\mathbf{A}\rVert$ by `eigenMoves.jl` in `results/moves-9d4acd4-57bdde5-eigen.txt`): 3450 of the 3519 results are bit for bit, the solves' with them, and the 69 that moved are all Float32 Lanczos runs, most of which had returned a Float64 $\lambda$ and now return a Float32 one, with no status changed and 1 or 2 products fewer in 26.
  Where $\lambda$ is resolvable ($\lvert\lambda\rvert\geq 10^{-3}\lVert\mathbf{A}\rVert$) it moved by at most $0.9\varepsilon\lVert\mathbf{A}\rVert$, and the residuals by at most $5\varepsilon$ (one by $74\varepsilon$, under the tolerance of $200\varepsilon$); on the graded instances, whose $\lvert\lambda\rvert$ lies between $10^{-32}$ and $10^{-13}\lVert\mathbf{A}\rVert$, far below what products resolve in Float32, $\lambda$ and $\mathbf{w}$ moved anywhere within that resolution ($\lvert\Delta\lambda\rvert\leq 5\times 10^{-7}\varepsilon\lVert\mathbf{A}\rVert$, which relative to $\lambda$ reads as up to $10^{24}\varepsilon$ in the harness's own sizing): the double precision that had resolved them better was the accident the change removed.
- **Certified duals** (2026-11-29, §1 "Rounding and residuals"): `certificates`' `dual` is the certified upper end, the raw dual plus `dualCorrection` ($\lVert\mathbf{r}\rVert^{2}/\lambda_{\text{lower}}$, `Inf` without a check that bounds $\lambda_{\min}$ below) and `dualRounding`; the former value is `rawDual`, bit for bit, and `penalizedDual` and the defect are unchanged.
  New fields bound the displacements of $\tilde{\mathbf{x}}$ and of the fields and the errors of the gradient and of $\mathbf{R}$. Nothing else moved: the bit-identity harness found all 3519 of its results bit for bit against the version pinned at subSetSum-playground 3be4ce8.

Where things stood after the third round (one core, a reused workspace):

| instance | operation | time |
|---|---|---|
| L0, $n = 10^{6}$, $\kappa = 1$, graded | `definiteCheck` (direct) | 0.48 s (7.92 s before the first round) |
| L0, $n = 10^{6}$ | `solve(q)`, without status counts | 36 ms |
| L0, $n = 10^{6}$ | dual step with `definiteCheck` | 0.35 s |
| L1pairs, $10^{6}$ pairs | `solve(q, W)`, 4 sources | 256 ms |
| L1pairs | `definiteCheck` (direct / Lanczos) | 0.49 s / 1.29 s |
| L1chains, $4\times 10^{5}$ coordinates | `definiteCheck` (direct / Lanczos) | 0.98 s / 4.13 s (5.56 s / 7.96 s before) |
| L1random, $3\times 10^{5}$ coordinates | `definiteCheck` (direct / Lanczos) | 0.48 s / 2.65 s |
| L2mock, $n = 100$ | `traceInner(q, q)` | 0.61 s (1.89 s before) |

### From the ground up (2026-11-28)

`roofline.jl` times each primitive and core operation against its compulsory memory traffic at the machine's streaming bandwidth (11.8 GB/s for a triad on one core; a pass that only reads streams at 15 to 22 GB/s, so it can exceed 100%), at $n = 10^{6}$ (`results/roofline-9d4acd4.txt`, the code before the review's changes):

| operation | L0 | L1pairs |
|---|---|---|
| `applyA!`, 1 / 4 columns | 1.95 / 9.5 ms (175 / 78%) | 2.3 / 14.4 ms (283 / 116%) |
| `evaluate`; `pair`, 4 fields | 1.66; 6.5 ms (164; 105%) | 3.7; 14.6 ms (120; 105%) |
| `solve(q)` | 39.6 ms (9%) | 90 ms (7%) |
| `solve(q)`, `statusCounts = false` | 31.6 ms (11%) | 70 ms (9%) |
| `solve(q, W)`, 4 sources | 63.5 ms (12%) | 127 ms (13%) |
| `definiteCheck`, `InertiaCount` | 4.8 ms (70%) | 34.9 ms (19%) |
| `definiteCheck`, `DirectEigen` | 187 ms (2%); graded 521 ms (1%) | 231 ms (3%) |

- **The products and the pairings run at memory speed**, and so do the primitives (inner products, `_sumOf`, the factored products up to four columns): on the CPU nothing is left in them but their number of passes. The exception is faer's $\mathbf{U}^{\dagger}\mathbf{V}$ from about 16 columns on (74% at $3\times 16$), below.
- **A solve costs ten passes or more.** `solve(q)` on L0 takes 31.6 ms without its status counts where one pass over its data takes 3.4, and its profile is passes: the factored products (24%: the compression, the bordered solves, the residual and a step of refinement), `_maxAbs` (6%), the column norms and the right-hand side; the refinement and the certificates are what require them. The status counts added 8 ms (two then; one since, §6).
- **`DirectEigen` is its counts**: 29 bisection steps on L0 and 14 on graded L0, each a count, beside the widening of the bracket and three steps of inverse iteration. On graded L0, whose bordered systems near $\lambda_{\min}$ have order about 1000, the counts took 75% of the call (assembling the bordered systems 43%, of which the equilibration 9%; faer's $\mathbf{L}\mathbf{B}\mathbf{L}^{\intercal}$ 36%) and inverse iteration 20%. The equilibration now sweeps its row maxima down the columns (`_equilibration`, exact, 2.7 times faster at order 1000); fewer counts would be the lever, and the accelerated bisection does not deliver it (the levers below).
- **faer against BLAS by shape** (`productShapes.jl`, `results/productShapes-9d4acd4.txt`, one core, $n = 10^{6}$): faer's $\mathbf{U}^{\dagger}\mathbf{V}$ is 1.0 to 2.3 times faster than OpenBLAS's at every shape measured ($r$ = 1 to 10 columns of $\mathbf{U}$, $m$ = 1 to 64 of $\mathbf{V}$; equal at $r = 10$ with one or two columns), while its $\mathbf{U}\mathbf{W}$ accumulated into an output is 1.0 to 2.2 times slower (1.6 at $r = 1$, $m = 4$, the shape of a product with four fields). Both fall from 15 to 30 GB/s to 6 to 12 as $m$ grows. Choosing the backend per shape would take the better of each but split the CPU pipeline that §8 keeps whole, for its comparisons: a decision for the group.

### Lazy sums in `evaluate`, `pair` and `hPair` (2026-11-23, built 2026-11-24)

`evaluate` and `pair` reduced their diagonal part, and `pair` its fields, through a materialized temporary, `sum(d .* abs2.(Y))`, an $n\times K$ array for $K$ fields; reducing the broadcast lazily avoids it but can change the order of the sum, and so its rounding, which the promise of bit-identity ruled out until 2026-11-23.
`experiments/lazySums.jl` measured four ways to form these sums (`results/lazySums-6c56acb.txt`; Float64, one thread, minima of alternating runs; "bit for bit" against the materialized sum): the materialized sum, Base's pairwise sum of the array; the lazy sum of the `Broadcasted` object, pairwise for a vector but sequential, in linear index order, for a matrix; a lazy sum per column of $\mathbf{Y}$, then the sum of the columns; and a chunked replica of Base's pairwise tree, its leaves formed in a small buffer.

| n | K | materialized | lazy | per column | chunked |
|---|---|---|---|---|---|
| $10^{6}$ | 1 | 2.43 ms | 1.20 ms, bit for bit | 1.18 ms, bit for bit | 1.51 ms, bit for bit |
| $10^{6}$ | 4 | 8.36 ms | 15.2 ms | 4.05 ms | 5.47 ms, bit for bit |
| $10^{6}$ | 16 | 66.4 ms | 65.4 ms | 16.5 ms | 22.3 ms, bit for bit |

The materialized sums allocate eight bytes per entry (122 MB at $K = 16$), the others nothing.
Against BigFloat (errors in units of $\varepsilon\sum\lvert\text{terms}\rvert$, maxima over 8 to 200 trials, Float64 and Float32, diagonals of one sign, of both signs and graded over six orders, $n$ from $10^{3}$ to $10^{6}$) the materialized, chunked and per-column sums stay below 2, while the sequential lazy sum of a matrix grows with $nK$: up to 461 in Float64 and 36 900 in Float32 (a relative error of $2\times 10^{-3}$) at $n = 10^{6}$, $K = 4$, with a diagonal of one sign.

**Built** (2026-11-24) in `_sumOf` (now in `src/linalg/arrays.jl`): the sum of a broadcast that is never formed, on a device one reduction of the broadcast, on the host a vector by Base's pairwise reduction of it and a matrix column by column, each column pairwise, then the columns' sums. The chunked replica, which depends on Base's block size and tree (`Base.pairwise_blocksize`), was the way to most of that speed under the promise of bit-identity, and is not needed under certificates to rounding.
`evaluate`, `pair` and `hPair` sum their diagonal and centred terms through it, and `_couplingEnergy` its couplings, which formed a temporary per coupling (nonzeros × columns for fields); `_pairEigen`'s largest residual and `_kthSmallest`'s masked minima reduce without forming their arguments, exactly.
The plain lazy reduction of a matrix is not used.

- **The vector sums move too.** Base walks the same pairwise tree over the same entries, but from 16 entries on each leaf is a `@simd` loop, which LLVM vectorizes by its body (a load for an array, the summand's arithmetic for a broadcast), so the leaves' partial sums can split differently.
  Measured again (diagonal and centred terms, couplings through gathered and contiguous views; Float64, Float32, ComplexF64 and ComplexF32; $n$ from 1 to $10^{6}$): the bits agree in 123 of 184 cases on Julia 1.13 and 154 of 184 on 1.10, always below 16 entries (a plain loop) and only sometimes above; the cases of 2026-11-23 all agreed.
  Under the promise of certificates to rounding this changes nothing: both are pairwise sums with the same bounds.
- **Precision.** Against BigFloat the sums stay within 1.3 units of $\varepsilon\sum\lvert\text{terms}\rvert$ (vectors, matrices and centred terms with a row argument on the CPU and JLArrays, couplings through gathered rows on the CPU; $n$ up to $10^{5}$ with four columns, where a sequential sum would be off by about 100 units); the tests ask for 4, or $m/\sqrt{n}$ where that is larger, for a sum of $n$ terms in leaves of $m$ (2026-11-29).
  The second term is for `Pkg.test`, which runs with `--check-bounds=yes`: there LLVM does not vectorize Base's leaves, each adds its up to 1024 terms in sequence, and on terms of one sign the error walks to about $m/(8\sqrt{n})$ units rms (measured over 3000 trials on Julia 1.10 and 1.13: 2.1 at $n = 1025$, two leaves of about 512, with 99.9% below 7; 4.1 at $n = 1024$, one leaf; 0.4 at $n = 10^{5}$). A column of 1025 such terms erred by 4.17 units in CI on Julia 1.10, against the 4 asked before.
- **Allocations.** `evaluate`, `pair` and `hPair` form no array of size $n$ (tested at $n = 10^{5}$ with eight fields, offsets, a coupling through gathered rows and a factored part: less than $n$ bytes each, against $8nK$ before).
  A column of a view of rows is taken from its parent (`_columnOf`): Base's view of such a view copies the row indices.
- **A fixed cost to avoid.** The first version decided the device path by `broadcast isa Broadcasted{<:AbstractGPUArrayStyle}`, which builds that type at every call, and was not specialized on its varargs: about 1 µs and 560 bytes per sum, which left `pair` and `hPair` at $n = 10^{4}$ with one field up to 20% slower than the materialized sums in the A/B (now 1.3 to 1.7 times faster).
  Dispatch decides it now (`_isDeviceBroadcast`) and the arguments are a `Vararg{Any, N}`, so a sum costs what a loop does and allocates nothing (tested; Julia 1.10 boxes the result, 16 bytes).
- **Moves** (`bitIdentity.jl moves` against the commit before, whose 3519 results are the reference's bit for bit; `results/lazySums-moves-44cbc38.txt`): 40 results moved, all of them `evaluate`, `pair` and `hPair` on the CPU, none in a discrete part.
  Relative to their values the largest are $68.8\varepsilon$ (Float64), $51.6\varepsilon$ (Float32) and $17.2\varepsilon$ (Double64), on an instance whose value cancels to 0.3% of its terms; on the terms' scale, $\varepsilon\sum\lvert\text{terms}\rvert$, none exceeds 1.4 (`experiments/lazySumsMoves.jl`).
  Nothing moved on JLArrays, where GPUArrays reduces a broadcast with the kernel it uses for an array, nor in BigFloat, whose 256 bits hold these sums of products of Float64 data exactly, in any order.
- **Measured** (`experiments/abLazySums.jl` under `abFrom.sh`, before and after alternating, minima of two rounds, one core; `results/ab-lazySums-772d650.txt`), how many times faster:

| instance | `evaluate` | `pair`, $K = 1$, 4, 16 | `hPair`, $K = 1$, 4, 16 | `pair` at $K = 16$ allocated |
|---|---|---|---|---|
| L0, $n = 10^{4}$ | 1.55 | 1.66, 1.68, 2.10 | 1.37, 1.72, 1.94 | 1.3 MiB → 0 |
| L0, $n = 10^{6}$ | 1.35 | 1.61, 1.59, 2.45 | 1.47, 1.53, 2.10 | 130 MiB → 0 |
| L1pairs, $n = 10^{6}$ | 1.38 | 1.72, 1.79, 3.07 | 1.74, 1.59, 2.56 | 195 MiB → 0 |
| offsets, $n = 10^{6}$ | 1.36 | 1.54, 1.72, 2.49 | 1.39, 1.47, 2.35 | 130 MiB → 0 |

  `certificates` of a Lagrangian with four wall sources is 1.46 times faster at $n = 10^{4}$ and 1.15 at $10^{6}$ (48.5 → 42.2 ms, 46 MiB → 0).

### The lazy sums on CUDA (2026-11-25)

What the lazy reduction is on a real GPU, in which order it sums, and whether it forms the broadcast anyway.
Read from the sources of CUDA.jl 6.5.1, GPUArrays 12.2.0, AcceleratedKernels (AK) 0.5.13 and KernelAbstractions 0.10.8, the versions of `experiments/Manifest.toml` (CUDA.jl is the first release on GPUArrays 12), and emulated in `experiments/deviceSums.jl` (`results/deviceSums-0335c11.txt`, and `deviceSums-0335c11-julia110.txt` for Julia 1.10, at small sizes).

- **The analog exists, and it is the same kernel on every device.** CUDA.jl 6.5 has no reduction of its own any more; `sum` of a `Broadcasted` on CuArrays, and along `dims`, goes through GPUArrays 12 to AK's `mapreduce`, which JLArrays runs too (on PoCL).
  On Julia 1.12 and later AK reads the broadcast inside the reduction kernel, element by element (`LinearBroadcast`), and forms nothing: summing a broadcast of $10^{5}$ entries on JLArrays allocates 1.6 kB, against 0.8 MB for the formed array.
  On Julia 1.10 AK forms the broadcast first, with one more launch and as many bytes as the formed array, so the lazy sums save nothing there; GPU runs want Julia 1.12 or later.
- **The order** (`dims = :`), fixed by $n$ and the element type: threads of 256, each reading $K$ entries per tile (8 in Float64, 16 in Float32, 4 in ComplexF64) over grid-stride tiles of at most 256 blocks; within a block a perfect binary tree of neighbours (warp shuffles of width 32 on CUDA), and the blocks' partials the same way in a second launch.
  No atomics: the result is the same run to run and on every GPU.
  The emulation gives `sum` of a lazy broadcast on JLArrays bit for bit, in 60 of 60 cases on Julia 1.13 (Float64, Float32 and ComplexF64; energies and inner products; $n$ from 2 to $4\times 10^{6}$) and 36 of 36 on 1.10 ($n$ to $10^{5}$).
- **Precision.** Beyond $n\approx 5\times 10^{5}$ each thread adds about $n/65536$ entries in sequence before 16 levels of trees, so the bound grows like $(n/65536 + 16)\thinspace\varepsilon\sum\lvert\text{terms}\rvert$; measured against BigFloat it stays within 0.66 units of $\varepsilon\sum\lvert\text{terms}\rvert$ up to $n = 10^{7}$, as Base's pairwise sum on the host does, where a sequential sum reaches 144 units in Float64 and $1.5\times 10^{5}$ in Float32 (a relative error of 1.8%).
- **What can still differ on a GPU.** GPUCompiler compiles with FMA contraction on, so a summand fused into the kernel, such as $d\lvert y\rvert^{2}$ added to the accumulator, may round once where the formed array rounds twice; PoCL, under JLArrays, does not contract.
  `deviceSums.jl --cuda`, in an environment with CUDA.jl, checks the emulation and the allocations on a GPU; it has not been run here (no GPU).
  `Double64` is not commutative for GPUArrays and takes AK's ordered kernels, another order.
  A host `Vector` cannot index a view inside a kernel (the package passes device indices, `_indexSet`), and CUDA's `dot` of wrapped arrays combines blocks with atomics (the package does not call it on device arrays).
- **Costs per sum:** a device array of the partials, one or two launches, and a blocking read of the result (a synchronization), against the formed array's $n$ entries and one more launch.

**Built** (2026-11-25).
The device `innerProduct`, which formed $\overline{\mathbf{a}}\circ\mathbf{b}$, sums its broadcast (`_sumOf`): bit for bit on JLArrays, where AK reads the same entries in the same order fused or formed.
The iterative methods' column sums (`_columnDots`, `_columnAbsDots`: two or three per iteration of conjugate gradients) reduce their broadcast along the first dimension on a device (`_columnSums`), which forms no $n\times m$ array (2.3 kB against 42 kB at $1000\times 5$, 4.7 kB against 0.7 MB at $300\times 300$); the host keeps its formed columns, bit for bit.
Along `dims = 1` AK reads an array with vector loads where it can and a broadcast one entry at a time, so the order is not always the formed array's, and those sums move within rounding (errors within 0.2 units of $\varepsilon\sum\lvert\text{terms}\rvert$, formed or not, at $300\times 300$); none of the harness's results moved (`results/moves-0335c11-89b46bd.txt`).

### The GPU's cost model (2026-11-28)

There is no GPU here, so the review of 2026-11-23 read the code for what would cost on one; on 2026-11-28 the cost was counted instead.
`gpuCounts.jl` instruments JLArrays' kernel launch and element copy, and counts per operation the launches and the transfers between host and device (`results/gpuCounts-9d4acd4.txt` before that day's review, `results/gpuCounts-57bdde5.txt` after).
On CUDA a launch costs about 5 µs and a blocking read to the host 10 to 20 µs (typical figures, not measured here), while a pass over $10^{4}$ entries takes about a microsecond, so up to $n$ of about $10^{6}$ these counts, not the arithmetic, set an operation's time; they depend neither on $n$, apart from iteration counts, nor on the machine.
At $n = 10^{4}$, launches / transfers to the host (the transfers to the device are 0 to 3 per call, apart from Lanczos's 20 or 21):

| operation | L0 | L1pairs |
|---|---|---|
| `evaluate`; `pair`, 4 fields | 7 / 4; 12 / 6 | 10 / 5; 18 / 8 |
| `applyA!`, 1 or 4 columns; `normBound` | 4 / 0; 3 / 3 | 7 / 0; 6 / 3 |
| `solve(q)` | 46 / 17 → 42 / 15 | 111 / 26 → 107 / 24 |
| `solve(q)`, `statusCounts = false` | 38 / 13 | 103 / 22 |
| `definiteCheck`, `InertiaCount` | 14 / 8 | 48 / 14 |
| `definiteCheck`, `DirectEigen` | 379 / 156, 35 counts | 462 / 174, 39 counts |
| `solve(q)`, `solve(q, W)` by conjugate gradients (1, 2 iterations) | 40 / 10, 52 / 13 | 72 / 13, 91 / 16 |
| `definiteCheck`, `PreconditionedLanczos` (12 products) | 223 / 60 → 211 / 56 | 310 / 63 → 298 / 59 |

Graded L0 differs from L0 only in `DirectEigen` (487 / 204 for 20 counts).
On a Lagrangian at level zero with four wall sources `solve!` takes 66 / 17, `certificates` 34 / 15, `gradient!` 7 / 3, `hessian!` 19 / 6, `hessianTimes!` 41 / 3 and `definiteCheck!` with `InertiaCount` 7 / 3, none changed by the review.

**What the review changed**, bit for bit unless said:

- `DirectSolve` decides its status with one count beside the one at zero (§6): 4 launches and 2 transfers fewer per `solve(q)`, and on the CPU one bordered system, or one factorization of the pointwise part, fewer.
- An exhaustive (confirming) Lanczos run formed its lowest Ritz pair and its residual at every step without reading them, and forms them once, at its return: two products with the basis and a transfer fewer per step of such a run (12 launches and 4 transfers fewer over L0's 12 products).
- The Hessian's quadrature tests the curvature's sign alone when its node is certified, which makes the test exact (§10): a reduction and a transfer fewer per iteration (it differs only where a direction's length overflows, and stops there now).
- The factor groups' stacked Gram matrix (`normBound`, the compression) is assembled on the device and brought over once, where a transfer per pair of groups had made $O(G^{2})$ synchronizations: 20 301 per `normBound` at level two's shape with $n = 200$.
- A product family's point errors form nothing of size $n$ on a device (§10).

**What remains**, by cost:

- *`DirectEigen`'s counts*: each assembles and factors a bordered system on the host (§6, §8), about 11 to 24 launches and 4 to 10 transfers per count with the setup spread over them, 20 to 40 counts per call. The accelerated bisection needs 6 or 7 counts where the bisection takes 14 to 31, each step a solve (the levers below): on a GPU, where the transfers dominate, it may win what it does not win on the CPU, to be measured there.
- *The iterative methods' reductions*: conjugate gradients bring two or three column reductions to the host per iteration for their convergence tests (`_columnNorms`, `_columnDots`), Lanczos its Rayleigh–Ritz matrices per block step, about five transfers per product. Batching conjugate gradients' reductions into one transfer was tried and reverted: assembling the batch on the device took more launches than the transfers it saved (40 → 49 launches against 10 → 9 transfers on L0's `solve(q)`), a loss at 5 µs a launch and 15 µs a transfer. A fused kernel that reduces several columns in one launch, or CUDA graphs, would save there.
- *Launches per group and per coupling*: $O(C + G)$ per product, harmless at level one and the main cost at level two (§12); batching the couplings into one gather operator and the groups by block is the device-side change level two needs.
- *The host's factorizations*: the sparse engine moves the rows of components larger than pairs to the host and back at every factorization and transform (§5), and the small dense factorizations go there by design (§8; their transfers are latency, not bandwidth). A device factorization is the way for the first (cuDSS; the survey of engines below).
- *The pairs' eigendecompositions* form an array of five-element tuples and copy each part out (`_pairEigen`); on a GPU, five fused broadcasts that recompute the closed form would trade cheap arithmetic for memory traffic, where on the CPU the square roots would lose. Left until a GPU can measure it.

Two findings of 2026-11-23 are resolved: `_columnDots` reduces without its $n\times m$ temporary on a device (2026-11-25, above), and Lanczos computes its confirming shift in the problem's precision, so a Float32 problem confirms in Float32 (2026-11-28, §7).

### Levers measured and not taken, and what is open

- **Small components diagonalized once per call** (declined 2026-11-20): a component of $k$ coordinates diagonalized as a pair is, $\mathbf{P}_{c} = \mathbf{Q}_{c}\boldsymbol{\Lambda}_{c}\mathbf{Q}_{c}^{\dagger}$, makes $\mathbf{T}$ unitary at every shift, counts free of factorizations and the Lanczos congruence spectral.
  Estimated: chains of 4 from 1.1 s to 0.2 to 0.3 s in the direct `definiteCheck` and from 4.7 s to 0.3 to 0.4 s in Lanczos, with `solve` paying 1.5 to 2.5 times more for its factorization; the cut-off is small, about $k\leq 8$ to 12.
  Declined because the savings are for small problems, which will not stay of interest.
- **Large fronts** (two-dimensional grids, one component): the front kernels are scalar, 2 to 3 GFlop/s (254 ms for a $300\times 300$ grid, fronts up to 498); a partial factorization by panels, with one `multiply!` for each panel's Schur update, would be 10 to 20 times faster on such fronts (estimate). For level 2's $\mathbf{H}$ and photonics.
- **Measured and not adopted**: smaller relaxed-amalgamation limits (no consistent gain, and they move results); processing a block's columns together in the sparse maps (faster from four columns on, slower for one or two and on large fronts); the maps in place through views (slower on large fronts); preallocating the Lanczos basis once per call (moved Float32 results); batching conjugate gradients' transfers (2026-11-28, the GPU's cost model above).
- **The accelerated bisection on the shift-invariant paths** (§6; measured again on 2026-11-28 under the promise of certificates to rounding, `acceleratedBisection.jl`, `results/acceleratedBisection-9d4acd4.txt`, $n = 10^{6}$): 6 or 7 counts where `DirectEigen`'s bisection takes 14 to 31, but each of its steps is a solve, and it ran only 0.84 to 1.73 times as fast as the bisection (1.0 to 1.3 times on four of the six instances, slower on graded L1pairs); its $\lambda$ moved within both certified brackets, by up to $6\times 10^{-10}$ relative on the graded instances. Not adopted on the CPU; on a GPU its fewer counts save transfers (above), to be measured there.
- **External engines** (survey, 2026-11-20). Certifying the inertia of an indefinite matrix needs threshold pivoting with delayed pivots and no perturbed pivots.
  MUMPS has them for real symmetric matrices; whether its complex mode covers Hermitian matrices is to be checked (otherwise the real form of order $2n$).
  HSL's MA57 and MA97 distinguish Hermitian from complex symmetric matrices, under an academic licence.
  SPRAL SSIDS (BSD) runs threshold pivoting on CPUs and NVIDIA GPUs, for real matrices as far as its documentation shows.
  cuDSS (1.0) has Bunch–Kaufman pivoting for symmetric and Hermitian indefinite matrices and reports the inertia, but replaces small pivots by `pivot_epsilon`, so its inertia is that of a perturbed matrix unless no pivot was replaced (how that is reported is to be checked).
  faer 0.24.4 has no delayed pivots (§5).
  None handles Double64 or BigFloat, so the engine stays for the high-precision tiers in any case.
- **The direct methods' range.** Scaled by $10^{160}$ (Float64) the direct methods fail (`solve` reports `:singular` for an indefinite $\mathbf{A}$, and the bordered solves overflow): squared quantities exceed the exponent range; at $10^{\pm 100}$ and $10^{-160}$ everything holds. A range check, or a scaling of $q$ before the solve, would make the failure explicit.
- **The public quadratic functions** that allocate temporaries of size $n$ take no workspace; since the lazy sums above (2026-11-24) `evaluate`, `pair` and `hPair` allocate none, and `normBound` allocates only its row sums, with couplings.
- **Level 2** ($K = n + 1$), measured on L2mock before lifting: closures at block granularity are dense (every group's closure is every block, so in the factor basis each group's rows fill all $n(n + 1)$ coordinates although only $2n$ are nonzero, and the Gram matrices of the bordered systems cost $O(n^{4})$: 18 ms per bordered system at $n = 100$); `_sharedRuns(layout, support, every block)` is $O(K)$ inside every group's operations, and `_couplingsOn` builds index arrays on every call. Per-group plans precomputed with the structure, batched couplings and groups (above), and for the bordered system either dense blocks with batched Gram matrices or a sparse factorization of §6's $\mathbf{H}$ with the group columns as variables, decided with the L2mock numbers.
- **Compile time.** The default test tier takes about 50 minutes on this machine (47 minutes for its 22 890 tests on 2026-11-27; Julia 1.13, two threads), mostly compiling: `Quadratic` has seven type parameters, instantiated by the tests in many combinations of device, element type and parts present. A PrecompileTools workload for Float64 and ComplexF64 on the CPU, and a type-stability pass (JET or `@code_warntype`) over `applyA!`, `_solveErrors!`, `_borderedSystem`, `_transform`, `_sparseFactor` and the Lanczos loop, would also shorten the time to a first solve.
- **Reopened by the promise of 2026-11-23**, the levers declined because they moved results where bit-identity was promised: the per-column lazy sums (built 2026-11-24, above), Lanczos's confirming shift in the problem's precision (built 2026-11-28, §7), and the accelerated bisection (measured again on 2026-11-28 and not adopted, above).
- **Found by the review of 2026-11-28 and left open**, each in `docs/plans/review.md` with what it measured:
  `adapt` builds a quadratic's pointwise and rule structures again from the patterns where `copy` shares them (208 ms against 1.5 ms on L1random with $10^{5}$ coordinates; §5);
  `weightedSum` copies its parts two or three times (313 MiB allocated for a result of 107 MiB, 160 to 190 ms against 26 ms for `weightedSum!` with a plan);
  every operation scans the $K^{2}$ labels for rule terms (`_checkRules`: 26 of `applyA!`'s 26.5 µs at $K = 301$, level two's shape), and the block indices are built by a quadratic fold (`reduce(vcat, …)`: 8.7 ms and 105 MiB at 301 blocks against 0.09 ms);
  on a device the pointwise factorization moves every coupling's values and $\mathbf{D}$'s sparse rows to the host at every shift, where once per call would do;
  `normBound` and the compression's $\lVert\mathbf{A}\rVert$ compute the factored part's norm by different decompositions, equal only to rounding (51 of 300 random quadratics differ in the last bits), which a shared helper would unify, moving results.
- **Open questions**: a lazy or an eager pointwise structure; the backward-error probe and the trigger of iterative refinement as parameters; faer or LAPACK in the long run (§8), or each by the shape of a product (from the ground up, above); the bisection floor (§6: keep $\mathrm{tolerance}\cdot\max(\lvert\lambda\rvert, d_{\max})$, or split it into a relative and an absolute tolerance); the constants that remain in `src/` (`_RELAXED_COLUMNS = 16`, `_CHUNK_VARIABLES`, `_dependenceThreshold`, inverse iteration's attempts, the fixed seed of the backward-error probe, the five attempts of the Davidson methods' starts to fill their block with random vectors), each to become a documented precision constant or a parameter; those of the rules' methods that the review of 2026-11-28 listed became options of `TwoPathDavidson` and a precision constant of the conformance kit (2026-11-29, §11).

**Where to look hardest** (an audit list, correctness first): the sparse engine's index arithmetic of delayed variables and relaxed amalgamation, the Duff–Reid $2\times 2$ test with complex entries, exact zero pivots and an exactly singular $\mathbf{P} - \sigma$, the root blocks, and the single fixed-seed probe as the backward error (cross-check against an independent dense $\mathbf{L}\mathbf{B}\mathbf{L}^{\dagger}$ on adversarial patterns: stars, size-capped cliques, shifts near eigenvalues, pivots exactly at the threshold); the coupled branch of Lanczos (the floor on $\lvert\mathbf{D}_{T}\rvert$, the hyperbolic factor, the confirming runs); the aliasing logic of `weightedSum!`, the conjugation of reversed couplings and the re-sorting of placed supports; `traceInner` with couplings; `_sharedRuns`; and the stride contracts of the faer bridge.
Checked on 2026-11-28 and fixed: the widening of `DirectEigen`'s bracket, which had no cap and on a NaN never ended (it throws once the shift is not finite, and non-finite data are refused first), and the faer bridge's aliasing and conjugation (§8).

## 10. The Lagrangian

Decisions of the 2026-11-21 design discussion, revised on 2026-11-22 and in four review passes on 2026-11-23.
The code is `src/qcqp/` (`families.jl`, `lagrangian.jl`, `evalSlots.jl`), its structs in `src/types.jl`.

- **The model.** $\mathcal{L}(\boldsymbol{\lambda}, \boldsymbol{\nu}) = q_{0} + \sum_{f}\left(\lambda_{f}R_{f} + \nu_{f}Q_{f}\right)$.
  - The objective has weight one and is never folded or rescaled, so its offset form stays exact (§2).
  - A constraint family is a collection of underlying constraints with one structure. It has one representative $R_{f}$, a quadratic in that structure, and one compressed constraint $Q_{f}$ of the same structure, with global multipliers $\lambda_{f}$ and $\nu_{f}$.
  - The family's update function rewrites the representative between inner minimizations, by any rule within the structure, unchecked.
- **The loop the type serves.**
  - The inner minimization of $\breve{\mathtt{D}}$ over $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, for fixed representatives, is permissive: nothing in it checks definiteness. The 3D mirror of dolphindes made large gains this way, since the definite check is generally the most expensive part of the algorithm.
  - At its end the policy checks definiteness. If it is violated, the policy adds wall sources along the wall directions and restarts.
  - Otherwise it folds a sub-selection of the families into their compressed constraints, $Q_{f}\leftarrow\nu_{f}Q_{f} + \lambda_{f}R_{f}$, then $\nu_{f}\leftarrow 1$ and $\lambda_{f}\leftarrow 0$, so the dual value is unchanged. Then it chooses new representatives by any rule, since the dual is convex.
  - The policy belongs to the dual programs, not to the type.
- **One rule per structure, for folds and for assembly.**
  - Each structure has a combine rule for $\lambda R + \nu Q$, applied to the components. Written into $Q$, it is the fold. Written into an evaluation slot's copy of the structure, it is the family's single term in the evaluation slot's quadratic.
  - The built-in structures write a vector linearly into fixed places: a diagonal profile, or one side of an outer product with the other side fixed. So $\lambda_{1}R(\mathbf{r}_{1}) + \lambda_{2}R(\mathbf{r}_{2}) = R(\lambda_{1}\mathbf{r}_{1} + \lambda_{2}\mathbf{r}_{2})$, and their rules combine the written components.
  - Each such rule keeps the structure's rank (2 for a product family), rounds every combined entry once and needs no truncation tolerance. A weighted sum would instead append the written column at every fold, and carry both terms' columns in every evaluation slot.
  - Neither updates nor combinations change the structure, so the Lagrangian's structure is fixed once it is built: each evaluation slot's sum plan serves its whole life, and nothing is reallocated.
- **Exact merging at assembly.** Columns that never change merge exactly in an evaluation slot's sum plan (§4) when they are equal entry for entry, offsets included, with the cores summed, so $\mathbf{U}$ and $\boldsymbol{\beta}$ are never rounded. Their terms declare them: the objective's, a product family's fixed side, a scalar constraint's.
  The comparison is made once, when the plan is built; folds need no merging.
  At level one of subset sum, the objective, the four interval families and the scalar interval constraint come to 7 columns; combined but unmerged they would be 11, and with neither 19.
- **Numbers with a vector underneath.** A representative reports one number, $g_{f} = \partial\breve{\mathtt{D}}/\partial\lambda_{f}$ = `pair(R_f, x, Y)`, and its compressed constraint another.
  - Underneath them are the point errors of the underlying constraints, $\mathbf{E}_{f}$ ($n_{f}\times(1+K)$: one column for $\mathbf{x}$, one per field), which the update policies will be built on.
  - For the built-in structures $g_{f} = \mathbf{r}^{\intercal}\mathbf{E}_{f}\mathbf{1}$, with $\mathbf{r}$ the vector the update wrote, and likewise with the compressed constraint's vector.
  - The point errors and the gradient are separate calls: `errors!` is the entrywise version of `pair`.
- **Evaluation slots, walls, workspaces.**
  - The caller sets the number of evaluation slots and, separately, the number of workspaces; any task may use any workspace, one at a time (review of 2026-11-22: workspaces, not workers).
  - The evaluation slots, the current one an index, differ only in their multipliers and their copies of the families' structures. Representatives, compressed constraints and wall sources are shared.
  - An evaluation slot's variable is the full moment factor $[\mathbf{x}\ \hat{\mathbf{Y}}]$, with $\hat{\mathbf{Y}} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\hat{\mathbf{W}}$ for unit sources. Pairings use $\mathbf{Y} = \hat{\mathbf{Y}}\mathrm{diag}(\boldsymbol{\mu})$, so the magnitudes (the barrier) go to zero without touching the fields' directions (§1's division of roles). The caller sets the number of sources, not the Barvinok–Pataki bound.
  - Each evaluation slot tracks its stage (`:multipliers`, `:assembled`, `:solved`), so stale results throw `StaleEvalSlotError`. Operations on distinct evaluation slots in distinct workspaces run concurrently, bit for bit the same calls in sequence; operations on shared state run serially.
- **Definiteness labels.** An evaluation slot is `:unverified` until something is known at its multipliers. Every change to them, to a representative or to a compressed constraint resets the label to `:unverified` and drops the wall direction and the last check, since both belong to the old quadratic.
  - A solve marks the evaluation slot `:violated` when its own work happens to see a negative direction: for the direct solve, its count at zero (its status counts are skipped, `statusCounts = false`); for conjugate gradients, a direction of negative curvature with a negative Rayleigh quotient, kept as a candidate wall source.
  - Only the definite check, run when the policy asks, marks an evaluation slot `:verified` ($\mathbf{A}_{\boldsymbol{\lambda}}\succ 0$ certified), `:violated` (a negative eigenvalue certified) or `:singular` (the sign unresolved: the wall). The labels are read off the `EigenResult`: `InertiaCount`'s `:definite`, `:notConcave` and `:singular` give `:verified`, `:violated` and `:singular`; otherwise the bracket decides, a positive lower end verifying and a negative upper end or a negative count violating, anything else `:singular`.
  - An eigenpair method also gives the wall direction; `InertiaCount` is the cheaper check when no direction is needed. `definiteCheck!` takes the caller's `warmStart` for any method (2026-11-29; the direct ones ignore it), and without one starts `PreconditionedLanczos` from a solved evaluation slot's $[\mathbf{x}\ \hat{\mathbf{Y}}]$; for the Davidson methods the eigenvector of the previous multiplier point is the start (§11, "A start from the previous point").
  - $\mathtt{D}(\boldsymbol{\lambda})$ is a certified bound only for a `:verified` evaluation slot with multipliers in the cone (`certified` in its `DualCertificates`), for representatives and folds that are valid constraints, which nothing checks; the bound is `dual`, the raw dual plus the correction for the solve's residual and an allowance for rounding (§1, "Rounding and residuals", since 2026-11-29: before, `dual` was the raw dual).
- **Equality and inequality.** Every family carries a label, shared by its representative and its compressed constraint, and inequality multipliers must be nonnegative. Keeping an inequality representative and its folds valid constraints is the update policy's responsibility.
  An inactive compressed multiplier must be zero (`setMultipliers!` throws otherwise), so the gap term needs no mask.
- **The low-rank part.** Numerical compression stays in the solver, per connected component of the core (§6), so the objective's column is never rotated.

**The built-in structures** (`families.jl`).
`DiagonalFamily` ($q_{i} = c_{0i} + 2\mathrm{Re}(\overline{b_{0i}}x_{i}) - d_{0i}\lvert x_{i}\rvert^{2}$; the representative for $\mathbf{r}$ is $\sum_{i}r_{i}q_{i}$), `ProductFamily` ($q_{i} = \mathrm{Re}[\overline{(s_{i}x_{i} + t_{i})}(\mathbf{a}^{\dagger}\mathbf{x} + \alpha)]$; the representative is a rank-2 outer product whose written side is $\mathbf{r}\circ\overline{\mathbf{s}}$ with the offset $\mathbf{r}^{\intercal}\mathbf{t}$, and whose fixed side $(\mathbf{a}, \alpha)$ is the family's fixed column) and `ScalarConstraint` (one constraint, entering as $\lambda R$ only, with every column fixed; a scalar constraint is the family without a combine function).
Their functions are callable structs holding the family's data (`_DiagonalUpdate`, `_DiagonalCombine`, `_DiagonalErrors`, and so on), so `adapt` moves a family with the Lagrangian, and `DiagonalFamily{T}` and its kin are aliases of `ConstraintFamily` with those functions' types, so `DiagonalFamily{T}(…)` builds a family in T, as `Quadratic{T}(…)` builds a quadratic, and `family isa DiagonalFamily` tests the structure.
Their data are kept in T's precision (real data in real(T)): a Float64 vector left in a Float32 Lagrangian's update and point errors would run those broadcasts in Float64, slowly on a GPU (review of 2026-11-22: a family built from `0.5 .* ones(Float32, n)`, which is Float64).
The count $n_{f}$ sizes $\mathbf{E}_{f}$ and $\mathbf{e}_{f}$ in the workspace and checks the array given to `errors!`; only the built-in constructors can derive it, since a family's $n_{f}$ need not match its blocks (level two's consistency families, for instance).

**How the code is organized.**
The constructor `Lagrangian(objective, families; …)` moves each family to the objective's device (`_familyOnDeviceOf`, with `adapt`), checks its placement, converts it to the element type (`_familyInEltype`: the representative by `_asEltype`, a copy that the Lagrangian owns, and the built-in functions' data by `_inPrecision`), copies the representatives as the compressed constraints (`_structureCopies`), and builds each evaluation slot (`_newEvalSlot`) with the structure of its sum (`_evalSlotStructure`: its own copies of the families' structures, the plan of $q_{0} + \sum_{f}T_{f}$ with the fixed columns declared, and a quadratic of that structure).
`assemble!` writes each family's combine rule into the slot's copy and runs `weightedSum!` with the slot's plan (the scalar constraints enter with weight $\lambda_{f}$); `solve!` is the combined solve into the slot's $\mathbf{x}$ and $\hat{\mathbf{Y}}$; `definiteCheck!` labels the slot (`_definitenessLabel`).
The certificates, gradients, point errors and Hessians work on the family's rows: `_familyRows` takes the rows of $\mathbf{x}$ and the fields on a family's blocks (views for one block, a gather into the workspace otherwise), `_scaledFields` forms $\mathbf{Y} = \hat{\mathbf{Y}}\mathrm{diag}(\boldsymbol{\mu})$ in the workspace, `_energy` forms $\mathbf{R}$ source by source (inner products of columns, no $n\times K$ temporary), and `_pointErrorNorm` forms $\mathbf{e}_{f} = \mathbf{E}_{f}\mathbf{1}$ as a product with ones in the workspace.
The Hessian $H_{ij} = 2\mathop{\mathrm{Re}}\sum_{k}\hat{\mathbf{g}}_{i,k}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\hat{\mathbf{g}}_{j,k}$ takes the columns $\hat{\mathbf{g}}_{j,k}$ from `hMul!` on each active term's rows (`_hessianColumns!`: $[\mathbf{x}\ \mathbf{Y}]$ lifted by `_liftedMoments!` once per placement, the blocks of a family in its order, on their rows only (`_blockRuns`), and each term's product written into its columns of $\mathbf{G}$ directly when the blocks are consecutive and in order (`_blockRowRange`), or otherwise into the workspace and scattered by `_scatterRows!`); with a direct method it reads $\mathbf{A}_{\boldsymbol{\lambda}}^{-1}$ through them by the energy split (`_energyHessian`, on `_energySplit!` and `_energyParts` of `src/solve.jl`) from the setup the slot's solve kept (`_slotSetup`), and with conjugate gradients it brackets them by quadrature (`_quadratureHessian`, on `_quadratureSolve!` and `_preconditionedBound` of `src/solve.jl`); `_solvedHessian`, the solve-based form, is the direct methods' form with rule parts (§11) and the reference of the tests and experiments.
`hessianTimes!` assembles $Q(\mathbf{v}) = \sum_{j}v_{j}q_{j}$ in a per-workspace copy of the slots' structure (`_workspaceScratch`, built at its first use by the task using that workspace, so concurrent tasks do not race) and solves once with $1 + K$ columns, by the split-refined solve (`_splitSolve!`) with a direct method; each term's columns, from the same lift (a family's rows of it by `_familyLift`), meet the solution in a sum that forms no product array (`_sumOf`).
`solve!` keeps its setup with the slot (`_solveKeepingSetup!`, into the slot's own `setupWorkspace`), from which the direct definite checks start (`_keptSystems`); see "The Hessian" below.
The operations on shared state are serial, and do only what their change requires.
`updateRepresentative!` and `compress!` change every slot's $\mathbf{A}_{\boldsymbol{\lambda}}$, so they copy the current slot's multipliers into the others and reset every slot (`_resetEvalSlots!`, `_invalidate!`): stage `:multipliers`, label `:unverified`, and no wall direction, last check, Hessian report or kept setup, all of which belong to the quadratic before (the last check and the Hessian report survived until 2026-11-28, so `certificates` could report a definite check of the old quadratic).
The wall sources leave $\mathbf{A}_{\boldsymbol{\lambda}}$ alone: `addWallSource!` sends each solved slot back to `:assembled`, its fields a column short, and keeps the labels; `removeWallSource!` and `setWallMagnitudes!` change no stage or label, and removing the last source drops each slot's fields' `SolveResult`, which `certificates` reported after the fields had gone until 2026-11-28.

**Built** (2026-11-22, three steps, each with its tests on the CPU and JLArrays with scalar indexing disabled, in Float64, ComplexF64, Double64 and BigFloat, and every result of the bit-identity harness bit for bit `main`'s).

1. The quadratic layer became a module of its own, exporting nothing and declaring its interface `public`.
2. What the Lagrangian needs from the solvers (§6, §7): the in-place and combined solves, `definiteCheck!(w, q)`, sum plans, compression per core component, `coreRank`, `statusCounts = false`, `InertiaCount`, `EigenResult`'s `bracket` and the public `workspaceArray`.
   Measured (`experiments/lagrangianNeeds.jl`, `results/lagrangianNeeds-5a6cb94.txt`; each pair alternated call by call, minima, one core, workspaces reused):

   | instance | calls | new | old | ratio |
   |---|---|---|---|---|
   | L0, $n = 10^{6}$, $\kappa = 1$ | `solve!(x, Y, q, W)` / `solve(q)` + `solve(q, W)`, 4 sources | 92 ms | 111 ms | 1.21 |
   | | `solve(q)`, `statusCounts = false` / `true` | 36 ms | 44 ms | 1.22 |
   | | `definiteCheck`, `InertiaCount` / `DirectEigen` | 9.0 ms | 202 ms | 22 |
   | | `weightedSum!`, a plan built once / per call | 6.6 ms | 6.9 ms | 1.04 |
   | L0, graded | `solve!(x, Y, q, W)` / two calls | 99 ms | 109 ms | 1.11 |
   | | `statusCounts = false` / `true` | 36 ms | 43 ms | 1.19 |
   | | `InertiaCount` / `DirectEigen` | 9.3 ms | 677 ms | 72 |
   | L1pairs, $10^{6}$ pairs | `solve!(x, Y, q, W)` / two calls | 380 ms | 549 ms | 1.44 |
   | | `statusCounts = false` / `true` | 175 ms | 210 ms | 1.20 |
   | | `InertiaCount` / `DirectEigen` | 90 ms | 584 ms | 6.5 |
   | | `weightedSum!`, plan / per call | 16 ms | 18 ms | 1.07 |
   | L1chains, $4\times 10^{5}$ coordinates | `solve!(x, Y, q, W)` / two calls | 177 ms | 289 ms | 1.63 |
   | | `statusCounts = false` / `true` | 77 ms | 129 ms | 1.67 |
   | | `InertiaCount` / `DirectEigen` | 118 ms | 1153 ms | 9.7 |

   The combined solve saves the setup, the more where it factors the pointwise part (chains); without its status counts the solve skipped two bordered systems, or one factorization of the pointwise part with larger components (one since 2026-11-28, §6); `InertiaCount` skips the bisection and the eigenvector.
   Building a plan per call costs little at level one, whose terms have few groups and no couplings to match; the plan matters for its merges and for keeping an evaluation slot's structure fixed.
3. The Lagrangian, its families and evaluation slots, with tests of: level zero of subset sum against its closed form, to $10^{-16}$ in Float64; the evaluation slot's quadratic against the plain weighted sum, with level one at 7 columns; folding that leaves $\mathtt{D}$ unchanged; the identity $\breve{\mathtt{D}} - \breve{\mathtt{P}} = \boldsymbol{\lambda}^{\intercal}\mathbf{e} + 2\mathbf{R}$ (its defect about $3\times 10^{-32}$ in Double64) and $g = \mathbf{r}^{\intercal}\mathbf{e}$; the gradient and the Hessian against central differences, in Double64 and BigFloat; weak duality against exact answers; a damped Newton descent on the Lagrangian's derivatives that reaches the level-zero optimum; the labels each definite-check method gives, stale use, label resets and `accept!`; and concurrent tasks, each in its own workspace, bit for bit the sequential results.

   Measured (`experiments/benchmarks.jl dual`, `results/benchmarks-1fa5d14.csv`), the Lagrangian's dual step (`updateRepresentative!`, `assemble!`, `solve!`, `definiteCheck!` when asked for or when the count at zero sees a negative eigenvalue, `certificates`) beside a hand-written one (`weightedSum!`, `solve(q)` and `solve(q, W)`, its own point errors), on L0 at $\kappa = 1$ with four sources: at $n = 10^{6}$ 437 ms against 428 ms with the check and 158 against 159 ms without it, with $\mathtt{D}$ bit for bit and $\mathbf{R}$, $\lVert\mathbf{e}\rVert_{\infty}$ and $\boldsymbol{\lambda}^{\intercal}\mathbf{e}$ to $5\times 10^{-15}$ relative; the Lagrangian computes more (the Shor value, the gradient, the defect) and allocates less.
   `certificates` forms no $n\times K$ temporaries (one inner product per source for the energy, a product with ones for the point-error norm), which took it from 72 to 53 ms and its allocations from 88 to 48 MB at $n = 10^{6}$ with four sources; what remained was in `evaluate` and `pair`, and the lazy sums removed it (§9, 2026-11-24: 42 ms, nothing allocated).
   A product family's point errors formed $\overline{\mathbf{a}}\circ\mathbf{x}$ and $\overline{\mathbf{a}}\circ\mathbf{Y}$ to sum them, $n(1 + K)$ entries per family and call, until they went through `_sumOf` and `_columnSums` (2026-11-28): on a device they form nothing of size $n$, and on the host the vector's sum forms nothing and moves within the pairwise sums' rounding, while the column sums are formed as before, bit for bit.

**Decided while building and reviewing it** (2026-11-22 and 2026-11-23).

- **Names.** Slots are evaluation slots (`evalSlots`, `evalSlot`, `currentEvalSlot`, `StaleEvalSlotError`); "fake sources" are wall sources throughout (the wall-source energy $\mathbf{R}$, `addWallSource!`, `wallSources`).
- **Workspaces, not workers.** The caller declares `workspaces = N`, and the operations take `workspace = k`, the index of one; one workspace per task, or one per evaluation slot to keep each slot's storage sized for it.
- **No `scalar` field**: a scalar constraint is the family without a combine function (its type parameter is `Nothing`).
- **`solve!(L, evalSlot)` returns `(stationary, fields)`**, the two `SolveResult`s (`fields` is `nothing` without sources), and the slot keeps them for its certificates.
- **The Hessian is symmetrized**, with zero rows and columns for inactive multipliers.
- **Argument errors come before stale-evaluation-slot errors**, so a wrong call is reported as one whatever the slot's stage (`gradient!`, `errors!`, `hessian!` and `hessianTimes!` checked the stage first until 2026-11-28).
- **`errors!` into an array on another device** forms the errors on the Lagrangian's device and copies them over with a warning, as the in-place operations of the quadratics do.
- **A `ScalarConstraint`'s point errors pair the Lagrangian's copy of its quadratic** (converted to the Lagrangian's element type and device), the copy the gradient pairs.
- **Julia 1.10: no reshape of a vector that is resized later.** On 1.10, `reshape(L.μ, 1, K)` marks μ as sharing its data, and the mark stays after the reshape is gone; every later `push!` or `deleteat!` on μ then throws, so `addWallSource!` and `removeWallSource!` failed once an evaluation slot's fields had been scaled. The row is reshaped from a copy of μ (`permutedims(μ)`, for a vector, is itself a reshape and failed too).
- **Newton from λ = 1 on the negative branch slides toward the origin.** There $\mathtt{D}\to 0$ along the rays of the orthant and the Hessian degenerates, so the test starts on the branch; input for the optimization policies.
- **One package** (fourth review): the Lagrangian enhances the quadratics and belongs with them; together they serve nearly any QCQP, and what general applications still need is a dense quadratic part and instructions for writing rule parts (§11). Nothing moved numerically.
- **Embedding a Lagrangian** (fourth review): `embed(L, blockSizes, into; …)` places a Lagrangian into a larger layout, as when new moments enter as auxiliary variables, mirroring `embed` for a quadratic; it carries the objective, every family with its placement, representative, compressed constraint and fold, the multipliers of the slots the caller names, and the wall sources the caller names, their unit directions padded with zeros and kept to the last bit. With a decoupled auxiliary block the embedded Lagrangian's $\mathtt{D}$, $\mathbf{R}$ and $\boldsymbol{\lambda}^{\intercal}\mathbf{e}$ are the original's.
- **Namespace: qualification, not a prefix.** Nothing is exported; callers write `import Quadratics as Quad` and `Quad.solve(q)`. Clashes come from `using` two modules that export different functions of the same name, in practice generic verbs: `solve` with SciML, `lift` and `scale!` with Makie, and `dual`, `gradient` and `hessian` with JuMP and Zygote. Qualification avoids them without renaming anything.

**Postponed.**

- **Re-factorization at a fold**, for a family whose fold would not keep the structure: a thin QR of the lifted $\hat{\mathbf{U}} = [\boldsymbol{\beta}^{\dagger};\ \mathbf{U}]$, an eigendecomposition of $\mathbf{R}\mathbf{C}\mathbf{R}^{\dagger}$, and truncation at an explicit tolerance, with the dropped part reported. It needs a thin QR in faer, LAPACK, the pure-Julia pipeline and on the device (the alternative, the Gram-based thin decomposition that §6 uses when there is no diagonal, squares the conditioning). Every family now supplies a combine rule that keeps its structure, so this waits for one that cannot.
- **The Hessian in the underlying multipliers.** For a diagonal family the half-gradient columns are diagonal, $\hat{\mathbf{G}}_{k} = \mathrm{diag}(\mathbf{g}_{k})$, so $\mathbf{H} = 2\thinspace \mathrm{Re}\big[(\sum_{k}\bar{\mathbf{g}}_{k}\mathbf{g}_{k}^{\intercal})\circ\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\big]$. Without couplings $\mathbf{A}_{\boldsymbol{\lambda}}^{-1}$ is diagonal plus rank $r$ (Woodbury), so $\mathbf{H}$ is diagonal plus rank at most $r(1 + K)$: itself a diagonal-plus-low-rank quadratic, and at level zero a Newton step in the underlying multipliers costs $O(n)$. A tool for update policies.

### The Hessian (2026-11-24)

Steps 0 to 2 of the plan for cheaper Hessians of the dual; its third, conjugate gradients with quadrature bounds, was built on 2026-11-25 (below).
The measurements are `experiments/hessian.jl` (Newton steps, the Hessian's parts, the precision of its forms on a suite and on adversarial cases) and `experiments/abHessian.jl` (before and after, alternating).

**What it cost** (step 0; `results/hessian-breakdown-44cbc38.txt`, `results/hessian-step-44cbc38.txt`).
`hessian!` was one `solve!(Z, q, G)` with $m(1 + K)$ columns, the setup, the bordered solves, a residual per column and a refinement step, and with couplings the map back from the factor basis, followed by the products $\mathbf{G}_{k}^{\dagger}\mathbf{Z}_{k}$.
At $n = 10^{6}$ it took 48 ms (level zero, $F = 1$, $K = 0$) to 1.93 s (level one's five families folded, $m = 10$, $K = 4$), 60% of the Newton step there (3.2 s); the setup was 10 to 92 ms of it, the residuals and refinement about as much as the solves, and forming the columns 20%.

**The slot keeps its setup** (step 1).
The direct solve's `_DirectSetup` (the shifted systems, the factorization of the pointwise part and the compression at $\sigma = 0$, the partition and the bordered system) is kept with the evaluation slot while it is solved, in storage the slot owns (`setupWorkspace`), and dropped when its quadratic changes or a wall source is added.
`hessian!` and `hessianTimes!` use it when their `DirectSolve` factors and partitions alike (`smallDiagonal`, `coreTolerance` and `pointwise` equal; the status counts aside), and build a setup without status counts otherwise; the direct checks (`InertiaCount`, `DirectEigen`) start from what in it depends on neither the shift nor their options, the pairs' eigendecompositions, the groups rotated on them and the scales, and where it holds at every shift the factorization and compression (same `coreTolerance`).
Nothing moves: the solve, the checks and the Hessian from a kept setup are those of a fresh one bit for bit, tested on level one, pairs and chains on the CPU and JLArrays, including another slot solved in the same workspace in between.
The setup lived in the caller's workspace before; it cannot stay there, since any other operation in that workspace would overwrite it, so a Lagrangian with $N$ slots now holds up to $N$ setups (the compression's rotated columns, $1/d$, and with couplings the pointwise factorization), one more per slot than a shared workspace held.

**The solve's form cancels, and so does the plan's Schur form.**
For $\mathbf{x} = \mathbf{A}^{-1}\mathbf{g}$ by the bordered system, the solve's $\mathbf{g}^{\dagger}\mathbf{x} = \mathbf{g}_{\bar{S}}^{\dagger}\mathbf{W}\mathbf{g}_{\bar{S}} - \mathbf{m}^{\dagger}\boldsymbol{\eta} + \mathbf{g}_{S}^{\dagger}\mathbf{x}_{S}$ (with $\mathbf{W} = \mathbf{D}_{\bar{S}}^{-1}$ and $\mathbf{m} = \mathbf{U}_{\bar{S}}^{\dagger}\mathbf{W}\mathbf{g}_{\bar{S}}$) and the plan's Schur form $\mathbf{g}_{\bar{S}}^{\dagger}\mathbf{W}\mathbf{g}_{\bar{S}} + \mathbf{h}^{\dagger}\mathbf{B}^{-1}\mathbf{h}$ are one large positive term and one large negative term when $\mathbf{g}$ lies along a dominant factored direction, and lose $\varepsilon$ times about $\boldsymbol{\Lambda}\mathbf{U}^{\dagger}\mathbf{W}\mathbf{U}$: $\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s}$ for subset sum, $10^{13}$ to $10^{25}$ for weights of 20 to 40 bits.
Refinement cannot recover it, since the correction is solved with the same system.
At level zero this is no corner case: at a stationary point the binary family's half-gradient is $\mathbf{r}\circ(\tfrac{1}{2} - \mathbf{x}) = \mathbf{s}(\mathbf{s}^{\intercal}\mathbf{x} - v)/\lambda$, exactly along $\mathbf{s}$.
Against the exact compression of the same columns (in BigFloat; the reference for the algorithm alone; `hessian.jl precision`, `results/hessian-precision-44cbc38-energy.txt`, $n = 40$, the scaled error $\max\lvert H_{ij} - R_{ij}\rvert/\sqrt{\lvert R_{ii}R_{jj}\rvert}$):

| instance | energy split | its cancellation factor | the solve's form |
|---|---|---|---|
| level zero, $\kappa = 0.5$, multipliers 1, no wall sources | $1.2\times 10^{-16}$ | 1 | $2.0\times 10^{-6}$ |
| level zero, $\kappa = 0.5$, multipliers $10^{-6}$, no wall sources | $1.2\times 10^{-15}$ | 1 | 18 |
| level zero, $\kappa = 1$, no wall sources | $2\times 10^{-17}$ | 1 | $1.3\times 10^{-11}$ to $1.8\times 10^{-11}$ |
| level zero, two wall sources of magnitude $10^{-4}$ | $10^{-17}$ to $10^{-16}$ | 1 | the same |
| level one ($\kappa = 1$; also with a binary multiplier $10^{-12}$) | $5\times 10^{-15}$ | 13.5 to 14.3 | $5\times 10^{-14}$ to $6\times 10^{-14}$ |
| an auxiliary block coupled entrywise; chains | $3\times 10^{-17}$ to $3.5\times 10^{-16}$ | 1 | the same |
| inside the negative branch's wall, $\delta = -0.5$, $-10^{-3}$, $-10^{-6}$ | $10^{-17}$, $1.7\times 10^{-13}$, $2.3\times 10^{-10}$ | 1.4, $2\times 10^{3}$, $1.9\times 10^{6}$ | $1.1\times 10^{-16}$, $2.4\times 10^{-13}$, $2.7\times 10^{-11}$ |

Without wall sources, the setting of a dual loop's first inner minimization, the solve's form was off by up to 18 times the Hessian; with wall sources the fields' terms dominate and hide the $k = 0$ column's loss.

**The energy split** (step 2, in place of the Schur form; `_energySplit!`, `_energyParts`).
The bordered system gives $\mathbf{x}_{S}$ and $\boldsymbol{\eta}$, and $\mathbf{x}_{\bar{S}} = \mathbf{W}\mathbf{g}'$ with $\mathbf{g}' = \mathbf{g}_{\bar{S}} - \mathbf{U}_{\bar{S}}\boldsymbol{\eta}$: the elimination read before its division by $\mathbf{D}$.
With $\boldsymbol{\zeta} = \mathbf{U}^{\dagger}\mathbf{x} = \boldsymbol{\Lambda}^{-1}\boldsymbol{\eta}$, the energy of $\mathbf{x}$ splits along the parts of $\mathbf{A} = \mathbf{D} + \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\dagger}$,

```math
  \mathbf{g}_{i}^{\dagger}\mathbf{A}^{-1}\mathbf{g}_{j} = \mathbf{x}_{i}^{\dagger}\mathbf{A}\mathbf{x}_{j} = \mathbf{g}_{i}'^{\dagger}\mathbf{W}\mathbf{g}_{j}' + \mathbf{x}_{S,i}^{\dagger}\mathbf{D}_{S}\mathbf{x}_{S,j} + \boldsymbol{\eta}_{i}^{\dagger}\boldsymbol{\Lambda}^{-1}\boldsymbol{\eta}_{j},
```

three Gram matrices, so the compression is Hermitian by construction and each term is positive semidefinite when $\mathbf{D}$ and $\boldsymbol{\Lambda}$ are: nothing can cancel then.
A column along $\mathbf{U}$ leaves a small $\mathbf{g}'$, whose rounding enters squared; and with $S$ empty the split is stationary in $\boldsymbol{\eta}$ (it is $\mathbf{x}^{\dagger}\mathbf{D}\mathbf{x} + \boldsymbol{\eta}^{\dagger}\boldsymbol{\Lambda}^{-1}\boldsymbol{\eta}$ on $\mathbf{D}\mathbf{x} + \mathbf{U}\boldsymbol{\eta} = \mathbf{g}$, minimal there when $\mathbf{D}$ and $\boldsymbol{\Lambda}$ are positive definite), so the error of the small solve enters to second order too.
With couplings the columns go into the factor basis once, $\mathbf{T}^{-1}\mathbf{G}$, and nothing comes back.
It costs the bordered solve's own products, the measurements $(\mathbf{W}\circ\mathbf{U})^{\dagger}\mathbf{G}$, $\mathbf{g}' = \mathbf{G} - \mathbf{U}\boldsymbol{\eta}$ formed in place and $\mathbf{W}\mathbf{g}'$, then the Gram products block by block; no residual, refinement or map back follows, and the setup is the solve's.

**Neither a projection nor a fallback.**
Projecting each column onto the range of $\mathbf{U}$ in the inner product of $\mathbf{W}$ was tried first: it needs $(\mathbf{U}^{\dagger}\mathbf{W}\mathbf{U})^{-1}$, which level one makes singular (the interval families' fixed sides $\mathbf{1}$ and $-\mathbf{1}$ do not merge: condition number $5\times 10^{27}$, errors 0.4 to 1.7), and where a coordinate of $S$ carries a stiff column it cancels inside its small system ($6\times 10^{-2}$); its cancellation factor stayed 1 in both.
The energy split needs no such inverse.
The plan's fallback to the refined solve, for columns whose cancellation factor exceeds a threshold, would win little and could lose everything (`hessian.jl adversarial`, `results/hessian-adversarial-44cbc38-energy.txt`).
On adversarial cases (the negative branch's wall approached to $\delta = -10^{-9}$ and crossed, cores of both signs that nearly cancel, chains with indefinite pointwise parts, a diagonal entry of $10^{-10}$, $10^{-14}$ or 0 under a stiff column) the solve was at most 2.7 times more accurate (chains, cancellation factor 112) and usually less, and on the precision suite at most 8.5 times (the wall at $\delta = -10^{-6}$ with wall sources: $2.7\times 10^{-11}$ against $2.3\times 10^{-10}$), the split staying within $\varepsilon$ times its cancellation factor in each; where a coordinate of $S$ carries a stiff column the solve was off by 1 and 380 relatively, the split by $10^{-16}$ to $4\times 10^{-7}$.
So the factor is reported, and nothing falls back: a threshold would trade a factor of a few near the wall for a failure where the bordered system is stiff.

**`hessianTimes!`** splits only its $1 + K$ combined columns $\mathbf{c}_{k}$, by `_splitSolve!`: the bordered system with one step of refinement of the split's two relations, $\mathbf{D}_{S}\mathbf{x}_{S} + \mathbf{U}_{S}\boldsymbol{\eta} = \mathbf{c}_{S}$ and $\mathbf{U}_{\bar{S}}^{\dagger}\mathbf{W}\mathbf{g}' = \boldsymbol{\Lambda}^{-1}\boldsymbol{\eta} - \mathbf{U}_{S}^{\dagger}\mathbf{x}_{S}$, whose residuals are solved for with the same system, so that $\mathbf{g}'$ keeps no rounding along $\mathbf{U}$.
The products $\hat{\mathbf{g}}_{i,k}^{\dagger}\mathbf{z}_{k}$ with every term's columns are then accurate without splitting those columns, and the product stays $O(n(m + p)(1 + K))$: against the exact products of its own columns (`hessian.jl precision`, on the scale $(\max_{i} R_{ii})^{1/2}(\mathbf{c}^{\dagger}\mathbf{A}^{-1}\mathbf{c})^{1/2}$ that bounds them), $10^{-17}$ to $4\times 10^{-15}$ with wall sources and $6\times 10^{-17}$ to $3\times 10^{-8}$ without, where the solve-based product lost up to 27; near the negative branch's wall both are at $\varepsilon$ times the cancellation factor.

**The report.** `hessianReport(L, k)` returns the slot's last `HessianReport`: the form (`:energy`, or `:quadrature` for conjugate gradients, below), the status (`:singular`, with $\mathbf{H}$ NaN, when the bordered system is), and the largest cancellation factor over the terms, $\sum\lvert\text{energies}\rvert/\lvert\sum\text{energies}\rvert$ for each term's diagonal entry, with $\lvert\mathbf{W}\rvert$, $\lvert\mathbf{D}_{S}\rvert$ and $\lvert\boldsymbol{\Lambda}^{-1}\rvert$ (the quadrature's fields are below).
Measured: 1 at level zero, 13.5 to 14.3 at level one (the product families' cores have both signs), $2\times 10^{3}$ to $2\times 10^{6}$ approaching the negative branch's wall, and the errors at most $\varepsilon$ times it.
At level one the factor grew with $n$ (57 at $n = 160$, 130 at 400): it came from the rotation of the product cores, not their signs, and with the balanced rotation of 2026-11-25 it is 1.04 at every $n$ (§6).
It is not a certificate, since none depends on the Hessian, and the certificates do not carry it.

**What the factor does not see.** The split inherits the bordered system's conditioning.
A diagonal entry of $10^{-14}$ under a stiff column of 30-bit weights, a coordinate of $S$, costs it $4\times 10^{-7}$ off the diagonal (the diagonal entries stay at $10^{-13}$) with the factor at 1 (above).
Stiff columns that are dependent but did not merge (equal columns with different offsets, in different components of the core) made that condition number about $\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s}$: an objective $-(\mathbf{s}^{\intercal}\mathbf{x})^{2}$ and a scalar constraint $-(\mathbf{s}^{\intercal}\mathbf{x} + 1)^{2}$ at 30 bits made the direct solve itself singular in Float64, and with an interval $(\mathbf{s}^{\intercal}\mathbf{x} - l)(u - \mathbf{s}^{\intercal}\mathbf{x})\geq 0$ beside the objective both Hessian forms lost alike in Double64 (about $10^{8}\varepsilon$, the solve's own residual at $\varepsilon$), with the cancellation factor at 1.
Since 2026-11-25 the compression collapses parallel columns within a group (§6), and both cases solve to $10^{-16}$ with the Hessian as accurate as its columns allow; parallel columns whose offsets do not complete a square (level one's interval sides, harmless since the balanced rotation of §6) and dependent columns that are not parallel stay apart.

**The inputs limit any form.** Without wall sources, near stationarity, the $k = 0$ term lies far below the rounding of the half-gradient it is built from: $\mathbf{r}\circ(\tfrac{1}{2} - \mathbf{x})$ cancels to about $10^{-13}$ from terms of order one, its rounding of about $10^{-16}$ adds about $10^{-31}$ to $\mathbf{H}$, and the Hessian of the exact $\mathbf{x}_{\circledast}$ is about $10^{-51}$ at $\kappa = 1$: against it, every form is off by up to $10^{19}$ there.
The split computes the Hessian of its inputs to rounding, which is all a form can do; with wall sources the fields' terms dominate and are well determined.

**Measured** (`experiments/abHessian.jl` under `abFrom.sh`, before and after alternating, minima of two rounds of three runs, one core; `results/ab-hessian-44cbc38.txt`), the direct method at $n = 10^{6}$ (L1chains: $10^{5}$ chains of four):

| instance | `hessian!` | `hessianTimes!` | `InertiaCount`, solved slot | Newton step |
|---|---|---|---|---|
| L0, $F = 1$, $K = 0$ | 41.9 → 14.6 ms | 58.6 → 35.3 ms | 8.2 → 6.8 ms | 96 → 72 ms |
| L0, $F = 1$, $K = 4$ | 187 → 68 ms | 249 → 152 ms | 7.4 → 6.5 ms | 358 → 235 ms |
| L0, $F = 5$, $K = 0$ | 436 → 170 ms | 245 → 180 ms | 48.7 → 21.8 ms | 663 → 386 ms |
| L0, $F = 5$, $K = 4$ | 1865 → 639 ms | 765 → 629 ms | 48.1 → 20.0 ms | 2437 → 1222 ms |
| L1pairs, $K = 4$ | 355 → 136 ms | 464 → 310 ms | 83.1 → 13.8 ms | 844 → 595 ms |
| L1chains, $K = 4$ | 126 → 37.5 ms | 138 → 77 ms | 107 → 100 ms | 271 → 187 ms |

`hessian!` is 2.6 to 3.4 times faster and the Newton step (the solve, its certificates, the gradient and the Hessian) 1.3 to 2.0 times; `InertiaCount` gains most where the kept setup holds at every shift (the pairs, 6 times) and least on chains, which factor anew at each shift.
`solve!` and `gradient!` stay within the machine's noise; `certificates`, whose code did not change, measured 1 to 8% slower in every instance, but timed on one slot with its setup kept and dropped, alternating, it took 14.1 and 14.4 ms (L0, $F = 1$, $K = 0$) and 46.7 and 47.8 ms ($K = 4$), the A/B's minima before the change: the kept setup does not slow it.
What remains of `hessian!` is mostly forming its columns (`results/hessian-breakdown-44cbc38-energy.txt`: 480 ms timed alone, against 678 ms for the whole `hessian!` at $F = 5$, $K = 4$, and at most 314 ms for the split with its Gram matrices, both parts timed with a clear or a copy of $\mathbf{G}$ that `hessian!` skips): every term lifted $[\mathbf{x}\ \mathbf{Y}]$ again, multiplied into the workspace, and its product was copied into $\mathbf{G}$.
Since 2026-11-25 $[\mathbf{x}\ \mathbf{Y}]$ is lifted once per placement (the blocks of a family, in its order: the five families of L0 share one), on the placement's rows only, and each product goes into its columns of $\mathbf{G}$ directly, a strided view that faer, BLAS and the GPU products take as they are; $\mathbf{G}$ is bit for bit the term-by-term one (tested on the CPU and JLArrays, with a family on blocks 3 and 1 that still scatters).
Forming the columns is 1.1 to 1.6 times faster at $n = 10^{6}$ (`results/hessian-columns-0335c11-lifted.txt`, the per-term path replicated and timed alternately in one process): 323 to 197 ms at $F = 5$, $K = 4$, 60 to 43 ms for the pairs, and 7.3 to 4.6 ms for the chains, whose family covers one block of four, where a first version that lifted all $n$ rows once per call took 6.4 ms.
Without sources ($K = 0$) the lift is a copy of $\mathbf{x}$ and the gain at most 1.2 times; at $n = 10^{4}$ it is within the noise.

### The Hessian by conjugate gradients with quadrature bounds (2026-11-25)

The third step of the plan for cheaper Hessians of the dual, for the problems that have no direct factorization (the photonic Hessians of §12); the plan is deleted, and its decisions are here.
With `ConjugateGradient`, `hessian!` had solved $\mathbf{Z} = \mathbf{A}^{-1}\mathbf{G}$ to the method's residual tolerance and formed $2\mathop{\mathrm{Re}}\sum_{k}\mathbf{G}_{k}^{\dagger}\mathbf{Z}_{k}$ (`_solvedHessian`, now the direct methods' form with rule parts and the reference of the tests and experiments).
It now solves only as far as $\mathbf{H}$ needs, and brackets it.
The measurements are `hessian.jl quadrature` (`results/hessian-quadrature-0335c11.txt`).

**The error is quadratic in the solves' errors.**
For any $\mathbf{Z}$, with the true residuals $\mathbf{R} = \mathbf{G} - \mathbf{A}\mathbf{Z}$ and the errors $\mathbf{E} = \mathbf{A}^{-1}\mathbf{R}$, $\mathbf{G}^{\dagger}\mathbf{A}^{-1}\mathbf{G} = \mathbf{Z}^{\dagger}\mathbf{G} + \mathbf{R}^{\dagger}\mathbf{Z} + \mathbf{E}^{\dagger}\mathbf{A}\mathbf{E}$ exactly.
So $\hat{\mathbf{H}} = 2\mathop{\mathrm{Re}}\sum_{k}(\mathbf{Z}_{k}^{\dagger}\mathbf{G}_{k} + \mathbf{R}_{k}^{\dagger}\mathbf{Z}_{k})$ misses $\mathbf{H}$ by $2\mathop{\mathrm{Re}}\sum_{k}\mathbf{E}_{k}^{\dagger}\mathbf{A}\mathbf{E}_{k}\succeq 0$, second order in the errors, where $\mathbf{G}^{\dagger}\mathbf{Z}$ alone would miss by $\mathbf{R}^{\dagger}\mathbf{Z}$, first order off the diagonal (the columns of different indices come from different Krylov spaces, so Galerkin orthogonality does not remove it).
By Cauchy–Schwarz $\lvert H_{ij} - \hat{H}_{ij}\rvert\leq\sqrt{\beta_{i}\beta_{j}}$ with $\beta_{i} = 2\sum_{k}\lVert\mathbf{e}_{i,k}\rVert_{\mathbf{A}}^{2}$, so a relative tolerance $\tau$ on every $\beta_{i}/H_{ii}$ gives $\lvert H_{ij} - \hat{H}_{ij}\rvert\leq\tau\sqrt{H_{ii}H_{jj}}$, the accuracy in the Jacobi scaling of $\mathbf{H}$, independent of the multipliers' units.

**Gauss quadrature bounds the energies** (`_quadratureSolve!`; Golub and Meurant, Matrices, Moments and Quadrature, 2010; Strakoš and Tichý 2002; Meurant and Tichý 2013).
Each column runs its own preconditioned conjugate gradients from $\mathbf{z}_{0} = \mathbf{0}$, all with one product per iteration as in `solve!`.
After $k$ steps the Gauss rule $\ell = \sum_{i < k}\alpha_{i}\mathbf{r}_{i}^{\dagger}\mathbf{M}^{-1}\mathbf{r}_{i}$ is a lower bound, with $\mathbf{g}^{\dagger}\mathbf{A}^{-1}\mathbf{g} - \ell = \lVert\mathbf{e}_{k}\rVert_{\mathbf{A}}^{2}$, and for $0 < \mu\leq\lambda_{\min}(\mathbf{M}^{-1}\mathbf{A})$ the Gauss–Radau rule bounds the error's energy above, $\lVert\mathbf{e}_{k}\rVert_{\mathbf{A}}^{2}\leq\gamma_{k}\mathbf{r}_{k}^{\dagger}\mathbf{M}^{-1}\mathbf{r}_{k}$ with $\gamma_{0} = 1/\mu$ and $\gamma_{k+1} = (\gamma_{k} - \alpha_{k})/(\mu(\gamma_{k} - \alpha_{k}) + \delta_{k+1})$, $\delta_{k+1}$ the ratio of consecutive $\mathbf{r}^{\dagger}\mathbf{M}^{-1}\mathbf{r}$.
A Hessian index's $1 + K$ columns form a group, and a column stops once $(1 + K)\thinspace b\leq\tau\sum\ell$ over its group, so that $\beta_{i}\leq\tau H_{ii}$; the columns of an index that converges early stop early.
$\tau$ is `hessian!`'s `tolerance`, by default the method's own ($\varepsilon^{2/3}$): the energy needs only $\sqrt{\tau}$ on each solve, about half the iterations of the residual test at the same $\tau$, and a Newton loop can pass a forcing term that tightens with the gradient (Eisenstat and Walker 1996).

**The node: a lower bound on the preconditioned spectrum, certified by inertia** (`_preconditionedBound`).
With $\mathbf{M} = \lvert\mathbf{D}\rvert$ ($\lVert\mathbf{A}\rVert$ for zero entries), or $\mathbf{T}\lvert\mathbf{D}_{T}\rvert\mathbf{T}^{\dagger}$ with couplings, the preconditioned operator is $\mathbf{N} = \mathbf{J} + \tilde{\mathbf{U}}\boldsymbol{\Lambda}\tilde{\mathbf{U}}^{\dagger}$, $\mathbf{J} = \mathrm{sign}(\mathbf{d})$ and $\tilde{\mathbf{U}} = \mathbf{M}^{-1/2}\mathbf{U}$ in the compression (in the factor basis with couplings, §6).
In each sign class $s$ the coordinates orthogonal to its rows of $\tilde{\mathbf{U}}$ are eigenvectors with eigenvalue $s$, and on the rest $\mathbf{N}$ acts as $\mathrm{diag}(\mathbf{I}, \mathbf{J}_{\text{rest}}) + \mathbf{R}\boldsymbol{\Lambda}\mathbf{R}^{\dagger}$, of order at most $2p$: $\mathbf{R}_{+}^{\dagger}\mathbf{R}_{+} = \tilde{\mathbf{U}}_{+}^{\dagger}\tilde{\mathbf{U}}_{+}$ from one weighted Gram matrix, and the rows of the classes 0 and $-1$ themselves, which must be at most $p$ for $\mathbf{A}\succ 0$ (`_preconditionedEstimate`).
Its smallest eigenvalue is an estimate, and its rounding is that of the stiff columns; the bound is certified by an inertia count of $\mathbf{A} - \mu\mathbf{M}$, which is the compression with the diagonal $\mathbf{d} - \mu\lvert\mathbf{d}\rvert$ (congruent to it with couplings), counted by its bordered system with the options of a direct `eigenMethod` (`_generalizedCount`): no negative eigenvalue, so $\mathbf{A}\succeq\mu\mathbf{M}$.
The candidate is $7/8$ of the estimate, at most $3/4$ (so that $\lvert d_{i} - \mu\lvert d_{i}\rvert\rvert\geq\lvert d_{i}\rvert/4$ keeps the bordered system as small as $\mathbf{A}$'s own), quartered after a count that fails, four times.
On subset sum on the positive orthant $\mathbf{N} = \mathbf{I} + \tilde{\mathbf{s}}\tilde{\mathbf{s}}^{\intercal}$ and $\mu = 3/4$; on the negative branch it follows the wall ($0.29$, $4.4\times 10^{-4}$ and $4.4\times 10^{-7}$ at $\delta = -0.5$, $-10^{-3}$ and $-10^{-6}$); where $\mathbf{A}$ is indefinite the estimate is not positive and nothing is counted.
It costs the compression, one weighted Gram matrix and one bordered system, a few passes over $n$.
With an iterative `eigenMethod`, or no preconditioner, there is no certified node: the columns stop on their residuals, as in `solve!`, and the report's bounds are infinite.

**The curvature test of `solve!` misfires on stiff problems.**
`solve!` stops at $\mathbf{p}^{\dagger}\mathbf{A}\mathbf{p}\leq\mathtt{curvatureTolerance}\cdot\lVert\mathbf{A}\rVert\lVert\mathbf{p}\rVert^{2}$, which a positive definite $\mathbf{A}$ meets wherever its condition number exceeds $1/\mathtt{curvatureTolerance}$: subset sum at level zero with 20-bit weights ($\lVert\mathbf{A}\rVert\approx\mathbf{s}^{\intercal}\mathbf{s}$) and the negative branch stopped the solve-based form at its first or second iteration, so it returned nothing usable there (and for every instance at $n = 10^{6}$ measured below).
With the node certified, $\mathbf{A}\succeq\mu\mathbf{M}\succ 0$ is proven, and only a computed curvature $\leq 0$ stops the quadrature, as a breakdown; without the node it keeps `solve!`'s test.

**Two limits of finite precision, and what the report says about them.**

- *The inner products round.* On a column along a stiff factored direction the solves' $\mathbf{z}$ is nearly orthogonal to $\hat{\mathbf{g}}$, and $\mathbf{z}^{\dagger}\hat{\mathbf{g}}$ has the condition $\sum\lvert\mathbf{z}\rvert^{\dagger}\lvert\hat{\mathbf{g}}\rvert/\mathbf{z}^{\dagger}\hat{\mathbf{g}}$: $2.7\times 10^{4}$ at level zero with 20-bit weights and no wall sources, where the error is $8.4\times 10^{-13}$ (the energy split's $1.2\times 10^{-16}$, the solve-based form's $2.1\times 10^{-13}$).
  The largest condition over the indices is the report's `cancellation`; sums of $n$ terms, the products round to about $\sqrt{n}\varepsilon$ times it ($5.0\times 10^{-12}$ at $n = 10^{6}$ on the negative branch, condition $2\times 10^{3}$), which the tests allow beside the bounds.
- *The iterates stagnate.* At $\lambda\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s}\approx 10^{25}$ (40-bit weights) conjugate gradients reach their attainable accuracy within a few iterations: the true error's energy stays at $6\times 10^{-9}$ of $H$ while the recurrence goes on to $10^{-47}$, and the Gauss–Radau bound, which is the recurrence's, falls below the true error (traced in BigFloat).
  The true residual cannot bound it, since it lies along the stiff directions ($\mathbf{r}^{\dagger}\mathbf{M}^{-1}\mathbf{r}/\mu$ was $10^{17}$ times $H$); but the Gauss rule $\ell$ of the recurrence and each column's own $\hat{h} = \mathrm{Re}(\mathbf{z}^{\dagger}\hat{\mathbf{g}} + \mathbf{r}^{\dagger}\mathbf{z})$ from the true residual are equal in exact arithmetic, and once rounding takes over $\ell$ climbs past $H$, so their drift $\lvert\ell - \hat{h}\rvert$ covers what $b$ no longer does.
  The bounds include the drift, and the status is `:stagnated` where the drift alone exceeds the tolerance: then they estimate the error (within a factor of three on the suite: one instance, level one with a binary multiplier of $10^{-12}$, has an entry off the diagonal at 2.7 times its estimate), and with `:converged` they bound it.

On the precision suite at $n = 40$ against BigFloat (the scaled error, as above), every positive definite instance converges or stagnates honestly; the solve-based form stopped on its curvature test in 13 of the 19:

| instance | status, iterations | errorBound | cancellation | error | solve-based form |
|---|---|---|---|---|---|
| level zero, $\kappa = 0.5$, multipliers 1, no / two wall sources | converged, 3 / 2 | $1.6\times 10^{-12}$ / $2.5\times 10^{-16}$ | $2.7\times 10^{4}$ / 1 | $8.4\times 10^{-13}$ / $7.3\times 10^{-17}$ | $2.1\times 10^{-13}$ / $9.6\times 10^{-17}$ |
| level zero, $\kappa = 0.5$, multipliers $10^{-6}$, no / two wall sources | stagnated, 4 / converged, 2 | $2.4\times 10^{-9}$ / $1.6\times 10^{-14}$ | $3.4\times 10^{8}$ / 1 | $6.4\times 10^{-9}$ / $4.5\times 10^{-15}$ | negative curvature |
| level zero, $\kappa = 1$, multipliers 1, no / two wall sources | stagnated, 11 / 3 | $1.6\times 10^{-5}$ / $2.6\times 10^{-9}$ | 276 / 1 | $9.8\times 10^{-9}$ / $4.6\times 10^{-10}$ | negative curvature |
| level zero, $\kappa = 1$, multipliers $10^{-6}$ | stagnated, 362; 1000 iterations with sources | $\infty$ | 1.3 to 282 | $2.5\times 10^{-2}$, $0.19$ | negative curvature |
| level one ($\mathbf{A}$ indefinite) | negative curvature, $\mu = 0$ | | | | negative curvature |
| level one with a binary multiplier $10^{-12}$; an auxiliary block coupled entrywise | stagnated, 11 to 18 | $1.9\times 10^{-7}$, $2.3\times 10^{-6}$ | 1.8, 1 | $1.6\times 10^{-7}$, $5.4\times 10^{-8}$ | negative curvature |
| chains, no / two wall sources | converged, 4 | $2.2\times 10^{-16}$ / $7.1\times 10^{-12}$ | 1 | $2.7\times 10^{-17}$ / $3.3\times 10^{-12}$ | $2.7\times 10^{-17}$ / $8.2\times 10^{-17}$ |
| negative branch, $\delta = -0.5$, $-10^{-3}$, $-10^{-6}$ | converged, 4; 4; stagnated, 5 | $2.5\times 10^{-16}$, $4.9\times 10^{-12}$, $1.5\times 10^{-10}$ | 1.4, $2\times 10^{3}$, $2\times 10^{6}$ | $1.3\times 10^{-16}$, $1.4\times 10^{-13}$, $2.9\times 10^{-11}$ | $10^{-17}$, $4.4\times 10^{-12}$, negative curvature |

At its default tolerance the quadrature asks for $\varepsilon^{2/3}$ and gets it, where the solve-based form, solving every column to that residual, usually got more than it was asked (chains with sources: $3.3\times 10^{-12}$ against $8.2\times 10^{-17}$).
The direct method remains the precise route; conjugate gradients are for the problems without one.

**Measured at scale** (one core, minima of three runs, errors against the energy split; `results/hessian-quadrature-0335c11.txt`).
The positive definite instances of the suite factor in few iterations, since $\mathbf{N}$ is $\mathbf{J}$ plus a rank of 1 to 5; an objective of rank $p$ graded over three orders spreads $\mathbf{N}$'s spectrum and shows the iteration count:

| instance | solve-based: status, iterations, ms | quadrature, default $\tau$: iterations, ms | quadrature, $\tau = 10^{-6}$: iterations, ms |
|---|---|---|---|
| level zero, $n = 10^{6}$, $K = 0$ / 4 | negative curvature at 2 / 1 | 4, 91 / 2, 344 | 3, 83 / 2, 326 |
| negative branch, $\delta = -10^{-3}$, $n = 10^{6}$, $K = 4$ | negative curvature at 2 | 5, 513 | 5, 538 |
| rank 50, $n = 10^{5}$, $K = 4$ | converged, 128, 1464 | 77, 930 | 47, 585 |
| rank 200, $n = 10^{5}$, $K = 0$ | converged, 521, 15014 | 247, 7395 | 125, 4049 |

At the same tolerance the quadrature takes 47 to 60% of the solve-based form's iterations, as the plan estimated (1.6 and 2.0 times faster), and at $\tau = 10^{-6}$ 24 to 37% (2.5 and 3.7 times faster); an iteration costs about the same in both, and the node a few passes over $n$.
The saving is the second-order estimate's: $\hat{\mathbf{H}}$ needs the solves only to about $\sqrt{\tau}$, where the solve-based form, first order off the diagonal, needed $\tau$; what the quadrature adds is knowing when $\sqrt{\tau}$ is reached, with a bound, index by index.

**Only the active columns are multiplied** (built 2026-11-25).
With several families the indices converge at very different rates (`hessian.jl stopping`, `results/hessian-stopping-93bbba3.txt`, $n = 10^{5}$): with three families 58 to 64% of the column-iterations had gone to columns that had already stopped at the default tolerance, and 78 to 80% at $10^{-6}$, where twelve of the fifteen columns stop after the first iteration.
The $1 + K$ columns of one index may stop together (level zero: 10%, over two iterations) or not: on the one family of rank 50 a single column goes on alone for 61 of the 77 iterations (66%; 78% at $10^{-6}$).
`_quadratureSolve!` keeps the active columns in a block, the first $a$ columns of its arrays $\mathbf{E}$, $\mathbf{W}$, $\mathbf{P}$ and $\mathbf{A}\mathbf{P}$, and the products, the preconditioner and the updates work on the block's views.
A column that stops leaves the block for good: the block's last column takes its place, with its error and direction (`_leaveBlock!`; the leaving column's own are not read again, and $\mathbf{W}$ and $\mathbf{A}\mathbf{P}$ are recomputed before they are read).
The iterates stay in the caller's $\mathbf{Z}$, each in its own column, updated through the block's columns (`_blockColumns`: a range while they are contiguous, device indices otherwise), so nothing is put back at the end.
The workspace keeps one array per size, so the preconditioner's inner array and the sparse maps' host block take a `capacity` (`_precondition!`, `_transform!`): kept at the full width and used through a view, where a shrinking block would have allocated one of each size; and `_scratch` keys an array by the array that holds the data of `like` (§9), so that the views share it with the full arrays.
The bookkeeping is a few column copies per stopped column, against $a$ fewer products at every later iteration.
A last active column is multiplied beside a stale one, so that the change stays a pure refactor: faer takes a single column through its matrix–vector kernel, which rounds $\mathbf{U}^{\dagger}\mathbf{x}$ differently from its products of several (neither more accurately: within a fraction of $\varepsilon\sum\lvert\text{terms}\rvert$ either way, ahead of the block at one size and behind it at another), and the iterates would leave the path they follow in a block; two columns or more are bit for bit the whole block's.
With it the results are bit for bit those of every column multiplied, on the host and on JLArrays, on instances of one to five families, pairs and chains; without it (5fcee2d) the one family of rank 50 of `abQuadrature.jl`, whose block keeps a single column for 61 of its 77 iterations, had its Hessian moved within its bounds (the error against the energy split from $4.0$ to $4.6\times 10^{-12}$, with one more iteration at $10^{-6}$), an iteration's sensitivity to rounding, and beyond the $\varepsilon$ that a refactor may move a result by.
The second column costs little, since the factored products read $\mathbf{U}$ once whatever the block's width: at rank 200 ($10^{5}\times 200$, 160 MB) $\mathbf{U}^{\dagger}\mathbf{P}$ and $\mathbf{U}\mathbf{W}$ take 65 ms for fifteen columns, 62 for five, 42 for two and 39 for one, and at rank 50 14.8, 8.4, 5.6 and 4.8 ms (`hessian.jl stopping`, `results/hessian-stopping-93bbba3.txt`, with the rounding of $\mathbf{U}^{\dagger}\mathbf{x}$ alone and in a block).
For the same reason the products save less than the columns do, and the saving is mostly the work that grows with them: the updates, the preconditioner and the inner products.

Measured against every column multiplied, replicated and alternated call by call in one process (`hessian.jl block`, `results/hessian-block-93bbba3.txt`; the loops alone, the minimum of five calls each):

| instance | iterations | products, every column → block | default $\tau$, ms | $\tau = 10^{-6}$, ms |
|---|---|---|---|---|
| level zero, $n = 10^{6}$, $K = 4$ | 2, 2 | 15 → 14, 15 → 14 | 271 → 225 (1.21×) | 257 → 240 (1.07×) |
| negative branch, $\delta = -10^{-3}$, $n = 10^{6}$, $K = 4$ | 5, 5 | 30 → 26, 30 → 26 | 625 → 550 (1.14×) | 596 → 512 (1.16×) |
| auxiliary block (pairs), $\kappa = 0.5$, $n = 10^{5}$, $K = 4$ | 3, 2 | 20 → 17, 15 → 15 | 54 → 44 (1.23×) | 41 → 41 (1.00×) |
| level one, $\kappa = 0.5$, $n = 10^{5}$, $K = 4$ | 8, 5 | 450 → 207, 300 → 180 | 999 → 403 (2.48×) | 641 → 340 (1.89×) |
| rank 50, one family, $n = 10^{5}$, $K = 4$ | 77, 47 | 390 → 197, 240 → 102 | 1128 → 651 (1.73×) | 734 → 334 (2.20×) |
| three families, rank 50, $n = 10^{5}$, $K = 4$ | 63, 40 | 960 → 414, 615 → 146 | 1801 → 846 (2.13×) | 1362 → 377 (3.61×) |
| three families, rank 200, $n = 10^{5}$, $K = 4$ | 209, 116 | 3150 → 1152, 1755 → 370 | 16197 → 10792 (1.50×) | 10422 → 6046 (1.72×) |

Every result is bit for bit that of every column multiplied, and `hessian!` itself, run under `abFrom.sh` against 5eab298 (`abQuadrature.jl`), gives the same Hessians bit for bit on all of these at both tolerances (`results/ab-quadrature-5eab298-93bbba3.txt`; its times drifted by up to 40% between the two commits' runs, even where the block changes little, which is why the loops are timed alternately, call by call).

**Left open, and measured** (`hessian.jl stopping`, `results/hessian-stopping-c65c40c.txt`, $n = 10^{5}$).

- *Quadrature in `hessianTimes!` would not save.* Its entries $(\mathbf{H}\mathbf{v})_{i} = 2\mathop{\mathrm{Re}}\sum_{k}\hat{\mathbf{g}}_{i,k}^{\dagger}\mathbf{A}^{-1}\mathbf{c}_{k}$ are bilinear, first order in the solve's error: only the curvature $\mathbf{v}^{\dagger}\mathbf{H}\mathbf{v}$, a quadratic form, gains the squaring, and the adjoint solves that would make the entries second order are the full Hessian's.
  Stopped by quadrature on $\mathbf{v}^{\dagger}\mathbf{H}\mathbf{v}$ at $\varepsilon^{2/3}$ the solve takes 62 and 204 iterations (three families, ranks 50 and 200) instead of 101 and 398 by its residual, but the entries are then at $3\times 10^{-9}$ and $7\times 10^{-9}$ on the scale $\sqrt{H_{ii}\mathbf{v}^{\dagger}\mathbf{H}\mathbf{v}}$.
  At matched accuracy of the entries the two stops take the same iterations (62 and 69, 40 and 39; 204 and 233, 113 and 115), and with the true residual's correction even $\mathbf{v}^{\dagger}\mathbf{H}\mathbf{v}$ is as accurate after them.
  What saves is the tolerance itself, a forcing term: at $10^{-3}$ the residual stop takes 39 and 115 iterations with the entries at $3\times 10^{-7}$ and $10^{-7}$, which `hessianTimes!` gives today with `method = ConjugateGradient(tolerance = 1e-3)`.
  A quadrature would add a bound on the curvature, which a Newton–CG loop in the multipliers could use to stop its own iteration, but no speed.

## 11. Rule parts

Built 2026-11-26 from the plan "Rule blocks coupled to the package's parts" (discussions of 2026-11-24 and 2026-11-25); what the plan proposed and is not built yet is in `docs/plans/rules.md`.
The code is `src/rules/`: the interface (`interface.jl`), how rule terms meet the other parts (`structure.jl`), their place in the operations (`products.jl`), the reference rules (`reference.jl`), the direct methods (`coupled.jl`), MINRES and the iterative methods' rule rows (`iterative.jl`), the two-path Davidson method (`davidson.jl`), shift-and-invert Davidson (`shiftInvert.jl`) and the conformance kit (`conformance.jl`); the hooks in `src/solve.jl`, `src/quadratic.jl`, `src/placement.jl` and `src/qcqp/` dispatch on `q.rules === nothing` first, so a quadratic without rule terms runs the code of before.

A rule part is $-\mathbf{x}_{b}^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})\mathbf{x}_{b}$ on one block $b$, in addition to the block's stored parts, where $\mathbf{R}(\boldsymbol{\vartheta})$ is a family of Hermitian operators, linear in a parameter $\boldsymbol{\vartheta}$, known only through the rule's own code: the Green-function blocks of photonics (GilaElectromagnetics), or any operator someone can multiply by.
The aim that shaped every decision below: a new rule, or a new way of working with rules, should cost a subtype and a few methods, never a change to the solvers.

### What a rule provides

- **The rule holds what does not change, the parameter what the multipliers move.**
  The rule object holds the operator, its plans and buffers; the parameter lives in the quadratic, is copied with it, converted to its element type and device, and combined linearly in weighted sums.
  Linearity is what makes a Lagrangian work unchanged: $\lambda\mathbf{R}(\boldsymbol{\vartheta}_{1}) + \nu\mathbf{R}(\boldsymbol{\vartheta}_{2}) = \mathbf{R}(\lambda\boldsymbol{\vartheta}_{1} + \nu\boldsymbol{\vartheta}_{2})$.
- **Three ways to write one.**
  An `OperatorRule` is $\mathbf{R}(\boldsymbol{\vartheta}) = w\mathbf{R}_{0} + \mathrm{Diagonal}(\mathbf{d})$ with a `DiagonalParameter(w, d)`, and implements the product with $\mathbf{R}_{0}$, `applyOperator!`.
  A `PortRule` is $\mathbf{R}(\boldsymbol{\vartheta}) = \sum_{jl}\mathbf{L}_{j}^{\dagger}\mathrm{Diagonal}(\boldsymbol{\vartheta}_{jl})\mathbf{L}_{l}$ over $r$ ports, $\mathbf{L}_{1} = \mathbf{I}$, with a `PortParameter` (an $m\times r\times r$ array, one Hermitian block per pixel), and implements `portCount`, `applyPort!` and `applyPortAdjoint!` for $j\geq 2$: the photonic form with $\mathbf{L}_{2} = \mathbf{G}_{0}$, every material and multiplier dependence in $\boldsymbol{\vartheta}$ and the operator only in the ports.
  Any other `RulePart` implements `applyRule!` and brings a parameter of its own, with `parameterSize`, `absorbsPorts`, `absorb!`, `combineParameters!`, `copy` and `Adapt.adapt_structure`.
  The third way runs wherever the other two do since 2026-11-29, with an optional `parameterArrays` that says where such a parameter lives ("A parameter of one's own", below).
- **Optional methods unlock routes, each behind a trait that is false by default.**
  `rulePreconditioner(rule, ϑ, σ)`, a Hermitian positive definite $\mathbf{M}\approx\lvert\mathbf{R}(\boldsymbol{\vartheta}) - \sigma\rvert$, speeds MINRES, Davidson and the iterative methods: the identity by default, Jacobi's for an operator rule with `operatorDiagonal`, and Jacobi's for a port rule with `portDiagonal` (and `portColumnNorms`) for its ports, on $\vartheta_{11} + \sum_{j}2\mathrm{Re}(\vartheta_{1j}\circ\mathop{\mathrm{diag}}\mathbf{L}_{j}) + \sum_{j}\vartheta_{jj}\circ\lVert\mathbf{L}_{j}\mathbf{e}_{i}\rVert^{2}$ (exact for constant $\vartheta_{jj}$; the cross terms between ports $j, l\geq 2$ left out).
  For a translation-invariant Green function both diagonals are constant away from the boundary, so one product with a unit vector at a central pixel gives them: on the photonic toy this one-probe Jacobi took within a few solves of Jacobi with the exact diagonal (84 to 114 against 78 to 114 at 8 and 12 pixels a side), and four to five times fewer than no preconditioner on graded instances; `ruleFactorization` with `hasRuleFactorization` unlocks the exact solves, the counts and `DirectEigen`; `operatorNormBound` and `portNormBound` replace power-iteration estimates (a scale, not a bound) where a scale is needed; `ruleWitnesses`, candidate vectors for the bottom of $\mathbf{R}(\boldsymbol{\vartheta})$'s spectrum (plane waves at the extremes of a translation-invariant operator's symbol), start `TwoPathDavidson` there, before random vectors, and show a violation along them in the first step.
  Traits rather than abstract types, since the capabilities are independent: a port rule may or may not factor, an operator rule may or may not know its diagonal.
- **Factorizations and preconditioners are anything with `ldiv!`.**
  `ldiv!(Y, F, X)` is the protocol every Julia factorization already speaks (LinearAlgebra's, SparseArrays' CHOLMOD and UMFPACK, Pardiso.jl, CUDSS.jl), so a rule can return one as it is, wrapped only to report `ruleInertia(F)` (from its pivots, by Sylvester's law) and `perturbedPivots(F)`; `backwardError(F)` is optional.
  A factorization that perturbed pivots (PARDISO and cuDSS do, to finish an indefinite factorization) solves, but its count is that of a nearby matrix: the direct methods then report no count rather than a wrong one.
- **The generic methods constrain only the rule.**
  `rulePreconditioner(rule::OperatorRule, ϑ, σ)` and its kind leave the parameter and the shift untyped, so a rule's own method, on its type with any signature, is always the more specific; typing them (`ϑ::DiagonalParameter, σ::Real`) made a student's natural `rulePreconditioner(::MyRule, ϑ, σ)` ambiguous while this was built.
  The same trap reappeared in the optional methods' defaults (`portNormBound(::RulePart, ::Integer)`, and so `portDiagonal`, `portColumnNorms`, `ruleWitnesses`) and in the generic `applyRule!` (typed `Y` and `X`, against an operator rule's own fused product), until a test with rules written as a student writes them, every argument but the rule untyped, caught it; that test (`test_rules.jl`) now guards every optional method.
- **The reference rules.** `DenseRule` and `DensePortRule` hold dense matrices and provide every optional method (exact norms, a host eigendecomposition for the solves with a Bunch–Kaufman count for the inertia, and the preconditioners `:spectral`, the floored $\lvert\mathbf{R} - \sigma\rvert^{-1}$, `:diagonal` and `:identity`), each withheld on request, so that every route is tested against them.

### Rule terms in a quadratic

- **`RuleTerm(block, rule, ϑ)`, at most one per block.**
  The block is labelled `:rule` (§3); the parameter is converted to the quadratic's element type (`real(T)` for a diagonal parameter) and copied on its device; the rule is shared by `copy`, weighted sums and placement.
- **Terms on one block must share their rule, and their parameters combine.**
  A weighted sum combines the parameters of the terms on each block (`combineParameters!`, which may write into one of its sources), provided they hold the same rule: the same object, or rules equal by `==` (`_sameRule`); different rules on one block are refused, since a sum of two black boxes is a third that no parameter describes.
  Identity alone was not enough: moving terms to a device one by one gives each a copy of the rule (a Lagrangian moves its families to the objective's device), which the device tests of the rule Lagrangian refused, so the reference rules compare their matrices (on the host when they live on different devices) and a rule of one's own may define `==`.
  `scale!` scales the parameter, and a Lagrangian's objective and families share one rule per block, as photonics has one Green function per design region.
- **The operations.**
  `evaluate`, `pair`, `hPair`, `hMul!`, `applyA!` and `normBound` take each rule term through `applyRule!` on its block (`_applyRules!`, `_ruleEnergy`); `traceInner` throws `RuleUnsupportedError`, since a rule gives products, not entries; `homogeneousMatrix` forms the rule densely from products, for tests.
- **Couplings on ports.**
  `PointwiseCoupling(k, l, rows, cols, ξ; ports = (p_k, p_l))` attaches either side to a port: port 1 is a block's own coordinates, port $j\geq 2$ the output $\mathbf{L}_{j}\mathbf{x}_{l}$ of the port rule on that block, so that $\mathbf{A}[\text{coordinate}, (j, \text{pixel})] = \xi$ enters as rows of $\mathbf{L}_{j}$.
  This writes the photonic coupling of a density to the field $\mathbf{G}_{0}\mathbf{p}$ without the operator ever being stored; the ports are part of a coupling's pattern, so equal patterns still merge, and a port beyond 1 needs a port rule with that many ports on its block.
  The products apply them as gathers of the ports' values, one port product per port per operation (`_applyPortCouplings!`).

### A parameter of one's own (2026-11-29)

Built from the first item of the review's plan (`docs/plans/review.md`, 2026-11-28), which found the third way documented and broken: the norm estimate, the coupled system's border and `checkRule` took their device and element type from a built-in parameter's array (`_parameterArray`), which a parameter of one's own lacks, so `normBound` failed in the power estimate (`float(Any)`), `solve` in `_coupledSystem` (`_scratch` with `nothing`) even with a `ruleNormBound` of the rule's own, and `checkRule` refused the parameter.

- **The device and element type from the quadratic.** Wherever a parameter supplied them, the quadratic does: the border's buffers go on the device of `_prototype(q)`, and the norm of a rule at a parameter of its own is estimated on vectors like `_typedPrototype(q)`, an empty array on the quadratic's device in its element type T (the quadratic's own arrays may be real where T is complex, as D's are).
  That covers `normBound` (`_rulesNormBound`, the ports' norms included), the scale of the coupled systems (`_ruleShiftedSystems`), the error estimate of a rule block's solves (`_ruleSolveError`) and the Lanczos congruence's scaling (`_scaleRuleRows!`).
  In T, not complex: a real rule need not take complex vectors.
- **`like`, an argument of the estimate, not of `ruleNormBound`.** Beside a quadratic the package calls `_ruleNormBound(rule, ϑ, like)`: when the method of `ruleNormBound` that applies to the positional arguments is the generic estimate (`_genericNormBound`, by `which`), the estimate runs on vectors like `like` (`_estimatedRuleNorm`); any other method, a built-in kind's or a rule's own `ruleNormBound(rule::MyRule, ϑ)`, is called as it is (the tests' `BoundedOwnRule`).
  The plan's `like` was first a keyword of `ruleNormBound`, passed wherever the method took it (`hasmethod` with the keyword's name); the test of a rule's own bound caught it bypassing that bound: a call with a keyword goes to the most specific method that takes keywords, here the generic one, whenever the rule's own method takes none, and `hasmethod` answers for that method too. A keyword passed always would bypass such methods the same way, a third positional argument as the hook would leave them uncalled, and a trait (`hasRuleNormBound`) is one more name to get right; `ruleNormBound(rule, ϑ)` keeps its signature.
  Called alone, the generic estimate runs on the device of the parameter's arrays in complex arithmetic (any rule takes complex vectors), and for a parameter that declares none it throws, naming the ways out.
- **The built-in parameters as before.** Their estimates take their vectors from the parameter's array (real for a diagonal parameter) whatever `like` is (`_estimateLike`), and the border lands on the same device in the same type, filled before it is read.
  On 1004 results of every operation and method that reads a rule's norm, device or type, with the built-in parameters (a `DenseRule`, a `DensePortRule`, an operator rule from products only and a rule of the third kind with a `DiagonalParameter`, factored and not, at two shifts: `ruleNormBound`, `normBound`, products, energies, sums, the direct solves, `DirectEigen`, `InertiaCount`, both Davidson methods, Lanczos, conjugate gradients and every value of `checkRule`, on the CPU in Float64, Double64 and ComplexF64 and on JLArrays in Float64 and ComplexF64), every result is bit for bit that of `5635cd8`, by a script of the session in the manner of §9's harness, which has no rule parts.
- **The protocol for a parameter's arrays.** `parameterArrays(ϑ)`, optional and empty by default (`(ϑ.d,)` and `(ϑ.blocks,)` for the built-in kinds), says where a parameter lives and what it brings to a quadratic's element type: the parts of a new quadratic meet on its device (`_collectArrays!` of a rule term), a quadratic whose only arrays are its parameters' lives there (`_deviceArray`), a parameter whose arrays live elsewhere is moved to the quadratic's device by its `adapt_structure` (`_parameterAs`; it is copied in its own element type, which the package cannot convert), and `ruleNormBound` and `checkRule`, given the parameter alone, work on its device.
  Without it the quadratic's other arrays say where the parameter lives, which suffices everywhere but in a quadratic that holds nothing else, such as a family's representative of a constant and a rule term: it says nothing of its device, and does not move with a Lagrangian's objective (the manual says to declare the arrays there).
  Moving such a quadratic whenever its device is unknown was the alternative; it would rebuild quadratics that need no move, and touch the device rules of §9 for one corner.
- **The kit.** `checkRule(rule, ϑ; like)` runs on the device of `like`, of the parameter's arrays, or on the host, with T promoted from `like`'s element type as well; for a parameter of one's own it checks linearity with the `ϑ₂` given, and a rule of the third kind that defines its own `ruleNormBound` has it checked as a bound against the dense norm (the method that applies is not the generic estimate, `_genericNormBound`, by `which`), where every such rule's had been taken for an estimate.
- **The tests** (`test_ruleParameter.jl`): R(ϑ) = s·R₀ + Diagonal(d) with ϑ a struct of the tests' own, its arrays declared or not, through construction, products, energies, sums and their plans, placement, `adapt`, the norm (estimated, and a bound of the rule's own), the direct solves with and without a factorization, `DirectEigen`, `InertiaCount`, both Davidson methods, conjugate gradients, Lanczos and `checkRule`, on the CPU and JLArrays against dense references, and in a Lagrangian against the same program written with the built-in operator rule (certificates, moments, gradient and Hessian within $10^{4}\varepsilon$, the same labels).

### Closure: the structure the direct methods need

- **The package side and the rule side.**
  The blocks without rules are the package side, whose couplings form the pointwise part $\mathbf{P}$ of §5; a coupling between a package block and a rule block, on any port, is eliminated into the rule's parameter; a coupling between two rule blocks does not compose.
- **Each package component touches at most one pixel of one rule.**
  Then eliminating the component adds an $r\times r$ Schur update to the parameter at that pixel, on the ports it touches, which the parameter absorbs when `absorbsPorts` says so (`absorb!`): a `DiagonalParameter` absorbs port 1, a `PortParameter` all of its ports.
  `_ruleStructure` checks this once, from the patterns, when the quadratic is built, and the methods that need it throw a `RuleCouplingError` naming the problem; the products, pairings and sums of a quadratic that does not compose still work.
- **Gathers, not loops.**
  Per rule, `touching` is an ELL index matrix ($m\times w$: the coordinates of the components at each pixel, padded with the sentinel $n + 1$) and `pixelOf` the pixel each coordinate's component touches (sentinel $m + 1$); every gathered array gets a zero row appended (`_padded`), so a per-pixel sum is $w$ gathers and broadcasts (`_pixelSums`, `_pixelRowSums`), with no scalar indexing and no branch on the device.

### The direct methods: the elimination solve and the count

With the package side $\mathbf{y}$ split at the shift $\sigma$ into the small set $S$ and the rest $\bar{S}$ (§6), in the factor basis $\mathbf{z} = \mathbf{T}^{\dagger}\mathbf{y}$ of its pointwise part, and a rule block $\mathbf{x}$ coupled to it through $\tilde{\boldsymbol{\Xi}} = \boldsymbol{\Xi}\mathbf{T}^{-\dagger}$ on its ports ($\mathbf{R}(\boldsymbol{\vartheta}) = \boldsymbol{\Phi}^{\dagger}\boldsymbol{\vartheta}\boldsymbol{\Phi}$, $\boldsymbol{\Phi}$ the stacked ports), eliminating $\mathbf{z}_{\bar{S}}$ and then $\mathbf{x}$ from §6's $\mathbf{H}$ gives

```math
\boldsymbol{\vartheta}_{\text{eff}} = \boldsymbol{\vartheta} + \mathbf{D}_{x} - \tilde{\boldsymbol{\Xi}}_{\bar{S}}\mathbf{D}_{\bar{S}}^{-1}\tilde{\boldsymbol{\Xi}}_{\bar{S}}^{\dagger},\qquad
\mathbf{W} = \left[\boldsymbol{\Phi}^{\dagger}\tilde{\boldsymbol{\Xi}}_{S},\ \mathbf{U}_{x} - \boldsymbol{\Phi}^{\dagger}\tilde{\boldsymbol{\Xi}}_{\bar{S}}\mathbf{D}_{\bar{S}}^{-1}\tilde{\mathbf{U}}_{\bar{S}}\right],\qquad
\mathbf{B}(\sigma) = \mathbf{B}_{0}(\sigma) - \mathbf{W}^{\dagger}\left(\mathbf{R}(\boldsymbol{\vartheta}_{\text{eff}}) - \sigma\right)^{-1}\mathbf{W},
```

with $\mathbf{B}_{0}$ the package's bordered system of §6, and by Haynsworth's inertia additivity

```math
\#\lbrace\lambda(\mathbf{A}) < \sigma\rbrace = \#\lbrace i\in\bar{S}: d_{i} < \sigma\rbrace + \sum_{\text{rules}} i_{-}\left(\mathbf{R}(\boldsymbol{\vartheta}_{\text{eff}}) - \sigma\right) + i_{-}(\mathbf{B}(\sigma)) - i_{+}(\boldsymbol{\Lambda}).
```

The first update is per pixel because of the closure, which is why the rule's own factorization, at the reduced parameter, is all the elimination needs.

- **The package machinery runs unchanged.**
  The rule rows get an infinite diagonal in the package's partition and bordered system (`_ruleCompression`): $\lvert d_{i} - \sigma\rvert$ exceeds every threshold and $1/(d_{i} - \sigma) = 0$, so §6's code partitions, compresses and eliminates the package side as before.
  The small set's threshold is relative to the package's own scale, not the rules' (`_packageThreshold`): a large rule must not push package coordinates into $S$.
- **The couplings as vectors.** One column per (rule, port) that receives couplings, $\mathbf{g}_{j}$ with the entry of each coupling at its package coordinate, mapped by $\mathbf{T}^{-1}$ into the factor basis once per shift; $\boldsymbol{\vartheta}_{\text{eff}}$ (`_reducedParameter`) and $\mathbf{W}$ are then gathers through `touching`, and $\mathbf{B}$ is assembled on the host ($s + p$ is small) from $\mathbf{B}_{0}$ without its equilibration (powers of two, exact) less $\sum_{r}\mathbf{W}_{r}^{\dagger}\mathbf{Z}_{r}$, $\mathbf{Z}_{r} = (\mathbf{R}(\boldsymbol{\vartheta}_{\text{eff}}) - \sigma)^{-1}\mathbf{W}_{r}$, and equilibrated again (`_coupledSystem`).
- **The solve in four steps** (`_borderedSolve!` for a `_CoupledSystem`): $\mathbf{D}_{\bar{S}}^{-1}$ on the package rows; each rule block's reduced right-hand side $\mathbf{r}_{x} - \boldsymbol{\Phi}^{\dagger}\tilde{\boldsymbol{\Xi}}_{\bar{S}}\mathbf{D}_{\bar{S}}^{-1}\mathbf{r}_{\bar{S}}$ and its solve; the small system $\mathbf{B}$ for $(\mathbf{z}_{S}, \boldsymbol{\eta})$; back-substitution of $\mathbf{x}$, then of $\mathbf{z}_{\bar{S}}$ pointwise.
  Refinement on the true residual follows as in §6.
- **The error of a rule's solves.** The factorization's `backwardError` when it reports one; otherwise the residual of one random combination of the border's solves, from one product (`_ruleSolveError`), into the setup's factorization error.
- **The eigenvalue methods.** `DirectEigen` bisects with these counts, factoring each rule at $\boldsymbol{\vartheta}_{\text{eff}}(\sigma)$ at every shift, from the bracket $[-\lVert\mathbf{A}\rVert, \min(\text{the package's } d_{i} + (\mathbf{U}\mathbf{C}\mathbf{U}^{\dagger})_{ii}, \text{a random Rayleigh quotient})]$ (`_ruleBracket`); `InertiaCount` counts at zero and $\pm$ its window.
  Both need `hasRuleFactorization` and say so otherwise (`RuleUnsupportedError`, naming the route that works).

### Without a factorization: MINRES in the rule's place

- **The direct solve eliminates the package side exactly and solves the rule block by MINRES.**
  `_KrylovRuleSolve` stands in for the rule's factorization: preconditioned MINRES (Paige and Saunders, in the preconditioned form of Elman, Silvester and Wathen, Algorithm 2.4) on $\mathbf{R}(\boldsymbol{\vartheta}_{\text{eff}}) - \sigma$ with `rulePreconditioner` at $(\boldsymbol{\vartheta}_{\text{eff}}, \sigma)$, each column its own recurrence and one block product per iteration (`_minres!`), to `ruleTolerance` ($\sqrt{\varepsilon}$) in the preconditioner's norm; the whole solve then takes up to `ruleRefinementSteps` steps of refinement on the true residual, and its status is `:converged` once the residual is at most `ruleTolerance`.
  MINRES because $\mathbf{R}(\boldsymbol{\vartheta}_{\text{eff}}) - \sigma$ is indefinite wherever the dual is interesting (near the wall), which breaks conjugate gradients, and because its preconditioner need only be positive definite, which is what `rulePreconditioner` promises.
- **No counts.** Such a solve reports `negativeCount = nothing`, and the counting methods refuse; definiteness then comes from the two-path Davidson method.
- **The element type and the convergence test** (fixed 2026-11-28). The recurrence's vectors take the solution's element type (a copy of a real right-hand side for a complex block raised an `InexactError`), and a column counts as solved when its right-hand side is zero or it meets the tolerance, never when its right-hand side is not finite (such a column was reported converged).

### The minimum eigenvalue from products: the two-path Davidson method

Write $\mathbf{A} = [\mathbf{A}_{xx}\ \mathbf{C};\ \mathbf{C}^{\dagger}\ \mathbf{Q}]$ with $\mathbf{x}$ the rule blocks and $\mathbf{Q}$ the whole package side, and $\mathbf{T}(\sigma) = \mathbf{A}_{xx} - \sigma - \mathbf{C}(\mathbf{Q} - \sigma)^{-1}\mathbf{C}^{\dagger}$.
For $\sigma < \lambda_{\min}(\mathbf{Q})$, $\mathbf{T}$ is decreasing and concave, and for a rule-side orthonormal basis $\mathbf{V}$ the smallest root $\theta$ of $g(\sigma) = \lambda_{\min}(\mathbf{V}^{\dagger}\mathbf{T}(\sigma)\mathbf{V})$ is the Rayleigh–Ritz value of $\mathbf{A}$ over $\mathbf{V}\oplus\mathbb{C}^{n_{y}}$ (Voss and Werner's Rayleigh functional): the package side is always wholly in the search space, through its own direct solves.
`TwoPathDavidson` finds $\theta$ by Newton from an upper bound, with $g'(\sigma) = -\lVert\tilde{\mathbf{u}}\rVert^{2}$ for the completed Ritz vector $\tilde{\mathbf{u}} = (\mathbf{u}_{x}, -(\mathbf{Q} - \sigma)^{-1}\mathbf{C}^{\dagger}\mathbf{u}_{x})$, at $k$ package solves per step (`_rayleighFunctionalRoot`).

- **Two paths for the directions.** $\tilde{\mathbf{u}}$'s residual has zero package rows, and its rule rows $\mathbf{r}_{x}$ give up to two directions per step: path 1 (`:reduced`) applies the rule's preconditioner at $\boldsymbol{\vartheta}_{\text{eff}}(\theta)$, the package's pointwise part eliminated into it as in the direct methods; path 2 (`:blockwise`) applies it at the rule's own parameter, with the first coupling correction $\mathbf{M}^{-1}\mathbf{r}_{x} + \mathbf{M}^{-1}\mathbf{C}(\mathbf{Q} - \theta)^{-1}\mathbf{C}^{\dagger}\mathbf{M}^{-1}\mathbf{r}_{x}$.
  Both by default, so that the extraction is never worse than either path alone; which one carries the convergence on a real Green function is a question for the 2D toy (`docs/plans/rules.md`).
- **Near the package's spectrum: the count of the projected matrix.** Newton converges monotonically from the right of the root while left of the pole at $\lambda_{\min}(\mathbf{Q})$ ($g$ is concave and decreasing there), and overshoots from the left.
  When the upper bound lies in the package's spectrum, Newton starts from a lower bound on $\lambda_{\min}(\mathbf{Q})$ (count zero there, `_packageLowerBound`, by `DirectEigen` to the relative `packageTolerance`, $10^{-8}$, never below its own default $4\varepsilon$ of the problem's type), found once and backed off from the pole by $\max(\text{width}, \mathtt{poleMargin}\cdot\text{scale})$, $\mathtt{poleMargin} = 10^{-6}$; that start can lie left of the root, and the step from it past the pole.
  The root is then bracketed by the exact count of the projected matrix $\mathbf{P} = [\mathbf{H}\ (\mathbf{C}\mathbf{V})^{\dagger};\ \mathbf{C}\mathbf{V}\ \mathbf{Q}]$, which by Haynsworth is $\lvert\lbrace\lambda(\mathbf{Q}) < \sigma\rbrace\rvert + i_{-}(\mathbf{V}^{\dagger}\mathbf{T}(\sigma)\mathbf{V})$ at any $\sigma$ off $\mathbf{Q}$'s spectrum, on either side of the pole: Newton from the left is taken only inside the bracket, and bisection on the count does the rest (`_rayleighFunctionalRoot`, at most `newtonSteps` steps of either, 200).
  A root is accepted only where $g$ vanishes to the method's tolerance: when the bottom eigenvector of $\mathbf{A}$ is the package's own, barely coupled to $\mathbf{V}$, the count changes with $\mathbf{Q}$'s at the pole itself, $g$ does not vanish there, and the completed vector $(\mathbf{V}\mathbf{c}, -(\mathbf{Q} - \theta)^{-1}\mathbf{C}^{\dagger}\mathbf{V}\mathbf{c})$ is ill-conditioned (it stalled the iteration at a residual of $10^{-5}$ in the tests' instance).
- **At the pole: the package's bottom eigenvector deflated.** Then the method takes the package's bottom eigenpair $(\mathbf{q}_{1}, \lambda_{Q})$ from its own direct method and keeps $\alpha\mathbf{q}_{1}$ explicit in the projected problem,
  $\tilde{\mathbf{T}}(\sigma) = [\mathbf{H} - \sigma - (\mathbf{P}_{\perp}\mathbf{C}\mathbf{V})^{\dagger}\mathbf{Z}_{\perp},\ (\mathbf{C}\mathbf{V})^{\dagger}\mathbf{q}_{1};\ \mathbf{q}_{1}^{\dagger}\mathbf{C}\mathbf{V},\ \lambda_{Q} - \sigma]$ with $\mathbf{Z}_{\perp} = \mathbf{P}_{\perp}(\mathbf{Q} - \sigma)^{-1}\mathbf{P}_{\perp}\mathbf{C}\mathbf{V}$, whose pole lies at $\lambda_{2}(\mathbf{Q})$; since $\theta\leq\lambda_{Q}$, Newton from $\min(\text{upper}, \lambda_{Q})$ starts right of the root and converges monotonically (`_deflatedRoot`, at most `deflatedNewtonSteps` steps, 100).
  The solves are with $\tilde{\mathbf{Q}} = \mathbf{Q} + \tau\mathbf{q}_{1}\mathbf{q}_{1}^{\dagger}$, a rank-one factor group on the package, which acts on $\mathbf{q}_{1}^{\perp}$ as $\mathbf{Q}$ does and is nonsingular up to $\lambda_{2}(\mathbf{Q})$, so the package's direct method solves and counts with it unchanged; a first version solved with $\mathbf{Q} - \sigma$ and projected afterwards, and its solve at $\sigma = \lambda_{Q}$, where the root sits to rounding, was singular. Path 2's coupling correction takes the deflated package too.
  The tests' instance now converges in 2 iterations and 5 products (the handover to Lanczos had taken 50); a cluster at the bottom of the package, which a block would deflate, still hands over.
  The photonic toy (below) measured why both matter: with graded multipliers the root lies just below the pole and the start left of it in every instance, and the handover to Lanczos had cost 2336 to 2936 solves where the bracket keeps Davidson at 96 to 144 with Jacobi's preconditioner; at the pole itself sat a third of the graded instances at 16 and 24 pixels a side.
- **What it certifies.** $\lambda$ is the Rayleigh quotient of the returned vector, from a product, and the bracket is $(-\infty, \lambda)$: products cannot show that nothing lies lower, so a positive $\lambda$ verifies nothing, while a negative one certifies a negative eigenvalue to the rounding of one product.
  With a factorization, `DirectEigen` gives the certified bracket; the one-sided certificates that need no factorization are planned (`docs/plans/rules.md`).
  In a Lagrangian a negative $\lambda$ labels the slot `:violated`, and a positive one leaves it `:unverified` (`_definitenessLabel`): the generic rule would have called an unresolved sign `:singular`, the wall, which a dual program reads as a signal to act.
  This holds whatever the status: until 2026-11-28 only a converged positive $\lambda$ was `:unverified`, and one that stopped at `maxIterations` was labelled `:singular`.
- **Its constants are options** (2026-11-29, found by the review of 2026-11-28): the caps of the root's search (200 steps, Newton's and the bisection's; 100 deflated), the package bound's tolerance $10^{-8}$ and the pole margin $10^{-6}$ were literals in `davidson.jl`, and are now `newtonSteps`, `deflatedNewtonSteps`, `packageTolerance` and `poleMargin`, with those defaults, so results are bit for bit.
  Options rather than precision constants, since none of them is a rounding level: the caps are budgets, $10^{-8}$ trades the bound's bisection against how close to the pole Newton starts, and the margin is a distance from the pole chosen well above its rounding; the floor under the bound's tolerance, `DirectEigen`'s default $4\varepsilon$ of the problem's type, is the precision constant and stays one.
- **Its factorization error** is the largest backward error of every factorization it used: the package's at the Newton shifts, the deflated package's, and the package's own direct checks for its lower bound and its bottom eigenpair (the last three were left out until 2026-11-28). Its tolerance enters in the problem's precision, so a Float32 problem works in Float32.
- **The restart in deflated mode** (fixed 2026-11-29, found by the review of 2026-11-28). A restart keeps the `restartSize` lowest eigenvectors of the projected problem at $\theta$, which in deflated mode is the bordered $\tilde{\mathbf{T}}(\theta)$ of order $k + 1$, whose lowest eigenvector is the Ritz vector's $(\mathbf{c}, \alpha)$.
  The restart had kept the eigenvectors of $\mathbf{T}$ without its border $[(\mathbf{C}\mathbf{V})^{\dagger}\mathbf{q}_{1};\ \lambda_{Q} - \sigma]$, which need not span $\mathbf{c}$: the next root then lay above the last $\theta$, where Newton starts ($\min(\text{upper}, \lambda_{Q})$ with the upper bound at most the last $\theta$), so it started left of the root, `_deflatedRoot` gave up, and the method handed over to Lanczos.
  It now takes the eigenvectors of $\tilde{\mathbf{T}}(\theta)$ and keeps their first $k$ rows, orthonormalized (`_orthonormalize`, which drops a direction the truncation made dependent: $r$ orthonormal vectors of $\mathbb{C}^{k+1}$ keep rank at least $r - 1$ on $k$ rows), so that $\mathbf{V}\mathbf{c}$ stays in the basis (`_davidsonRestart`; tested on one step by hand, where the eigenvectors of $\mathbf{T}$ lost $\mathbf{V}\mathbf{c}$).
  On the deflated instance with a coupling of 0.1 (30 rule pixels, a package entry at $-50$, Jacobi's preconditioner) and a basis of 6 restarted to 2, the old restart handed over at its first restart in deflated mode, 84 products in all, in Float64 and ComplexF64 on the CPU and JLArrays; the new one converges in 5 or 6 iterations and 8 or 9 products (the tests). Over couplings from $10^{-3}$ to 0.3, package bottoms at $-50$, 0 and 2, bases of 4 to 30 restarted to 1 to 4, with and without Jacobi's preconditioner (an exploration of 162 runs), the old restart handed over in 50 and ended at `maxIterations` in 21; the new one never hands over, and ends at `maxIterations` in 8, all restarted to a single vector without a preconditioner (a subspace of three vectors), their $\lambda$ within $10^{-15}\lVert\mathbf{A}\rVert$.
  It moves no other result: instrumented, the deflated branch of the restart ran in the test suite only in that new test, and the bit-identity harness has no rule parts.
- **A start from the previous point** (2026-11-29). `definiteCheck(q; warmStart)` always passed its start to both Davidson methods (`_davidsonStart` puts its rule rows first, `ShiftInvertDavidson` hands it to its `startMethod`); `definiteCheck!(L, k; warmStart)` now does too, for any method, where it had built a start only for Lanczos ($[\mathbf{x}\ \hat{\mathbf{Y}}]$, still its default).
  In a dual loop the start is the eigenvector of the last point, kept before `setMultipliers!` drops the wall direction; each method copies the start before the eigenvector overwrites the wall direction, so the slot's own direction may be passed.
  Without a start every result is bit for bit that of before; the default stays the methods' own start, since a start from elsewhere moves an iterative result within its tolerance, not its rounding.
  On a small Lagrangian with rule parts the start changes nothing (the methods converge in eight products from any start); started from the exact eigenvector they take fewer, which the tests check.
  On the photonic toy (`experiments/davidsonWarmStart.jl`, `results/davidsonWarmStart-3be4ce8.txt`: sides 16 and 24, multipliers of order one and graded, $\lambda_{\min}/\lVert\mathbf{A}\rVert = 10^{-1}$ and $10^{-3}$, the next point with every multiplier part scaled by $1 + \delta\cdot\mathcal{N}(0, 1)$), the start from the last point's eigenvector took 0.55 to 0.82 of the cold start's solves with `TwoPathDavidson` (median 0.70 at $\delta = 10^{-3}$, 0.75 at $10^{-2}$) and 0.62 to 0.94 with `ShiftInvertDavidson` (median 0.85), every run converged to $10^{-12}\lVert\mathbf{A}\rVert$ or better.
  A constant factor, not an order: the methods' own starts find the bottom of the spectrum in a few iterations, and most of the work is refinement either way.
  Making the slot's last eigenvector the default start would take that factor in every dual loop, and move iterative results within their tolerance: the group's call.

### The minimum eigenvalue by shift-and-invert Davidson (2026-11-28)

Built from the group's plan of 2026-11-28, after progress with inverse solves in the 3D photonics code: an alternative to the two-path method in which both share the rule's preconditioner at its reduced parameter (path 1) and the elimination of the package side, materialized here as the direct methods' coupled system (`src/rules/shiftInvert.jl`, `ShiftInvertDavidson`).

- **Full vectors.** The basis $\mathbf{V}$ holds full vectors and its products $\mathbf{A}\mathbf{V}$; Rayleigh–Ritz on $\mathbf{A}$ gives the lowest pair $(\theta, \mathbf{u})$ and its residual $\mathbf{r}$, and the new direction is $\mathbf{t}\approx(\mathbf{A} - \sigma)^{-1}\mathbf{r}$ at a shift $\sigma$ below $\theta$, through `DirectSolve`'s elimination (`_shiftSystems`, `_shiftInvertSolve`): the package side eliminated exactly into $\boldsymbol{\vartheta}_{\text{eff}}(\sigma)$, the border $\mathbf{W}$ and $\mathbf{Z} = (\mathbf{R}(\boldsymbol{\vartheta}_{\text{eff}}) - \sigma)^{-1}\mathbf{W}$ formed once per shift, and the rule block by $m$ iterations of MINRES with `rulePreconditioner(rule, ϑ_eff, σ)` (`_innerSystem` gives the expansions their own iterations beside the border's), or exactly by the rule's factorization.
  Not a third path of the two-path method, by the plan's decision: on full vectors the extraction is linear, with no Rayleigh functional and no pole at $\lambda_{\min}(\mathbf{Q})$, so the package's bottom eigenvector and a cluster there need neither the bracket nor the deflation (tested from a cold start: a package diagonal entry at $-50$ barely coupled, and two of them $10^{-9}$ apart, converge with no handover); the price is that a solve, not a product, carries the package side into each direction.
  Applied to $\mathbf{r}$ rather than to $\mathbf{u}$, an exact solve spans the same space (as $\mathbf{u}\in\mathbf{V}$), and an inexact one errs relative to $\lVert\mathbf{r}\rVert$, which falls with convergence.
- **The products** count the rule products inside MINRES, one per column per iteration (the plan's decision), with the products with $\mathbf{A}$; `details`, a field of `EigenResult` since this method (empty for the others), has the shifts, the factorizations, the counts, MINRES's iterations in the expansions and in the borders, the rule products and the elimination's port products. `_KrylovRuleSolve` counts its iterations and products for it; `DirectSolve` reads neither, and the harness's 3519 results stayed bit for bit.
- **What a step costs**, in the photonic toy's unit (one sparse solve; a product with $\mathbf{A}$ is 4, one with the rule block 2, the coupled solve's reduced right-hand side and back-substitution 2): an outer iteration $6 + 2m$, a shift $p(1 + 2m_{B}) + 2$ (the border's $p$ columns, one port product each and $m_{B}$ MINRES iterations, and `_ruleSolveError`'s product), as the plan priced them. The toy's counter equals $4(P - R) + 2R + \Pi$ from a result's products $P$, rule products $R$ and port products $\Pi$ (`experiments/shiftInvertCosts.jl`, `results/shiftInvertCosts-45e75a7.txt`: on all twelve runs, to the solve; the plan's per-step model within four solves, the confirming product).
- **An orthonormal basis, and $\lambda$ a Rayleigh quotient** (2026-11-29, found by the conformance kit in Float32, §11 "Adding a rule").
  A direction $\mathbf{t}$ that lies in $\mathrm{span}(\mathbf{V})$ to rounding, as it does once the method cannot improve on its residual, leaves a remainder of rounding after its projection, which the normalization scales up with the overlap rounding left in it; appended, it took $\mathbf{V}$ away from orthonormal a little at every step.
  Asked for $10^{-9}$ in Float32, over its 160 to 190 shifts that turned the Ritz vector $\mathbf{u} = \mathbf{V}\mathbf{c}$ into a vector of norm well above one, whose $\mathbf{u}^{\dagger}\mathbf{A}\mathbf{u}$ ($-209$ to $-702$ against $\lambda_{\min}\approx -4$) the method reported as $\lambda$: below $\lambda_{\min}$, so the upper end of its bracket was false, and with a factorization it crossed the counted lower end.
  Now a new direction whose overlap with $\mathbf{V}$ stays above $100\varepsilon$ is projected once more, and dropped if it stays there (the step has stagnated, `_appendDirections`), and the Ritz vector is scaled to unit length before every quotient (`_unitRitzVector`), so that the reported $\lambda$ is a Rayleigh quotient of $\mathbf{A}$ whatever rounding does to $\mathbf{V}$.
  The same instances stagnate after 14 iterations at $\lambda_{\min}$ to Float32's resolution, their brackets holding it (the test "shift-and-invert Davidson below its type's resolution"); in Float64 and above the projection's third pass does not trigger, and the scaling moves results by rounding.

**The shift.** $\sigma = \theta_{1} - \text{margin}$, kept while its promised contraction $\lvert\theta_{1} - \sigma\rvert/(\theta_{2} - \sigma)$ is at most `reshift` (0.5).
The plan's margin, a tenth of the gap below $\lambda_{1}$, is right once the lowest Ritz pair is resolved, $\lVert\mathbf{r}\rVert\leq\mathtt{resolution}\cdot(\theta_{2} - \theta_{1})$ (0.5); the method then converges in one to ten iterations (the plan expected four to eight of exact inverse iteration).
From a cold start it is wrong: $\theta_{1}$ lies in the interior, where the local gap $\theta_{2} - \theta_{1}$ is small, and a shift a tenth of it below finds the next interior eigenvalue down, one after another, as Rayleigh quotient iteration does (the toy at 8 pixels a side: 50 iterations, 37 shifts and 10218 solves, against 90 for `TwoPathDavidson`).
Until the pair is resolved the margin is therefore $\lVert\mathbf{r}\rVert$ (some eigenvalue lies within it of $\theta_{1}$): 11 iterations, 4 shifts and 160 solves on that instance.
Once resolved, the margin is at most $\max(\lvert\theta_{1}\rvert, \lVert\mathbf{r}\rVert)$: a stiff factored direction in the basis can make $\theta_{2}$ an outlier ($10^{12}$ against $\lambda_{\min}\approx 0.5$ on the subset-sum control), and a tenth of that gap put the shift at $-10^{11}$, where it helps no more than none.
Doubling the margin while a count is positive (§12's lazy refactorization) was tried and dropped: on a cold descent the counts are positive by design, and the doubling pushed later shifts far below $\lambda_{1}$ (6 to 7 shifts, each a factorization, on the tests' instances of 17 coordinates).

**The border.** Solved to $\sqrt{\varepsilon}$, as `DirectSolve`'s rule solves are, a shift cost about 260 solves with Jacobi's preconditioner on the toy (two columns of about 65 MINRES iterations), more than a whole run of the two-path method.
The expansions are inexact anyway, so the border takes their effort by default (`borderIterations = innerIterations`, `borderTolerance = innerTolerance`): on the instance above 160 solves against 620 with a converged border, in about the same iterations.
A rule block solved by MINRES is inexact by design and moves only the speed (the eigenpair comes from Rayleigh–Ritz with $\mathbf{A}$), so its residual stays out of `factorizationError`, which keeps the factorizations' (the package's pointwise part, the rules').
`innerTolerance` ($\sqrt{\varepsilon}$) stops MINRES early where it converges, as with the spectral preconditioner in two iterations; at zero it ran the full $m$ on that rounding.

**Started by the two-path method** (the group's suggestion while this was built). From a cold start the method must find the bottom of the spectrum itself; started by `TwoPathDavidson` at a loose tolerance, its vector alone starts the basis, the first margin is its residual, and one shift locks in.
The start's tolerance is relative to $\lVert\mathbf{A}\rVert$, loose for graded spectra, whose bottom gaps lie far below $\lVert\mathbf{A}\rVert$: at $10^{-4}$ graded instances took up to 20 factorizations in the factored regime, at $10^{-6}$ every instance two.
The default is `TwoPathDavidson(T; tolerance = max(1e-6, tolerance), paths = :reduced)`, skipped without rule parts; `startMethod = nothing` starts cold.
A cold start converged to the wrong eigenvalue on 13 of the toy's 672 cold runs (10 of them on two order-one instances at 32 pixels with the spectral preconditioner, at every $m$ from 2) and once in the tests (a random instance with $\lambda_{2} - \lambda_{1}\approx 1$ and $\lVert\mathbf{A}\rVert\approx 98$: the start held little of $\mathbf{x}_{1}$, and the iteration resolved $\lambda_{2}$ first and met the tolerance there, with an overlap of $10^{-9}$); started, never.
The price for the group's decision: a started run spends most of its products in the two-path method, so it cannot replace that method's special machinery, which the start runs.

**Factored, and without rule parts.** With a factorization of every rule each shift's coupled system counts (Haynsworth, as `DirectEigen`'s), and without rule parts the shifts are §6's bordered systems, exact.
The bracket then decides, at `DirectEigen`'s kind of resolution, $\mathrm{tolerance}\cdot\max(\lvert\lambda\rvert, d_{\max})$, rather than relative to $\lVert\mathbf{A}\rVert$:
the iteration closes only once $\theta_{1}$ has settled to it (as well as the residual test), takes $\lambda$ and the vector from one more exact solve, $\sigma + \mathrm{Re}(\mathbf{y}^{\dagger}\mathbf{u})/\lVert\mathbf{y}\rVert^{2}$ for $(\mathbf{A} - \sigma)\mathbf{y} = \mathbf{u}$, the quotient of §6's accelerated bisection, which a product would round at $\varepsilon\lVert\mathbf{A}\rVert$, and certifies $(\lambda - \delta, \lambda)$ by a closing count at $\lambda - \delta$, $\delta$ the smallest of the resolution, Kato and Temple's $4\lVert\mathbf{r}\rVert^{2}/(\theta_{2} - \lambda)$ and Weyl's $\lVert\mathbf{r}\rVert$ that the count confirms, plus ten roundings of $\max(\lvert\lambda\rvert, d_{\max})$, and only margins within the resolution.
A count that finds an eigenvalue below every margin means the iteration missed the minimum: the counted bracket then lies below $\theta_{1}$, convergence above it is refused, and the shifts bisect the bracket, from `DirectEigen`'s lower bound with its geometric midpoints, with solves from random right-hand sides until Rayleigh–Ritz finds the missed eigenvalue (tested from a warm start exactly on the third eigenvector).
Converged or not, the bracket reported is the counts': below, the highest shift without an eigenvalue below it; above, the smaller of $\lambda$ and the lowest shift with one.
`negativeCount` is 0 when the lower end is above zero and otherwise not counted, which would take one more factorization.
On a Lagrangian's slot a bracket without a counted lower end, or unconverged, and a positive $\lambda$ leaves the label `:unverified`, as for the two-path method; a converged counted one labels as `DirectEigen`'s does.
The first version of this regime closed as the products-only one does, on $\lVert\mathbf{r}\rVert\leq\mathtt{tolerance}\cdot\lVert\mathbf{A}\rVert$ and Weyl's margin; the control without rule parts (below) found it accepting a random start on subset-sum Lagrangians, where $\lVert\mathbf{A}\rVert$ is $10^{14}$ to $10^{26}$, with brackets as wide as $10^{10}$ times $\lambda$, and bisecting a missed minimum from $-\lVert\mathbf{A}\rVert$ with arithmetic midpoints (57 counts).

**Measurements** (`experiments/shiftInvertToy.jl`, `results/shiftInvertToy-45e75a7.txt`: the photonic toy's 28 instances, sides 8 to 32, tolerance $10^{-8}$; `shiftInvertCosts.jl`; `shiftInvertControl.jl`, `results/shiftInvertControl-45e75a7-n100000.txt`; `gpuCounts.jl`):

- **Without a factorization**, against `TwoPathDavidson` on path `:reduced` with the same preconditioner, the best $m$ of each instance, in the toy's solves (the ratio's minimum, median and maximum over the 28 instances):

  | preconditioner | cold start | started at $10^{-6}$ | started at $10^{-4}$ |
  |---|---|---|---|
  | none | 0.46, 1.50, 2.21 | 0.56, 1.09, 1.23 | 0.50, 1.12, 1.42 |
  | Jacobi from one probe | 1.28, 1.63, 2.00 | 1.09, 1.17, 1.29 | 1.06, 1.25, 1.64 |
  | Jacobi, exact diagonal | 1.14, 1.61, 2.05 | 1.09, 1.17, 1.31 | 1.09, 1.27, 1.56 |
  | spectral | 1.14, 2.04, 3.33 | 1.07, 1.20, 1.29 | 1.10, 1.27, 2.31 |

  The optimum is at a few inner iterations, as the plan expected: started, the median ratio with Jacobi from one probe is 1.22, 1.20, 1.19, 1.23, 1.43 and 1.87 at $m$ = 1, 2, 3, 5, 10 and 20 (cold 1.79, 1.65, 1.85, 2.38, 4.23 and 10.0); with the spectral preconditioner MINRES stops at its tolerance after two iterations, and $m$ no longer matters.
  After the start the lock-in took at most one shift (none where the start already met the tolerance) and 1 to 10 iterations with a preconditioner (the plan's estimate for exact inverse iteration was 4 to 8), and up to 50 without one at $m = 1$.
  Every run converged; the 672 started ones to within $4.2\times 10^{-12}\lVert\mathbf{A}\rVert$ of the dense $\lambda_{\min}$ (angles to its eigenvector up to $5.7\times 10^{-5}$, the tolerance's $10^{-8}$ over small bottom gaps).
  The method wins where the two-path method has no preconditioner on graded multipliers: cold, 0.46 to 0.87 of its solves at $m$ = 5 to 10 (452 against 990 at 16 pixels), MINRES's inner iterations doing what a missing preconditioner cannot.
- **The plan's expectations against the measurement**: with the spectral preconditioner it expected a tie at 60 to 80 solves; started, the method took 62 to 144 solves against the two-path method's 54 to 120, 1.07 to 1.29 times, and cold 1.14 to 3.33 times. With Jacobi it expected a loss of 2 to 5 times at the best $m$; it lost 1.1 to 1.3 times started and 1.3 to 2 times cold.
- **With a factorization** (the toy's Green rule with the dense reference's factorization, each factorization priced by the augmented system's sparse LU at 102 to 216 solves): started at $10^{-6}$, two factorizations on every instance, one shift and the closing count, against `DirectEigen`'s 4 to 25: 0.12 to 0.80 of its solve-equivalents, the start's products included.
  The bracket's width was $4.6\times 10^{-15}$ to $5.5\times 10^{-14}$ of $\lVert\mathbf{A}\rVert$ (`DirectEigen`'s about $10^{-15}$).
  From a cold start it took 3 to 20 factorizations, and started at $10^{-4}$ up to 20 on graded instances, where the start's tolerance relative to $\lVert\mathbf{A}\rVert$ is loose.
- **Without rule parts** (`shiftInvertControl.jl`, $n = 10^{5}$), every solve exact and every shift counted: where products resolve the bottom of the spectrum (L1chains, components of four coordinates, $\lVert\mathbf{A}\rVert$ a few units) the method converged in 13 shifts and 14 counts against `DirectEigen`'s 9, to $2.4\times 10^{-16}$ of the scale, its bracket $2.2\times 10^{-15}$ wide.
  On the subset-sum Lagrangians (L0 at $\kappa$ = 0.5 and 1, graded, L1pairs), where $\lVert\mathbf{A}\rVert$ is $10^{14}$ to $10^{26}$ and a product rounds at $\varepsilon\lVert\mathbf{A}\rVert$, from $0.04$ to $10^{10}$, far above the gaps at the bottom of the spectrum ($10^{-3}$ to $10^{-5}$ of the multipliers), Rayleigh–Ritz on products cannot resolve $\lambda_{\min}$ however exact the solves: the method ended at `maxIterations` after about 200 counts (4.5 s against `DirectEigen`'s 16 to 38 counts in 0.02 s), $\lambda$ off by $2.5\times 10^{-7}$ to $0.34$ of the scale (preconditioned Lanczos, at its tolerance, by 0.07 to 0.33), its counted bracket still valid (at $\kappa = 0.5$ its bisection closed it to $7\times 10^{-17}$).
  It is the limit §6 and §7 found for every method built on products, which the extraction, not the solves, sets; `DirectEigen` stays the method there.
- **On a GPU's cost model** (`gpuCounts.jl`, `results/gpuCounts-45e75a7.txt`: a two-port reference rule of 200 pixels coupled to a package block, Jacobi's preconditioner, on JLArrays): started, the method took 4316 and 4106 launches and 1216 and 1177 blocking reads at $m$ = 2 and 5, against the two-path method's 4245 and 1242 to $10^{-8}$; beyond its start (3550 and 1072), the lock-in took 766 and 556 launches and 144 and 105 reads, where the two-path method's own tail from $10^{-6}$ took 695 and 170.
  A MINRES iteration on one column makes 14 launches (7 of them the rule's product), 2 blocking reads (its column dots) and 7 uploads (the recurrence's coefficients as device rows, the review's seven transfers): inner effort pays two blocking reads per iteration on a GPU beside the rule's product, which is why fewer, better-preconditioned inner iterations matter more there than the solve counts show.

**The plan's decision**, on its three criteria:

1. *Within 1.2 times of `TwoPathDavidson` at its best $m$, with the pole and the cluster handled without a handover*: not met. Cold, the method handles both without a handover (tested) but costs 1.5 to 2 times the two-path method's solves at the median, and reached the wrong eigenvalue on 2% of the toy's runs; started, it costs 1.2 times, but its start is the two-path method with its pole machinery and its handover. It is no replacement for that machinery.
2. *Behind by more than 2 times everywhere without a factorization*: not that either; the plan left the middle undecided. On its reasoning the two-path method stays the products-only method (the best variant of the new one runs it first and costs a fifth more), and the new one is kept for the factored regime, where it wins.
3. *Half or fewer of `DirectEigen`'s factorizations for a certified bracket in the factored regime*: met on every instance, two against 4 to 25 (exactly half on the four instances where `DirectEigen` took four). On this evidence it is the candidate certified check for rules with factorizations, the photonic augmented system of §12: the group's decision, with the open items of `docs/plans/rules.md`.

**The group's call** (2026-11-29): `TwoPathDavidson` stays the method for the minimal eigenpair from products; `ShiftInvertDavidson` is kept until it meets real problems, and is a candidate for pruning.
What a real problem should test first is the factored regime, the one where it won and where the two-path method certifies nothing: its two factorizations against `DirectEigen`'s bisection, with the augmented system's sparse factorization of §12 in place of the toy's dense one.

### Certifying from products: the filtered certificate

`filteredCertificate(q; lower, upper)` certifies that $\mathbf{A}$ has no eigenvalue at or below zero, except with probability $\delta$ over a random start, from products alone (2026-11-26, the plan's first route to certificates without a factorization; `src/certificate.jl`).

- **The filter.** $h(t) = T_{d}(x(t))^{2}$, with $x$ the affine map of $[\ell, u]$ onto $[-1, 1]$: $h\leq 1$ there, and $h\geq\gamma^{2}$ on all of $(-\infty, 0]$ for the growth $\gamma$ (2 by default), since $\lvert T_{d}\rvert$ grows monotonically left of its interval.
  The degree is the least that reaches the growth at zero, $d = \lceil\mathop{\mathrm{acosh}}\gamma/\mathop{\mathrm{acosh}}\lvert x(0)\rvert\rceil\approx 0.66\sqrt{u/\ell}$ for $\gamma = 2$, computed in BigFloat as $\mathrm{acosh}(1 + \delta) = \mathrm{log1p}(\delta + \sqrt{\delta(2 + \delta)})$ with $\delta = 2\ell/(u - \ell)$ (`_filterDegree`): in the working precision $\lvert x(0)\rvert = 1 + \delta$ rounds where $u/\ell$ is large, near the wall, and until 2026-11-28 the degree came out too small there (from $u/\ell\approx 8\times 10^{3}$ in Float32 and $3\times 10^{10}$ in Float64; an `InexactError` beyond).
  A lower end at or below $100\varepsilon u$ is refused, since products cannot resolve an eigenvalue at zero from one in $[\ell, u]$ there, and the test is strict (an estimate below $\gamma^{2}/2$).
- **The interval need not hold.** $h\geq\gamma^{2}$ on $(-\infty, 0]$ whatever $\ell$ and $u$ are, so both are tentative: a fraction of the $\lambda$ `TwoPathDavidson` finds, and `normBound` (an estimate where a rule gives no bounds).
  An eigenvalue in $(0, \ell)$ or above $u$ raises $h$ and can make the check inconclusive; none can make it certify falsely, so the certificate needs no trusted norm bound, unlike the plan's other routes.
- **The probability.** Lanczos runs on the positive semidefinite $h(\mathbf{A})$ from a uniformly random start; by Kuczyński and Woźniakowski its estimate falls below half of $\lambda_{\max}(h(\mathbf{A}))$ with probability at most $1.648\sqrt{n}\thinspace e^{-\sqrt{1/2}(2k-1)}$ (the real case's bound; a complex start only does better), so with $k$ set by that bound an estimate at most $\gamma^{2}/2$ certifies that no eigenvalue of $h(\mathbf{A})$ reaches $\gamma^{2}$, and so none of $\mathbf{A}$ lies at or below zero.
  For $n = 10^{7}$ and $\delta = 10^{-10}$ that is $2k - 1\geq 44.7$, $k = 23$ steps (the plan said 22); for $n = 100$, 19.
- **The cost** is $2dk$ products, so near the wall, where $u/\ell$ is large, it grows as $\sqrt{u/\ell}$: a preconditioned filter would cut it, but needs a start uniform in the preconditioner's inner product (`docs/plans/rules.md`).
- **A violation for free.** The top Ritz vector of $h(\mathbf{A})$ points at the most negative eigenvalues when there are any; its Rayleigh quotient with $\mathbf{A}$, from one more product, certifies a negative eigenvalue outright when negative, and the vector is a wall direction.
- **What it does not do yet:** label a Lagrangian's slot. A probabilistic certificate needs a label of its own or a field beside `:verified`, the group's decision; until then it is a separate call with its own report.

### The iterative methods and the Lagrangian

- **Conjugate gradients** precondition the rule rows with `rulePreconditioner(rule, ϑ + D_b, 0)`, the block's rows of $\mathbf{D}$ absorbed, beside §7's package preconditioner (`_rulePreconditioners`, `_preconditionRules!`).
- **Preconditioned Lanczos** scales the rule rows of its congruence by the constant $1/\sqrt{\lVert\mathbf{R}\rVert}$ (`_scaleRuleRows!`): any positive scaling keeps the inertia (Sylvester), and only the speed depends on it.
- **The quadrature bounds of §10** need a certified lower bound on $\lambda_{\min}(\mathbf{M}^{-1}\mathbf{A})$, which no count gives with rules (the preconditioner is no longer diagonal): `_preconditionedBound` returns 0, no bound, and a Hessian by conjugate gradients stops on its residuals with infinite bounds.
- **The Lagrangian.** Families with rule terms need nothing new: the representative carries a rule term, `update!` writes its parameter and `combine!` combines parameters (`combineParameters!` reads its sources before writing, so $T = Q$ is safe).
  With rule parts the direct method's Hessian takes the solve-based form (`:solve`: $\mathbf{Z} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{G}$ from one coupled solve and $\mathbf{H} = 2\mathop{\mathrm{Re}}\sum_{k}\mathbf{G}_{k}^{\dagger}\mathbf{Z}_{k}$), and `hessianTimes!` solves with `solve!`; the energy split of the coupled bordered system is planned.
  A family adopted by a Lagrangian of another element type keeps its rule terms (`_asEltype` dropped them until the rule Lagrangian tests caught it).

### Adding a rule: the conformance kit

`checkRule(rule, ϑ; σ)` runs the checks every new rule runs first, against references built from the rule's own products, and returns a `RuleReport` with each check's value and threshold (by default $10^{4}\varepsilon$ of the working type): Hermitian products, linearity in $\boldsymbol{\vartheta}$, the closure updates (`absorb!` against $\mathbf{L}_{j}^{\dagger}\mathrm{Diagonal}(\mathbf{v})\mathbf{L}_{l}$), the ports' adjoints, the preconditioner (Hermitian, positive definite, a fixed linear map), the norm bound, the factorization's residual, inertia and pivots, and the rule inside a small coupled quadratic (an auxiliary block coupled on every port the parameter absorbs, with a factor group across both), solved and counted by the direct methods, factored and by MINRES, with its minimum eigenvalue by `TwoPathDavidson` and by `ShiftInvertDavidson` (by MINRES, and factored with its counted bracket; since 2026-11-28), against the dense quadratic.
A new rule passes it on the device it will run on before it enters a quadratic, as a change passes the bit-identity harness of §9.

- **The eigenvalue checks follow the working type** (2026-11-29, found by the review of 2026-11-28). `:coupledEigen` and `:shiftInvertEigen` ran their methods at a tolerance of $10^{-9}$ against a threshold of $10^{-7}$ on $\lvert\lambda - \lambda_{\min}\rvert/\max(\lvert\lambda_{\min}\rvert, \lVert\mathbf{R}\rVert)$, below what Float32 resolves: every Float32 `DenseRule` of the tests' kind failed, `:coupledEigen` by $1.1$ to $1.9\times 10^{-7}$ and `:shiftInvertEigen` outright (below).
  They now take $\max(10^{-9}, \varepsilon^{2/3})$ and $\max(10^{-7}, 100\varepsilon^{2/3})$, the methods' default tolerance where the type cannot reach $10^{-9}$ (`_eigenCheckTolerances`, a precision constant of the kit): $2.4\times 10^{-5}$ and $2.4\times 10^{-3}$ in Float32, and the numbers of before in Float64 and above, whose reports are bit for bit.
  Every reference rule in Float32 and ComplexF32, operator and port, factored or not, with each preconditioner, passes on the CPU and JLArrays (48 reports; the tests run 32 of them).
  `ShiftInvertDavidson` asked for $10^{-9}$ in Float32 ran to `maxIterations` and returned $\lambda = -541$ against $\lambda_{\min} = -6.05$ (and $-567$ against $-4.81$ by MINRES), with a counted bracket whose ends cross.
  That was a defect of the method, not of the kit (fixed 2026-11-29, "Shift-and-invert Davidson" below): over its 160 to 190 shifts the basis drifted from orthonormal, and the reported $\lambda$ was $\mathbf{u}^{\dagger}\mathbf{A}\mathbf{u}$ of a Ritz vector that was no longer a unit vector, below $\lambda_{\min}$ and so no Rayleigh quotient; at the same tolerance the method now stagnates after 14 iterations at $\lambda_{\min}$ to Float32's resolution, with brackets that hold it.
- **The kit converts the built-in parameters to the working type**, as a quadratic does with its rule terms: a Float64 parameter of a Double64 rule rounded the kit's linearity and closure checks to Float64 until it did (a parameter of another kind is checked as it is, and one that rounds to a coarser type fails, as it would lose those digits in the solves).
- **The way in for a student.**
  Subtype `OperatorRule` or `PortRule` and write the products (or, for a parameter of a new kind, `RulePart` with a parameter of its own, the manual's §7.4); run `checkRule`; add a preconditioner when MINRES or Davidson is slow; add a factorization (a sparse direct solver's, through `ldiv!`) when exact solves and counts are wanted.
  The tests' `ProductsOnlyRule` is the minimal case: products only, it passes the kit with an estimated norm, solves by MINRES and gets its minimum eigenvalue from `TwoPathDavidson`.

### Measurements

On the tests' instances (rule blocks of 6 to 12 pixels, every structure the direct methods distinguish, on the CPU and JLArrays, in Float64, Double64 and ComplexF64):

- **Counts.** The coupled counts agreed with dense eigenvalues at every shift farther than $10^{-12}$ of the spectrum's scale from an eigenvalue: between the eigenvalues, $10^{-6}$ of the spread from them, at the package's diagonal entries (which puts them in $S$) and outside.
- **Solves.** Residuals below $10\varepsilon$, factored and by MINRES with refinement; with a stiff factored direction across the rule block and a graded package side ($s_{i}$ to $2^{20}$, $\boldsymbol{\lambda}$ from $10^{-3}$ to $10^{3}$) the coupled solve kept the factored offset, within $10^{-13}$ of a BigFloat solve of the exact data, and its $\lambda_{\min}$ the relative accuracy of the counts ($10^{-12}$ relative, checked by exact counts in BigFloat).
- **The minimum eigenvalue.** `DirectEigen` within $10^{3}\varepsilon$ of the dense $\lambda_{\min}$; `TwoPathDavidson`'s root equal to the Rayleigh–Ritz value over $\mathbf{V}\oplus\mathbb{C}^{n_{y}}$ to $10^{-12}$, and on blocks of 10 pixels 9 to 14 rule products against 90 to 194 for `PreconditionedLanczos` on the same quadratics.
  These are small problems; the costs that decide the design (products against factorizations, the paths on a Green function) are the 2D toy's to measure.
- **The Lagrangian.** Against the same program with the rule written as a dense factor group ($\mathbf{U} = [\mathbf{I}\ \mathbf{G}_{0}^{\dagger}]$ with the per-pixel blocks on the diagonals of its core), which runs on §6's direct methods and §10's energy split, the dual's certificates, $\mathbf{x}$, the fields, the point errors, the gradient and the Hessian agreed within $10^{4}\varepsilon$; the gradient and Hessian matched central differences in Double64 and BigFloat.
- **The photonic toy** (`experiments/photonicToy.jl`, `results/photonicToy-6f098d9.txt`): a 2D FDFD Green function as a port rule (ports $\mathbf{I}$ and $\mathbf{G}_{0}$, $\mathbf{G}_{0}$ by solves with one sparse LU of the Helmholtz operator) in a quadratic of §12's shape, design regions of 8 to 32 pixels a side ($m$ = 64 to 1024), multipliers of order one or graded over two decades, $\lambda_{\min}/\lVert\mathbf{A}\rVert$ from $10^{-1}$ to $10^{-5}$ above the wall and $10^{-3}$ below it; cost in sparse solves, eigenvalues within $2.4\times 10^{-12}\lVert\mathbf{A}\rVert$ of the dense ones throughout.
  `TwoPathDavidson` on path `:reduced` with the one-probe Jacobi preconditioner took 84 to 204 solves on all 28 instances, growing slowly with $m$ (about 90 at 64 pixels, 200 at 1024), against 1080 to 5632 for `PreconditionedLanczos`; the spectral preconditioner, the ideal one, took 54 to 120, so a better preconditioner can gain about a factor of two there, and none took 96 to 216 at order one but 348 to 990 graded.
  Path `:both` took about 1.6 times the solves of `:reduced` (fewer iterations, two directions each), on every instance: `:reduced` is the better default on this evidence, a change left to the group with the plan's path-1 decision.
  `DirectEigen` took 4 to 25 counts, each a factorization at a new shift, priced by UMFPACK's LU of the augmented system at 115 to 241 solves: 460 to 6000 solve-equivalents for the certified bracket.
  Before the bracketed root and the deflation, every graded instance had handed over to Lanczos (2336 to 4160 solves); after them, none does.
- **Without rule terms**, every result of the bit-identity harness (§9) is bit for bit that of `main` before the rules (`e720df4`).
- **Costs the review of 2026-11-28 found** (an operator rule of 40 pixels without a norm bound, coupled to a package block of 30; a two-port `DensePortRule` of 200 pixels in a quadratic of 500 coordinates): each call site that needs the rule's scale estimates it again by power iteration, so of `solve(q)`'s 141 column products 90 are three identical estimates, and of `TwoPathDavidson`'s 296, 180; and `applyA!` with the port rule allocates 37 times (34 kB) per call, 67 times (62 kB) with a coupling on a port, where it allocates once without rules (`_portCouplingGroups` builds a dictionary per call, `_portEntries` conjugates $\xi$ per product). One estimate per call, kept with the shifted systems, and the port groups built with the rule structure are in `docs/plans/review.md`.

## 12. Planned: dense parts, lifting and the photonic Hessian

What comes next, roughly in the order it is expected; nothing in this section is code yet.

### Dense parts

(Direction of 2026-11-23.) The package was first to be called DLRQuadratics, for its diagonal, low-rank and rule parts; a dense part was planned for the update that brought the rule machinery (§11) and left for after it, since a user who wants dense constraints should be able to state them.
What to settle then:

- **Storage.** A dense Hermitian matrix on a block pair, labelled as the rule parts are (`:dense` beside `:matrix` and `:rule`) and additive to the stored parts; on an off-diagonal pair stored once with its mirror implied, as couplings are.
- **Products.** `applyA!`, `hMul!` and the pairings take it as a matrix product per block pair, which keeps the GPU rules; `traceInner` pairs it in closed form with the other parts.
- **Solves and checks.** The dense blocks join the pointwise part, $\mathbf{P} = \mathbf{D} + \boldsymbol{\Xi} + (\text{dense})$, whose components the multifrontal engine of §5 already factors: a dense block is one large front, which makes the panels of §9 (one `multiply!` per panel's Schur update) necessary, and then the factor-basis machinery of §6 and §7 applies unchanged. The iterative methods need nothing beyond `applyA!`.
- **Precision.** A dense part has no offset form, so squares known as such still belong in factor groups (§2); the docstring should say so, as the constructor's does for expanded squares.
- **Cost.** $O(m^{3})$ per factorization for a dense block of $m$ coordinates, against $O(m)$ for the diagonal: the caller's choice.

### Lifting

Lasserre-style, never beyond level 2.
The level-2 variable is stored as plain blocks, an $n\times(n+1)$ matrix $\mathbf{V} = [\mathbf{x}\ x_{1}\mathbf{x}\ \dots\ x_{n}\mathbf{x}]$, rank one at feasible points, so lifted operators are Kronecker-structured and apply as matrix products.
Its strength comes from the moment-consistency constraints (symmetric duplicates, idempotence $x_{i}^{2} = x_{i}$), which are couplings between blocks and structured families, and new moments enter a Lagrangian by `embed` (§10).
What level 2 costs in the current machinery is measured on L2mock (§9): closures at block granularity are dense, the per-group and per-coupling loops launch $O(n)$ kernels, and the bordered system grows with the number of groups.
Per-group plans, batched couplings and groups, and a sparse factorization of §6's $\mathbf{H}$ with the group columns as variables are the candidates, to be decided with those numbers.

### The photonic Hessian: what the experiments of 2026-11-18 found

A proposal from the seventh design discussion, for the port to dolphindes, from scratch experiments: a two-dimensional scalar FDFD toy (8 to 32 pixels per wavelength, design regions up to $2\times 2$ wavelengths, synthetic multipliers, dense factorizations), boundary checks with a perfectly matched layer, and dense test matrices.
The rule parts of §11 have since built the part that needs no factorization (a Green function as a `PortRule`, `TwoPathDavidson`, the filtered certificate, and the photonic toy of `experiments/photonicToy.jl`); what follows is what those experiments found for the routes with one, still open for the port.

**Setting.** With polarization $\mathbf{p}$ and density $\boldsymbol{\rho}$ on the design region $\Omega$, $\mathbf{A} = \mathbf{A}_{0} + \mathbf{U}\mathbf{C}\mathbf{U}^{\dagger}$ with
$\mathbf{A}_{0} = [\mathbf{D}_{p} + \mathbf{P}\mathbf{G}_{0} + \mathbf{G}_{0}^{\dagger}\mathbf{P}^{\dagger},\ \mathbf{G}_{0}^{\dagger}\mathbf{P}_{2}^{\dagger};\ \mathbf{P}_{2}\mathbf{G}_{0},\ \mathbf{D}_{\rho}]$, $\mathbf{D}_{p}$ and $\mathbf{D}_{\rho}$ real diagonal, $\mathbf{P}$ and $\mathbf{P}_{2}$ complex diagonal, and $\mathbf{G}_{0}$ the vacuum Green function on $\Omega$ (dense, complex symmetric; for FDFD $\mathbf{G}_{0} = k_{0}^{2}\mathbf{I}_{\Omega}\mathbf{L}^{-1}\mathbf{I}_{\Omega}^{\intercal}$ with $\mathbf{L}$ the Helmholtz operator on a box of $n_{B}$ pixels).
§7's diagonal congruence reaches only the multiplier diagonals: the Green part is dense and of full rank, so it leaves a full-rank remainder rather than rank $r$.

**Exact counts and solves: the augmented system.**
Keeping the field $\boldsymbol{\varphi}$ on the whole box as an unknown, with the constraint $\mathbf{L}\boldsymbol{\varphi} = k_{0}^{2}\mathbf{I}_{\Omega}^{\intercal}\mathbf{p}$ and its multiplier, removes $\mathbf{G}_{0}$: the sparse matrix $\mathbf{H}$ in $(\mathbf{p}, \boldsymbol{\varphi}, \boldsymbol{\rho}, \boldsymbol{\nu})$ has $\mathbf{A} - \sigma$ as its Schur complement onto $(\mathbf{p}, \boldsymbol{\rho})$, and since $\mathbf{L}$ is nonsingular (Gould 1985, with Haynsworth's additivity) $\mathrm{In}(\mathbf{H}) = \mathrm{In}(\mathbf{A} - \sigma) + (n_{B} + r_{b}, n_{B} + r_{b}, 0)$, $r_{b}$ the rank of an objective bordered on the field.
One factorization of $\mathbf{H}$ thus gives exact counts, exact shift-invert solves, and the eigenvector at $\sigma = \lambda_{\min}$ as a null vector; checked at every shift tried (up to 144 eigenvalues below $\sigma$), provided $\sigma$ enters only the $(\mathbf{p}, \boldsymbol{\rho})$ blocks (18 of 30 counts were wrong otherwise) and the absorbing layer keeps $\mathbf{L}$ nonsingular.
With a dense Bunch–Kaufman factorization the counts were nearly as precise as those of $\mathbf{A} - \sigma$ itself (flipping within $2\times 10^{-16}\lVert\mathbf{A}\rVert$ of $\lambda_{\min}$ in Float64, $10^{-8}$ to $10^{-7}$ in Float32); a sparse factorization with inertia is untested, and its precision as $\mathrm{cond}(\mathbf{L})$ grows (like the square of the pixels per wavelength) is open.
It needs a sparse Hermitian indefinite factorization that reports a true inertia (§9's survey of engines: faer's sparse $\mathbf{L}\mathbf{B}\mathbf{L}^{\intercal}$ does not pivot across supernodes, PARDISO and cuDSS perturb pivots; the multifrontal engine of §5 and MUMPS on the real form are the candidates).

**Sparsifying $\mathbf{G}_{0}$ and the boundary.**
A congruence $\mathrm{blockdiag}(\mathbf{G}^{\sharp}, \mathbf{I})$ with a sparse local $\mathbf{G}^{\sharp}$ (a sparsifier in Ying's sense) turns every Green block into a local one, and a Bunch–Kaufman factorization of the result at $\sigma_{F}$ then clusters $\mathbf{N}_{\sigma}$ at $\pm 1$ plus rank $r$ (2 of $2n_{\Omega}$ eigenvalues off $\pm 1$ in all 14 instances, about 6 products per run).
On a bounded $\Omega$ no local $\mathbf{G}^{\sharp}$ inverts $\mathbf{G}_{0}$, and the closure at the boundary decides the cost: a Dirichlet closure is singular at the interior resonances of $\Omega$ ($\mathrm{cond}(\mathbf{G}^{\sharp})$ from 94 to $6\times 10^{16}$ approaching one), while a first-order absorbing closure has no real resonances ($\mathop{\mathrm{cond}}\approx 44$) and cut the Lanczos steps from 21–46 to 7–15.
Holes in $\Omega$ make $\mathbf{G}_{0}$ itself singular at their resonances; the augmented system is unaffected.
Counting through the sparsified matrix squares $\mathrm{cond}(\mathbf{G}^{\sharp})$ and certifies nothing (its inertia differs from $\mathbf{A} - \sigma$'s by up to $2n_{\partial} + r$).

**Shift policies: do not over-tune the congruence.**
A congruence rebuilt at every shift, as §7 rebuilds its diagonal one, failed for the photonic Hessian: the spectral congruence flattens every eigenvalue below the shift to $-1$, so the shift creeps through the spectrum (39 outer iterations where plain Lanczos took 4), and a factorization at an indefinite shift is worse (106).
What worked is lazy refactorization: one factorization of the whole $\mathbf{A} - \sigma_{F}$, accepted only when it certifies $\sigma_{F} < \lambda_{\min}$ ($i_{-} = i_{0} = 0$), placed about a tenth of the estimated gap below a converged estimate (on a cold start after one unpreconditioned run, at $\hat{\lambda} - 0.01\lVert\mathbf{A}\rVert$, doubling the margin while the count is positive), and refactored when it has degraded rather than when the estimate drifts (proposed trigger: the convergence ratio $1 - \theta_{2}/\theta_{\max}$ of the last run above 0.5 to 0.8).
It converged in all 320 cold starts of 12 instances, with one factorization in 12 of 12; the parameters (margin, step-down factor, floor of the gap estimate, drift threshold) would be explicit.
Subset sum keeps its diagonal congruence rebuilt at every shift, which no fixed or lazy placement beat from warm starts.

**A congruence without factorization.** Completing the square in the polarization block, $\boldsymbol{\Gamma} = \mathbf{D}_{p} - \sigma_{F} + \mathbf{P}\mathbf{G}_{0}$ gives an exact congruence that needs only solves with $\boldsymbol{\Gamma}$ (the operator of the polarization-formulation scattering solves), leaving $\mathrm{sign}$ plus a term second order in $\mathbf{G}_{0}$ while $\lVert\tilde{\mathbf{D}}^{-1}\mathbf{P}\mathbf{G}_{0}\rVert < 1$; eliminating $\boldsymbol{\rho}$ too left 13 eigenvalues of $\mathbf{N}$ off $\pm 1$ by more than 0.01 against 250 with the diagonal scaling (one wavelength a side). It needs $\sigma_{F}$ outside the multiplier diagonals' range and the solves exact to rounding.

**Integral equations and three dimensions.** With an integral-equation $\mathbf{G}_{0}$ a sparsifier is approximate: use it at a fixed shift with Euclidean Rayleigh–Ritz extraction (Arnoldi on $\mathbf{F}\mathbf{F}^{\dagger}(\mathbf{A} - \sigma)$), and the guard of the shift policy certifies nothing (the FDFD surrogate of the integral-equation toy had $\lambda_{\min} = -5\times 10^{-3}\lVert\mathbf{A}\rVert$ where $\mathbf{A}$ had $+8\times 10^{-5}\lVert\mathbf{A}\rVert$). In three dimensions, and for in-plane fields in two, the dyadic $\mathbf{G}_{0}$ has a non-compact part, which no pixel-diagonal scaling clusters; the augmented system with the Yee curl–curl operator handles it (untested).

**Open.** The precision of the augmented counts with a sparse factorization and graded multipliers; real densities, for which the realified form's $\mathbf{A}\succeq 0$ is sufficient but not necessary; the cost of the augmented factorization in three dimensions; the convergence-ratio trigger inside a dual loop; and the cost ratio of a factorization to a product, which decides between the policies above.
