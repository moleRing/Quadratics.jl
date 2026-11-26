# Quadratics: developer notes

The plumbing of Quadratics: how its parts work together, why they are built the way they are, and the measurements behind the choices.
The interface is documented in the manual (`docs/manual.md`), and the proofs that the definiteness checks rest on are in `docs/supportingMaterial.tex`.
These notes grew out of the design notes of the subSetSum-playground repository (first design discussion 2026-11-10), where subset sum was the model problem; dated entries keep their dates, and subset sum still supplies most of the examples and measurements.
Read them before changing a solver, and keep them in step with the code.

Maximization convention throughout: the primal is maximized and the dual minimized.
The formulas are written for real data; for complex data read $\mathbf{b}^{\intercal}\mathbf{x}$ in $q$ as $\operatorname{Re}(\mathbf{b}^{\dagger}\mathbf{x})$ and every transpose as a conjugate transpose (Quadratics supports both).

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

Then, with $\mathbf{X} = \mathbf{x}\mathbf{x}^{\intercal} + \sum_{k}\mathbf{y}_{k}\mathbf{y}_{k}^{\intercal}$ and $\breve{\mathtt{P}}$ the Shor primal objective $c_{0} + 2\mathbf{b}_{0}^{\intercal}\mathbf{x} - \operatorname{Tr}\left(\mathbf{A}_{0}\mathbf{X}\right)$:

```math
  \frac{\partial\breve{\mathtt{D}}}{\partial\lambda_j} = e_{j}\left(\mathbf{X}\right) := c_{j} + 2\,\mathbf{b}_{j}^{\intercal}\mathbf{x}_{\circledast} - \operatorname{Tr}\left(\mathbf{A}_{j}\mathbf{X}\right),
```

```math
  \breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right) - \breve{\mathtt{P}}\left(\mathbf{X}\right) = \boldsymbol{\lambda}^{\intercal}\mathbf{e}\left(\mathbf{X}\right) + 2\,\mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right), \qquad \mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right) := \sum_{k} \mathbf{w}^{\intercal}_{k}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{k} = \operatorname{Tr}\!\left[\mathbf{A}_{\boldsymbol{\lambda}}\left(\mathbf{X} -\mathbf{x}_{\circledast}\mathbf{x}_{\circledast}^{\intercal}\right)\right].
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
The division of roles is the storage: a `Lagrangian` keeps its wall sources as unit directions $\hat{\mathbf{W}}$ with magnitudes $\boldsymbol{\mu}$ ($\mathbf{w}_{k} = \mu_{k}\hat{\mathbf{w}}_{k}$), an evaluation slot holds the fields of the unit sources, $\hat{\mathbf{Y}} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\hat{\mathbf{W}}$, and every pairing uses $\mathbf{Y} = \hat{\mathbf{Y}}\operatorname{diag}(\boldsymbol{\mu})$, so shrinking the barrier (`setWallMagnitudes!`) solves nothing again (§10).
`pair(q, x, Y)` is $c + 2\mathbf{b}^{\intercal}\mathbf{x} - \operatorname{Tr}(\mathbf{A}\mathbf{X})$ with $\mathbf{X} = \mathbf{x}\mathbf{x}^{\intercal} + \mathbf{Y}\mathbf{Y}^{\intercal}$: for a constraint the point error $e_{j}(\mathbf{X})$, for the objective the Shor value $\breve{\mathtt{P}}(\mathbf{X})$ (§2).
`certificates` reports $\mathtt{D}$, $\mathbf{R} = \sum_{k}\mu_{k}^{2}\hat{\mathbf{w}}_{k}^{\intercal}\hat{\mathbf{y}}_{k}$, $\breve{\mathtt{D}}$, $\breve{\mathtt{P}}$, $\boldsymbol{\lambda}^{\intercal}\mathbf{e}$, $\lVert\mathbf{e}\rVert_{\infty}$ and the defect $\lvert\breve{\mathtt{D}} - \breve{\mathtt{P}} - \boldsymbol{\lambda}^{\intercal}\mathbf{e} - 2\mathbf{R}\rvert$ of the identity above, zero in exact arithmetic: one number that checks the rounding of the whole evaluation.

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
- **The rank subspace** $\operatorname{span}\lbrace \mathbf{w}_{k}\rbrace$.
  Kept across iterations, grown from new minimum eigenvectors at the PSD wall, capped at the Barvinok–Pataki bound (in practice, hopefully, much smaller).
- **Lock-in.** With the directions fixed, solve the small problem in $\operatorname{span}\lbrace \mathbf{x}_{\circledast}, \mathbf{y}_{1}, \dots, \mathbf{y}_{K}\rbrace$ that zeroes $\mathbf{e}$ exactly, then report the certified bracket $[\thinspace \breve{\mathtt{P}}\left(\mathbf{X}\right), \breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right)\thinspace ]$.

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
- The reported bound is the raw dual (penalties excluded) at a PSD-feasible $\boldsymbol{\lambda}$, so the bound itself stays valid.
  The precision problems affect tightness and primal recovery.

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
  For each group in turn, with $\mathbf{t}$ the shift for which $\mathbf{U}\mathbf{C}\mathbf{t}$ is the least-squares projection of $\mathbf{b}$ onto the group's columns, $c + 2\operatorname{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \boldsymbol{\zeta}^{\dagger}\mathbf{C}\boldsymbol{\zeta} = c' + 2\operatorname{Re}(\mathbf{b}'^{\dagger}\mathbf{x}) - \boldsymbol{\zeta}'^{\dagger}\mathbf{C}\boldsymbol{\zeta}'$ with $\boldsymbol{\zeta}' = \mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta} - \mathbf{t}$, $\mathbf{b}' = \mathbf{b} - \mathbf{U}\mathbf{C}\mathbf{t}$ and $c' = c + \mathbf{t}^{\dagger}\mathbf{C}\mathbf{t} - 2\operatorname{Re}(\mathbf{t}^{\dagger}\mathbf{C}\boldsymbol{\beta})$, the same quadratic for any $\mathbf{t}$.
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
  For subset sum ($\mathbf{D} = \operatorname{diag}(\boldsymbol{\lambda})$, $\mathbf{b} = \boldsymbol{\lambda}/2$) this is the closed form of `subsetSum.tex`, $\left(1 + v_{\boldsymbol{\lambda}}\right)\zeta = h - v$: the gap between the centre of the constraint part and the centre of the objective, with no $v^{2}$.
  Near small entries of $\mathbf{D}$ the factor $\mathbf{D}^{-1}$ needs the regular forms, which the direct solve provides (§6).
- **The homogeneous form exists only in evaluation methods.**
  $q\left(\mathbf{x}\right) = \hat{\mathbf{x}}^{\dagger}\hat{\mathbf{Q}}\hat{\mathbf{x}}$ with $\hat{\mathbf{x}} = (1, \mathbf{x})$, $\hat{\mathbf{Q}} = \left[\thinspace c,\ \mathbf{b}^{\dagger};\ \mathbf{b},\ -\mathbf{D}\thinspace \right] - \hat{\mathbf{U}}\mathbf{C}\hat{\mathbf{U}}^{\dagger}$ and $\hat{\mathbf{U}} = \left[\boldsymbol{\beta}^{\dagger};\ \mathbf{U}\right]$.
  Lifted arrays are stored as a pair (`Lifted`: the homogeneous row, the body); `homogeneousMatrix` forms $\hat{\mathbf{Q}}$ densely, for tests only.
- **Pairing with moment matrices is the primary operation.**
  `pair(q, x, Y)` is $\operatorname{Tr}(\hat{\mathbf{Q}}\hat{\mathbf{X}}) = c + 2\thinspace \mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \operatorname{Tr}(\mathbf{A}\mathbf{X})$ with $\mathbf{X} = \mathbf{x}\mathbf{x}^{\dagger} + \sum_{k}\mathbf{y}_{k}\mathbf{y}_{k}^{\dagger}$: the point error $e_{j}\left(\mathbf{X}\right)$ of §1 for a constraint, and $\breve{\mathtt{P}}\left(\mathbf{X}\right)$ for the objective.
  It is computed part by part, a factor group as $\boldsymbol{\zeta}^{\dagger}\mathbf{C}\boldsymbol{\zeta}$ from its measurements.
  `hMul!` ($\hat{\mathbf{Q}}\hat{\mathbf{f}}$) is the primitive of the iterative methods; its body at $\hat{\mathbf{f}} = (1,\mathbf{x})$ is half the gradient.
- **The trace inner product reduces to pairings** whenever one side is factored, $\operatorname{Tr}(\hat{\mathbf{Q}}\thinspace \hat{\mathbf{U}}\mathbf{C}\hat{\mathbf{U}}^{\dagger}) = \operatorname{Tr}(\mathbf{C}\thinspace \hat{\mathbf{U}}^{\dagger}\hat{\mathbf{Q}}\hat{\mathbf{U}})$; the constant, linear and diagonal parts pair in closed form.
  Unlike the pairing it depends on coordinates: under $\hat{\mathbf{x}} = \mathbf{T}\hat{\mathbf{z}}$ it is preserved only for unitary $\mathbf{T}$, so the orthogonality of constraints differs between coordinate systems (for subset sum, between $\mathbf{x}$ and $\mathbf{z} = 2\mathbf{x} - \mathbf{1}$).
  With rule parts it throws (`RuleUnsupportedError`) rather than estimate, since a rule gives products, not entries.
- **Arithmetic.** Products and inner products go through the linear algebra pipelines of §8; elementwise work (diagonal scalings, weighted sums) stays as broadcasts.
  Every type and operation supports GPU arrays, and all arrays of a quadratic live on one device (§9).

**How the parts fit.**
The keyword constructor `Quadratic{T}(n; c, b, D, lowRank, couplings, blockSizes, labels, rules, completeSquares)` builds a quadratic in stages.
`_quadraticParts` checks the parts against each other and copies them as T (`_copyAs`, which also materializes wrappers such as `Hermitian`) onto one device, the meeting device of §9.
`_diagonalParts` places each `OffsetDiagonal` part, zero outside its support, and merges it into an earlier part whose offsets agree (`_mergeOffsets!`); `q.D` is the sum of the parts' entries (`_sumEntries`).
`_resolveGroups` resolves the supports of the factor groups (`nothing` is every block), converts each group, drops groups without columns and merges groups on equal supports (`_concatenateGroups`: columns side by side, offsets stacked, cores joined block-diagonally, copies only).
`_resolveCouplings` places each coupling (`_placeCoupling`, §3) and merges equal patterns in order of first appearance.
`_resolveRules` checks the rule terms and converts their parameters (§11); with rule terms, `_ruleStructure` and `_packagePointwise` take the place of `_pointwiseStructure` below.
Then `_completeSquares` rewrites the constant and linear part into the groups' offsets where they complete a square (`_squareShift` for $\mathbf{t}$, `_subtractFactorProduct!` and `_fusedSubtract` for $\mathbf{b} - \mathbf{U}\mathbf{C}\mathbf{t}$), and `_pointwiseStructure` builds the structure of the pointwise part (§5).
A quadratic's arrays may be overwritten later (by `weightedSum!`, or a Lagrangian's combine rules), but its structure (layout, supports, ranks, coupling patterns, labels, rule terms) is fixed at construction, and its pointwise structure with it.

Every operation then starts with `_checkRules` (a `:rule` label without a rule term throws), brings its arguments to the quadratic's device (`_matchDevice`, §9) and works part by part.
The explicit part ($c$, $\mathbf{b}$, $\mathbf{D}$ and the offsets) is broadcasts, read centred or expanded as above (`_explicitConstant`, `_explicitLinear` form the expanded ones); the pairings sum theirs, and the couplings', without forming them (`_sumOf`, §9).
A factor group enters through its measurements, `_measure` ($\mathbf{U}_{g}^{\dagger}\mathbf{X}$ over the rows it shares with the operand, §3) and `_measurements` ($\hat{\mathbf{U}}^{\dagger}\hat{\mathbf{f}}$ for lifted arrays), and adds into outputs with `_addFactorProduct!` ($\mathbf{U}_{g}\mathbf{W}$ on the shared rows).
The couplings enter by gathers and scatters, one coupling after another (`_applyCouplings!` for $\boldsymbol{\Xi}\mathbf{V}$, `_couplingEnergy` for $\sum_{j}\mathbf{f}_{j}^{\dagger}\boldsymbol{\Xi}\mathbf{f}_{j}$).
`normBound` bounds $\lVert\mathbf{A}\rVert_{2}$ by $\lVert\mathbf{D} + \boldsymbol{\Xi}\rVert$ from row sums (`_pointwiseNorm`) plus $\max_{g}\lVert\mathbf{C}_{g}\rVert_{2}$ times $\lambda_{\max}$ of the Gram matrix of the stacked $\mathbf{U}$ (`_factorNorms`, from `_stackedGram`, which assembles the blocks $\mathbf{U}_{g}^{\dagger}\mathbf{U}_{h}$ over shared supports with `_crossGram`).
`traceInner` pairs one side's factor groups through the other's lifted product restricted to a support (`_gram`, `_hMul!`), the explicit parts in closed form, and couplings on the same entries through `_matchingPairs`.

## 3. Blocks

Decisions of the eighth design discussion (2026-11-19), revised in the ninth (2026-11-20) to factor the pointwise part instead of storing its eigenbasis (§5).
The code is `src/blocks.jl` (layouts, labels, couplings and the row helpers), with every operation in `src/quadratic.jl` working by group and coupling.

The variable splits into blocks, one per optimization variable: the design variable and its auxiliaries, which is the lever for adding moment auxiliaries to a Lagrangian (§10, `embed`).

- **The layout.** $K$ blocks (default 1) with sizes $n_{k}$ and offsets $o_{k}$, $\mathbf{x}_{k} = \mathbf{x}[o_{k}+1 : o_{k}+n_{k}]$, held on the host; $\mathbf{x}$, $\mathbf{b}$ and $\mathbf{D}$ stay flat, so Lanczos, conjugate gradients and the GPU rules need no change.
  With $K = 1$, or with any layout that has no couplings and the factored part on every block, every result is bit for bit what it was before blocks: checked on 312 results (every operation, `solve`, `definiteCheck`, conjugate gradients and Lanczos, in four precisions), and kept since by the harness (§9).
- **One logical factored part, stored in factor groups with block support.** Group $g$ keeps $\mathbf{U}_{g}$ only on the rows of its support $\operatorname{supp}(g)$, a sorted list of blocks stacked in that order, with its own offsets $\boldsymbol{\beta}_{g}$ and core $\mathbf{C}_{g}$; the stacked core is $\operatorname{blockdiag}(\mathbf{C}_{g})$, and block $(k, l)$ of $\mathbf{A}$ receives $\sum_{g}\mathbf{U}_{g,k}\mathbf{C}_{g}\mathbf{U}_{g,l}^{\dagger}$ over the groups whose support holds both.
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
  Fixed columns that are equal entry for entry in the stacking of the container support, offsets included, merge into one, in the place of the first, with the cores combined as $\mathbf{C} = \mathbf{P}^{\intercal}\operatorname{blockdiag}(\alpha_{t}\mathbf{C}_{t})\mathbf{P}$ ($\mathbf{P}$ the merging matrix), accumulated on the host in term order; $\mathbf{U}$ and $\boldsymbol{\beta}$ are copied, never rounded, and cancelling weights cancel exactly in the core.
  The comparison is made once, when the plan is built: a merge decided by the values of columns written later would break.
  At level one of subset sum the objective, four product families and a scalar constraint come to 7 columns; combined but unmerged they would be 11, and with neither merging nor combine rules 19.
  The diagonal's parts with offsets merge the same way (§2): equal offsets merge exactly, different ones stay apart.

**How a sum is formed.**
`_sumPlan` builds the plan without merges: `_containerLayout` fixes the container (unplaced terms must already be on it), and for each group `_placedRows` maps its support into the container, sorted, with the row copies that re-sort its row blocks (one per run of blocks that stay adjacent and in order); the plan holds, per group of the sum, its members and their columns, and per coupling pattern its members and whether placement reversed them.
`sumPlan` then adds the merges: `_fixedColumns` reads each term's declaration, and `_columnMerge` compares the declared columns of one group of the sum (each read in the container's stacking by `_containerColumn`); `_planRank` counts a group's columns, merged ones once.
`_offsetPlan` plans the diagonal's parts with offsets when some term has them (part 0 of a term being its whole diagonal without offsets), merged as the constructor merges them.
Forming the sum is then copying and weighted adding, part by part: `_sumVectors` for $\mathbf{b}$ and the entries of $\mathbf{D}$, `_sumOffsetPart` for each part with offsets, `_sumGroups` and `_fillGroup!` for the groups, `_sumCouplingValues` for each coupling's $\boldsymbol{\xi}$ (conjugated where placement reversed the blocks).
The in-place versions write into the destination's storage directly, unless the destination shares storage with a term or has another element type than the sum: then the sum goes through a fresh array, copied over (rounded once at the end), and the new cores are built before anything is written, since a core of `dest` may be one of the terms'.
Terms on another device than the destination are moved there first, with a warning (`_termsOnDeviceOf`, §9).

## 5. The pointwise part

Decided in the ninth design discussion (2026-11-20).
The code is `src/pointwise.jl`.

The solvers need $\mathbf{P} - \sigma$, $\mathbf{P} = \mathbf{D} + \boldsymbol{\Xi}$, through a factorization $\mathbf{P} - \sigma = \mathbf{T}\mathbf{D}_{T}\mathbf{T}^{\dagger}$ with $\mathbf{D}_{T}$ real diagonal: Bunch–Kaufman's $\mathbf{L}\mathbf{B}\mathbf{L}^{\dagger}$, with every $2\times 2$ pivot, and every block left over at a root, diagonalized, so that by Sylvester's law $\mathbf{D}_{T}$ has the inertia of $\mathbf{P} - \sigma$.
In the coordinates $\mathbf{z} = \mathbf{T}^{\dagger}\mathbf{x}$, the factor basis, the quadratic is diagonal plus factored again ($\mathbf{D}_{T}$ for $\mathbf{D} - \sigma$, $\mathbf{T}^{-1}\mathbf{U}$ for $\mathbf{U}$), so the direct methods apply unchanged (§6).

- **The structure is kept, not the factorization.** `PointwiseStructure` (the field `q.pointwise`) is built from the patterns with the quadratic: the components, the pairs as a device index matrix, and for larger components an approximate minimum degree ordering (faer, through the bridge, or SuiteSparse's AMD on the LAPACK route), the postordered elimination tree, fundamental supernodes merged into their parents up to 16 columns, and each front's assembly maps; and each factor group's closure (below).
  It holds no numbers, so `copy` and `scale` share it and `adapt` moves its device index arrays instead of rebuilding it.
  The first design stored the eigenbasis $\mathbf{D} + \boldsymbol{\Xi} = \boldsymbol{\Phi}\mathbf{D}_{\Phi}\boldsymbol{\Phi}^{\dagger}$ as a cache with change detection and certificates.
  In a dual iteration the multipliers move every component at every step, so the cache saved nothing there and its refresh cost more than the solve (0.37 to 0.45 s at $10^{6}$ pairs, mostly the certificates); its memory grew like $\sum m^{2}$ over component sizes $m$, and four of the five bugs an independent review found were in it.
  Nothing numerical is kept between calls now: no numerical caches inside a `Quadratic` (§9).
- **Pairs** are one $2\times 2$ pivot each, diagonalized in closed form (the rotation of the Jacobi method, §8, with Rutishauser's formulas), batched along the pairs on the device.
  That factorization holds for every $\sigma$ ($\mathbf{D}_{T} = \boldsymbol{\mu} - \sigma$, $\mathbf{T} = \mathbf{Q}$ unitary on the pair), so a quadratic whose components are all pairs is factored once per call for every shift, $\mathbf{T}$ is perfectly conditioned there, and the Lanczos congruence is the spectral one.
- **Larger components** go through a multifrontal $\mathbf{L}\mathbf{B}\mathbf{L}^{\dagger}$ on the host.
  Each front eliminates its fully summed variables with threshold pivoting: a $1\times 1$ pivot $p$ when $\lvert p\rvert\geq u\gamma$ ($\gamma$ the largest other entry of its column in the front), a $2\times 2$ pivot $\mathbf{P}$ when $\lvert\mathbf{P}^{-1}\rvert(\gamma_{1}, \gamma_{2})^{\intercal}\leq 1/u$ (Duff and Reid), so every multiplier is at most $1/u$.
  Pivots that fail move to the parent (delayed pivots), and those still delayed at a root form a dense block, diagonalized by an eigendecomposition (faer for machine floats, Jacobi for the high-precision tiers).
  The threshold sets the precision: every error made in the factor basis is amplified by $\operatorname{cond}(\mathbf{T})$, which reached $10^{7}$ at the usual sparse $u = 0.1$ on random components of about 100 coordinates (shifts across the spectrum) and stayed at most 160 for $u\geq 0.5$, with almost no delays.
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
A Float32 problem confirms in Float64 (§9) and returns its quotient there, so the two ends are promoted together.
`definiteCheck!(w, q)` writes the eigenvector into the caller's vector.
$\lVert\mathbf{A}\rVert$ is `normBound(q)` (§2).

**One Hermitian system solves and counts.**
The core is compressed first: $\mathbf{C} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^{\dagger}$, eigenvalues with $\lvert\Lambda_{i}\rvert\leq$ `coreTolerance`$\cdot\lVert\mathbf{C}\rVert$ dropped (`weightedSum` keeps zero-weight columns, so $\mathbf{C}$ can be singular), $\mathbf{U}\leftarrow\mathbf{U}\mathbf{Q}_{+}$, $\boldsymbol{\beta}\leftarrow\mathbf{Q}_{+}^{\dagger}\boldsymbol{\beta}$; this is exact.
The compression is per factor group and, within a group, per connected component of the core's pattern (2026-11-22): a column alone is copied exactly, so the objective's column in a Lagrangian's group keeps its stored entries, and a core that is already diagonal is not rotated at all.

**Parallel columns collapse into one** (2026-11-25), within a group, before its core is decomposed.
With $\mathbf{U} = \mathbf{U}'\mathbf{P}$, where $\mathbf{P}$ holds the ratios of the parallel columns to the one kept (0 for a zero column), the core becomes $\mathbf{C}' = \mathbf{P}\mathbf{C}\mathbf{P}^{\dagger}$ and the offsets solve $\mathbf{C}'\boldsymbol{\beta}' = \mathbf{P}\mathbf{C}\boldsymbol{\beta}$, which completes the square: $(\mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta})^{\dagger}\mathbf{C}(\mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta})$ changes by a constant only, $\mathbf{A}$ and the stationary point not at all, and the norm and scale stay those of the groups as given.
Candidates pass the Gram test $\lvert G_{ab}\rvert^{2}\geq\max(1 - 5n\varepsilon, \tfrac{1}{2})\thinspace G_{aa}G_{bb}$, which parallel columns meet within the Gram matrix's rounding, and are confirmed by the residual $\lVert\mathbf{u}_{b} - \alpha\mathbf{u}_{a}\rVert\leq$ `coreTolerance`$\cdot\lVert\mathbf{u}_{b}\rVert$; a group whose collapsed core has an eigenvalue at or below `coreTolerance`$\cdot\lVert\mathbf{C}\rVert$ stays as it is, since its offsets would need $\mathbf{P}\mathbf{C}\boldsymbol{\beta}$ in the range of a singular $\mathbf{C}'$.
Equal stiff columns with different offsets, in different components of the core, had made the bordered system singular to within $\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s}$ (§10, "What the factor does not see"); collapsed, its condition number is about 1.
The objective $-(\mathbf{s}^{\intercal}\mathbf{x} - v)^{2}$ beside a scalar constraint $-(\mathbf{s}^{\intercal}\mathbf{x} + 1)^{2}$ ($n = 12$): $\mathbf{x}$ to $2.7\times 10^{-6}$ before and $4.8\times 10^{-17}$ after at 20 bits, and at 30 bits a singular solve before and $9.3\times 10^{-17}$ after; beside an interval $(\mathbf{s}^{\intercal}\mathbf{x} - l)(u - \mathbf{s}^{\intercal}\mathbf{x})\geq 0$, whose sides $\mathbf{s}$ and $-\mathbf{s}$ collapse too, $2.5\times 10^{-7}$ to $2.7\times 10^{-16}$ at 20 bits and $0.22$ to $2.2\times 10^{-16}$ at 30 bits, with the Hessian from NaN to $2.6\times 10^{-16}$ (tested in Float64 and Double64, `test_lagrangian.jl`, and on the CPU and JLArrays with exact compressed columns, `test_lagrangianNeeds.jl`).
What remains is the conditioning of the columns themselves: a column along $\mathbf{s}$ moves its own diagonal entry of the Hessian by $\varepsilon^{2}\lambda\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s}$ under perturbations of size $\varepsilon$ ($1.5\times 10^{3}\varepsilon$ at 30 bits), and the entry between a column along $\mathbf{s}$ and one across it by $\varepsilon(\lambda\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s})^{1/2}$, as for any backward stable method.
Level one's interval families do not collapse. Their fixed sides $\mathbf{1}$ and $-\mathbf{1}$ are parallel, but their offsets $-l$ and $u$ differ: folding $-\mathbf{1}$ into $\mathbf{1}$ leaves the linear term $(u - l)\sum_{f}\lambda_{f}\mathbf{r}_{f}^{\intercal}\mathbf{x}$, over the families on the side $-\mathbf{1}$, which no offset of the merged column carries, so $\mathbf{P}\mathbf{C}\boldsymbol{\beta}$ is not in the range of the collapsed core (by about $u - l$; the residual of $6\times 10^{-13}$ first reported here was relative to the objective's offset, about $10^{13}$).
They stay apart, and since the balanced rotation (below) they cost no precision: what had made level one's bordered system ill-conditioned was the rotation of each product core, not the two sides.

**Fix 2, considered and not built.** Collapse such columns anyway, with the offsets of the collapsed core by least squares on its range, $\boldsymbol{\beta}' = \mathbf{C}'^{+}\mathbf{P}\mathbf{C}\boldsymbol{\beta}$, and the remainder $\boldsymbol{\nu} = \mathbf{P}\mathbf{C}\boldsymbol{\beta} - \mathbf{C}'\boldsymbol{\beta}'$, in the null space of $\mathbf{C}'$, moved into the right-hand side of `solve(q)` as $-\mathbf{U}'\boldsymbol{\nu}$: the only place offsets enter, since the counts, the energy split and `hessianTimes!` never see them.
Level one would go from seven columns to five (three after the compression drops the collapsed core's null space, against five now).
It saves columns, not digits, and gives up the factored form for the remainder, the form that keeps $\mathbf{x}_{\circledast}$ precise when offsets are large: moderate at level one, $(u - l)\lambda_{f}\mathbf{r}_{f}$, but not in general.
Whether the columns saved are worth that is doubtful, so it waits for a case where the bordered system's order matters.

**Components rotate in a balanced basis** (2026-11-25).
A component of several columns is rotated by the eigenvectors of $\mathbf{N}\mathbf{C}\mathbf{N}$, its core with the columns scaled to unit norm by powers of two $\mathbf{N}$ (exactly), and its columns by $\mathbf{N}^{-1}\tilde{\mathbf{V}}$, no longer orthogonal (`_balancedDecomposition`, `_columnScales`).
The core's own eigenvectors mix columns of any scale: a product family's core $[0\ -\tfrac{1}{2};\ -\tfrac{1}{2}\ 0]$ joining its written side (of norm about $10^{-3}$ at level one) to its fixed side $\mathbf{1}$ (of norm $\sqrt{n}$) gave $(\mathbf{u}\pm\mathbf{1})/\sqrt{2}$, two columns nearly parallel ($\lvert\cos\rvert$ of $1 - 10^{-6}$ at $n = 40$ and $1 - 10^{-12}$ beyond $10^{5}$).
The bordered system's condition number grew like $n^{2}$ with them (level one at $\kappa = 1$: $1.5\times 10^{14}$ at $n = 40$, $1.6\times 10^{16}$ at 400, $10^{23}$ at $10^{6}$), and the solves lost digits (at $n = 400$, `solve(q)` $1.8\times 10^{-12}$, `solve(q, W)` $1.2\times 10^{-12}$, the energy split's Hessian $4.9\times 10^{-14}$ with its cancellation factor at 130).
In the balanced basis the largest $\lvert\cos\rvert$ is 0.81 to 0.89 and the condition number $6\times 10^{5}$ to $1.3\times 10^{7}$ at $\kappa = 0.5$ and $6\times 10^{11}$ to $1.4\times 10^{13}$ at $\kappa = 1$, from $n = 40$ to $10^{6}$ ($10^{8}$ to $10^{17}$ and $10^{14}$ to $10^{23}$ before; what remains at $\kappa = 1$ is the stiff objective column's), the solves are at $10^{-16}$ and the Hessian at $1.2\times 10^{-15}$ with the factor at 1.04 (`experiments/levelOnePrecision.jl` before and after, `results/levelOne-balanced-b1c13bf.txt`; tested at $n = 400$ in `test_lagrangian.jl`).
By Ostrowski's theorem the $k$-th eigenvalue of $\mathbf{N}\mathbf{C}\mathbf{N}$ is the $k$-th of $\mathbf{C}$ times a positive factor, so a compression keeps the same positions of either decomposition: the rank and the signs, and with them `coreRank` and $i_{+}(\boldsymbol{\Lambda})$ in the counts, are those decided on $\mathbf{C}$, and `coreTolerance` keeps its meaning.
Scaling every column instead, the lone objective column included, set the core's scale to $\lVert\mathbf{s}\rVert^{2}\approx 10^{25}$ at $\kappa = 1$, and the rule relative to it dropped the product terms altogether.
A column alone is still copied exactly.
The coordinates split into a small set $S$, $\lvert d_{i} - \sigma\rvert\leq$ `smallDiagonal`$\cdot d_{\max}$ for a shift $\sigma$, and the rest $\bar{S}$, eliminated through the diagonal.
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
`solve` reports `negativeCount` $=$ count$(0)$, and its status from the counts at $\pm$`singularTolerance`$\cdot d_{\max}$: `:notConcave` if an eigenvalue lies below the window, `:singular` if one lies in it.
`DirectSolve(T; statusCounts = false)` (2026-11-22) skips those two counts, which cost further bordered systems (or factorizations of the pointwise part), and reports the count at zero only, with $\mathbf{x}$ bit for bit; a Lagrangian's evaluation slots solve this way, since the definite check is a separate decision there (§10).

**The scale is the diagonal, not $\lVert\mathbf{A}\rVert$.**
The thresholds use $d_{\max} = \max_{i}\lvert d_{i}\rvert = \lVert\mathbf{D}\rVert$ (with couplings, the row-sum bound on $\lVert\mathbf{D} + \boldsymbol{\Xi}\rVert$).
Subset sum at $\kappa = 1$ has $\lVert\mathbf{s}\mathbf{s}^{\intercal}\rVert\approx 2^{84}$ against multipliers of order one; relative to $\lVert\mathbf{A}\rVert$ every coordinate would be small (a dense $O(n^{3})$ solve), every $\mathbf{A}_{\boldsymbol{\lambda}}$ singular to the tolerance, and a bisection stopping at tolerance$\cdot\lVert\mathbf{A}\rVert$ would locate $\lambda_{\min}$ only to about $10^{10}$.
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
  $\lambda_{\min}$ came out only to $2\times 10^{-4}$ relative, but that is the bisection's floor (tolerance$\cdot d_{\max}$ with $d_{\max} = 2\times 10^{12}$), the same without couplings: with the tolerance at $10^{-30}$ the counts resolve it to $8\times 10^{-17}$.
  Whether to lower the floor is open.
- Near-degenerate pairs (equal diagonals, $\xi\approx 10^{-14}$): everything to $10^{-16}$.
  Random sparse components with $\mathbf{D}$ graded over $10^{6}$: solves to $1.6\times 10^{-16}$ normwise, $\lambda_{\min}$ again at the bisection floor.

**In-place and combined solves** (2026-11-22). `solve!(x, q)`, `solve!(Y, q, W)` and `solve!(x, Y, q, W)`, the last from one setup (the shifted systems, the compression, the factorization of the pointwise part, the partition, the bordered system and the counts), each right-hand side with its own refinement; conjugate gradients share the preconditioner and its factorization.
The results are bit for bit those of `solve(q)` and `solve(q, W)` in every field, tested on every structure (uncoupled, pairs only, sparse components definite and not, no diagonal, $\mathbf{A} = 0$), both methods, the CPU in three precisions and JLArrays, and with views of one matrix as the outputs, as a Lagrangian's evaluation slot holds them; `solve` is `solve!` into new arrays.
An output on another device receives a copy, with a warning (§9).
Measured at $n = 10^{6}$: the combined solve 1.11 to 1.63 times faster than two calls, the more where it factors the pointwise part (chains); without its status counts the solve is 1.2 to 1.67 times faster (§10's table).

**Bisection and inverse iteration (`DirectEigen`).**
The bracket is Weyl's lower bound $\min_{i} d_{i} - \max(0, -\min\Lambda)\lVert\mathbf{U}\rVert^{2}$ (with couplings, Gershgorin for $\mathbf{D} + \boldsymbol{\Xi}$ in place of $\min_{i} d_{i}$ where $\mathbf{P}$ is factored at each shift) and, above, the smaller of the best coordinate Rayleigh quotient $d_{i} + (\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\dagger})_{ii}$ and, by interlacing, the $(1 + p_{+})$-th smallest $d_{i}$ ($p_{+}$ the number of positive $\Lambda_{i}$; for subset sum on the positive orthant this is $[\lambda_{(1)}, \lambda_{(2)}]$).
Bisection on the counts of §6 tests $\sigma = 0$ first when the bracket contains it (the sign of $\lambda_{\min}$ is what matters most), takes geometric midpoints while the bracket spans more than a factor of two, and stops at tolerance$\cdot\max(\lvert\lambda\rvert, d_{\max})$: relative accuracy, with the diagonal scale as the floor near zero.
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
On the shift-invariant paths the same acceleration was measured and not adopted: it cuts the counts from 14 to 46 to 6 or 7, but a count there is a bordered system of $O(nr^{2})$, about the cost of the solve it adds, so the time barely moves (226 against 177 ms on L0 at $10^{6}$, 815 against 822 ms on $10^{6}$ pairs), and it moved results where bit-identity was then promised (§9).
This replaced the plan of the 2026-11-20 discussion, block shift-invert Lanczos with one factorization certified below $\lambda_{\min}$ (§12 keeps it for the photonic problems).

**`InertiaCount`** (2026-11-22): the definite check by counts alone, one or two counts at $\pm$`singularTolerance`$\cdot d_{\max}$, with the status `:definite`, `:singular` or `:notConcave` and no eigenvector: the cheaper check when no wall direction is needed (a Lagrangian's evaluation slot that only needs its label, §10).
Its verdicts agree with `DirectEigen`'s on the precision suite (graded subset sum at $\kappa = 0.5$ and 1 with multipliers 1 and $10^{-6}$, with and without an auxiliary block; the wall of the negative branch at $\delta = \pm 10^{-3}$, $\pm 10^{-9}$ and 0; coupled components, definite and not) wherever $\lambda_{\min}$ is clear of the window by more than `DirectEigen`'s resolution.
Measured at $n = 10^{6}$: 6.5 to 72 times faster than `DirectEigen` (§10's table).

**Cost.** $O(np^{2})$ for each bordered system ($p$ the compressed rank) plus $(\lvert S\rvert + p)^{3}$ on the host.
At $n = 10^{6}$, $r = 3$, Float64 (2026-11-17): `solve` 0.1 s, `solve` with four wall sources 0.2 s, against 6 ms for one product with $\mathbf{A}$; all of it scales linearly in $n$.
The direct `definiteCheck` takes about 0.5 s on graded subset-sum Lagrangians at $n = 10^{6}$ (4 to 8 s before the counts came from Bunch–Kaufman, §9); with $10^{6}$ pairs `solve` takes about 0.16 s and `definiteCheck` 0.53 s; with larger components, $4\times 10^{5}$ coordinates in chains of 4 solve in 0.10 s and check in 1.35 s, and $3\times 10^{5}$ coordinates of random maps in 0.08 s and 0.55 s.
§9 has the current numbers.

**How the code is organized.**
`solve`, `solve!` and the definite checks dispatch on the method; every entry point checks its outputs (`_checkSolution`, `_checkUnaliased`: the outputs must not share memory with each other, with $\mathbf{W}$, or with the parts of $q$ read as right-hand sides) and runs on the quadratic's device through `_intoCallerArrays`, which writes into the caller's arrays when they live there and otherwise into arrays on the quadratic's device, copied over afterwards with a warning.
The direct methods build one `_ShiftedSystems` per call: what does not depend on the shift is computed once (`_compress`: the diagonal as a real vector and the factored part with its parallel columns collapsed, `_collapseParallelColumns` and `_collapseGroup`, and its cores compressed, per group and per core component, `_coreDecomposition` and `_coreComponents`; the scales $\lVert\mathbf{A}\rVert$ and $d_{\max}$; with couplings the pairs' eigendecompositions and the groups' rows rotated on the pairs, §5), and `_shifted` gives the structure at a shift: the factorization of $\mathbf{P} - \sigma$ (nothing without couplings, the shift-invariant one for pairs only), the compression in its factor basis, and the shift its bordered systems take.
From a structure, `_borderedSystem` forms $\mathbf{B}$ (`_threshold` decides $S$, `_factorRows` and `_localRows` bring $\mathbf{U}_{S}$ to the host, `_weightedGram` forms $\mathbf{U}_{\bar{S}}^{\dagger}(\mathbf{D}_{\bar{S}} - \sigma)^{-1}\mathbf{U}_{\bar{S}}$ group pair by group pair, zero for disjoint supports), `_equilibration` scales it by powers of two, `_inertiaCount` counts, and `_borderedSolve!` solves, with the offsets $\boldsymbol{\beta}$ for `solve(q)`; `_shiftedSolve!` wraps it with the maps of the factor basis (`_applyTInverse`).
A direct solve is `_directSetup` (the shared part, at $\sigma = 0$: a `_DirectSetup` with the shifted systems, the factorization and compression, the partition and the bordered system) and `_directSolve!` per right-hand side, with refinement from `_solveErrors!`; `_solve!` runs one or both right-hand sides from one setup, and `_solveKeepingSetup!` hands the setup to a caller that keeps it (a Lagrangian's evaluation slot, §10).
`_ShiftedSystems(systems, method, workspace)` starts a later direct call at the same quadratic from an earlier call's systems (their pairs, groups on the pairs and scales, and the factorization and compression where they hold at every shift), with results bit for bit those of a fresh start.
`_energySplit!`, `_energyParts` and `_splitSolve!` read $\mathbf{A}^{-1}$ through given columns for the Hessian (§10).
`_definiteCheck` for `DirectEigen` takes the trivial structures first (`_diagonalEigen`, `_factoredEigen`), then the bracket (`_bracket`, with `_kthSmallest`, masked minima that run on the device), bisection on `_countBelow` (`_bisectionPoint`, or `_acceleratedBisection` where every count refactors, widening a bound that a count refutes with `_widen`), and `_inverseIteration` through the shifted bordered system just below the bracket; the iterates alternate between two workspace arrays (`_otherIterate`).
`InertiaCount` is one or two `_countBelow` calls on the same `_ShiftedSystems`.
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

The structure enters through $\mathbf{M}_{\sigma} = \lvert\mathbf{D} - \sigma\rvert$ (entries floored at $\sqrt{\varepsilon}\thinspace d_{\max}$): then $\mathbf{N}_{\sigma} = \operatorname{sign}(\mathbf{D} - \sigma) + (\text{rank } r)$ has at most $2r + 2$ distinct eigenvalues, and each Lanczos run terminates within $2r + 2$ steps whatever the shift.
For subset sum on the positive orthant $\mathbf{N}_{\sigma} = \mathbf{I} + \mathbf{s}_{\sigma}\mathbf{s}_{\sigma}^{\intercal}$, $\mathbf{s}_{\sigma} = \mathbf{M}_{\sigma}^{-1/2}\mathbf{s}$ (two steps), on the negative branch four.
With couplings the congruence is $\mathbf{F}_{\sigma} = \mathbf{T}^{-\dagger}\max(\lvert\mathbf{D}_{T}\rvert, \text{floor})^{-1/2}$ at every shift, with $\mathbf{N}_{\sigma} = \mathbf{F}_{\sigma}^{\dagger}(\mathbf{A} - \sigma)\mathbf{F}_{\sigma} = \operatorname{sign}(\mathbf{D}_{T}) + (\text{rank } r)$, so runs still terminate within $2r + 2$ products; on pairs it is spectral, and on larger components it carries the hyperbolic factor of §12 wherever $\mathbf{P} - \sigma$ is indefinite (5 to 27% more products on chains of five coordinates, 34 to 63% on random sparse components, the same $\lambda$; it never failed to converge).
Measured on subset-sum Lagrangians ($n = 40$, block size 2, including the confirming run): 11 to 13 products at $\kappa = 0.5$ and $1$, 30 to 50 at $\kappa = 0.25$ (where the multipliers and weights are closer in scale and the floor matters), on both sides of the wall.
With $\mathbf{M} = \mathbf{I}$ the pencil is $\mathbf{A} - \sigma$ itself and the method is restarted block Lanczos on $\mathbf{A}$: its Krylov space deflates isolated outliers, which a three-term recurrence cannot, but nothing helps a diagonal that spans eight orders.
Stress test: 818 cases (random, PSD wall, repeated, indefinite and Lagrangian families, complex versions, subset sum at three $\kappa$ on both branches and at the wall, zero diagonal entries, no diagonal, $n = 2$), 480 adversarial ones (warm starts exactly on an eigenvector of a higher eigenvalue with one column per block, exactly repeated minima, decoupled clusters $10^{-9}$ wide, unpreconditioned, Double64) and the 540 warm starts above: $\lambda_{\min}$ every time.
The limit it shares with every method built on products: on graded problems `applyA` is accurate only to $\varepsilon\lVert\mathbf{A}\rVert$ in norm, so the residual $\lVert\mathbf{A}\mathbf{w} - \lambda\mathbf{w}\rVert$, and with it the certified accuracy of the iterative $\lambda_{\min}$, is tolerance$\cdot\lVert\mathbf{A}\rVert$ and no better.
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
`PreconditionedLanczos` builds its start (`_startBlock`: the warm start when given, filled with random vectors from `_randomBlock`, drawn in Float64 so that every precision sees the same numbers), its congruence (`_scaled`, a `_Congruence` struct: the diagonal $\mathbf{M}^{-1/2}$ without couplings, $\mathbf{F}_{\sigma}$ with them, `_fromTilde` for the maps), and runs `_lanczosRun` on `_applyN` (one product with $\mathbf{A}$ per column; `_shiftedInFactorBasis` in the coupled case) with SVQB orthonormalization (`_orthonormalize`, twice; `_dependenceThreshold` is a precision constant, not a tolerance) and `_rayleighRitz` on the host; the basis grows in a workspace buffer by doubling (`_appendColumns`).
The certificates come from `_eigenResidual` and `_rayleighQuotient`, and the column norms and inner products from `_columnNorms` and `_columnDots`, one transfer to the host each.
The Hessian's conjugate gradients (`_quadratureSolve!`, §10) share `_cgSetup` and the preconditioner with `_cgSolve!` (`_precondition!`, `_preconditionedEltype`), multiply only the block of their active columns (`_leaveBlock!`, `_blockColumns`, and the `capacity` of `_precondition!` and `_transform!`), and take the Gauss–Radau node from `_preconditionedBound` (`_preconditionedEstimate`, `_generalizedCount`), which counts with the direct methods' compression and bordered system (§6).

## 8. Linear algebra pipelines

Decisions of the fourth design discussion (2026-11-17), with the LAPACK route of 2026-11-20.
The code is `src/linalg/` (`backends.jl` for the interface and its dispatch, one file per backend) and the Rust bridge in `rust/` (`rust/src/lib.rs`), built by `deps/build.jl`.

Structure comes first: the quadratic type keeps diagonal, factored and pointwise parts apart, so the dense work is $r\times n$ products and small factorizations.
That remaining work goes through one interface (`multiply!`, `innerProduct`, `solveLU`, `choleskySolve`, `isPositiveDefinite`, `hermitianEigen`, `hermitianInertia`, and the internal `_amdOrder` for the sparse orderings) with four implementations, chosen by `linearAlgebraBackend` from the array and element types:

- **`FaerBackend`**, the default for CPU arrays of Float32, Float64, ComplexF32 and ComplexF64.
  The Rust library wraps faer behind a C ABI: products (with conjugation flags), LU with partial pivoting, Cholesky, the self-adjoint eigendecomposition, the Bunch–Kaufman $\mathbf{L}\mathbf{B}\mathbf{L}^{\intercal}$ (only $\mathbf{B}$ is returned, for the inertia) and the approximate minimum degree ordering.
  Arrays and strided views pass as pointer, shape and strides, without copies; an adjoint is the same data with swapped strides and the conjugation flag.
  faer runs sequentially (no thread pool), so results are reproducible run to run.
  Rust panics are caught and returned as status codes.
- **`LapackBackend`** (2026-11-20), the same routines for the same types through Julia's LinearAlgebra: BLAS for the products and LAPACK's `getrf`, `potrf`, `syevr`/`heevr` and `sytrf`/`hetrf`, behind libblastrampoline (OpenBLAS by default, MKL when MKL.jl is loaded), with SuiteSparse's AMD for the orderings (it returned faer's orderings on every pattern tried; faer's AMD is a port of it).
  It is a parallel route, chosen process-wide with `setCPUBackend!` or the environment variable `QUADRATICS_CPU_BACKEND=lapack`, kept for two reasons: to compare the full stack on real problems, and an install with nothing to build, which matters for students (install Julia, add the package).
- **`DeviceBackend`**: GPU arrays.
  Products go through `mul!`, which the GPU packages implement with the vendor libraries (CUBLAS for CUDA).
  Factorizations are only needed for small systems, so they are copied to the host, solved there with the backend that suits the element type, and copied back.
- **`JuliaBackend`**: everything else, in particular the two high-precision tiers, double-double (`Double64` from DoubleFloats.jl, about 32 digits) and BigFloat: plain loops, independent of faer and of LinearAlgebra's factorizations, so that it is a reference.
  Products are the triple loop, `solveLU` is LU with partial pivoting, `choleskySolve` is $\mathbf{L}\mathbf{L}^{\dagger}$ with substitution, `hermitianInertia` is Bunch–Kaufman with partial pivoting (Bunch and Kaufman 1977), and `hermitianEigen` is the cyclic Jacobi method: each rotation removes the phase of $a_{pq}$, then diagonalizes the real $2\times 2$ block with $t = \tan\theta$ the smaller root of $t^{2} + 2\tau t - 1 = 0$, $\tau = (a_{qq} - a_{pp})/(2|a_{pq}|)$, skipping pairs with $|a_{pq}|\leq\varepsilon\sqrt{|a_{pp}a_{qq}|}$ (Demmel and Veselić's relative criterion, which keeps small eigenvalues accurate relative to their own size, as needed near the PSD wall), and sweeping until a sweep makes no rotation.
  The phase is computed as $\operatorname{cis}(\arg a_{pq})$, so that it has unit modulus even when $a_{pq}$ is subnormal; computing it as $a_{pq}/|a_{pq}|$ lost orthogonality for $100\times 100$ ComplexF32 matrices at the PSD wall.

Conventions shared by all: Cholesky and the eigendecomposition read only the lower triangle; eigenvalues are returned in nondecreasing order, so the first eigenpair is the one needed at the PSD wall; singular and indefinite inputs throw `SingularException` and `PosDefException` (faer does not report singular LU factors, so its `solveLU` checks for non-finite entries).
Every backend also accepts an explicit first argument, `multiply(JuliaBackend(), A, B)`, so the pipelines can be compared on the same input; the tests do this for every routine, and use the BigFloat pipeline to check that Float64 solves are off by about $\operatorname{cond}(\mathbf{A})\thinspace \varepsilon$ and no more.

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
  The host-only sparse engine (§5) is the one documented exception until there is a device factorization (cuDSS, §12).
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
`instances.jl` builds the instances, with fixed seeds and the sizes as knobs: L0 (a subset-sum Lagrangian on one block, $n = 10^{4}$ to $10^{6}$, $\kappa = 0.5$ and 1, multipliers of order one and graded), L1pairs (L0 with an auxiliary block coupled entrywise, up to $10^{6}$ pairs), L1chains and L1random (sparse components: chains of 4 to 5 coordinates, random one-to-one maps with components up to about 22; $10^{5}$ to $4\times 10^{5}$ coordinates) and L2mock (the shape of level-2 lifting, §12: $K = n + 1$ blocks, symmetric-duplicate and idempotence couplings, groups on supports $\lbrace \mathbf{x}, \text{block } i\rbrace$, $n = 20$ to 300).
Subset sum at $\kappa$ draws weights from $\lbrace 1,\dots,2^{\kappa n}\rbrace$, which Float64 cannot hold past $n\approx 50$; the large instances keep the magnitudes of $n = 40$ (weights of $40\kappa$ bits).

- **`bitIdentity.jl`**: 3519 results (every public operation, both direct methods, conjugate gradients and Lanczos, on 25 instances, in Float64, ComplexF64, Float32, Double64 and BigFloat on the CPU and Float64 and ComplexF64 on JLArrays), recorded and compared exactly; each result is marked by whether bit-identity is promised for its instance.
  `referenceFrom.sh` records the reference of any commit (in a worktree, with that commit's own environment for old layouts); `bitIdentity.jl backends` compares faer with LAPACK (§8).
  Moves so far, each a recorded decision: the 24 results moved by the counts from Bunch–Kaufman (2026-11-20, `negativeCount` of exactly singular matrices and Float32 graded eigenvalues, now at rounding level); the 274 of completed squares (2026-11-23, §2), with the rewrite off by default for the harness's instances; the 40 of the lazy sums (2026-11-24, below), within $1.4\varepsilon$ of their terms' scale.
  The split into a package and the read-through of 2026-11-23 moved nothing: all 3519 results are bit for bit those of the commit before.
  Under the promise of certificates to rounding the exact comparison stays the check for pure refactors, and `bitIdentity.jl moves` is the tolerance mode for the rest (2026-11-24): every result that moved, by its difference in units of its type's $\varepsilon$ (numbers relative to the reference, eigenvectors up to phase, the certificates, already relative to $\lVert\mathbf{A}\rVert$, absolutely, as `backends` compares faer with LAPACK), with discrete changes (statuses, counts, exceptions) listed apart and the largest move by operation and element type; any discrete change, or a move above $10^{3}\varepsilon$, fails it for the developer to judge.
  Its first record is the lazy sums below.
- **`benchmarks.jl`** times the structure (constructors with couplings, `copy`, `adapt`, `weightedSum`, `weightedSum!`), the products, the factorization and its maps, the direct methods stage by stage, `solve` with 1, 4 and 16 wall sources, `definiteCheck` with its counts, the iterative methods, and a dual step, with allocations and GC time, and writes one CSV per commit; `compareBenchmarks.jl` compares two.
- **A/B runs** (`abFrom.sh` with `abFresh.jl`, `abLevelOne.jl`, `abLevelOneReused.jl`): the machine's speed drifts by 20 to 40% between sessions, so before-and-after numbers come from two commits run alternately, call by call, in one window.
  Ratios below about 1.3 between separate sessions are not attributable.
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

### Lazy sums in `evaluate`, `pair` and `hPair` (2026-11-23, built 2026-11-24)

`evaluate` and `pair` reduce their diagonal part, and `pair` its fields, through a materialized temporary: `sum(d .* abs2.(x))` and `sum(d .* abs2.(Y))`, an $n\times K$ array for $K$ fields.
Reducing the broadcast lazily avoids the temporary but can change the order of the sum, and so its rounding, which the promise of bit-identity ruled out when these were measured.
`experiments/lazySums.jl` measures four ways to form these sums (output: `experiments/results/lazySums-<commit>.txt`):

- **materialized**: the code as it is, Base's pairwise sum of the array;
- **lazy**: the sum of the `Broadcasted` object. Base reduces it pairwise for a vector but sequentially, in linear index order, for a matrix;
- **per column**: a lazy sum per column of $\mathbf{Y}$, then the sum of the columns;
- **chunked**: a replica of Base's pairwise tree over the linear index, its leaves (at most 1024 entries, as in Base) formed in a small buffer: the materialized sum's order of operations, without the $n\times K$ array.

Measured (`experiments/results/lazySums-6c56acb.txt`; Float64, one thread, minima of alternating runs; "bit for bit" against the materialized sum):

| n | K | materialized | lazy | per column | chunked |
|---|---|---|---|---|---|
| $10^{6}$ | 1 | 2.43 ms | 1.20 ms, bit for bit | 1.18 ms, bit for bit | 1.51 ms, bit for bit |
| $10^{6}$ | 4 | 8.36 ms | 15.2 ms | 4.05 ms | 5.47 ms, bit for bit |
| $10^{6}$ | 16 | 66.4 ms | 65.4 ms | 16.5 ms | 22.3 ms, bit for bit |

The materialized sums allocate eight bytes per entry (122 MB at $K = 16$), the others nothing; at $n = 10^{4}$ the ratios are about the same.

- **Precision** (errors in units of $\varepsilon\sum\lvert\text{terms}\rvert$, maxima over 8 to 200 trials, Float64 and Float32, diagonals of one sign, of both signs and graded over six orders, $n$ from $10^{3}$ to $10^{6}$): the materialized sum (and so the chunked one) and the per-column sums stay below 2 everywhere.
  The lazy sum of a matrix, sequential, grows with $nK$: up to 461 in Float64 and 36 900 in Float32 (a relative error of $2\times 10^{-3}$) at $n = 10^{6}$, $K = 4$, with a diagonal of one sign.
- **Bit-identity.** For a vector the lazy sum walks Base's pairwise tree over the same entries with the same leaf loop, and gave the materialized sum's bits in every case measured; the chunked replica gives them by construction (the script asserts it in every precision trial); per-column sums move results.
  Corrected on 2026-11-24 (below): over more cases the vector sums move too.
- **The share of the calls.** The reductions are 53 to 75% of `evaluate` and `pair` on L0 ($n = 10^{4}$ and $10^{6}$, $K = 4$). With the lazy sum for $\mathbf{x}$ and the chunked one for $\mathbf{Y}$, `evaluate` at $n = 10^{6}$ would take about 3.0 ms instead of 4.1, and `pair` about 11.5 ms instead of 15.7 (estimate from the parts: about 1.35 times faster each).
- **On JLArrays** the lazy reduction gives the materialized result in 54 of 54 cases (diagonal terms and couplings; Float64, Float32 and ComplexF64; $n$ from 17 to $10^{5}$; 1 to 8 columns): GPUArrays reduces a `Broadcasted` with the same kernel as an array.

**Recommendation** (under the promise of certificates to rounding; the decision is open).
On the CPU, the lazy sum for vectors (`evaluate`, and the point in `pair`) and per-column lazy sums for matrices (the fields in `pair`): the vector sums give the materialized sum's bits, and the per-column sums move it only within rounding (their errors stay below 2 in units of $\varepsilon\sum\lvert\text{terms}\rvert$, as the materialized sum's do); they are the fastest forms measured, and neither depends on Base's internals.
Together they would make `evaluate` about 1.35 and `pair` about 1.5 times faster at $n = 10^{6}$ with four fields (estimate from the parts), and remove every $n\times K$ temporary of both.
The chunked replica of Base's tree was the way to most of that speed under the old promise, at the cost of depending on Base's block size and tree (`Base.pairwise_blocksize`); it is no longer needed.
On GPU arrays, the lazy reduction throughout; on CUDA its agreement with the materialized one is to be confirmed with the harness, since a GPU reduction's order is the kernel's (read from the sources on 2026-11-25, below).
Plain lazy reduction of a matrix should not be used anywhere: it is sequential on the CPU, slower than the materialized sum, and its error grows with $nK$.
Two exact reductions materialize their arguments too, `_pairEigen`'s largest residual (an $N$-vector) and `_kthSmallest`'s masked minima (an $n$-vector per pass); $\max$ and $\min$ are exact, so their lazy forms give the same bits in any order, a small saving (about 1% of those calls) that goes with the same change.

**Built** (2026-11-24), as recommended, in `_sumOf` (`src/quadratic.jl`): the sum of a broadcast that is never formed, on a device one reduction of the broadcast, on the host a vector by Base's pairwise reduction of it and a matrix column by column, each column pairwise, then the columns' sums.
`evaluate`, `pair` and `hPair` sum their diagonal and centred terms through it, and `_couplingEnergy` its couplings, which formed a temporary per coupling (nonzeros × columns for fields); `_pairEigen`'s largest residual and `_kthSmallest`'s masked minima reduce without forming their arguments, exactly.
The plain lazy reduction of a matrix is not used.

- **The vector sums move too.** Base walks the same pairwise tree over the same entries, but from 16 entries on each leaf is a `@simd` loop, which LLVM vectorizes by its body (a load for an array, the summand's arithmetic for a broadcast), so the leaves' partial sums can split differently.
  Measured again (diagonal and centred terms, couplings through gathered and contiguous views; Float64, Float32, ComplexF64 and ComplexF32; $n$ from 1 to $10^{6}$): the bits agree in 123 of 184 cases on Julia 1.13 and 154 of 184 on 1.10, always below 16 entries (a plain loop) and only sometimes above; the cases of 2026-11-23 all agreed.
  Under the promise of certificates to rounding this changes nothing: both are pairwise sums with the same bounds.
- **Precision.** Against BigFloat the sums stay within 1.3 units of $\varepsilon\sum\lvert\text{terms}\rvert$ (vectors, matrices and centred terms with a row argument on the CPU and JLArrays, couplings through gathered rows on the CPU; $n$ up to $10^{5}$ with four columns, where a sequential sum would be off by about 100 units); the tests ask for 4.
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

The open point above: what the lazy reduction is on a real GPU, and whether it forms the broadcast anyway.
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

### A review for the GPU (2026-11-23)

What would cost on a GPU, from the code (no GPU here, so nothing is measured on one; JLArrays checks correctness, not speed):

- **Host synchronizations in the iterative methods.** Conjugate gradients and Lanczos bring their column norms and inner products to the host every iteration (`_columnNorms`, `_columnDots`, the Rayleigh–Ritz matrices), one synchronization each; they are needed for the convergence tests and the small eigenproblems, but they can be batched into one transfer per iteration.
  `_columnDots` also forms an $n\times m$ temporary of the products before reducing (`sum(conj.(X) .* Y; dims = 1)`), which a lazy reduction over the `Broadcasted` would avoid, with the same caution about the order of the sums as above (`_columnNorms` reduces `abs2` directly and forms none).
- **Kernel launches per group and per coupling.** Each coupling is a pair of broadcasts and each factor group a pair of products in every operation, $O(C + G)$ launches per `applyA!`: harmless at level one (one or two of each), but level 2 has $G\approx n$ groups and many couplings (§12).
  Batching the couplings into one operator (CSR with a precomputed gather of the values: one SpMV) and the groups by block (each block stacks the columns of the groups whose support contains it) is the device-side change level 2 needs.
- **The sparse engine is on the host.** Every factorization and every transform of a quadratic with components larger than pairs moves the sparse rows to the host and back; the device path is a device factorization (cuDSS, §12).
  Pairs stay on the device (batched closed forms), as do the products.
- **The pairs' eigendecompositions** form an array of five-element tuples and copy each part out (`_pairEigen`: five extra passes over $N$ tuples).
  On a GPU, recomputing the closed form per output (five fused broadcasts, no tuple array) trades cheap arithmetic for memory traffic and would win; on the CPU it would lose (the closed form takes square roots), and a single pass writing five outputs needs a struct-of-arrays broadcast (StructArrays.jl, a dependency) or a kernel.
  Left until a GPU can measure it.
- **The small factorizations** go to the host by design (§8); they are $r\times r$ and $(\lvert S\rvert + p)$-sized, and their transfers are latency, not bandwidth.
- **Mixed precision is accidental in one place**: Lanczos's confirming shift is computed in Float64 for a Float32 problem (its tolerance field is Float64), which promotes the confirming run to Float64; harmless on the CPU, but on a GPU it would run that run in double precision, slowly on consumer cards.
  Computing the shift in the problem's precision moves every Float32 Lanczos result (a decision).

### Levers measured and not taken, and what is open

- **Small components diagonalized once per call** (declined 2026-11-20): a component of $k$ coordinates diagonalized as a pair is, $\mathbf{P}_{c} = \mathbf{Q}_{c}\boldsymbol{\Lambda}_{c}\mathbf{Q}_{c}^{\dagger}$, makes $\mathbf{T}$ unitary at every shift, counts free of factorizations and the Lanczos congruence spectral.
  Estimated: chains of 4 from 1.1 s to 0.2 to 0.3 s in the direct `definiteCheck` and from 4.7 s to 0.3 to 0.4 s in Lanczos, with `solve` paying 1.5 to 2.5 times more for its factorization; the cut-off is small, about $k\leq 8$ to 12.
  Declined because the savings are for small problems, which will not stay of interest.
- **Large fronts** (two-dimensional grids, one component): the front kernels are scalar, 2 to 3 GFlop/s (254 ms for a $300\times 300$ grid, fronts up to 498); a partial factorization by panels, with one `multiply!` for each panel's Schur update, would be 10 to 20 times faster on such fronts (estimate). For level 2's $\mathbf{H}$ and photonics.
- **Measured and not adopted**: smaller relaxed-amalgamation limits (no consistent gain, and they move results); processing a block's columns together in the sparse maps (faster from four columns on, slower for one or two and on large fronts); the maps in place through views (slower on large fronts); preallocating the Lanczos basis once per call (moved Float32 results); the accelerated bisection on the shift-invariant paths (§6).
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
- **Compile time.** The default test tier takes about 30 minutes on this machine (Julia 1.13, two threads), mostly compiling: `Quadratic` has seven type parameters, instantiated by the tests in many combinations of device, element type and parts present. A PrecompileTools workload for Float64 and ComplexF64 on the CPU, and a type-stability pass (JET or `@code_warntype`) over `applyA!`, `_solveErrors!`, `_borderedSystem`, `_transform`, `_sparseFactor` and the Lanczos loop, would also shorten the time to a first solve.
- **Reopened by the promise of 2026-11-23.** Levers declined because they moved results where bit-identity was promised are candidates again, each to be measured with the harness's tolerance mode: the per-column lazy sums (above; built 2026-11-24); computing Lanczos's confirming shift in the problem's precision, so that a Float32 problem confirms in Float32 (the review for the GPU, above); and the accelerated bisection on the shift-invariant paths (§6), whose time barely moved.
- **Open questions**: a lazy or an eager pointwise structure; the backward-error probe and the trigger of iterative refinement as parameters; faer or LAPACK in the long run (§8); the bisection floor (§6: keep tolerance$\cdot\max(\lvert\lambda\rvert, d_{\max})$, or split it into a relative and an absolute tolerance); the constants that remain in `src/` (`_RELAXED_COLUMNS = 16`, `_CHUNK_VARIABLES`, `_dependenceThreshold`, inverse iteration's attempts, the fixed seed of the backward-error probe), each to become a documented precision constant or a parameter.

**Where to look hardest** (an audit list, correctness first): the sparse engine's index arithmetic of delayed variables and relaxed amalgamation, the Duff–Reid $2\times 2$ test with complex entries, exact zero pivots and an exactly singular $\mathbf{P} - \sigma$, the root blocks, and the single fixed-seed probe as the backward error (cross-check against an independent dense $\mathbf{L}\mathbf{B}\mathbf{L}^{\dagger}$ on adversarial patterns: stars, size-capped cliques, shifts near eigenvalues, pivots exactly at the threshold); `_widen`, which has no iteration cap and ends in practice only because the step overflows; the coupled branch of Lanczos (the floor on $\lvert\mathbf{D}_{T}\rvert$, the hyperbolic factor, the confirming runs); the aliasing logic of `weightedSum!`, the conjugation of reversed couplings and the re-sorting of placed supports; `traceInner` with couplings; `_sharedRuns`; and the stride and aliasing contracts of the faer bridge.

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
  - An evaluation slot's variable is the full moment factor $[\mathbf{x}\ \hat{\mathbf{Y}}]$, with $\hat{\mathbf{Y}} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\hat{\mathbf{W}}$ for unit sources. Pairings use $\mathbf{Y} = \hat{\mathbf{Y}}\operatorname{diag}(\boldsymbol{\mu})$, so the magnitudes (the barrier) go to zero without touching the fields' directions (§1's division of roles). The caller sets the number of sources, not the Barvinok–Pataki bound.
  - Each evaluation slot tracks its stage (`:multipliers`, `:assembled`, `:solved`), so stale results throw `StaleEvalSlotError`. Operations on distinct evaluation slots in distinct workspaces run concurrently, bit for bit the same calls in sequence; operations on shared state run serially.
- **Definiteness labels.** An evaluation slot is `:unverified` until something is known at its multipliers. Every change to them, to a representative or to a compressed constraint resets the label to `:unverified` and marks the wall direction absent, since the direction belongs to the old quadratic.
  - A solve marks the evaluation slot `:violated` when its own work happens to see a negative direction: for the direct solve, its count at zero (its status counts are skipped, `statusCounts = false`); for conjugate gradients, a direction of negative curvature with a negative Rayleigh quotient, kept as a candidate wall source.
  - Only the definite check, run when the policy asks, marks an evaluation slot `:verified` ($\mathbf{A}_{\boldsymbol{\lambda}}\succ 0$ certified), `:violated` (a negative eigenvalue certified) or `:singular` (the sign unresolved: the wall). The labels are read off the `EigenResult`: `InertiaCount`'s `:definite`, `:notConcave` and `:singular` give `:verified`, `:violated` and `:singular`; otherwise the bracket decides, a positive lower end verifying and a negative upper end or a negative count violating, anything else `:singular`.
  - An eigenpair method also gives the wall direction; `InertiaCount` is the cheaper check when no direction is needed. Only `PreconditionedLanczos` is warm-started, from a solved evaluation slot's $[\mathbf{x}\ \hat{\mathbf{Y}}]$; the others have no use for a warm start.
  - $\mathtt{D}(\boldsymbol{\lambda})$ is a certified bound only for a `:verified` evaluation slot with multipliers in the cone (`certified` in its `DualCertificates`), for representatives and folds that are valid constraints, which nothing checks.
- **Equality and inequality.** Every family carries a label, shared by its representative and its compressed constraint, and inequality multipliers must be nonnegative. Keeping an inequality representative and its folds valid constraints is the update policy's responsibility.
  An inactive compressed multiplier must be zero (`setMultipliers!` throws otherwise), so the gap term needs no mask.
- **The low-rank part.** Numerical compression stays in the solver, per connected component of the core (§6), so the objective's column is never rotated.

**The built-in structures** (`families.jl`).
`DiagonalFamily` ($q_{i} = c_{0i} + 2\operatorname{Re}(\overline{b_{0i}}x_{i}) - d_{0i}\lvert x_{i}\rvert^{2}$; the representative for $\mathbf{r}$ is $\sum_{i}r_{i}q_{i}$), `ProductFamily` ($q_{i} = \operatorname{Re}[\overline{(s_{i}x_{i} + t_{i})}(\mathbf{a}^{\dagger}\mathbf{x} + \alpha)]$; the representative is a rank-2 outer product whose written side is $\mathbf{r}\circ\overline{\mathbf{s}}$ with the offset $\mathbf{r}^{\intercal}\mathbf{t}$, and whose fixed side $(\mathbf{a}, \alpha)$ is the family's fixed column) and `ScalarConstraint` (one constraint, entering as $\lambda R$ only, with every column fixed; a scalar constraint is the family without a combine function).
Their functions are callable structs holding the family's data (`_DiagonalUpdate`, `_DiagonalCombine`, `_DiagonalErrors`, and so on), so `adapt` moves a family with the Lagrangian, and `DiagonalFamily{T}` and its kin are aliases of `ConstraintFamily` with those functions' types, so `DiagonalFamily{T}(…)` builds a family in T, as `Quadratic{T}(…)` builds a quadratic, and `family isa DiagonalFamily` tests the structure.
Their data are kept in T's precision (real data in real(T)): a Float64 vector left in a Float32 Lagrangian's update and point errors would run those broadcasts in Float64, slowly on a GPU (review of 2026-11-22: a family built from `0.5 .* ones(Float32, n)`, which is Float64).
The count $n_{f}$ sizes $\mathbf{E}_{f}$ and $\mathbf{e}_{f}$ in the workspace and checks the array given to `errors!`; only the built-in constructors can derive it, since a family's $n_{f}$ need not match its blocks (level two's consistency families, for instance).

**How the code is organized.**
The constructor `Lagrangian(objective, families; …)` moves each family to the objective's device (`_familyOnDeviceOf`, with `adapt`), checks its placement, converts it to the element type (`_familyInEltype`: the representative by `_asEltype`, a copy that the Lagrangian owns, and the built-in functions' data by `_inPrecision`), copies the representatives as the compressed constraints (`_structureCopies`), and builds each evaluation slot (`_newEvalSlot`) with the structure of its sum (`_evalSlotStructure`: its own copies of the families' structures, the plan of $q_{0} + \sum_{f}T_{f}$ with the fixed columns declared, and a quadratic of that structure).
`assemble!` writes each family's combine rule into the slot's copy and runs `weightedSum!` with the slot's plan (the scalar constraints enter with weight $\lambda_{f}$); `solve!` is the combined solve into the slot's $\mathbf{x}$ and $\hat{\mathbf{Y}}$; `definiteCheck!` labels the slot (`_definitenessLabel`).
The certificates, gradients, point errors and Hessians work on the family's rows: `_familyRows` takes the rows of $\mathbf{x}$ and the fields on a family's blocks (views for one block, a gather into the workspace otherwise), `_scaledFields` forms $\mathbf{Y} = \hat{\mathbf{Y}}\operatorname{diag}(\boldsymbol{\mu})$ in the workspace, `_energy` forms $\mathbf{R}$ source by source (inner products of columns, no $n\times K$ temporary), and `_pointErrorNorm` forms $\mathbf{e}_{f} = \mathbf{E}_{f}\mathbf{1}$ as a product with ones in the workspace.
The Hessian $H_{ij} = 2\operatorname{Re}\sum_{k}\hat{\mathbf{g}}_{i,k}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\hat{\mathbf{g}}_{j,k}$ takes the columns $\hat{\mathbf{g}}_{j,k}$ from `hMul!` on each active term's rows (`_hessianColumns!`: $[\mathbf{x}\ \mathbf{Y}]$ lifted by `_liftedMoments!` once per placement, the blocks of a family in its order, on their rows only (`_blockRuns`), and each term's product written into its columns of $\mathbf{G}$ directly when the blocks are consecutive and in order (`_blockRowRange`), or otherwise into the workspace and scattered by `_scatterRows!`); with a direct method it reads $\mathbf{A}_{\boldsymbol{\lambda}}^{-1}$ through them by the energy split (`_energyHessian`, on `_energySplit!` and `_energyParts` of `src/solve.jl`) from the setup the slot's solve kept (`_slotSetup`), and with conjugate gradients it brackets them by quadrature (`_quadratureHessian`, on `_quadratureSolve!` and `_preconditionedBound` of `src/solve.jl`); `_solvedHessian`, the solve-based form, remains as the reference of the tests and experiments.
`hessianTimes!` assembles $Q(\mathbf{v}) = \sum_{j}v_{j}q_{j}$ in a per-workspace copy of the slots' structure (`_workspaceScratch`, built at its first use by the task using that workspace, so concurrent tasks do not race) and solves once with $1 + K$ columns, by the split-refined solve (`_splitSolve!`) with a direct method; each term's columns, from the same lift (a family's rows of it by `_familyLift`), meet the solution in a sum that forms no product array (`_sumOf`).
`solve!` keeps its setup with the slot (`_solveKeepingSetup!`, into the slot's own `setupWorkspace`), from which the direct definite checks start (`_keptSystems`); see "The Hessian" below.
The operations on shared state (`updateRepresentative!`, `compress!`, the wall sources) copy the current slot's multipliers into the others and reset every slot (`_resetEvalSlots!`, `_invalidate!`).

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

   The combined solve saves the setup, the more where it factors the pointwise part (chains); without its status counts the solve skips two bordered systems, or one factorization of the pointwise part with larger components; `InertiaCount` skips the bisection and the eigenvector.
   Building a plan per call costs little at level one, whose terms have few groups and no couplings to match; the plan matters for its merges and for keeping an evaluation slot's structure fixed.
3. The Lagrangian, its families and evaluation slots, with tests of: level zero of subset sum against its closed form, to $10^{-16}$ in Float64; the evaluation slot's quadratic against the plain weighted sum, with level one at 7 columns; folding that leaves $\mathtt{D}$ unchanged; the identity $\breve{\mathtt{D}} - \breve{\mathtt{P}} = \boldsymbol{\lambda}^{\intercal}\mathbf{e} + 2\mathbf{R}$ (its defect about $3\times 10^{-32}$ in Double64) and $g = \mathbf{r}^{\intercal}\mathbf{e}$; the gradient and the Hessian against central differences, in Double64 and BigFloat; weak duality against exact answers; a damped Newton descent on the Lagrangian's derivatives that reaches the level-zero optimum; the labels each definite-check method gives, stale use, label resets and `accept!`; and concurrent tasks, each in its own workspace, bit for bit the sequential results.

   Measured (`experiments/benchmarks.jl dual`, `results/benchmarks-1fa5d14.csv`), the Lagrangian's dual step (`updateRepresentative!`, `assemble!`, `solve!`, `definiteCheck!` when asked for or when the count at zero sees a negative eigenvalue, `certificates`) beside a hand-written one (`weightedSum!`, `solve(q)` and `solve(q, W)`, its own point errors), on L0 at $\kappa = 1$ with four sources: at $n = 10^{6}$ 437 ms against 428 ms with the check and 158 against 159 ms without it, with $\mathtt{D}$ bit for bit and $\mathbf{R}$, $\lVert\mathbf{e}\rVert_{\infty}$ and $\boldsymbol{\lambda}^{\intercal}\mathbf{e}$ to $5\times 10^{-15}$ relative; the Lagrangian computes more (the Shor value, the gradient, the defect) and allocates less.
   `certificates` forms no $n\times K$ temporaries (one inner product per source for the energy, a product with ones for the point-error norm), which took it from 72 to 53 ms and its allocations from 88 to 48 MB at $n = 10^{6}$ with four sources; what remained was in `evaluate` and `pair`, and the lazy sums removed it (§9, 2026-11-24: 42 ms, nothing allocated).

**Decided while building and reviewing it** (2026-11-22 and 2026-11-23).

- **Names.** Slots are evaluation slots (`evalSlots`, `evalSlot`, `currentEvalSlot`, `StaleEvalSlotError`); "fake sources" are wall sources throughout (the wall-source energy $\mathbf{R}$, `addWallSource!`, `wallSources`).
- **Workspaces, not workers.** The caller declares `workspaces = N`, and the operations take `workspace = k`, the index of one; one workspace per task, or one per evaluation slot to keep each slot's storage sized for it.
- **No `scalar` field**: a scalar constraint is the family without a combine function (its type parameter is `Nothing`).
- **`solve!(L, evalSlot)` returns `(stationary, fields)`**, the two `SolveResult`s (`fields` is `nothing` without sources), and the slot keeps them for its certificates.
- **The Hessian is symmetrized**, with zero rows and columns for inactive multipliers.
- **Argument errors come before stale-evaluation-slot errors**, so a wrong call is reported as one whatever the slot's stage.
- **`errors!` into an array on another device** forms the errors on the Lagrangian's device and copies them over with a warning, as the in-place operations of the quadratics do.
- **A `ScalarConstraint`'s point errors pair the Lagrangian's copy of its quadratic** (converted to the Lagrangian's element type and device), the copy the gradient pairs.
- **Julia 1.10: no reshape of a vector that is resized later.** On 1.10, `reshape(L.μ, 1, K)` marks μ as sharing its data, and the mark stays after the reshape is gone; every later `push!` or `deleteat!` on μ then throws, so `addWallSource!` and `removeWallSource!` failed once an evaluation slot's fields had been scaled. The row is reshaped from a copy of μ (`permutedims(μ)`, for a vector, is itself a reshape and failed too).
- **Newton from λ = 1 on the negative branch slides toward the origin.** There $\mathtt{D}\to 0$ along the rays of the orthant and the Hessian degenerates, so the test starts on the branch; input for the optimization policies.
- **One package** (fourth review): the Lagrangian enhances the quadratics and belongs with them; together they serve nearly any QCQP, and what general applications still need is a dense quadratic part and instructions for writing rule parts (§11). Nothing moved numerically.
- **Embedding a Lagrangian** (fourth review): `embed(L, blockSizes, into; …)` places a Lagrangian into a larger layout, as when new moments enter as auxiliary variables, mirroring `embed` for a quadratic; it carries the objective, every family with its placement, representative, compressed constraint and fold, the multipliers of the slots the caller names, and the wall sources the caller names, their unit directions padded with zeros and kept to the last bit. With a decoupled auxiliary block the embedded Lagrangian's $\mathtt{D}$, $\mathbf{R}$ and $\boldsymbol{\lambda}^{\intercal}\mathbf{e}$ are the original's.
- **Namespace: qualification, not a prefix.** Nothing is exported; callers write `import Quadratics as Quad` and `Quad.solve(q)`. Clashes come from `using` two modules that export different functions of the same name, in practice generic verbs: `solve` with SciML, `lift` and `scale!` with Makie, and `dual`, `gradient` and `hessian` with JuMP and Zygote. Qualification avoids them without renaming anything.

**Postponed.**

- **Re-factorization at a fold**, for a family whose fold would not keep the structure: a thin QR of the lifted $\hat{\mathbf{U}} = [\boldsymbol{\beta}^{\dagger};\ \mathbf{U}]$, an eigendecomposition of $\mathbf{R}\mathbf{C}\mathbf{R}^{\dagger}$, and truncation at an explicit tolerance, with the dropped part reported. It needs a thin QR in faer, LAPACK, the pure-Julia pipeline and on the device (the alternative, the Gram-based thin decomposition that §6 uses when there is no diagonal, squares the conditioning). Every family now supplies a combine rule that keeps its structure, so this waits for one that cannot.
- **The Hessian in the underlying multipliers.** For a diagonal family the half-gradient columns are diagonal, $\hat{\mathbf{G}}_{k} = \operatorname{diag}(\mathbf{g}_{k})$, so $\mathbf{H} = 2\thinspace \mathrm{Re}\big[(\sum_{k}\bar{\mathbf{g}}_{k}\mathbf{g}_{k}^{\intercal})\circ\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\big]$. Without couplings $\mathbf{A}_{\boldsymbol{\lambda}}^{-1}$ is diagonal plus rank $r$ (Woodbury), so $\mathbf{H}$ is diagonal plus rank at most $r(1 + K)$: itself a diagonal-plus-low-rank quadratic, and at level zero a Newton step in the underlying multipliers costs $O(n)$. A tool for update policies.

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
With `ConjugateGradient`, `hessian!` had solved $\mathbf{Z} = \mathbf{A}^{-1}\mathbf{G}$ to the method's residual tolerance and formed $2\operatorname{Re}\sum_{k}\mathbf{G}_{k}^{\dagger}\mathbf{Z}_{k}$ (`_solvedHessian`, kept as the reference of the tests and experiments).
It now solves only as far as $\mathbf{H}$ needs, and brackets it.
The measurements are `hessian.jl quadrature` (`results/hessian-quadrature-0335c11.txt`).

**The error is quadratic in the solves' errors.**
For any $\mathbf{Z}$, with the true residuals $\mathbf{R} = \mathbf{G} - \mathbf{A}\mathbf{Z}$ and the errors $\mathbf{E} = \mathbf{A}^{-1}\mathbf{R}$, $\mathbf{G}^{\dagger}\mathbf{A}^{-1}\mathbf{G} = \mathbf{Z}^{\dagger}\mathbf{G} + \mathbf{R}^{\dagger}\mathbf{Z} + \mathbf{E}^{\dagger}\mathbf{A}\mathbf{E}$ exactly.
So $\hat{\mathbf{H}} = 2\operatorname{Re}\sum_{k}(\mathbf{Z}_{k}^{\dagger}\mathbf{G}_{k} + \mathbf{R}_{k}^{\dagger}\mathbf{Z}_{k})$ misses $\mathbf{H}$ by $2\operatorname{Re}\sum_{k}\mathbf{E}_{k}^{\dagger}\mathbf{A}\mathbf{E}_{k}\succeq 0$, second order in the errors, where $\mathbf{G}^{\dagger}\mathbf{Z}$ alone would miss by $\mathbf{R}^{\dagger}\mathbf{Z}$, first order off the diagonal (the columns of different indices come from different Krylov spaces, so Galerkin orthogonality does not remove it).
By Cauchy–Schwarz $\lvert H_{ij} - \hat{H}_{ij}\rvert\leq\sqrt{\beta_{i}\beta_{j}}$ with $\beta_{i} = 2\sum_{k}\lVert\mathbf{e}_{i,k}\rVert_{\mathbf{A}}^{2}$, so a relative tolerance $\tau$ on every $\beta_{i}/H_{ii}$ gives $\lvert H_{ij} - \hat{H}_{ij}\rvert\leq\tau\sqrt{H_{ii}H_{jj}}$, the accuracy in the Jacobi scaling of $\mathbf{H}$, independent of the multipliers' units.

**Gauss quadrature bounds the energies** (`_quadratureSolve!`; Golub and Meurant, Matrices, Moments and Quadrature, 2010; Strakoš and Tichý 2002; Meurant and Tichý 2013).
Each column runs its own preconditioned conjugate gradients from $\mathbf{z}_{0} = \mathbf{0}$, all with one product per iteration as in `solve!`.
After $k$ steps the Gauss rule $\ell = \sum_{i<k}\alpha_{i}\mathbf{r}_{i}^{\dagger}\mathbf{M}^{-1}\mathbf{r}_{i}$ is a lower bound, with $\mathbf{g}^{\dagger}\mathbf{A}^{-1}\mathbf{g} - \ell = \lVert\mathbf{e}_{k}\rVert_{\mathbf{A}}^{2}$, and for $0 < \mu\leq\lambda_{\min}(\mathbf{M}^{-1}\mathbf{A})$ the Gauss–Radau rule bounds the error's energy above, $\lVert\mathbf{e}_{k}\rVert_{\mathbf{A}}^{2}\leq\gamma_{k}\mathbf{r}_{k}^{\dagger}\mathbf{M}^{-1}\mathbf{r}_{k}$ with $\gamma_{0} = 1/\mu$ and $\gamma_{k+1} = (\gamma_{k} - \alpha_{k})/(\mu(\gamma_{k} - \alpha_{k}) + \delta_{k+1})$, $\delta_{k+1}$ the ratio of consecutive $\mathbf{r}^{\dagger}\mathbf{M}^{-1}\mathbf{r}$.
A Hessian index's $1 + K$ columns form a group, and a column stops once $(1 + K)\thinspace b\leq\tau\sum\ell$ over its group, so that $\beta_{i}\leq\tau H_{ii}$; the columns of an index that converges early stop early.
$\tau$ is `hessian!`'s `tolerance`, by default the method's own ($\varepsilon^{2/3}$): the energy needs only $\sqrt{\tau}$ on each solve, about half the iterations of the residual test at the same $\tau$, and a Newton loop can pass a forcing term that tightens with the gradient (Eisenstat and Walker 1996).

**The node: a lower bound on the preconditioned spectrum, certified by inertia** (`_preconditionedBound`).
With $\mathbf{M} = \lvert\mathbf{D}\rvert$ ($\lVert\mathbf{A}\rVert$ for zero entries), or $\mathbf{T}\lvert\mathbf{D}_{T}\rvert\mathbf{T}^{\dagger}$ with couplings, the preconditioned operator is $\mathbf{N} = \mathbf{J} + \tilde{\mathbf{U}}\boldsymbol{\Lambda}\tilde{\mathbf{U}}^{\dagger}$, $\mathbf{J} = \operatorname{sign}(\mathbf{d})$ and $\tilde{\mathbf{U}} = \mathbf{M}^{-1/2}\mathbf{U}$ in the compression (in the factor basis with couplings, §6).
In each sign class $s$ the coordinates orthogonal to its rows of $\tilde{\mathbf{U}}$ are eigenvectors with eigenvalue $s$, and on the rest $\mathbf{N}$ acts as $\operatorname{diag}(\mathbf{I}, \mathbf{J}_{\text{rest}}) + \mathbf{R}\boldsymbol{\Lambda}\mathbf{R}^{\dagger}$, of order at most $2p$: $\mathbf{R}_{+}^{\dagger}\mathbf{R}_{+} = \tilde{\mathbf{U}}_{+}^{\dagger}\tilde{\mathbf{U}}_{+}$ from one weighted Gram matrix, and the rows of the classes 0 and $-1$ themselves, which must be at most $p$ for $\mathbf{A}\succ 0$ (`_preconditionedEstimate`).
Its smallest eigenvalue is an estimate, and its rounding is that of the stiff columns; the bound is certified by an inertia count of $\mathbf{A} - \mu\mathbf{M}$, which is the compression with the diagonal $\mathbf{d} - \mu\lvert\mathbf{d}\rvert$ (congruent to it with couplings), counted by its bordered system with the options of a direct `eigenMethod` (`_generalizedCount`): no negative eigenvalue, so $\mathbf{A}\succeq\mu\mathbf{M}$.
The candidate is $7/8$ of the estimate, at most $3/4$ (so that $\lvert d_{i} - \mu\lvert d_{i}\rvert\rvert\geq\lvert d_{i}\rvert/4$ keeps the bordered system as small as $\mathbf{A}$'s own), quartered after a count that fails, four times.
On subset sum on the positive orthant $\mathbf{N} = \mathbf{I} + \tilde{\mathbf{s}}\tilde{\mathbf{s}}^{\intercal}$ and $\mu = 3/4$; on the negative branch it follows the wall ($0.29$, $4.4\times 10^{-4}$ and $4.4\times 10^{-7}$ at $\delta = -0.5$, $-10^{-3}$ and $-10^{-6}$); where $\mathbf{A}$ is indefinite the estimate is not positive and nothing is counted.
It costs the compression, one weighted Gram matrix and one bordered system, a few passes over $n$.
With an iterative `eigenMethod`, or no preconditioner, there is no certified node: the columns stop on their residuals, as in `solve!`, and the report's bounds are infinite.

**The curvature test of `solve!` misfires on stiff problems.**
`solve!` stops at $\mathbf{p}^{\dagger}\mathbf{A}\mathbf{p}\leq$ `curvatureTolerance`$\cdot\lVert\mathbf{A}\rVert\lVert\mathbf{p}\rVert^{2}$, which a positive definite $\mathbf{A}$ meets wherever its condition number exceeds $1/$`curvatureTolerance`: subset sum at level zero with 20-bit weights ($\lVert\mathbf{A}\rVert\approx\mathbf{s}^{\intercal}\mathbf{s}$) and the negative branch stopped the solve-based form at its first or second iteration, so it returned nothing usable there (and for every instance at $n = 10^{6}$ measured below).
With the node certified, $\mathbf{A}\succeq\mu\mathbf{M}\succ 0$ is proven, and only a computed curvature $\leq 0$ stops the quadrature, as a breakdown; without the node it keeps `solve!`'s test.

**Two limits of finite precision, and what the report says about them.**

- *The inner products round.* On a column along a stiff factored direction the solves' $\mathbf{z}$ is nearly orthogonal to $\hat{\mathbf{g}}$, and $\mathbf{z}^{\dagger}\hat{\mathbf{g}}$ has the condition $\sum\lvert\mathbf{z}\rvert^{\dagger}\lvert\hat{\mathbf{g}}\rvert/\mathbf{z}^{\dagger}\hat{\mathbf{g}}$: $2.7\times 10^{4}$ at level zero with 20-bit weights and no wall sources, where the error is $8.4\times 10^{-13}$ (the energy split's $1.2\times 10^{-16}$, the solve-based form's $2.1\times 10^{-13}$).
  The largest condition over the indices is the report's `cancellation`; sums of $n$ terms, the products round to about $\sqrt{n}\varepsilon$ times it ($5.0\times 10^{-12}$ at $n = 10^{6}$ on the negative branch, condition $2\times 10^{3}$), which the tests allow beside the bounds.
- *The iterates stagnate.* At $\lambda\mathbf{s}^{\intercal}\mathbf{D}^{-1}\mathbf{s}\approx 10^{25}$ (40-bit weights) conjugate gradients reach their attainable accuracy within a few iterations: the true error's energy stays at $6\times 10^{-9}$ of $H$ while the recurrence goes on to $10^{-47}$, and the Gauss–Radau bound, which is the recurrence's, falls below the true error (traced in BigFloat).
  The true residual cannot bound it, since it lies along the stiff directions ($\mathbf{r}^{\dagger}\mathbf{M}^{-1}\mathbf{r}/\mu$ was $10^{17}$ times $H$); but the Gauss rule $\ell$ of the recurrence and each column's own $\hat{h} = \operatorname{Re}(\mathbf{z}^{\dagger}\hat{\mathbf{g}} + \mathbf{r}^{\dagger}\mathbf{z})$ from the true residual are equal in exact arithmetic, and once rounding takes over $\ell$ climbs past $H$, so their drift $\lvert\ell - \hat{h}\rvert$ covers what $b$ no longer does.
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

- *Quadrature in `hessianTimes!` would not save.* Its entries $(\mathbf{H}\mathbf{v})_{i} = 2\operatorname{Re}\sum_{k}\hat{\mathbf{g}}_{i,k}^{\dagger}\mathbf{A}^{-1}\mathbf{c}_{k}$ are bilinear, first order in the solve's error: only the curvature $\mathbf{v}^{\dagger}\mathbf{H}\mathbf{v}$, a quadratic form, gains the squaring, and the adjoint solves that would make the entries second order are the full Hessian's.
  Stopped by quadrature on $\mathbf{v}^{\dagger}\mathbf{H}\mathbf{v}$ at $\varepsilon^{2/3}$ the solve takes 62 and 204 iterations (three families, ranks 50 and 200) instead of 101 and 398 by its residual, but the entries are then at $3\times 10^{-9}$ and $7\times 10^{-9}$ on the scale $\sqrt{H_{ii}\mathbf{v}^{\dagger}\mathbf{H}\mathbf{v}}$.
  At matched accuracy of the entries the two stops take the same iterations (62 and 69, 40 and 39; 204 and 233, 113 and 115), and with the true residual's correction even $\mathbf{v}^{\dagger}\mathbf{H}\mathbf{v}$ is as accurate after them.
  What saves is the tolerance itself, a forcing term: at $10^{-3}$ the residual stop takes 39 and 115 iterations with the entries at $3\times 10^{-7}$ and $10^{-7}$, which `hessianTimes!` gives today with `method = ConjugateGradient(tolerance = 1e-3)`.
  A quadrature would add a bound on the curvature, which a Newton–CG loop in the multipliers could use to stop its own iteration, but no speed.

## 11. Rule parts

Built 2026-11-26 from the plan "Rule blocks coupled to the package's parts" (discussions of 2026-11-24 and 2026-11-25); what the plan proposed and is not built yet is in `docs/plans/rules.md`.
The code is `src/rules/`: the interface (`interface.jl`), how rule terms meet the other parts (`structure.jl`), their place in the operations (`products.jl`), the reference rules (`reference.jl`), the direct methods (`coupled.jl`), MINRES and the iterative methods' rule rows (`iterative.jl`), the two-path Davidson method (`davidson.jl`) and the conformance kit (`conformance.jl`); the hooks in `src/solve.jl`, `src/quadratic.jl`, `src/placement.jl` and `src/qcqp/` dispatch on `q.rules === nothing` first, so a quadratic without rule terms runs the code of before.

A rule part is $-\mathbf{x}_{b}^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})\mathbf{x}_{b}$ on one block $b$, in addition to the block's stored parts, where $\mathbf{R}(\boldsymbol{\vartheta})$ is a family of Hermitian operators, linear in a parameter $\boldsymbol{\vartheta}$, known only through the rule's own code: the Green-function blocks of photonics (GilaElectromagnetics), or any operator someone can multiply by.
The aim that shaped every decision below: a new rule, or a new way of working with rules, should cost a subtype and a few methods, never a change to the solvers.

### What a rule provides

- **The rule holds what does not change, the parameter what the multipliers move.**
  The rule object holds the operator, its plans and buffers; the parameter lives in the quadratic, is copied with it, converted to its element type and device, and combined linearly in weighted sums.
  Linearity is what makes a Lagrangian work unchanged: $\lambda\mathbf{R}(\boldsymbol{\vartheta}_{1}) + \nu\mathbf{R}(\boldsymbol{\vartheta}_{2}) = \mathbf{R}(\lambda\boldsymbol{\vartheta}_{1} + \nu\boldsymbol{\vartheta}_{2})$.
- **Three ways to write one.**
  An `OperatorRule` is $\mathbf{R}(\boldsymbol{\vartheta}) = w\mathbf{R}_{0} + \operatorname{Diagonal}(\mathbf{d})$ with a `DiagonalParameter(w, d)`, and implements the product with $\mathbf{R}_{0}$, `applyOperator!`.
  A `PortRule` is $\mathbf{R}(\boldsymbol{\vartheta}) = \sum_{jl}\mathbf{L}_{j}^{\dagger}\operatorname{Diagonal}(\boldsymbol{\vartheta}_{jl})\mathbf{L}_{l}$ over $r$ ports, $\mathbf{L}_{1} = \mathbf{I}$, with a `PortParameter` (an $m\times r\times r$ array, one Hermitian block per pixel), and implements `portCount`, `applyPort!` and `applyPortAdjoint!` for $j\geq 2$: the photonic form with $\mathbf{L}_{2} = \mathbf{G}_{0}$, every material and multiplier dependence in $\boldsymbol{\vartheta}$ and the operator only in the ports.
  Any other `RulePart` implements `applyRule!` and brings a parameter of its own, with `parameterSize`, `absorbsPorts`, `absorb!`, `combineParameters!`, `copy` and `Adapt.adapt_structure`.
- **Optional methods unlock routes, each behind a trait that is false by default.**
  `rulePreconditioner(rule, ϑ, σ)`, a Hermitian positive definite $\mathbf{M}\approx\lvert\mathbf{R}(\boldsymbol{\vartheta}) - \sigma\rvert$, speeds MINRES, Davidson and the iterative methods: the identity by default, Jacobi's for an operator rule with `operatorDiagonal`, and Jacobi's for a port rule with `portDiagonal` (and `portColumnNorms`) for its ports, on $\vartheta_{11} + \sum_{j}2\operatorname{Re}(\vartheta_{1j}\circ\operatorname{diag}\mathbf{L}_{j}) + \sum_{j}\vartheta_{jj}\circ\lVert\mathbf{L}_{j}\mathbf{e}_{i}\rVert^{2}$ (exact for constant $\vartheta_{jj}$; the cross terms between ports $j, l\geq 2$ left out).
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

### The minimum eigenvalue from products: the two-path Davidson method

Write $\mathbf{A} = [\mathbf{A}_{xx}\ \mathbf{C};\ \mathbf{C}^{\dagger}\ \mathbf{Q}]$ with $\mathbf{x}$ the rule blocks and $\mathbf{Q}$ the whole package side, and $\mathbf{T}(\sigma) = \mathbf{A}_{xx} - \sigma - \mathbf{C}(\mathbf{Q} - \sigma)^{-1}\mathbf{C}^{\dagger}$.
For $\sigma < \lambda_{\min}(\mathbf{Q})$, $\mathbf{T}$ is decreasing and concave, and for a rule-side orthonormal basis $\mathbf{V}$ the smallest root $\theta$ of $g(\sigma) = \lambda_{\min}(\mathbf{V}^{\dagger}\mathbf{T}(\sigma)\mathbf{V})$ is the Rayleigh–Ritz value of $\mathbf{A}$ over $\mathbf{V}\oplus\mathbb{C}^{n_{y}}$ (Voss and Werner's Rayleigh functional): the package side is always wholly in the search space, through its own direct solves.
`TwoPathDavidson` finds $\theta$ by Newton from an upper bound, with $g'(\sigma) = -\lVert\tilde{\mathbf{u}}\rVert^{2}$ for the completed Ritz vector $\tilde{\mathbf{u}} = (\mathbf{u}_{x}, -(\mathbf{Q} - \sigma)^{-1}\mathbf{C}^{\dagger}\mathbf{u}_{x})$, at $k$ package solves per step (`_rayleighFunctionalRoot`).

- **Two paths for the directions.** $\tilde{\mathbf{u}}$'s residual has zero package rows, and its rule rows $\mathbf{r}_{x}$ give up to two directions per step: path 1 (`:reduced`) applies the rule's preconditioner at $\boldsymbol{\vartheta}_{\text{eff}}(\theta)$, the package's pointwise part eliminated into it as in the direct methods; path 2 (`:blockwise`) applies it at the rule's own parameter, with the first coupling correction $\mathbf{M}^{-1}\mathbf{r}_{x} + \mathbf{M}^{-1}\mathbf{C}(\mathbf{Q} - \theta)^{-1}\mathbf{C}^{\dagger}\mathbf{M}^{-1}\mathbf{r}_{x}$.
  Both by default, so that the extraction is never worse than either path alone; which one carries the convergence on a real Green function is a question for the 2D toy (`docs/plans/rules.md`).
- **Near the package's spectrum: the count of the projected matrix.** Newton converges monotonically from the right of the root while left of the pole at $\lambda_{\min}(\mathbf{Q})$ ($g$ is concave and decreasing there), and overshoots from the left.
  When the upper bound lies in the package's spectrum, Newton starts from a lower bound on $\lambda_{\min}(\mathbf{Q})$ (count zero there, `_packageLowerBound`), found once and backed off from the pole by $\max(\text{width}, 10^{-6}\cdot\text{scale})$; that start can lie left of the root, and the step from it past the pole.
  The root is then bracketed by the exact count of the projected matrix $\mathbf{P} = [\mathbf{H}\ (\mathbf{C}\mathbf{V})^{\dagger};\ \mathbf{C}\mathbf{V}\ \mathbf{Q}]$, which by Haynsworth is $\#\lbrace\lambda(\mathbf{Q}) < \sigma\rbrace + i_{-}(\mathbf{V}^{\dagger}\mathbf{T}(\sigma)\mathbf{V})$ at any $\sigma$ off $\mathbf{Q}$'s spectrum, on either side of the pole: Newton from the left is taken only inside the bracket, and bisection on the count does the rest (`_rayleighFunctionalRoot`).
  A root is accepted only where $g$ vanishes to the method's tolerance: when the bottom eigenvector of $\mathbf{A}$ is the package's own, barely coupled to $\mathbf{V}$, the count changes with $\mathbf{Q}$'s at the pole itself, $g$ does not vanish there, and the completed vector $(\mathbf{V}\mathbf{c}, -(\mathbf{Q} - \theta)^{-1}\mathbf{C}^{\dagger}\mathbf{V}\mathbf{c})$ is ill-conditioned (it stalled the iteration at a residual of $10^{-5}$ in the tests' instance).
- **At the pole: the package's bottom eigenvector deflated.** Then the method takes the package's bottom eigenpair $(\mathbf{q}_{1}, \lambda_{Q})$ from its own direct method and keeps $\alpha\mathbf{q}_{1}$ explicit in the projected problem,
  $\tilde{\mathbf{T}}(\sigma) = [\mathbf{H} - \sigma - (\mathbf{P}_{\perp}\mathbf{C}\mathbf{V})^{\dagger}\mathbf{Z}_{\perp},\ (\mathbf{C}\mathbf{V})^{\dagger}\mathbf{q}_{1};\ \mathbf{q}_{1}^{\dagger}\mathbf{C}\mathbf{V},\ \lambda_{Q} - \sigma]$ with $\mathbf{Z}_{\perp} = \mathbf{P}_{\perp}(\mathbf{Q} - \sigma)^{-1}\mathbf{P}_{\perp}\mathbf{C}\mathbf{V}$, whose pole lies at $\lambda_{2}(\mathbf{Q})$; since $\theta\leq\lambda_{Q}$, Newton from $\min(\text{upper}, \lambda_{Q})$ starts right of the root and converges monotonically (`_deflatedRoot`).
  The solves are with $\tilde{\mathbf{Q}} = \mathbf{Q} + \tau\mathbf{q}_{1}\mathbf{q}_{1}^{\dagger}$, a rank-one factor group on the package, which acts on $\mathbf{q}_{1}^{\perp}$ as $\mathbf{Q}$ does and is nonsingular up to $\lambda_{2}(\mathbf{Q})$, so the package's direct method solves and counts with it unchanged; a first version solved with $\mathbf{Q} - \sigma$ and projected afterwards, and its solve at $\sigma = \lambda_{Q}$, where the root sits to rounding, was singular. Path 2's coupling correction takes the deflated package too.
  The tests' instance now converges in 2 iterations and 5 products (the handover to Lanczos had taken 50); a cluster at the bottom of the package, which a block would deflate, still hands over.
  The photonic toy (below) measured why both matter: with graded multipliers the root lies just below the pole and the start left of it in every instance, and the handover to Lanczos had cost 2336 to 2936 solves where the bracket keeps Davidson at 96 to 144 with Jacobi's preconditioner; at the pole itself sat a third of the graded instances at 16 and 24 pixels a side.
- **What it certifies.** $\lambda$ is the Rayleigh quotient of the returned vector, from a product, and the bracket is $(-\infty, \lambda)$: products cannot show that nothing lies lower, so a positive $\lambda$ verifies nothing, while a negative one certifies a negative eigenvalue to the rounding of one product.
  With a factorization, `DirectEigen` gives the certified bracket; the one-sided certificates that need no factorization are planned (`docs/plans/rules.md`).
  In a Lagrangian a negative $\lambda$ labels the slot `:violated`, and a positive one leaves it `:unverified` (`_definitenessLabel`): the generic rule would have called an unresolved sign `:singular`, the wall, which a dual program reads as a signal to act.

### Certifying from products: the filtered certificate

`filteredCertificate(q; lower, upper)` certifies that $\mathbf{A}$ has no eigenvalue at or below zero, except with probability $\delta$ over a random start, from products alone (2026-11-26, the plan's first route to certificates without a factorization; `src/certificate.jl`).

- **The filter.** $h(t) = T_{d}(x(t))^{2}$, with $x$ the affine map of $[\ell, u]$ onto $[-1, 1]$: $h\leq 1$ there, and $h\geq\gamma^{2}$ on all of $(-\infty, 0]$ for the growth $\gamma$ (2 by default), since $\lvert T_{d}\rvert$ grows monotonically left of its interval.
  The degree is the least that reaches the growth at zero, $d = \lceil\operatorname{acosh}\gamma/\operatorname{acosh}\lvert x(0)\rvert\rceil\approx 0.66\sqrt{u/\ell}$ for $\gamma = 2$.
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
  With rule parts the direct method's Hessian takes the solve-based form (`:solve`: $\mathbf{Z} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{G}$ from one coupled solve and $\mathbf{H} = 2\operatorname{Re}\sum_{k}\mathbf{G}_{k}^{\dagger}\mathbf{Z}_{k}$), and `hessianTimes!` solves with `solve!`; the energy split of the coupled bordered system is planned.
  A family adopted by a Lagrangian of another element type keeps its rule terms (`_asEltype` dropped them until the rule Lagrangian tests caught it).

### Adding a rule: the conformance kit

`checkRule(rule, ϑ; σ)` runs the checks every new rule runs first, against references built from the rule's own products, and returns a `RuleReport` with each check's value and threshold (by default $10^{4}\varepsilon$ of the working type): Hermitian products, linearity in $\boldsymbol{\vartheta}$, the closure updates (`absorb!` against $\mathbf{L}_{j}^{\dagger}\operatorname{Diagonal}(\mathbf{v})\mathbf{L}_{l}$), the ports' adjoints, the preconditioner (Hermitian, positive definite, a fixed linear map), the norm bound, the factorization's residual, inertia and pivots, and the rule inside a small coupled quadratic (an auxiliary block coupled on every port the parameter absorbs, with a factor group across both), solved and counted by the direct methods, factored and by MINRES, with its minimum eigenvalue by `TwoPathDavidson`, against the dense quadratic.
A new rule passes it on the device it will run on before it enters a quadratic, as a change passes the bit-identity harness of §9.

- **The kit converts the built-in parameters to the working type**, as a quadratic does with its rule terms: a Float64 parameter of a Double64 rule rounded the kit's linearity and closure checks to Float64 until it did (a parameter of another kind is checked as it is, and one that rounds to a coarser type fails, as it would lose those digits in the solves).
- **The way in for a student.**
  Subtype `OperatorRule` or `PortRule` and write the products; run `checkRule`; add a preconditioner when MINRES or Davidson is slow; add a factorization (a sparse direct solver's, through `ldiv!`) when exact solves and counts are wanted.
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

### The photonic Hessian: congruences with Green-function blocks (preliminary)


Proposal from the seventh design discussion (2026-11-18), for the port to dolphindes; nothing here is code in this repository yet.
The numbers come from scratch experiments: a two-dimensional scalar FDFD toy (8 to 32 pixels per wavelength, design regions up to $2\times 2$ wavelengths, a graded absorbing layer, synthetic multipliers, dense LAPACK factorizations, one random start per run); boundary checks in a separate FDFD setup with a perfectly matched layer (regions up to $4\times 4$ wavelengths); and dense test matrices, marked as such where they appear.
Measured and proposed are kept apart: what was not run says so.

**Setting.**
With polarization $\mathbf{p}$ and density $\boldsymbol{\rho}$ on the design region $\Omega$ ($n_{\Omega}$ pixels each) and $\mathbf{x} = (\mathbf{p}, \boldsymbol{\rho})$, the quadratic part of the Lagrangian is $-\mathbf{x}^{\dagger}\mathbf{A}\mathbf{x}$, as in §1 and §2 (we call $\mathbf{A}$ the Hessian; strictly it is $-\mathbf{A}$), with

```math
  \mathbf{A} = \mathbf{A}_{0} + \mathbf{U}\mathbf{C}\mathbf{U}^{\dagger}, \qquad
  \mathbf{A}_{0} = \begin{bmatrix} \mathbf{D}_{p} + \mathbf{P}\mathbf{G}_{0} + \mathbf{G}_{0}^{\dagger}\mathbf{P}^{\dagger} & \mathbf{G}_{0}^{\dagger}\mathbf{P}_{2}^{\dagger} \\ \mathbf{P}_{2}\mathbf{G}_{0} & \mathbf{D}_{\rho}\end{bmatrix},
```

$\mathbf{D}_{p}$ and $\mathbf{D}_{\rho}$ real diagonal, $\mathbf{P}$ and $\mathbf{P}_{2}$ complex diagonal (multiplier-weighted projections), the objective factored as in §2, and $\mathbf{G}_{0}$ the vacuum Green function on $\Omega$: dense and complex symmetric ($\mathbf{G}_{0}^{\intercal} = \mathbf{G}_{0}$, reciprocity).
For FDFD, $\mathbf{G}_{0} = k_{0}^{2}\thinspace \mathbf{I}_{\Omega}\mathbf{L}^{-1}\mathbf{I}_{\Omega}^{\intercal}$, with $k_{0}$ the vacuum wavenumber, $\mathbf{L}$ the discrete Helmholtz operator on a box of $n_{B}$ pixels (absorbing layers included) and $\mathbf{I}_{\Omega}$ the restriction to $\Omega$; for an integral equation it is a convolution.
The eigenvalues of $\mathbf{A}$ are $\lambda_{\min} = \lambda_{1}(\mathbf{A})\leq\lambda_{2}(\mathbf{A})\leq\dots$, the gap is $g = \lambda_{2}(\mathbf{A}) - \lambda_{\min}$ (§7's bottom gap) with estimate $\hat{g}$, and inertias are $\operatorname{In}(\mathbf{X}) = (i_{+}, i_{-}, i_{0})$.
A congruence $\mathbf{F}$ is built at a shift $\sigma_{F}$, and Lanczos runs on $\mathbf{N}_{\sigma} = \mathbf{F}^{\dagger}(\mathbf{A} - \sigma)\mathbf{F}$ at the operator shift $\sigma$; §7's diagonal congruence has $\sigma_{F} = \sigma$.

§7's $\lvert\mathbf{D} - \sigma\rvert^{-1/2}$ reaches only the multiplier diagonals: the Green part is dense and of full rank, so the multiplier-diagonal scaling $\lvert\mathbf{D}_{p} - \sigma\rvert^{-1/2}\oplus\lvert\mathbf{D}_{\rho} - \sigma\rvert^{-1/2}$ leaves a full-rank remainder rather than rank $r$.
What carries over is the principle: any nonsingular $\mathbf{F}$ gives $\mathbf{N}_{\sigma}$ the inertia of $\mathbf{A} - \sigma$, so in exact arithmetic the congruence decides the speed and never the answer. In floating point a congruence can still mislead a test of the decrease of the shift, which is why §7's confirming run is an inertia test. A certificate needs exact clusters (a confirming run that reaches invariance, as for subset sum) or an exact count.

**Sparsify, then factor.**
Every Green block has $\mathbf{G}_{0}$ to the right of $\mathbf{P}$ or $\mathbf{P}_{2}$ (or $\mathbf{G}_{0}^{\dagger}$ to the left), so the congruence $\operatorname{blockdiag}(\mathbf{G}^{\sharp}, \mathbf{I})$ with a sparse local $\mathbf{G}^{\sharp}$ produces only the right product $\mathbf{G}_{0}\mathbf{G}^{\sharp}$, and diagonal $\mathbf{P}$ and $\mathbf{P}_{2}$ keep the blocks sparse.
A sparsifier in Ying's sense makes $\mathbf{G}_{0}\mathbf{G}^{\sharp}$ local; by reciprocity, if $\mathbf{G}^{\flat}\mathbf{G}_{0}$ is local (Ying's left sparsifier, his $\mathbf{Q}$), so is $\mathbf{G}_{0}\mathbf{G}^{\flat\intercal}$, and $\mathbf{G}^{\sharp} = \mathbf{G}^{\flat\intercal}$.
The blocks are then $\mathbf{G}^{\sharp\dagger}(\mathbf{D}_{p} - \sigma)\mathbf{G}^{\sharp} + \mathbf{G}^{\sharp\dagger}\mathbf{P}(\mathbf{G}_{0}\mathbf{G}^{\sharp}) + (\mathbf{G}_{0}\mathbf{G}^{\sharp})^{\dagger}\mathbf{P}^{\dagger}\mathbf{G}^{\sharp}$, $(\mathbf{G}_{0}\mathbf{G}^{\sharp})^{\dagger}\mathbf{P}_{2}^{\dagger}$, $\mathbf{P}_{2}(\mathbf{G}_{0}\mathbf{G}^{\sharp})$ and $\mathbf{D}_{\rho} - \sigma$; for an exact inverse, $\mathbf{G}_{0}\mathbf{G}^{\sharp} = \mathbf{I}$,

```math
  \mathbf{A}^{\sharp}_{\sigma} = \begin{bmatrix} \mathbf{G}^{\sharp\dagger}(\mathbf{D}_{p} - \sigma)\mathbf{G}^{\sharp} + \mathbf{G}^{\sharp\dagger}\mathbf{P} + \mathbf{P}^{\dagger}\mathbf{G}^{\sharp} & \mathbf{P}_{2}^{\dagger} \\ \mathbf{P}_{2} & \mathbf{D}_{\rho} - \sigma\end{bmatrix},
```

with the objective left out as a rank-$r$ remainder.
The $\pm 1$ part comes from a Bunch–Kaufman factorization of the whole sparse matrix at $\sigma_{F}$, $\boldsymbol{\Pi}^{\intercal}\mathbf{A}^{\sharp}_{\sigma_{F}}\boldsymbol{\Pi} = \mathbf{L}_{\sharp}\boldsymbol{\Theta}\mathbf{L}_{\sharp}^{\dagger}$: $\mathbf{F} = \operatorname{blockdiag}(\mathbf{G}^{\sharp}, \mathbf{I})\thinspace \boldsymbol{\Pi}\mathbf{L}_{\sharp}^{-\dagger}\lvert\boldsymbol{\Theta}\rvert^{-1/2}$, with $\lvert\boldsymbol{\Theta}\rvert$ and $\operatorname{sign}(\boldsymbol{\Theta})$ taken block by block for the $2\times 2$ pivots, gives $\mathbf{N}_{\sigma_{F}} = \operatorname{sign}(\boldsymbol{\Theta}) + (\text{rank } r)$ for an exact sparsifier (the $\mathbf{L}_{\sharp}\lvert\boldsymbol{\Theta}\rvert\mathbf{L}_{\sharp}^{\dagger}$ preconditioner of Gill, Murray, Ponceleón and Saunders 1992; absolute-value preconditioning, Vecharynski and Knyazev 2013).
Measured just above $\lambda_{\min}$, where $\boldsymbol{\Theta}\succ 0$: 2 of the $2n_{\Omega}$ eigenvalues away from $\pm 1$ in all 14 instances ($r = 2$), and about 6 products per Lanczos run; in general up to $\min(2r, r + i_{-}(\boldsymbol{\Theta}), r + i_{+}(\boldsymbol{\Theta}))$ move off $\pm 1$.
A factorization is not $\lvert\mathbf{A}_{0} - \sigma_{F}\rvert^{-1/2}$: every $\mathbf{F}$ with $\mathbf{F}^{\dagger}(\mathbf{A}_{0} - \sigma_{F})\mathbf{F} = \operatorname{sign}(\boldsymbol{\Theta})$ is one of them times a $\mathbf{V}$ with $\mathbf{V}^{\dagger}\operatorname{sign}(\boldsymbol{\Theta})\mathbf{V} = \operatorname{sign}(\boldsymbol{\Theta})$, and only $\mathbf{F}\operatorname{sign}(\boldsymbol{\Theta})\mathbf{F}^{\dagger} = (\mathbf{A}_{0} - \sigma_{F})^{-1}$ is fixed.
When $\boldsymbol{\Theta}\succ 0$, $\mathbf{V}$ is unitary and $\mathbf{F}\mathbf{F}^{\dagger} = (\mathbf{A}_{0} - \sigma_{F})^{-1}$; once it is indefinite, $\mathbf{V}$ can be hyperbolic, which matters for the shift policy below.

**The boundary closure decides the cost.**
On a bounded $\Omega$ no local $\mathbf{G}^{\sharp}$ inverts $\mathbf{G}_{0}$.
When the exterior block $\mathbf{L}_{\bar{\Omega}\bar{\Omega}}$ is nonsingular, $(\mathbf{I}_{\Omega}\mathbf{L}^{-1}\mathbf{I}_{\Omega}^{\intercal})^{-1}$ is its Schur complement: the interior stencil plus a dense $n_{\partial}\times n_{\partial}$ block on the boundary pixels (a discrete Dirichlet-to-Neumann map; checked to $6\times 10^{-14}$), and $\mathbf{G}_{0}\mathbf{G}^{\sharp} - \mathbf{I}$ for an interior-exact stencil has rank $n_{\partial}$.
Holes in $\Omega$ belong to the exterior but not to the absorbing layer: at a hole's discrete Dirichlet resonance $\mathbf{L}_{\bar{\Omega}\bar{\Omega}}$ is singular, and since $\det(\mathbf{I}_{\Omega}\mathbf{L}^{-1}\mathbf{I}_{\Omega}^{\intercal}) = \det\mathbf{L}_{\bar{\Omega}\bar{\Omega}}/\det\mathbf{L}$ so is $\mathbf{G}_{0}$, and no $\mathbf{G}^{\sharp}$ exists ($\operatorname{cond}(\mathbf{G}_{0}) = 2\times 10^{15}$ at the resonance of a hole 0.75 wavelengths wide, 171 without the hole); the augmented system below is unaffected.
The rank of the boundary error is not what matters; its spread is.
A stencil closed with Dirichlet values is singular at the interior Dirichlet resonances of $\Omega$, ordinary vacuum frequencies: $\operatorname{cond}(\mathbf{G}^{\sharp})$ went from 94 to $6\times 10^{16}$ as $k_{0}^{2}$ approached the $(1,2)$ resonance of a square one wavelength on a side, and even at an ordinary $k_{0}$ the eigenvalues of $\mathbf{N}_{\sigma}$ away from $\pm 1$ spread over $[10^{-6}, 360]$ and Lanczos needed as many steps as without it.
A first-order absorbing (impedance) closure has no real resonances ($\operatorname{cond}(\mathbf{G}^{\sharp})\approx 44$ at every $k_{0}$), kept the bulk of the eigenvalues of $\mathbf{N}_{\sigma}$ within about $[0.3, 2.5]$ on regions up to $2\times 2$ wavelengths (up to 5.8 on $4\times 4$), and cut the single-vector Lanczos steps from 21–46 to 7–15 (29 against 39 on the $4\times 4$ region, with $\sigma$ well below the wall).
For an integral-equation $\mathbf{G}_{0}$, a $3\times 3$ stencil fitted to the far field and truncated at $\partial\Omega$ spread the eigenvalues of $\mathbf{N}_{\sigma}$ up to $3\times 10^{3}$ and stagnated on a $24\times 24$-pixel $\Omega$; the exact FDFD inverse (stencil plus boundary block), used as a congruence fixed at $\sigma_{F} = 0$, preconditioned the integral-equation Hessian as well as the FDFD one (85 to 102 products against 89 to 125 unpreconditioned; rebuilt at every shift, 178 to 690), although the two Green functions differ by 2 to 4% (14% at 8 pixels per wavelength).
The candidates are a Ying-type sparsifier with absorbing boundary stencils (as in sparsify-and-sweep, Liu and Ying 2017), the exact boundary block, or the augmented system, which keeps the exterior.

**Exact counts and solves: the augmented system.**
Keeping the field $\boldsymbol{\varphi}$ on the whole box as an unknown, with the constraint $\mathbf{L}\boldsymbol{\varphi} = k_{0}^{2}\mathbf{I}_{\Omega}^{\intercal}\mathbf{p}$ (so that $\mathbf{I}_{\Omega}\boldsymbol{\varphi} = \mathbf{G}_{0}\mathbf{p}$) and its multiplier $\boldsymbol{\nu}$, removes $\mathbf{G}_{0}$:

```math
  \mathbf{H} = \begin{bmatrix}
    \mathbf{D}_{p} - \sigma & \mathbf{P}\mathbf{I}_{\Omega} & \mathbf{0} & -k_{0}^{2}\mathbf{I}_{\Omega} \\
    \mathbf{I}_{\Omega}^{\intercal}\mathbf{P}^{\dagger} & \mathbf{0} & \mathbf{I}_{\Omega}^{\intercal}\mathbf{P}_{2}^{\dagger} & \mathbf{L}^{\dagger} \\
    \mathbf{0} & \mathbf{P}_{2}\mathbf{I}_{\Omega} & \mathbf{D}_{\rho} - \sigma & \mathbf{0} \\
    -k_{0}^{2}\mathbf{I}_{\Omega}^{\intercal} & \mathbf{L} & \mathbf{0} & \mathbf{0}
  \end{bmatrix}
  \quad\text{in } (\mathbf{p}, \boldsymbol{\varphi}, \boldsymbol{\rho}, \boldsymbol{\nu}),
```

with the objective added to the $(\mathbf{p}, \boldsymbol{\varphi}, \boldsymbol{\rho})$ block: on $(\mathbf{p}, \boldsymbol{\rho})$, or on the field for monitors outside $\Omega$, where a dense field objective (a far field) is bordered rather than formed, with $\boldsymbol{\zeta} = \mathbf{U}_{\varphi}^{\dagger}\boldsymbol{\varphi}$ as $r_{b}$ extra unknowns and $r_{b}$ extra constraints.
Every block is sparse.
As for the $\mathbf{H}$ of §6, its Schur complement onto $(\mathbf{p}, \boldsymbol{\rho})$ is $\mathbf{A} - \sigma$, and because $\mathbf{L}$ is nonsingular (Gould 1985, with Haynsworth's additivity)

```math
  \operatorname{In}(\mathbf{H}) = \operatorname{In}(\mathbf{A} - \sigma) + (n_{B} + r_{b}, n_{B} + r_{b}, 0).
```

Every count below is that of $\mathbf{A} - \sigma$, read off a factorization of $\mathbf{H}$ as $i_{-}(\mathbf{A} - \sigma) = i_{-}(\mathbf{H}) - n_{B} - r_{b}$ (halved first for the real symmetric form below).
Checked at every shift tried, with up to 144 eigenvalues below $\sigma$, with the objective on $\mathbf{p}$, on $\boldsymbol{\varphi}$, on both, and bordered.
Two further conditions: $\sigma$ enters only the $(\mathbf{p}, \boldsymbol{\rho})$ blocks (subtracted on $\boldsymbol{\varphi}$ as well, it counts a different pencil: 18 of 30 counts were wrong), and $\mathbf{L}$ must be nonsingular, which the absorbing layer ensures.
One factorization of $\mathbf{H}$ therefore gives exact counts (the photonic form of §6's bordered counts), exact solves with $\mathbf{A} - \sigma$ (shift-invert), and the eigenvector as its null vector at $\sigma = \lambda_{\min}$ (overlap with the true eigenvector 1 within $10^{-15}$, residual $10^{-15}$ to $10^{-14}\lVert\mathbf{A}\rVert$; at a shift away from $\lambda_{\min}$ it is one step of inverse iteration).
With a dense Bunch–Kaufman factorization of $\mathbf{H}$ (a sparse one is untested) the counts were nearly as precise as those of a dense factorization of $\mathbf{A} - \sigma$, at toy sizes ($\operatorname{cond}(\mathbf{L})\leq 530$): in Float64 they flipped within $2\times 10^{-16}\lVert\mathbf{A}\rVert$ of $\lambda_{\min}$, against $3\times 10^{-17}$; in Float32 they resolved $10^{-8}$ to $10^{-7}\lVert\mathbf{A}\rVert$ at every detuning tested, down to $10^{-6}$ from a resonance, against $10^{-10}$ to $3\times 10^{-9}$.
The error analysis gives one power of $\operatorname{cond}(\mathbf{L})$, which grows like the square of the pixels per wavelength; that dependence is untested.
Counting through $\mathbf{A}^{\sharp}_{\sigma}$ instead squares the conditioning of $\mathbf{G}^{\sharp}$ (from $\mathbf{G}^{\sharp\dagger}(\cdot)\thinspace \mathbf{G}^{\sharp}$).
With the exact inverse its Float64 counts were correct only down to $3\times 10^{-15}\lVert\mathbf{A}\rVert$ at 8 pixels per wavelength and $6\times 10^{-13}\lVert\mathbf{A}\rVert$ at 20, within the bound $\varepsilon\operatorname{cond}(\mathbf{G}^{\sharp})^{2}$; with a Dirichlet-closed stencil approaching a resonance they were wrong up to $2\times 10^{-4}\lVert\mathbf{A}\rVert$ (Float64) and $0.1\lVert\mathbf{A}\rVert$ (Float32), while an impedance-closed one resolved $10^{-7}$ to $10^{-6}$ in Float32.
The inertia of $\mathbf{A}^{\sharp}_{\sigma}$ itself differs from that of $\mathbf{A} - \sigma$ by up to $2n_{\partial} + r$ for an interior-exact stencil, and certifies nothing.
Without an exact count a confirming run must reach invariance, which an approximate congruence does not provide, and "nothing lower found" is only probable: on a synthetic diagonal test matrix (order 2000, shift at $\lambda_{2}$ with $\lambda_{2} - \lambda_{1} = 10^{-8}$), runs started on the second eigenvector and capped at Krylov dimension 40 missed the negative direction in 20 of 20 trials, where a run to dimension 1200 found it.

**Do not over-tune the congruence.**
§7 rebuilds $\lvert\mathbf{D} - \sigma\rvert$ at every shift, which is free there.
Its photonic analogue, a $\pm 1$ congruence built afresh at every shift, failed:

  - **It flattens.** For the spectral congruence $\lvert\mathbf{A}_{0} - \sigma\rvert^{-1/2}$ every eigenvalue of $\mathbf{A}_{0}$ below $\sigma$ maps to $-1$, so only the remainder $\mathbf{U}\mathbf{C}\mathbf{U}^{\dagger}$ pulls the shift down: it moves by exactly $\lvert\theta_{1}\rvert$ times the harmonic mean of $\lvert\lambda_{i}(\mathbf{A}_{0}) - \sigma\rvert$ weighted by the components of the Ritz vector.
  With a weak to moderate remainder those weights sit on the eigenvalues nearest $\sigma$, and each outer iteration passes a few eigenvalues: on a dense test matrix ($n = 300$) the three nearest carried 91% of the weight and a median of 3 were passed per iteration; on the toy the spectral congruence rebuilt at every shift took 39 outer iterations, where plain Lanczos took 4.
  Without a remainder the count below $\sigma$ roughly halves each time, and with a dominant one the shift jumps; the creep is the middle case.
  §7's diagonal congruence shows it mildly: on a random test matrix $\mathbf{D} + \mathbf{U}\mathbf{C}\mathbf{U}^{\dagger}$ ($n = 200$, rank 3, graded mixed-sign $\mathbf{D}$ of magnitude 1 to $10^{3}$) the number of entries of $\mathbf{D}$ below $\sigma$ went $131\to 61\to 52\to\dots\to 1$ over 28 outer iterations, while one with a dominant factored part took 7, as subset-sum Lagrangians do (11 to 13 products).
  - **A factorization makes it worse.** At a shift where $\mathbf{A}_{0} - \sigma$ is indefinite, a Bunch–Kaufman congruence carries the hyperbolic factor above, its negative direction is not an eigenvector, and the Rayleigh quotient lands just below the factorization shift: 106 outer iterations against the spectral congruence's 39 on the same instance.
  Rebuilt at every shift, the objective-free factored congruence converged in 4 of 12 instances (those with order-one multipliers and $\Omega$ up to $16\times 16$ pixels, at 163 to 720 products and 26 to 109 factorizations; every graded instance hit the iteration or time cap), and with the objective inside the factorization ($\mathbf{N}_{\sigma} = \operatorname{sign}(\boldsymbol{\Theta})$ exactly) it failed in 12 of 14 and 4 of 8 instances of two experiments, with $\lambda - \lambda_{\min}$ up to $0.58\lVert\mathbf{A}\rVert$.

What worked is the rule proposed in the discussion: factor again only after enough drift (lazy refactorization), and then within a tolerance of the current guess, with four changes the experiments forced.

  - **One factorization, certified below $\lambda_{\min}$.** Factor the whole $\mathbf{A} - \sigma_{F}$ (that is, $\mathbf{H}$ with the objective) and accept it only when $i_{-}(\mathbf{A} - \sigma_{F}) = i_{0}(\mathbf{A} - \sigma_{F}) = 0$, i.e. $\sigma_{F} < \lambda_{\min}$.
  Then $\mathbf{F}\mathbf{F}^{\dagger} = (\mathbf{A} - \sigma_{F})^{-1}$ for any factorization, $\mathbf{N}_{\sigma}$ is shift-invert at $\sigma_{F}$ for every $\sigma$, and its Krylov spaces do not depend on $\sigma$: within one `definiteCheck` the shift updates only tighten the stopping test.
  With this guard the lazy rule converged in all 320 cold starts (12 instances, order-one and graded multipliers, $\Omega$ of 8 to 24 pixels on a side).
  Accepting $i_{-}(\mathbf{A} - \sigma_{F}) = 1$ as well, harmless with a spectral congruence, also converged in its 160 runs but let the shift creep through $(\lambda_{\min}, \lambda_{2}(\mathbf{A}))$, at up to 455 products and 118 factorizations: held fixed at a shift with $i_{-} = 1$, a factorization took 11 to 14 outer iterations (106 to 200 products) where the spectral congruence took 3 to 5.
  In the port only solves with $\mathbf{H}$ would be needed, through the Euclidean extraction below; this is proposed, not measured (the experiments factored $\mathbf{A} - \sigma_{F}$ densely and applied $\mathbf{F}^{-1}$).
  - **Place it a fraction of the gap below a converged estimate.** $\sigma_{F} = \hat{\lambda} - \gamma$ with $\gamma\approx 0.1\thinspace \hat{g}$, where $\hat{g}$ is the difference of the Rayleigh quotients of the two lowest mapped Ritz vectors (block size at least 2), floored at $10^{-8}\lVert\mathbf{A}\rVert$.
  The margin matters only mildly: on the toy one factorization at $\lambda_{\min} - c\thinspace g$ cost 60 to 66, 70 to 84 and 82 to 130 products for $c = 0.1$, 1 and 10; on a dense test matrix ($n = 300$) it cost 56 to 146 for $(\lambda_{\min} - \sigma_{F})/(\lambda_{2}(\mathbf{A}) - \sigma_{F})$ from 0.01 to 0.99, against 194 unpreconditioned.
  Closer than about $10^{-3}\hat{g}$ cost more on one toy instance (102 to 106 products against 72 to 76) but not on a graded one; the cause is not established.
  The real risk is factoring from an estimate whose error exceeds the margin: on the dense test matrix, placed after 2 or 5 plain Lanczos steps, the factorization sat above 55 or 12 eigenvalues, and the loop failed or stagnated.
  On a cold start, run the first outer iteration with $\mathbf{F} = \mathbf{I}$ (no factorization), factor at $\hat{\lambda} - 0.01\lVert\mathbf{A}\rVert$, and double the margin while $i_{-}(\mathbf{A} - \sigma_{F}) > 0$, down to a lower bound on $\lambda_{\min}$ (Weyl or Gershgorin in the port; the experiments used $-\lVert\mathbf{A}\rVert$), recording the lowest rejected shift $\sigma_{\text{up}}$, above which nothing is placed later.
  This took one factorization in 12 of 12 cold starts (the doubling never fired), at 68 to 86 products with order-one multipliers and 138 to 152 with graded ones, against 60 to 66 for an oracle placement.
  A step-down leaves $\sigma_{F}$ up to $2^{j}\gamma$ below $\hat{\lambda}$, and a drift test then places it closer once the estimate has converged; it did so in 130 of the 160 runs guarded by $i_{-} = 0$ without an identity run, and the full sequence (the identity run, $0.01\lVert\mathbf{A}\rVert$, then $0.1\thinspace \hat{g}$ with a drift threshold of $3\gamma$) made two factorizations on 3 of 4 instances, at 116 to 120 products with graded multipliers.
  - **Refactor when it has degraded, not when the estimate has drifted.** Across dual iterates a kept factorization stays a valid congruence by Sylvester's law; the question is when it has become slow.
  Drift of $\hat{\lambda}$ is the wrong signal: a shift $\mathbf{A}\to\mathbf{A} + \xi\mathbf{I}$ leaves the factorization exact (relabel $\sigma_{F}\to\sigma_{F} + \xi$), while a change of shape with no drift ruins it.
  With the multipliers perturbed by 10% per step, a drift-only rule cost 1.6 to 1.7 times the products of refactoring at every step on the toy, and 1.3 times with graded multipliers (never refactoring, 1.7 to 2.0 times).
  One matrix-aware trigger was run, a relative change of the multipliers of more than 1% since the factorization; it matched refactoring at every step at 10% noise and the lazy count at 0.1%, but those matches hold by construction, and on a path that moved only the multipliers it cost more than both (614 products against 598). Proposed instead, not yet run as a trigger: refactor when the convergence ratio $(\lambda_{\min} - \sigma_{F})/(\lambda_{2}(\mathbf{A}) - \sigma_{F})$, estimated for a kept factorization as $1 - \theta_{2}/\theta_{\max}$ from the Ritz values $\theta_{1}\leq\theta_{2}\leq\dots\leq\theta_{\max}$ of $\mathbf{N}_{\sigma}$ in the last (confirming) run, exceeds 0.5 to 0.8. On the dense test matrix a 40-column run estimated it to 3 digits, and the cost tracked it (48 to 130 products as it rose from 0.10 to 0.92).
  - **Certify at accepted iterates.** A kept factorization says nothing exact about a new matrix unless $\lVert\Delta\mathbf{A} - \xi\mathbf{I}\rVert < \operatorname{dist}(\sigma_{F}, \operatorname{spec}\mathbf{A}_{\text{old}})$ for some $\xi$, which gives $i_{-}(\mathbf{A}_{\text{new}} - \sigma_{F} - \xi) = i_{-}(\mathbf{A}_{\text{old}} - \sigma_{F})$; so a dual iterate whose bound is reported gets its own factorization and count.
  Near the wall the dual solve's own factorization at $\sigma = 0$ serves both: with $i_{-}(\mathbf{A}) = i_{0}(\mathbf{A}) = 0$ it certifies $\mathbf{A}\succ 0$, and as the congruence it took 52 to 88 products per step on the toy (88 when 0 came within $2\times 10^{-4}$ gaps of $\lambda_{\min}$, 198 when $\lambda_{\min}$ was 61 gaps above 0).
  Untested: a fresh factorization with $i_{-}(\mathbf{A} - \sigma_{F}) = 1$ (so $\lambda_{\min} < \sigma_{F}\leq\lambda_{2}(\mathbf{A})$) and a unit vector $\mathbf{w}$ whose Rayleigh quotient $\hat{\lambda}$, computed from a product with $\mathbf{w}$, lies below $\sigma_{F}$ bracket $\lambda_{\min}$ by Kato–Temple, $\hat{\lambda} - \lVert\mathbf{e}\rVert^{2}/(\sigma_{F} - \hat{\lambda})\leq\lambda_{\min}\leq\hat{\lambda}$ with $\mathbf{e} = \mathbf{A}\mathbf{w} - \hat{\lambda}\mathbf{w}$, widened by the rounding of both (any other value than the quotient voids the lower end); it would replace the confirming run, about 40 of the 56 to 80 products of a good placement.

The parameters are explicit, each with its scale: the margin $\gamma$ (0.1 of $\hat{g}$, or 0.01 of $\lVert\mathbf{A}\rVert$ for the first factorization of a cold start), the step-down factor (2), the floor of $\hat{g}$ ($10^{-8}\lVert\mathbf{A}\rVert$), the drift threshold within a solve ($3\gamma$), and the refactorization threshold across dual iterates (a convergence ratio of 0.5 to 0.8, proposed).

Subset sum keeps rebuilding its diagonal congruence at every shift.
Over 129 instances, cold and from warm starts at relative multiplier changes of $10^{-3}$ and $10^{-1}$ (the dual loop's setting), the creep appeared only from cold starts (18 instances, up to 45 outer iterations); from warm starts the package needed at most 10 outer iterations and 82 products, and no fixed or lazy placement beat it, an oracle placement included (1.1 to 1.6 times its products). At multiplier changes of 30% and 100% two and nine instances crept again (up to 24 outer iterations).
Fixing the diagonal congruence failed in two ways that a factorization does not share: placed far below $\lambda_{\min}$ it stops preconditioning the graded bottom of $\mathbf{D}$ (maximum iterations on every `psdWall` instance with $n = 200$, where a step-down from a poor first estimate put it $10^{6}$ gaps below), and placed on a diagonal entry (Weyl's bound is $\min_{i}d_{i}$ for a positive semidefinite core) the floor hides the decrease and the run stagnates.
The lazy-drift rule cost 2 to 4.5 times the package's products from warm starts.
The study also exposed a reliability defect of the confirming run, fixed in §7.

**A factorization-free congruence: absorb $\mathbf{P}$ into a solve with $\boldsymbol{\Gamma}$.**
Completing the square in the polarization block, with $\tilde{\mathbf{D}} = \mathbf{D}_{p} - \sigma_{F}$ and $\boldsymbol{\Gamma} = \tilde{\mathbf{D}} + \mathbf{P}\mathbf{G}_{0}$,

```math
  \tilde{\mathbf{D}} + \mathbf{P}\mathbf{G}_{0} + \mathbf{G}_{0}^{\dagger}\mathbf{P}^{\dagger} = \boldsymbol{\Gamma}^{\dagger}\tilde{\mathbf{D}}^{-1}\boldsymbol{\Gamma} - \mathbf{G}_{0}^{\dagger}\left(\mathbf{P}^{\dagger}\tilde{\mathbf{D}}^{-1}\mathbf{P}\right)\mathbf{G}_{0},
```

so $\mathbf{F} = \operatorname{blockdiag}\left(\boldsymbol{\Gamma}^{-1}\lvert\tilde{\mathbf{D}}\rvert^{1/2}, \lvert\mathbf{D}_{\rho} - \sigma_{F}\rvert^{-1/2}\right)$ is an exact congruence that needs only solves with $\boldsymbol{\Gamma}$, an operator of the form inverted in the polarization-formulation scattering solves (called W there; not the wall-source block $\mathbf{W}$ of §6; $\boldsymbol{\Gamma} = \mathbf{P}(\mathbf{P}^{-1}\tilde{\mathbf{D}} + \mathbf{G}_{0})$ for invertible $\mathbf{P}$).
It leaves $\operatorname{sign}(\tilde{\mathbf{D}})$ plus a term second order in $\mathbf{G}_{0}$ in the polarization block while the spectral radius of $\tilde{\mathbf{D}}^{-1}\mathbf{P}\mathbf{G}_{0}$ is below 1 (its norm was 0.35 to 0.74 on the toy, and the remainder was still small at 1.47 with graded multipliers); for strong coupling the polarization block of $\mathbf{N}$ collapses toward 0 on the strongly coupled modes.
The $\rho p$ coupling stays first order, about as large as with the multiplier-diagonal scaling; eliminating $\boldsymbol{\rho}$ as well, $\mathbf{F}_{2} = \left[\mathbf{I},\ \mathbf{0};\ -(\mathbf{D}_{\rho} - \sigma_{F})^{-1}\mathbf{P}_{2}\mathbf{G}_{0},\ \mathbf{I}\right]\mathbf{F}$, at one more product with $\mathbf{G}_{0}$ per application, makes the whole remainder second order: on $\Omega$ one wavelength on a side (16 pixels per wavelength) 13 eigenvalues of $\mathbf{N}$ lay farther than 0.01 from $\pm 1$, against 146 without the elimination and 250 with the multiplier-diagonal scaling.
The count is independent of the mesh at fixed physical size and grows with the area in square wavelengths: for the scalar (out-of-plane) field in two dimensions $\mathbf{G}_{0}$ is compact, but its $j$-th singular value decays only like $1/j$.
Measured without the elimination, with $\sigma_{F}$ fixed: with graded multipliers ($\mathbf{D}_{p}$, $\mathbf{D}_{\rho}$ in $[1, 100]$) it took 112 to 150 products against 87 to 102 for the factorization, 118 to 192 for the multiplier-diagonal scaling and 616 to 739 for plain Lanczos (which also missed the residual tolerance); with the toy's order-one multipliers it took 99 to 145, more than plain Lanczos (89 to 125) and the factorization (77 to 90); rebuilt at every shift, 220 to 2459.
Two requirements: $\sigma_{F}$ must stay outside the range of the multiplier diagonals (inside it every variant lost the clustering: hundreds of eigenvalues of $\mathbf{N}$ farther than 0.01 from $\pm 1$; spectra only, no runs), and the solves with $\boldsymbol{\Gamma}$ must be exact to rounding, since a solve stopped at a tolerance makes $\mathbf{F}$ a different map at each application and the congruence only approximate.
$\boldsymbol{\Gamma}$ is non-Hermitian, and $\mathbf{P}^{-1}\tilde{\mathbf{D}}$ need not be passive, so preconditioners that rely on passivity may not apply.

**Integral equations and three dimensions.**
With an integral-equation $\mathbf{G}_{0}$ the sparsifier, and so the congruence, is approximate.
Use it at a fixed shift, as above, with Euclidean Rayleigh–Ritz extraction: the Krylov spaces of $\mathbf{F}\mathbf{F}^{\dagger}(\mathbf{A} - \sigma)$ are $\mathbf{F}$ times those of $\mathbf{N}_{\sigma}$ and need neither $\mathbf{F}^{-1}$ nor $(\mathbf{G}^{\sharp})^{-1}$.
In exact arithmetic the decrease is at least that of the $\mathbf{N}_{\sigma}$ form, since the mapped $\mathbf{N}_{\sigma}$ Ritz vector lies in the same space (on random dense test matrices, 1.005 to 1.23 times as large in 200 of 200 trials).
$\mathbf{F}\mathbf{F}^{\dagger}(\mathbf{A} - \sigma)$ is not Hermitian, so its basis $\mathbf{V}$ needs full (Arnoldi) orthogonalization, and the Ritz pairs come from $\mathbf{V}^{\dagger}\mathbf{A}\mathbf{V}$ with the products the recurrence already forms; their error is $\varepsilon\lVert\mathbf{A}\rVert$ rather than $\varepsilon\lVert\mathbf{N}_{\sigma}\rVert\lVert\mathbf{F}^{-1}\rVert^{2}$ (derived), but orthonormalizing a basis graded by $\lVert\mathbf{F}\rVert^{2}$ can drop directions that are small in the Euclidean norm (untested).
The guard of the shift policy is then only as good as the surrogate's inertia, the inertia of the matrix factored in place of $\mathbf{A} - \sigma$.
A Hermitian change of rank $k$ moves $i_{-}$ by at most $k$, so the surrogate's count is within $r$ of $i_{-}(\mathbf{A} - \sigma)$ for an exact sparsifier and within $2n_{\partial} + r$ for an interior-exact stencil; with an integral-equation $\mathbf{G}_{0}$ the error $\mathbf{G}_{0}\mathbf{G}^{\sharp} - \mathbf{I}$ has full rank (interior rows up to 0.13 to 0.35 on the toy), and the surrogate brackets nothing: the FDFD surrogate of the integral-equation toy had $\lambda_{\min} = -5\times 10^{-3}\lVert\mathbf{A}\rVert$ where $\mathbf{A}$ had $+8\times 10^{-5}\lVert\mathbf{A}\rVert$.
In the FDFD toy with the exact inverse, where only the objective's rank 2 separates the counts, the lazy rule guarded by the surrogate's inertia converged in 160 of 160 runs, with 2 to 21 factorizations and no certificate; a guard from an approximate sparsifier is untested.
The certificate is probabilistic unless an exact sparse model sits alongside.
In three dimensions, and in two for in-plane (TE) fields, the dyadic $\mathbf{G}_{0}$ has a non-compact part (at high spatial frequency $k_{0}^{2}(\mathbf{I} + \nabla\nabla/k_{0}^{2})g$ tends to minus the projector onto curl-free fields), so no pixel-diagonal $\pm 1$ scaling can cluster its spectrum; the augmented system handles it with the Yee curl–curl operator as $\mathbf{L}$ (untested).

**Implementation sketch.**

  - **The type.** A photonic quadratic stores its components separately, as in §2: $\mathbf{D}_{p}$, $\mathbf{D}_{\rho}$, $\mathbf{P}$ and $\mathbf{P}_{2}$ as vectors; the objective as $(\mathbf{U}, \boldsymbol{\beta}, \mathbf{C})$ on $(\mathbf{p}, \boldsymbol{\rho})$, or with directions $\mathbf{U}_{\varphi}$ on the field (bordered in $\mathbf{H}$); and the Green function as an operator with `applyG!`, an FFT convolution for an integral equation or a solve with a stored sparse factorization of $\mathbf{L}$ for FDFD (which also keeps $\mathbf{L}$ and $\mathbf{I}_{\Omega}$).
  `applyA!` composes them; broadcasts, products and FFTs follow the GPU rules of §9 as they are, while sparse triangular solves need a device factorization (cuDSS) and a rule of their own in §8 and §9.
  - **Congruences are objects.** One holds its shift $\sigma_{F}$, its factorization, the inertia of $\mathbf{A} - \sigma_{F}$ that came with it, and the applications of $\mathbf{F}\mathbf{F}^{\dagger}$ (and of $\mathbf{F}$, $\mathbf{F}^{\dagger}$ and $\mathbf{F}^{-1}$ where cheap).
  The kinds: diagonal (§7, free to rebuild), augmented (a factorization of $\mathbf{H}$: exact counts and solves), sparsified (sparsify then factor; approximate unless the boundary block is exact) and $\boldsymbol{\Gamma}$-solve.
  `PreconditionedLanczos` would take a congruence kind and a shift policy in place of the `preconditioner` symbol, with subset sum keeping the diagonal congruence rebuilt at every shift.
  - **The shift policy** is its own object, holding the parameters above, $\sigma_{F}$, $\sigma_{\text{up}}$ and the running $\hat{g}$.
  The loop asks it before every run whether to refactor, and it reads the inertia of every new factorization.
  - **Factorizations.** A sparse Hermitian indefinite factorization $\boldsymbol{\Pi}^{\intercal}\mathbf{H}\boldsymbol{\Pi} = \mathbf{L}_{\mathbf{H}}\boldsymbol{\Theta}\mathbf{L}_{\mathbf{H}}^{\dagger}$ ($\mathbf{L}_{\mathbf{H}}$ unit lower triangular, not the Helmholtz $\mathbf{L}$ inside $\mathbf{H}$) with Bunch–Kaufman or rook pivoting, and its inertia. faer 0.24.4 does not provide it reliably (§5: its sparse $\mathbf{L}\mathbf{B}\mathbf{L}^{\intercal}$ pivots only within supernodes, and not at all when it picks the simplicial form). The candidates are this repository's multifrontal $\mathbf{L}\mathbf{B}\mathbf{L}^{\dagger}$ with delayed pivots (`src/pointwise.jl`, which factors the pointwise part of the Lagrangians), MUMPS on the real symmetric form $\left[\mathrm{Re}\thinspace \mathbf{H},\ -\mathrm{Im}\thinspace \mathbf{H};\ \mathrm{Im}\thinspace \mathbf{H},\ \mathrm{Re}\thinspace \mathbf{H}\right]$, which has the eigenvalues of $\mathbf{H}$, each twice; on GPUs cuDSS (inertia to check).
  PARDISO replaces tiny pivots by perturbed ones, so its reported inertia can be that of a nearby matrix (from its documentation; not checked here).
  A pure-Julia Bunch–Kaufman in Double64 and BigFloat, dense at test sizes, is the reference, as in §8.
  - **Certificates.** `negativeCount` keeps its §6 meaning, $i_{-}(\mathbf{A})$, the count at 0 (from the dual solve's own factorization, or one at $\sigma = 0$).
  A new field holds a count with the shift it was taken at: $i_{-}(\mathbf{A} - \sigma_{c})$ at $\sigma_{c} = \lambda - \tau\lVert\mathbf{A}\rVert$, from one augmented factorization. When it is 0, $\lambda_{\min}\in[\lambda - \tau\lVert\mathbf{A}\rVert, \lambda]$: "no lower eigenvalue was found" becomes "there is none more than $\tau\lVert\mathbf{A}\rVert$ below $\lambda$", while $\tau\lVert\mathbf{A}\rVert$ exceeds the count's resolution.
  - **First steps here.** The two-dimensional FDFD toy as a quadratic in `experiments/`; the augmented counts against dense eigendecompositions; the shift policy; then the integral-equation $\mathbf{G}_{0}$ and a Ying-type sparsifier.

**Open questions.**

  - Does faer factor sparse complex Hermitian indefinite matrices with Bunch–Kaufman pivoting and report the inertia? Answered from its source (0.24.4): it has a supernodal $\mathbf{L}\mathbf{B}\mathbf{L}^{\intercal}$ for complex Hermitian matrices, but pivots only within supernodes, delays no pivots, reports no inertia (it can be read off $\mathbf{B}$), and runs an unpivoted $\mathbf{L}\mathbf{D}\mathbf{L}^{\intercal}$ when its analysis picks the simplicial form; §5.
  - The precision of the augmented counts with a sparse factorization, with graded multipliers near dual convergence, and as $\operatorname{cond}(\mathbf{L})$ grows; also the row scaling of the constraint block: relative to $\lVert\mathbf{H}\rVert$, the eigenvalue of $\mathbf{H}$ tied to $\lambda_{\min} - \sigma$ was 56 to 1200 times smaller than $(\lambda_{\min} - \sigma)/\lVert\mathbf{A}\rVert$ depending on that scaling, although rook-pivoted counts stayed correct.
  - Real densities: if $\boldsymbol{\rho}$ is real, the relevant matrix is a principal part of the realified form, for which $\mathbf{A}\succeq 0$ is sufficient but not necessary.
  - Three dimensions: the augmented factorization costs a direct 3D Maxwell solve; whether an incomplete one keeps enough clustering for a fixed shift, and what then certifies.
  - With multipliers of order one the toy is easy for plain Lanczos ($\lambda_{\min}$ isolated; the best congruence saved 11 to 36% of the products); the payoff has to be measured with graded multipliers and clustered bottoms, as the dual converges.
  - The cost ratio of a factorization to a product decides between one factorization after an identity run (68 to 152 products) and about ten when the first one is already placed $0.1\thinspace \hat{g}$ below $\hat{\lambda}$ (70 to 98).
  - The convergence-ratio trigger across dual iterates has not been run inside the dual loop.
