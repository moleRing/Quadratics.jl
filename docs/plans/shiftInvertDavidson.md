# Plan: shift-and-invert Davidson

Proposed 2026-11-28 for the group's review; nothing here is code yet. A third
method for the minimum eigenpair of a quadratic with rule parts, beside
`TwoPathDavidson` and `PreconditionedLanczos` (developer notes §7, §11):
generalized Davidson whose directions come from the elimination solve of
`DirectSolve` at a shift, the rule block by MINRES with the rule's
preconditioner at its reduced parameter. These are the same elimination and
the same preconditioner as `TwoPathDavidson`'s path 1, used as an inverse
rather than applied once. When every rule factors, the same solve is exact and
counts, and the method becomes §12's lazy refactorization with Davidson in
place of Lanczos.

The notation is §11's: A = [A_xx C; Cᴴ Q] with x the rule blocks and Q the
package side; ϑ_eff(σ) the rule's parameter with the package's pointwise part
eliminated into it (`_reducedParameter`); M(σ) = `rulePreconditioner(rule,
ϑ_eff(σ), σ)` ≈ |R(ϑ_eff(σ)) − σ|; the border W and Z = (R(ϑ_eff) − σ)⁻¹W of
the s + p columns of the small set and the compressed factor groups; B the
coupled bordered system.

## The method

For an orthonormal basis V of full vectors (n × k), with AV stored:

1. Rayleigh–Ritz: (θ, c) the lowest eigenpair of Vᴴ(AV), u = Vc,
   r = (AV)c − θu.
2. Converged when ‖r‖ ≤ tolerance·‖A‖, confirmed by a fresh product, as in
   both Davidson and Lanczos today.
3. The direction t = (A − σ)⁻¹r at a shift σ < θ, by the coupled solve of §11
   (`_shiftedSolve!` through `_coupledSystem` at σ): S̄ eliminated through D,
   each rule block's reduced right-hand side solved by MINRES on
   R(ϑ_eff(σ)) − σ with M(σ), the small system B, then back-substitution.
4. t projected out of V, orthonormalized (SVQB, `_orthonormalize`), appended
   with its product A t.

Three facts frame it.

- **The shift and the inner accuracy change the speed, never the answer.**
  The extraction is Rayleigh–Ritz on A from products, so θ is a Rayleigh
  quotient and r a true residual whatever t is: a poor direction costs outer
  iterations, not correctness. This is §7's rule for the preconditioner
  carried over. As in the other product methods, λ is reported as the
  quotient of the returned vector from a fresh product.
- **At σ = θ an exact inverse stalls.** (A − θ)⁻¹r = u, already in V: the
  classical remark on Davidson with M = A − θ (Morgan and Scott 1986). For
  σ ≠ θ, (A − σ)⁻¹r = u − (θ − σ)(A − σ)⁻¹u, so after projection the
  direction is inverse iteration's (A − σ)⁻¹u. The shift is therefore held
  below θ by a margin δ (below), never at it. The right-hand side is the
  residual, not u: a solve to a relative tolerance τ then errs by about
  τ‖r‖, which shrinks with r. A solve on u errs by τ and stalls the outer
  iteration near τ; inexact inverse iteration needs a tolerance that shrinks
  with the residual (Golub and Ye 2000).
- **The two Davidson methods are the ends of one family.** One MINRES step
  from zero gives x₁ ∝ M⁻¹g, the preconditioned reduced right-hand side
  g = r_x − ΦᴴΞ̃_S̄D_S̄⁻¹r_S̄. At one inner iteration the direction's rule rows
  are therefore path 1's preconditioned residual: taken at σ rather than θ,
  with the package rows of r folded into g, and with B's correction for the
  small set and the factor groups, which path 1 ignores. At full accuracy
  the method is subspace-accelerated inverse iteration. The number of inner
  iterations m interpolates between the two, and the comparison is a sweep
  over m (see "Measurements").

## Decisions proposed

### Full vectors, not the rule side

`TwoPathDavidson` keeps a rule-side basis and the whole package in the search
space through the Rayleigh functional. That costs Newton on g(σ) at k package
solves per step, the package's lower bound, the bracket from the projected
count, and the deflation at the pole. All of that exists because its
directions see only the rule side. Here the inverse sees all of A, with the
package handled exactly by its direct elimination, so each direction already
carries the package's response, and plain Rayleigh–Ritz on full vectors is
enough:

- No Newton, no package lower bound, no pole. (A − σ)⁻¹ is singular only at
  A's eigenvalues, not Q's. A bottom eigenvector that is the package's own
  (the case `TwoPathDavidson` deflates) and a cluster at the bottom of the
  package (the case it hands to Lanczos) become ordinary inverse iteration.
- A warm start keeps its package rows: a Lagrangian slot's [x⊛ Y], where
  `TwoPathDavidson` keeps only the rule rows.
- The method runs without rule parts too, with exact solves, which isolates
  the outer loop for tests.

The cost is V and AV of n × `basisSize`, the size of Lanczos's buffers, and a
full product for each direction.

The rule-side alternative is a third path, `:inverted`, in `TwoPathDavidson`.
Its direction would be the rule rows of (A − σ)⁻¹(r_x, 0) = T(σ)⁻¹r_x, the
inverse of the Schur complement that path 1's preconditioner approximates. It
is a variant to build only if the measurements leave the extraction in
question.

### The shift policy

The margin is

    δ = max(shiftFraction · max(θ₂ − θ₁, ‖r‖), shiftFloor · max(|θ|, d_max)),

where θ₂ is the second Ritz value and d_max is the shifted systems' diagonal
scale (§6: relative to the structure, not to ‖A‖, so that graded problems
keep their shift near λ₁).

- **`:lazy`** (the default): σ = θ − δ. Keep it while σ < θ and θ − σ ≤ 2δ for
  the current δ; set it again when σ falls behind, or when θ drops below it.
  Each shift's coupled system (ϑ_eff, the preconditioner, the border Z, B) is
  built once and serves every direction until the next shift: the
  materialized elimination is amortized. The shifts number about
  log₂(δ₀/δ_final).
- **`:everyStep`**: σ = θ − δ at every iteration. This is Rayleigh-quotient-
  like and superlinear as δ shrinks with ‖r‖, at a new coupled system per
  iteration.
- A `SingularException` from B (σ at an eigenvalue, to rounding) moves σ down
  by 4δ, as `_inverseIteration` does.
- `shiftFraction = 0.1` follows §12, where a tenth of the gap estimate below a
  converged estimate worked for the lazy refactorization. `shiftFloor = √ε`.
  Both are placeholders until the sweep sets them.

The shift needs no certificate: if σ starts above λ₁, the method still
converges, only more slowly. The first-step σ can lie inside the spectrum,
since θ is only an upper bound.

### The inner solve is `DirectSolve`'s

The method holds the elimination's options (`smallDiagonal`,
`coreTolerance`, `pointwise`) and builds a `DirectSolve` from them for
`_ShiftedSystems`. The shifted systems, the reduced parameter, the
preconditioner and MINRES are therefore those of `solve`, with nothing new on
the rule side. The two kinds of solve get separate tolerances, because they
need different accuracy:

- The border Z, s + p columns once per shift, is solved to `borderTolerance`
  (√ε, `DirectSolve`'s `ruleTolerance`) within `borderIterations`. It enters
  B, so its error biases every direction for the life of the shift.
- Each direction is solved to `innerTolerance`, relative to its reduced
  right-hand side in M's norm (as `_minres!` measures), within
  `innerIterations`. These are expansion vectors, and Davidson keeps whatever
  they gain.
- No refinement around the directions (`ruleRefinementSteps`). Refinement
  makes a solve accurate, which the outer iteration does not need.

This needs a copy of a `_CoupledSystem` whose `_KrylovRuleSolve`s carry the
looser tolerance and share the preconditioners: a small helper in
`src/rules/iterative.jl`, with no change to `solve`. The first version may use
one tolerance for both, if that measures the same.

### Certificates

- **Products-only rules** (any rule solved by MINRES) give the bracket
  (−∞, λ), as `TwoPathDavidson` does. A negative λ certifies a negative
  eigenvalue, to the rounding of one product; a positive λ certifies
  nothing. A Lagrangian slot is labelled `:violated` or stays `:unverified`:
  `_definitenessLabel`'s method for `TwoPathDavidson` becomes a method for
  both.
- **Every rule factors** (no pivot perturbed), **or there are no rules**:
  each shift's coupled system counts by Haynsworth (`_inertiaCount`) at no
  extra cost. A shift with count 0 is a certified lower bound, and the
  bracket's lower end is the highest such shift. At convergence one closing
  count at θ − δ_c, with δ_c = tolerance·max(|θ|, d_max) as
  `_acceleratedBisection` closes, certifies [θ − δ_c, θ] when it is 0. When
  it is not 0, θ is not λ_min: the method converged to a higher eigenvalue.
  It then continues from a shift below the refuted one, with the shifted
  inverse of a fresh random vector as the next direction. `negativeCount`
  is 0 when a counted shift ≥ 0 has count 0, and `nothing` otherwise.
  - With such rules the method is §12's lazy refactorization (one
    factorization per shift, accepted below λ_min by its count), with
    Davidson in place of Lanczos and with inexact solves allowed between
    counts.
  - Against `DirectEigen` it replaces bisection's 4 to 25 factorizations on
    the photonic toy with a few shifts and one closing count.
- **`factorizationError`** is the largest backward error of the
  factorizations and rule solves the shifts used:
  `systems.factorizationError`, which `_coupledSystem` raises with
  `_ruleSolveError`.

### Start, restart, cost, precision

- **Start**: the warm start as full vectors, then the rules' witnesses
  embedded in their blocks, then random vectors from `rng`, up to
  `blockSize`. This is a full-vector version of `_davidsonStart`, written
  beside it so that `TwoPathDavidson` does not move.
- **Restart**: when V would pass `basisSize`, keep the `restartSize` lowest
  Ritz vectors (V ← VY, AV ← AVY, no products). One direction per iteration
  (the lowest Ritz pair's), as `TwoPathDavidson` takes.
- **Cost accounting**: `products` counts the products with A, and inside the
  inner solves the products with the rule blocks: one per MINRES iteration
  per column, the border's included. Without them the field would show the
  new method as the cheapest when it is not. The experiments count the rule's
  own operations (solves), as the photonic toy does.
- **Precision**:
  - The target is in the problem's precision (`RealT(tolerance)·normA`), as
    the review made the others.
  - The scales come from the shifted systems (`systems.normA`,
    `systems.dMax`), never from a second norm estimate (the review's finding
    on repeated power estimates).
  - The certified accuracy is tolerance·‖A‖, the limit of products (§7).
    The directions come from the structured solve, which resolves graded
    problems relatively (§6). That bears on the speed on graded problems,
    not on the accuracy reported.
- **Devices**: full vectors live on the quadratic's device, Rayleigh–Ritz
  runs on the host, and every array of size n comes from the workspace. There
  is no scalar indexing.

### Considered, not in the first version

- **Olsen's correction at σ = θ**: t = (A − θ)⁻¹r − ε(A − θ)⁻¹u, two columns
  from one setup. With exact solves this is simplified Jacobi–Davidson
  (Sleijpen and van der Vorst 1996). It is the upgrade for `:everyStep` if
  `:lazy` converges slowly.
- **A tuned preconditioner** (Freitag and Spence 2007): a rank-one change
  with M u = A u, which keeps the inner iterations bounded as σ approaches
  λ₁. MINRES needs M Hermitian positive definite, which the symmetric tuned
  form does not guarantee. Measure it only if the inner iterations grow near
  the eigenvalue.
- **Harmonic Ritz values about σ** suit interior eigenvalues. The minimum is
  extreme, and there standard Ritz values are upper bounds that decrease
  monotonically, the package's convention.
- **A polish by inverse iteration through the structured solve** after
  convergence, when the solves are exact. It would give the eigenvector
  componentwise on graded problems, as `DirectEigen`'s does.
- **The free product of exact solves**: At = σt + r, as the accelerated
  bisection uses. It would save the product per direction when every rule
  factors.
- **Block directions** (the residuals of the lowest b Ritz pairs), for
  clusters at the bottom of A.

## The interface

```julia
ShiftInvertDavidson(T = Float64; tolerance, maxIterations, blockSize,
                    basisSize, restartSize, shiftPolicy, shiftFraction,
                    shiftFloor, innerTolerance, innerIterations,
                    borderTolerance, borderIterations, smallDiagonal,
                    coreTolerance, pointwise)
```

| option | default | meaning |
|---|---|---|
| `tolerance` | ε^(2/3) | on ‖Aw − λw‖/‖A‖, as the other product methods |
| `maxIterations` | 200 | outer iterations |
| `blockSize` | 2 | the start: warm start, witnesses, random vectors |
| `basisSize`, `restartSize` | 30, 4 | as `TwoPathDavidson` |
| `shiftPolicy` | `:lazy` | or `:everyStep` |
| `shiftFraction` | 0.1 | δ's fraction of the gap estimate |
| `shiftFloor` | √ε | δ's floor, relative to max(\|θ\|, d_max) |
| `innerTolerance` | 1e-2 | MINRES per direction, relative |
| `innerIterations` | 50 | MINRES per direction, at most |
| `borderTolerance` | √ε | MINRES for the border, once per shift |
| `borderIterations` | 1000 | as `DirectSolve`'s `ruleIterations` |
| `smallDiagonal` | √ε | the elimination's, as `DirectSolve` |
| `coreTolerance` | 100ε | the elimination's, as `DirectSolve` |
| `pointwise` | `PointwiseFactorization()` | as `DirectSolve` |

The `EigenResult` fields:

- `λ`: the Rayleigh quotient of `w` from a fresh product.
- `residual`: ‖Aw − λw‖/‖A‖.
- `status`: `:converged`, `:stagnated` (no new direction survives the
  orthogonalization) or `:maxIterations`.
- `iterations`: outer iterations.
- `products`: as above, the inner products included.
- `negativeCount` and `bracket`: as under "Certificates".
- `factorizationError`: as under "Certificates".
- `coreRank`: the coupled systems', as `DirectSolve` reports it.

## Implementation steps

Each step is a commit with its tests. Nothing that exists changes its
results.

1. **The type**: `ShiftInvertDavidson` in `src/types.jl` with its argument
   checks; the constructor, the docstring and `_definiteCheck` in a new
   `src/rules/shiftInvert.jl`; the include and the public listing in
   `src/Quadratics.jl`.
2. **The outer loop with exact solves**: no rule parts, and rules with
   factorizations. Rayleigh–Ritz, the confirmation, the restart, the start,
   the `:lazy` policy, and the back-off on singular shifts.
3. **MINRES inner solves**: products-only rules, the two tolerances (the
   `_KrylovRuleSolve` copy in `src/rules/iterative.jl`), and the inner
   products in `products`.
4. **`:everyStep`**, then the certificates with counts and the closing count,
   including its recovery. This step can be deferred if the products-only
   comparison is wanted first.
5. **The Lagrangian label** (`src/qcqp/evalSlots.jl`); the method in
   `checkRule`'s coupled checks (`src/rules/conformance.jl`), if the group
   wants it there.
6. **The documents**:
   - The manual: §3.3 and §3.4's table, §7.3 and §7.5, an example checked
     with `docs/checkManual.jl`, and §9's index.
   - The developer notes: §11 gains "The minimum eigenvalue by
     shift-and-invert Davidson" with these decisions, and its measurements;
     this plan is then deleted.
7. **The measurements** (below) in subSetSum-playground's `experiments/`,
   with Quadratics' checkout developed into that environment (its README).
   `bitIdentity.jl compare` must show all 3519 results bit for bit, since no
   existing path changes; then the results and the pin are committed.

Things to avoid while building:

- New hard-coded constants (the review's list): every number is an option
  or a documented precision constant.
- Edits to `TwoPathDavidson`'s helpers that would move its results:
  `davidson.jl`'s repeated package solves are the review's refactor, not
  this one's.

## Testing plan

The tests go in `test/test_ruleSolve.jl` beside `TwoPathDavidson`'s, reusing
`ruleQuadratic`, `RULE_SHAPES` and `denseRuleA`. Each battery runs over
`BACKENDS` (the CPU, and JLArrays with scalar indexing disabled) and their
element types. References are dense eigendecompositions (in BigFloat or
Double64 through `JuliaBackend` where Float64 is not enough), and `DirectEigen`
only where it is itself checked against them.

1. **The battery**: every rule shape, shifts 0 and 8, both shift policies,
   with products-only rules (`factorization = false`).
   - λ within 10²·tolerance·‖A‖ of the dense λ_min.
   - `residual ≤ tolerance`, and ‖Aw − λw‖ ≤ 10·tolerance·‖A‖ from the
     dense A.
   - `bracket == (-Inf, λ)` and `norm(w) ≈ 1`.
   - λ in `real(T)`, so that a Float32 problem stays in Float32 (extended
     tier).
2. **Exact solves**, which test the outer loop alone.
   - Without rule parts, on graded subset sum at κ = 0.5 and 1 (the
     precision suite of §6): λ within 10·tolerance·‖A‖ of `DirectEigen`'s,
     and the bracket certified by counts, lower ≤ λ_min ≤ upper, against
     `DirectEigen`'s bracket.
   - Rules with factorizations (`DenseRule`, `DensePortRule`): the same
     against the dense λ_min, with `negativeCount` on instances on both
     sides of the wall.
3. **The family's ends**, as unit tests of the direction from a fixed Ritz
   pair.
   - With `innerIterations = 1` and an empty border (`groups = false`, a
     shift that leaves S empty): the rule rows are parallel to
     `rulePreconditioner(rule, ϑ_eff(σ), σ) \ g` to rounding.
   - With exact solves, the direction is parallel to the dense
     (A − σ)⁻¹r.
   - At σ = θ with exact solves, the projected direction vanishes. This
     documents the stall that the shift policy avoids.
4. **Shifts**:
   - σ < θ at every iteration, recorded through a test hook (an internal
     `_shiftHistory` in the result's construction, or the helper tested
     directly).
   - A singular shift (σ placed on an eigenvalue of a factored instance)
     backs off and converges.
   - `:lazy` builds fewer coupled systems than `:everyStep` on the same
     instance.
5. **The cases `TwoPathDavidson` special-cases**:
   - The tests' instance with the package's bottom eigenvector (D[n] = −50,
     weakly coupled): λ to 10⁻¹⁰ relative, with no deflation code involved.
   - A cluster at the bottom of the package (two package entries within
     10⁻⁹, weakly coupled), which `TwoPathDavidson` hands to Lanczos:
     converged, and fewer products than the handover.
   - Only rule blocks (the `lone` instance).
6. **Inexactness**: `innerIterations` of 1, 2 and 5, and `innerTolerance`
   from 10⁻¹ to √ε, all converge to the same λ within the tolerance, with
   more outer iterations at less inner effort. A MINRES that hits its cap
   changes the speed, not the status.
7. **Warm starts**:
   - A warm start's package rows are kept, so a slot's [x⊛ Y] start uses
     them.
   - Warm-started exactly on eigenvector 2, with `blockSize = 2` (random
     fill), the method returns λ_min.
   - With `blockSize = 1` and products-only rules it returns λ₂ at once:
     the documented limit, shared with `TwoPathDavidson`.
   - With factored rules the closing count refutes λ₂ and the method
     recovers λ_min, with a certified bracket.
8. **The Lagrangian**:
   - `test_ruleLagrangian.jl`'s loop over eigen methods gains the method.
   - `test_lagrangian.jl`'s label test covers the cases: a negative λ gives
     `:violated`; a positive λ without a certified lower end gives
     `:unverified`; a counted lower end above 0 gives `:verified`.
9. **Arguments**: the constructor refuses `restartSize ≥ basisSize`,
   `shiftFraction` outside (0, 1), a non-positive `innerIterations` and an
   unknown `shiftPolicy`; `definiteCheck` refuses parts that do not compose
   (`RuleCouplingError`), as the direct methods do.
10. **The conformance kit**, if adopted: `checkRule`'s report gains a row,
    the method against the dense λ_min, on the reference rules and
    `ProductsOnlyRule`.
11. **The manual's example** runs in `test/test_manual.jl`, and its values
    are checked by hand with `docs/checkManual.jl`.
12. **Unchanged results**: `bitIdentity.jl compare` against the pinned
    version shows all 3519 results bit for bit, since every existing path is
    untouched.

The default tier runs batteries 1 and 3 to 9 in Float64 and ComplexF64 on
both backends. The extended tier adds Float32 and Double64, and the whole
precision suite for battery 2.

## Measurements: how it compares

The comparison runs in a new `experiments/shiftInvert.jl` in
subSetSum-playground. It includes `photonicToy.jl`, which guards its `main`,
for the builders and the solve counter, so that the toy's own output stays
comparable with `results/photonicToy-6f098d9.txt`.

- **Instances**: the toy's 28 (sides 8 to 32, multipliers of order one and
  graded, λ_min/‖A‖ from 10⁻¹ to 10⁻⁵ and −10⁻³). As a control on the outer
  loop with exact solves, graded L0 without rules at n = 10⁴ and 10⁵
  (`instances.jl`).
- **Methods**:
  - The new method over `innerIterations` ∈ {1, 2, 5, 10, 20, 50} and
    `innerTolerance` ∈ {10⁻¹, 10⁻², √ε}, both shift policies, and the four
    preconditioners (identity, probed, Jacobi, spectral).
  - `TwoPathDavidson` on `:reduced` and `:both`.
  - `PreconditionedLanczos`.
  - In the factored regime, the new method with the dense reference rule
    against `DirectEigen`.
- **Metrics**:
  - Sparse solves (the toy's counter), outer iterations, MINRES iterations,
    shifts, and |λ − λ_min|/‖A‖.
  - The angle between w and the dense eigenvector.
  - In the factored regime, factorizations priced by the augmented LU, as
    the toy prices `DirectEigen`'s counts.
  - At one size, the launches and transfers on JLArrays (`gpuCounts.jl`):
    MINRES makes seven transfers per iteration (the review), which counts
    against inner effort on a GPU.

**The cost model, and what I expect.** In the toy's unit, one sparse solve:

- A full product costs c_A = 4: two for the rule's ports and two for the
  coupling on port 2.
- A product with the rule block alone costs c_R = 2, since the coupling is
  absorbed into ϑ_eff.
- The coupled solve maps the right-hand side and back-substitutes through
  port 2, two more solves.

So:

- An outer iteration costs about 6 + 2m.
- A shift costs about p(1 + 2m_B) + 2: the border and `_ruleSolveError`'s
  product, with p = 2 here.
- `TwoPathDavidson` on `:reduced` costs about c_A per iteration, since its
  preconditioner is free and its package solves are not sparse solves.

To tie, the new method needs (6 + 2m)/4 times fewer outer iterations: 2.5
times at m = 2, 4 at m = 5, 11.5 at m = 20. `TwoPathDavidson` with Jacobi takes
11 to 16 iterations on the toy. Exact inverse iteration with σ a tenth of the
gap below λ₁ contracts by about 0.1 per step, so 4 to 8 iterations to 10⁻⁸
after Rayleigh–Ritz.

Expected outcomes:

- **The optimum is at a few inner iterations.** There the method costs
  about what `TwoPathDavidson` costs, and more inner effort loses. MINRES
  discards its Krylov vectors after each solve, where Davidson keeps every
  direction.
- **The gap tracks M.** The cost relative to `TwoPathDavidson` should follow
  MINRES's iterations, that is, how far M is from |R(ϑ_eff) − σ|. With the
  spectral preconditioner MINRES needs two iterations and the two methods
  should tie (about 60 to 80 solves against 54 to 120). With Jacobi I expect
  the new method to lose by 2 to 5 times at its best m.
- **Where it can win**:
  - Instances where `TwoPathDavidson`'s special machinery engages: the pole,
    deflation and clusters.
  - The factored regime. There a factorization costs 115 to 241 solves, and
    `DirectEigen`'s 4 to 25 of them cost 460 to 6000 solve-equivalents for
    its bracket. Three or four shifts and a closing count would certify for
    a fraction of that.

**What decides.**

- **Within 1.2 times of `TwoPathDavidson`** at its best m on the toy, and the
  pole and cluster cases handled without a handover: a candidate to replace
  `TwoPathDavidson`'s special machinery, the group's decision.
- **Behind by more than 2 times everywhere** without a factorization:
  `TwoPathDavidson` stays the products-only method, and the new one is kept
  for the factored regime if it wins there. If it does not, it is dropped,
  with its measurements recorded as LOBPCG's are in §7.
- **Half or fewer of `DirectEigen`'s factorizations** for a certified bracket
  in the factored regime: the recommended certified check for rules with
  factorizations, the photonic augmented system of §12.

## Open questions

1. **Is the inverse solve the one on `main`?** That is `DirectSolve` with
   MINRES in the rule's place and `rulePreconditioner` at ϑ_eff (§11). If
   the recent advances on it live elsewhere, the inner solve's section
   changes.
2. **Full vectors** (proposed) or the rule-side third path of
   `TwoPathDavidson`?
3. **Counting inner rule-block products in `products`** (proposed). Should
   `TwoPathDavidson` be aligned? Its coupling correction's port products are
   not counted today.
4. **Quadratics without rule parts**: accept them (proposed: exact
   shift-and-invert, for the tests and the L0 control), or refuse them as
   `TwoPathDavidson` does?
5. **A row in `checkRule`**: every new rule would pay one more check.
6. **The name**: `ShiftInvertDavidson`?
