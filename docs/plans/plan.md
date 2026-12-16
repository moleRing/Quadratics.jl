# The plan: what is built, what is left, and in what order

*Consolidated on 2026-12-16 from the seven plans of the two repositories: Quadratics' `barrierModel.md`, `blockDecomposition.md`, `mixedFields.md`, `multiplierHierarchy.md` and `rules.md`, and subSetSum-playground's `iterativeDualSolve.md` and `liftedDualSolve.md`.
Read against Quadratics' `main` at `f34efa6` and the playground's at `34e8125`: what is called built or not built below was checked in the code that day, not copied from the plans.
This is the one plan of both repositories. An item is marked **Q** (Quadratics) or **P** (subSetSum-playground); "the notes" are Quadratics' `docs/developer-notes.md` and "the playground's notes" the other repository's.
An item that is built moves its decisions into its repository's notes and leaves this file; a decision of §3, once made, is recorded where it is built.
The seven plans read in git (§8); what they held that was built is in the notes.*

## 0. In short

- **Level one is built and measured.** Quadratics has its quadratics on blocks of either field with diagonal, low-rank, pointwise and rule parts, their solves and definiteness checks with certificates by direct methods and by products, block plans, and the Lagrangian with its barrier model. The playground has the dual solve, by the direct methods and by products alone, with its feasibility phase, and level two of subset sum as one fixed program.
- **The multiplier hierarchy (§1) has its parts and no program.** Of its four barriers, growth and retirement (H2: `embed`, `retract`) and the pairings per constraint (H3: `pairings!`) are built, the rule over variable fields (H1) has a leaning and no code, and consistency along dense directions (H4) is open. Nothing yet lifts a constraint along a chosen direction, chooses a direction from a dual solution, or grows and retires a lifted program: the dual solve calls none of `embed`, `retract` and `pairings!`, and its families are four kinds of its own, for real data.
- **Level two of subset sum stops at a floor** that its squared duplicates set (the playground's notes §6, "Level two of subset sum"), and H4 asks the same question of any lifting: one decision, D1. Two checks of 2026-12-16 show a way through with what exists: the squares at a fixed weight end four to five orders closer to level two's value.
- **The baseline is not green** (§4.1). The nightly runs of both repositories fail, and two tests of the playground's default tier fail against Quadratics' `main`.
- **Five decisions block the work** (§3, D1 to D5), and a list of smaller ones waits for a yes or a no. The work is ordered in §4; the designs it will build from are in §5; what the earlier plans left that is off that path is in §6.

## 1. The multiplier hierarchy

**The name.** The Shor bound is level one: the plain Lagrange dual of the QCQP, which photonic duality bounds already are. The climb above it is the **multiplier hierarchy**: its lifted constraints promote each constraint's Lagrange multiplier from a number to a low-degree polynomial in the field.

- Write $`q_{j}(\mathbf x) = \tilde{\mathbf x}^{\dagger}\tilde{\mathbf A}_{j}\tilde{\mathbf x}`$ homogeneously, $\tilde{\mathbf x} = (1, \mathbf x)$, and lift with moment columns $`\tilde{\mathbf y}^{c} = b_{c}(\mathbf x)\,\tilde{\mathbf x}`$, where $\mathbf b = (1, \mathbf x^{\dagger}\mathbf w_{1}, \dots, \mathbf x^{\dagger}\mathbf w_{m})$ for chosen directions $\mathbf w_{1}, \dots, \mathbf w_{m}$. So $\tilde{\mathbf y}^{0} = \tilde{\mathbf x}$, and the field part of $\tilde{\mathbf y}^{c}$ is $\mathbf y^{w_{c}} = \mathbf x(\mathbf x^{\dagger}\mathbf w_{c})$, the moment matrix applied to the direction. The multipliers of $q_{j}$'s lifted copies form a Hermitian matrix $\boldsymbol\Psi_{j}$ of order $m + 1$, and at lifted points
  ```math
    \sum_{c,c'}(\boldsymbol\Psi_{j})_{cc'}\,\tilde{\mathbf y}^{c\dagger}\tilde{\mathbf A}_{j}\tilde{\mathbf y}^{c'} = p_{j}(\mathbf x)\,q_{j}(\mathbf x),\qquad p_{j} = \mathbf b^{\dagger}\boldsymbol\Psi_{j}\mathbf b ,
  ```
  so $\boldsymbol\Psi_{j}$ is the Gram matrix of $q_{j}$'s polynomial multiplier in the basis $\mathbf b$.
- At $m = 0$, $\boldsymbol\Psi_{j}$ is the scalar multiplier and the bound is Shor's. The scattering constraints are equalities, so $\boldsymbol\Psi_{j}$ may be any Hermitian matrix; an inequality would need $\boldsymbol\Psi_{j}\succeq 0$, a sum-of-squares multiplier.
- Verlan's solution-weighted constraints (its eqs. (12)–(13)) are entries of this sum: $`f^{w}_{j} = (\mathbf x^{\dagger}\mathbf w)q_{j}`$, $`f^{w}_{*j} = (\mathbf w^{\dagger}\mathbf x)q_{j}`$ and $`s^{wv}_{j} = (\mathbf x^{\dagger}\mathbf w)(\mathbf v^{\dagger}\mathbf x)q_{j}`$ are the $`(0, w)`$, $`(w, 0)`$ and $`(v, w)`$ pairings, the $`(c, c')`$ pairing being $`\tilde{\mathbf y}^{c\dagger}\tilde{\mathbf A}_{j}\tilde{\mathbf y}^{c'}`$. Moment columns carry Hermitian moments only, so all of them are proper.
- Level two of subset sum is this lift along every coordinate direction, written through its duplicates: absorption is the binary constraints' $(0, c)$ pairings, and the pivots and the lifted binaries are their $(c, c')$ pairings, each up to the identities the other families state.

**Where it sits.**

- Tightening the Lagrangian dual with constraints implied by the original ones is Shor's own idea, from 1987 on, for polynomial minimization and for quadratic and Boolean quadratic problems (*Cybernetics* 23 (1987) 731–734, doi:10.1007/BF01070233; doi:10.1007/BF00122430).
- Lasserre's hierarchies make it systematic. His comparison of the LP and SDP hierarchies traces the multiply-then-lift idea to Adams and Sherali (1986) and Shor (1987) (*Math. Oper. Res.* 27 (2002)). The multiplier side is the sum-of-squares hierarchy, which Parrilo and Sturmfels credit to Shor and Parrilo (arXiv:math/0103170).
- Affine, then quadratic, functions as multipliers for QCQPs, with most SDP relaxations recovered as duals of the affine case: arXiv:1902.08861 (*J. Global Optim.*, 2022).
- Adaptive selection has a precedent in Molzahn and Hiskens' moment relaxations of optimal power flow, where an iterative heuristic decides where the higher-order constraints go (arXiv:1404.5071).
- What is new here: directions chosen from the dual solution (the walls' variance and lock-in), the dual, matrix-free form with wall sources, and solution-weighted constraints along field directions.

## 2. Where things stand

| | state on 2026-12-16 | where |
|---|---|---|
| **Q** quadratics, blocks, mixed real and complex fields | built: stages 1 to 5 of the mixed-fields plan, but for the items of §6.2 | notes §2 to §6, §11; manual §4.6, §7.6 |
| **Q** direct and iterative methods, block plans | built; measurements left on a border in a dual loop, larger machines and a GPU (§6.4) | notes §6, §7, §9 |
| **Q** the Lagrangian, the barrier model | built; five questions measured and left open (§6.3) | notes §1, §10; manual §6 |
| **Q** rule parts | built: the interface, the elimination solve, MINRES, `TwoPathDavidson`, `ShiftInvertDavidson` (experimental), the filtered and split certificates, rules on mixed layouts, counts at an improper reduced parameter up to `ruleSchurLimit`, $\mathbf J$ without copies in `TwoPathDavidson`; the rest is §6.1 | notes §11; manual §7 |
| **Q** families | built: `DiagonalFamily`, `DifferenceFamily`, `ProductFamily` with written blocks, `PointwiseFamily` across fields, scalar constraints, families of one's own, rule families. Not built: the pointwise family's field-side piece on a rule's ports (§5.3), any family of lifted copies along directions (§5.1) | notes §10; manual §6 |
| **Q** H2, growth and retirement | built: `embed`, `retract(q, blocks; at)`, `retract(L, blocks; …)`. Not built: Schur elimination of a block (D5) | notes §4, "Retraction"; §10 |
| **Q** H3, pairings per constraint | built: `pairings!(P, x, Y)` and `pairings!(P, L, k, f)`; a rule family's own function is left to it (§4.3) | notes §10, "Pairings per constraint" |
| **Q** H1, the rule over variable fields | not built; the group's leaning of 2026-12-15 (§5.2) | |
| **Q**, **P** H4, consistency along dense directions | not built; D1 and D2 | §5.1 |
| **P** the dual solve | built and measured on one block, by the direct methods and by products; real data, its full dual's algebra on the host | the playground's notes §1 to §6 |
| **P** level two of subset sum | built as `liftedSubsetSum`; solved at $n = 3$ and 4 to a floor; $n = 5$ and 7 and the random instances not measured against anything but that floor | the playground's notes §6, "Level two of subset sum" |
| **P** the dual solve on the iterative methods | built: deflated solves, the split certificate carried from point to point, refined corrections, T1 and T7. Open: T2, the rest of I2 with T3, T4, I4 with T5, I5 with T6 (§6.5) | the playground's notes §5, §6 |
| **P** the hierarchy's loop | nothing: no selective lift, no choice of directions, no growth or retirement in a solve | §4.2 |
| **P** a photonic design program | nothing: the toy (`experiments/photonicToy.jl`) is the photonic Hessian's shape at synthetic multipliers, and `photonicInstance` (the earlier studies' harness) a program of fixed susceptibility with scalar constraints; neither has a real density, and the dual solve takes no complex data | §4.3 |

## 3. Decisions to make

Each is stated with its options and a recommendation; D1 to D5 block steps of §4, and the rest wait for a yes or a no.

**D1. How a lifting holds the linear dependencies among its coordinates** (level two's floor, and H4).

- *What is measured* (the playground's notes §6, "Level two of subset sum"). Level two's duplicates, $`y^{i}_{j} = y^{j}_{i}`$ and $`y^{i}_{i} = x_{i}`$, give nothing as linear equalities and are needed as squares; with squares no moment is strictly feasible, and in the dual solve the squares' multipliers grow without bound as the barrier shrinks, as $\mathbf R^{-1/2}$ on the stress test. The rounding $\varrho$ and the wall's margin grow with them, since a square is written into the pointwise part, whose entries are then of the multiplier's size. The solve ended $2\times 10^{-6}$ to $3\times 10^{-6}$ above level two's value on the stress test at $n = 3$ and $1.7\times 10^{-3}$ to $6.6\times 10^{-3}$ above it at $n = 4$.
- *Why it is the hierarchy's question too.* Two or more directions bring the same dependencies, $`\mathbf w_{a}^{\dagger}\mathbf y^{w_{b}} = \overline{\mathbf w_{b}^{\dagger}\mathbf y^{w_{a}}}`$ (H4), and homogenizing scalars kept as variables bring $t_{c} = \mathbf x^{\dagger}\mathbf w_{c}$ (D2). Written as the linear equalities of H4's first draft they would add nothing, as the duplicates did; written as squares they bring the floor.
- *Two checks of 2026-12-16*, on the notes' four instances at $n\leq 4$ (the stress test at $n = 3$ and the plan's three). Both are scratch scripts, not in the repository: step 2 of §4.2 begins by making them experiments with results.
  - *Dense relaxations* (Clarabel through JuMP): the dual with its multipliers held within $\pm B$. On the stress test the squared program's dual is not attained: it stays $0.45/B$ to $0.6/B$ above level two's value for $B$ from 10 to $10^{3}$, where the solver's accuracy ends. On the plan's three instances it is attained, to the solver's accuracy, with the squares' multipliers at 7 to 330, where the dual solve drives them to $10^{8}$ and beyond. With the duplicates held exactly (one coordinate per monomial, the program of (a) and of (b)) the dual is attained on all four, its largest multiplier 2 on the stress test and 34 to 61 on the others.
  - *The reading.* The growth is the barrier's path, whether or not the optimum is attained: a larger multiplier of a square costs the dual nothing and moves $`\mathbf A_{\boldsymbol\lambda}`$ away from the wall, so without a strictly feasible moment the dual's level sets are unbounded along the squares and the path follows them.
  - *The squares at a fixed weight* $B$: rank-one columns of the objective's low-rank part and no family, `liftedSubsetSum` otherwise as it is and nothing changed in either package (Quadratics at `f34efa6`). The families that are left have a strictly feasible moment, and the bound pays what the first check measured: nothing where the dual is attained below $B$, and $0.6/B$ on the stress test. Through the dual solve ($`\varepsilon_{\text{gap}} = \varepsilon_{\text{feas}} = 10^{-10}`$), the certified bound above level two's value:

    | | the family of squares | $B = 10^{2}$ | $10^{4}$ | $10^{6}$ | $10^{8}$ | $10^{10}$ | $10^{12}$ |
    |---|---|---|---|---|---|---|---|
    | stress, $n = 3$ | $2.0\times 10^{-5}$ | $5.7\times 10^{-3}$ | $5.8\times 10^{-5}$ s | $6.6\times 10^{-7}$ s | $1.4\times 10^{-8}$ s | $1.7\times 10^{-10}$ | $4.1\times 10^{-9}$ |
    | plan, $n = 3$ | $1.1\times 10^{-7}$ | $7.8\times 10^{-12}$ | $3.2\times 10^{-11}$ | $1.2\times 10^{-11}$ | $2.6\times 10^{-11}$ | $4.6\times 10^{-11}$ | $7.3\times 10^{-11}$ |
    | plan, $n = 4$, $\mathbf s = (3, 5, 7, 11)$ | $4.2\times 10^{-4}$ | $2.5\times 10^{-2}$ s | $1.2\times 10^{-9}$ | $1.7\times 10^{-7}$ s | $2.9\times 10^{-5}$ s | $9.2\times 10^{-4}$ s | $2.4\times 10^{-6}$ |
    | plan, $n = 4$, $\mathbf s = (2, 3, 7, 9)$ | $4.8\times 10^{-3}$ | $3.1\times 10^{-4}$ | $4.0\times 10^{-8}$ s | $3.4\times 10^{-7}$ s | $7.2\times 10^{-4}$ | $4.9\times 10^{-6}$ s | $1.3\times 10^{-5}$ |

    An "s" marks a solve that ended `:stalled`, its moment's errors at $10^{-5}$ to $10^{-2}$ (the bound is certified all the same); the others ended `:converged` or `:rounding`, their moments feasible to $10^{-10}$. With the family the largest multiplier ends at $4\times 10^{7}$ to $3\times 10^{10}$ and $\varrho$ at $7\times 10^{-7}$ to $2\times 10^{-4}$; at a fixed weight they stay below $4\times 10^{4}$ and $2\times 10^{-10}$.
  - So at its best weight the floor falls by four to five orders with what exists, to $1.7\times 10^{-10}$, $7.8\times 10^{-12}$, $1.2\times 10^{-9}$ and $4.0\times 10^{-8}$. But no one weight serves: the stress test, whose dual is not attained, needs $10^{10}$, and at $n = 4$ the bounds lose digits without order from $10^{6}$ on, and ten of the 24 solves stall, at weights from $10^{2}$ to $10^{10}$. Why is not yet known; a weight of that size is in every product with $\mathbf A$.
- *Options.*
  - (a) **One coordinate per monomial**, $\mathbf V = \mathbf T\mathbf z$ (the lifted plan's remedy). Every family is rewritten on $\mathbf z$; the lifted variable loses its shape of $n + 1$ blocks of $n$, the product families their written blocks, and there is no counterpart for dense directions or for a rule's variable fields, whose coordinates are pixels.
  - (b) **Hard linear equalities**: the squares' multipliers taken to infinity exactly. A factor column whose core is infinite is a zero in the corner of the direct methods' bordered system, $`\mathbf H = [\mathbf D - \sigma,\ \mathbf U;\ \mathbf U^{\dagger},\ -\boldsymbol\Lambda^{-1}]`$ with $\boldsymbol\Lambda^{-1} = 0$ on those columns, counted with $i_{+}(\boldsymbol\Lambda)$ (notes §6); the quadratic is then definite on the subspace the equalities leave, which is facial reduction without a change of coordinates. The layout, the families and the block plans stay; the dual's value is the infimum over the squares' multipliers, a bound as before; and no multiplier is left to grow, nor a weight to choose. It is a new feature of Quadratics: columns of this kind in the type, the products and the iterative methods on the subspace (a projection; for duplicates an average of two entries), a Lagrangian's families that hold equalities without multipliers, certificates stated on the subspace, and a reference by the null space in BigFloat.
  - (c) **The squares as factor columns with their multipliers**, rank one each, in place of entries of the pointwise part: no new feature, a family that writes a core. The bordered system then holds the multipliers' reciprocals, so the rounding should stop growing with them; the multipliers still go to infinity, and the outer loop still follows them.
  - (d) **Leave it**: level two stays a test of soundness, and the hierarchy is tested at one direction only, where real data have no dependency.
  - (e) **The squares at a fixed weight**, as columns of the objective (the second check): nothing new in Quadratics, a keyword of `liftedSubsetSum`, and for H4 the same columns in a lifted program's objective. Its price is the weight, a parameter with a cost where the dual is not attained and a stall where it is large. (b) is its limit, without the weight.
- *Recommendation:* (e) at once and (b) as the design. (e) costs a keyword and lifts the floor far enough for level two at $n = 5$ and 7 and for the static study (§4.2, steps 1 to 4) to be measured now. Then the stalls at large weights are looked into: if they are the dual solve's own and a weight of $10^{10}$ can run everywhere, (e) is enough in double precision and (b) is not built; if they are the arithmetic's, (b) is built, the direct methods, the Lagrangian and the dual solve first and the iterative methods' projection after, with (e) as its cross-check.

**D2. The lifted program along chosen directions** (H4's form).

- *What must be fixed:* whether the homogenizing scalars $t_{c} = \mathbf x^{\dagger}\mathbf w_{c}$ are substituted or are variables; which classes of constraints a lift holds (the $(0, c)$ and $(c, c')$ pairings of each constraint, the definitions $\mathbf y^{w_{c}} = \mathbf x t_{c}$, the symmetry between variable fields); whether the directions are orthonormalized; and how many directions, chosen how (§4.2, step 5).
- *The scalars.* Substituted, a lifted copy of a pointwise family is a product family with its fixed side $\mathbf w_{c}$ on $\mathbf x$ and its written side on $\mathbf y^{w_{c'}}$, plus a pointwise coupling between two variable fields (§5.1): what level two is, with nothing new to tie. For real data that is the natural form. For complex data $t_{c}$ is conjugate-linear in $\mathbf x$, so substitution makes the lifted copies improper; kept as a variable, with $t_{c} = \mathbf x^{\dagger}\mathbf w_{c}$ a hard equality (D1 (b)) or a weighted column (D1 (e)), every lifted copy is the base family's own homogeneous form on a pair of copies of the variable, proper, and the leaning of H1 already gives each variable field its scalar on the package's side.
- *Recommendation:* settle the classes and the choice of directions by measurement before any solver work: the reference study of §4.2, step 1, on dense moment relaxations, whose order is $1 + n(m + 1)$, small enough for $n$ of a few tens. Substituted scalars for the study and for the first solves on subset sum (real data); scalars as variables, held as D1 decides, when H1 is designed. Orthonormal directions.

**D3. How the dual solve takes the lifted families.**

- (A) **New kinds of `FamilySpec`**, with the full dual's columns and pairings formed on the host as for its four kinds: the small job, for real data, dense in the number of constraints, and nothing a photonic program can use.
- (B) **The family protocol.** The dual solve's algebra from a family's own operations (the playground's notes §8, "Quadratics-side operations"): the combined columns by an update of a scratch representative and `hMul!`, the pairings by `pairings!`, the factor from the barrier model's fields. Any `ConstraintFamily` then runs, complex and mixed ones and rule families among them, on a device. It rewrites `constraints.jl` and `outer/fullDual.jl` under a solver whose 1 176 campaign solves are its record: the large job, with the campaign run again and its results moving within rounding.
- *Recommendation:* (A) for the static study on subset sum (§4.2, steps 3 and 4), so that the hierarchy's first results do not wait for a refactor; (B) as the first step of the photonic track (§4.3), with the campaign's direct runs as its cross-check. If the photonic track is to start at once, (B) first and (A) never.

**D4. The rule over variable fields** (H1): the leaning confirmed, and when.

- The leaning of 2026-12-15 is §5.2. Its two open points are the preconditioner at a parameter that couples variable fields, and how a lifted family's representatives keep structured parameters.
- It is the largest single item left: a rule term over several blocks wherever the code takes one (the rule structure, the products, the eliminations, the bordered system, the block plan), the per-pixel updates across blocks, `TwoPathDavidson`'s rule side at order $(m + 1)r$, the preconditioner.
- *Recommendation:* confirm the leaning as the design, and start it after the static study on subset sum reports (§4.2, step 4), which says which pairings carry strength and how many directions pay, so the order $(m + 1)r$ and whether the $(0, c)$ pairings alone would do. Until then only its two open points, each a scratch measurement on the toy's shape with no build.

**D5. The photonic track's scope in this round** (§4.3).

- *The program.* No photonic design program exists (§2). The proposal: the 2D toy with a real binary density on its region, the envelope as a `PointwiseFamily` and its field-side piece on the rule's ports (§5.3), solved at level one against a dense reference at small sizes. The bound $M_{i}$ of the envelope is open (§5.3).
- *Exact counts for an FDFD rule* (the mixed-fields plan's stage 6, §5.4): which engine factors the realified augmented system with a true inertia, MUMPS on the real form (a binary dependency of the experiments' environment; nothing in the package changes) or the package's multifrontal engine (notes §5; its large fronts are not factored by panels, notes §9), and where a production rule lives. `ShiftInvertDavidson` stays experimental until this test decides it (§6.1).
- *Gila.* A `PortRule` around GilaElectromagnetics' Green function, checked with `checkRule` on a GPU, is the integration test the students start from (§6.1). It needs a GPU and that package, which the cloud sessions that built the rest do not have.
- *Schur elimination of a block of auxiliaries* (H2's remainder; notes §3, "Postponed"): in a Lagrangian the block's part moves with the multipliers, so eliminating it is the solve's work, which the direct methods do already.
- *Recommendation:* in this round the toy's design program and the field-side piece, which need nothing outside the two repositories; the engine decided when a photonic run needs counts beyond `ruleSchurLimit`, MUMPS first since it changes nothing in the package; the Gila test written here and run by whoever has the machine; Schur elimination closed as not planned.

**To confirm, each a yes or a no.**

- **The iterative dual solve's remainder** (§6.5): the rest of I2 with T3, and T2, in this round, since any run by products alone reports a bound whose correction the stop must see; T4, I4 and I5 after a program by products is the bottleneck.
- **What is parked** (§6): the certificates without a factorization, the preconditioner builders and policies, the barrier model's five questions, the block plans' measurements on other machines, and dense parts (notes §12) stay recorded and are not on the path. The realified $4\times 4$ model for real densities (§6.1) is superseded by mixed fields and is dropped.
- **Names and defaults left by the reviews** (§7): `retract`; `ruleSchurLimit`, 2048; `hasImproperPreconditioner`, `false`; the code's "channels" renamed or kept; `WallPolicy.reserve` at 2 or 1; a public coverage query.
- **Housekeeping** (§4.1): the repositories' addresses moved from `moleRing` to `verlan-inverse-design`; the experiments' pin moved to `main`; the experiment branches that were never merged, recovered or their citations marked.
- **This file's home**: Quadratics' `docs/plans/plan.md` for both repositories, since five of the seven plans and the hierarchy's were here and the playground depends on Quadratics, not the reverse.

## 4. The work, in order

### 4.1 A green baseline (**Q**, **P**)

Found on 2026-12-16; none of it is fixed yet. CI on pushes and pull requests is green in both repositories; the nightly runs are not, and have not been since at least 2026-12-09, their failures changing as pull requests fixed some and brought others.

1. **Q, the extended tier: `DirectEigen` throws on a mixed quadratic with rules.** `test/test_stress.jl:573`, "stress: mixed quadratics with rules", at the scales 1 and $10^{\pm 100}$: seed 216 ends in a `SingularException` (a zero pivot). `mixedRuleStressProbe(216; scale)` reproduces it on `main`. The campaign came with PR #27.
2. **Q, the extended tier: a BigFloat result outside its tolerance.** `test/test_lagrangianNeeds.jl:663`, "parallel columns collapse into one: exact columns, exact results" in `Complex{BigFloat}`: the solution's relative error is $5.2\times 10^{-69}$ where the test allows $1.7\times 10^{-74}$. It reproduces on `main`, and first failed in the nightly of 2026-12-14, after PRs #25 to #27.
3. **Q, the nightly on Julia 1.10** was cancelled at the six-hour limit on 2026-12-14 (three hours the night before): the extended tier is split or trimmed there, or its limit raised.
4. **P, the default tier against Quadratics' `main`: a certificate above its bound.** `test/test_dual.jl:1040` and `:1084` (knap6, the bound by products and the carried certificate): `point.correction <= correctionBound(state, point)` reads $3.06\times 10^{-12}$ against $1.33\times 10^{-12}$. It passes against Quadratics at `4177718` (before PR #25) and fails, with the same bits, at `46643dd` (PR #25) and at every merge since. The playground's default tier runs on its own pushes only, so nothing ran it after Quadratics moved.
5. **P, the extended tier: level two's bound.** `test/test_dual.jl:1695`: the stress test at $n = 3$ ends $2.0\times 10^{-5}$ above $-\tfrac14$ where the test allows $2.5\times 10^{-6}$ and the notes record $2\times 10^{-6}$ to $3\times 10^{-6}$. It has failed at every nightly since its first, 2026-12-13. It is the floor of D1 at another value: to find which change moved it, and to hold the test to what D1 decides.
6. **A run of the playground's tests when Quadratics moves.** A job of Quadratics' CI that runs the playground's default tier against the branch, or the playground's nightly reported where it is seen: item 4 went unseen for three days.
7. **The repositories' addresses.** Fifteen files still say `moleRing` (the playground's `[sources]` in both `Project.toml`, the experiments' Manifest, its CI, `test/runtests.jl`, `experiments/worktree.sh`, the READMEs, both `CLAUDE.md`, the manual's §1.1, both notes); the old address redirects for now.
8. **The experiments' pin** is Quadratics at `cb3bd9f` (PR #19), nine pull requests behind `main`. Moving it is a run of the bit-identity harness and the benchmarks against the pinned record, with the moves recorded in the notes' §9.
9. **Experiments cited and not in the repository.** The two notes cite 34 scripts and 41 result files (of 100) that are not in the playground's `main`: the studies of 2026-12-12 and 2026-12-13 on the barrier model, the block plans' border and crossovers, the Davidson defaults, the bordered LBLᴴ and the rules' constants ran on branches that were never merged and are gone from the remote (`claude/block-border-experiments`, `claude/block-lagrangian-experiment`, `claude/lanczos-experiments`, `claude/lblt-experiments` among them). If a clone still has them, they are merged; if not, the notes' citations say so, and the measurements a decision rests on are run again.
10. **The mixed-fields mathematics in the supporting material.** The notes hold it since 2026-12-16 (§3, "The mathematics of mixed fields"), moved from the plan as it was; `docs/supportingMaterial.tex` is where the proofs the checks rest on belong (the counts by field, the elimination's improper part).

### 4.2 The hierarchy on subset sum (**P**, with **Q** where D1 and D3 say)

1. **The reference study** (after D2; no solver work). The selective lift along $m$ directions as a dense moment relaxation, by Clarabel through JuMP, in the experiments' environment: `experiments/liftedReference.jl` extended, or a script beside it.
   - Instances: the hierarchy's stress test, random subset-sum and number-partitioning instances at $\kappa = 0.5$ and 1 (design notes §3), a knapsack, at $n$ from 6 to a few tens; exact answers by `subsetSumExact`.
   - Classes of constraints switched on one at a time, as in level two's table: the $(0, c)$ pairings, the $(c, c)$ and $(c, c')$ pairings, the definitions, the symmetry as squares and as equalities on the moment's rows.
   - Directions: the optimum's own (an oracle, the most a choice can gain), the top eigenvectors of the level-one moment's covariance, the lock-in's moment, the coordinates of largest variance, and random ones as the control; $m$ from 1 to 4.
   - Reported: the bound against $m$ for each rule and class, which classes carry the strength, and the values the solver's tests take as constants. It decides D2 and says what D4 must hold.
2. **The floor** (D1). With (e): the two checks of D1 as experiments with their results; the duplicates at a fixed weight as a keyword of `liftedSubsetSum`; the stalls at large weights explained; level two at $n = 5$ and 7 (§6.6); the extended test of §4.1, item 5, at the tolerance the solve then reaches. With (b), if the stalls are the arithmetic's: hard columns in Quadratics' direct methods and Lagrangian, then in the dual solve, and level two's duplicates as hard equalities.
3. **Lifted families** (D3). The lifted copy of a diagonal or pointwise family along a pair of directions (§5.1), the definitions if step 1 keeps them, and the symmetry (D1); tests against dense references in BigFloat, and the stress generator.
4. **The static lift through the dual solve.** A builder beside `liftedSubsetSum`: a `DualProblem` for given directions, started inside the wall as level two is. Tests at $n\leq 8$ against step 1's values: the certified bound within $\varepsilon_{\text{gap}}$ of the relaxation's value and never below the exact optimum, the moment feasible to $\varepsilon_{\text{feas}}$, and every certificate of the playground's notes §1 at the stops.
5. **The choice of directions from a level-one solution**, measured against the oracle of step 1: the moment's factor $[\mathbf x\ \hat{\mathbf Y}]$ and its covariance, the lock-in's moment, and the pairings per constraint, point–wall, wall–wall or both (`pairings!` gives both: the first row of $\mathbf P$ and the block below it).
6. **The adaptive loop.** A direction enters by `embed`, the previous multipliers and wall sources as the start; one whose lifted multipliers stay at zero retires by `retract`, or is frozen at its moment's value; warm starts against solves from scratch; a stop on the bound's gain per direction.
7. **Measured**: level two at $n = 5$ and 7 and on the random instances (§6.6), the selective lift at $n$ of 16 to 64 against exact answers, the solves and seconds against $m$, with the ledger's split between Quadratics' calls and the host's algebra; a report script with one verdict per question, as `dualPolicyReport.jl` gives.

### 4.3 The hierarchy on photonic programs (**Q**, **P**)

1. **The dual solve on the family protocol** (D3 (B)): complex and mixed data, rule families, a device.
2. **The toy's design program** (D5): a real density, the envelope and its field-side piece (§5.3); level one solved and checked against a dense reference.
3. **The rule over variable fields** (D4, §5.2), and with it a rule family's own `pairings!`, from each column's forward port values ($K + 1$ port products) and pixelwise sums per region.
4. **The lifted photonic program** along $m$ directions, and the loop of §4.2 on it.
5. **Exact counts beyond `ruleSchurLimit`** (D5, §5.4), and `ShiftInvertDavidson`'s test in the factored regime.
6. **Gila** (D5).

## 5. Designs carried for that work

### 5.1 Lifted copies and consistency along directions (H4)

- **The lifted copy of a constraint.** For $`q_{j} = c_{j} + 2\,\mathrm{Re}(\mathbf b_{j}^{\dagger}\mathbf x) - \mathbf x^{\dagger}\mathbf A_{j}\mathbf x`$ and moment columns $\tilde{\mathbf y}^{c} = (t_{c}, \mathbf y^{c})$, $t_{c} = \mathbf x^{\dagger}\mathbf w_{c}$,
  ```math
    \tilde{\mathbf y}^{c\dagger}\tilde{\mathbf A}_{j}\tilde{\mathbf y}^{c'} = c_{j}\,\bar t_{c}t_{c'} + \bar t_{c}\,\mathbf b_{j}^{\dagger}\mathbf y^{c'} + \mathbf y^{c\dagger}\mathbf b_{j}\,t_{c'} - \mathbf y^{c\dagger}\mathbf A_{j}\mathbf y^{c'} .
  ```
  For a pointwise family ($\mathbf A_{j}$ a weight on coordinate $j$) the three kinds of term are a product of two scalars, a product of a scalar with a linear form of a variable field whose vector the representative writes ($`\sum_{j}r_{j}\mathbf b_{j}`$: a product family's written side, its fixed side $\mathbf w_{c}$ on $\mathbf x$ when the scalar is substituted), and a pointwise coupling between the variable fields $c$ and $c'$, a diagonal when $c = c'$. One multiplier per constraint and pairing holds the three together, so it is one family, not three: none of the built-in families is it, and a `ConstraintFamily` of one's own serves until the form settles (D2, D3).
- **The built-in level-two families** (`DiagonalFamily`, `DifferenceFamily`, `ProductFamily`, 2026-12-11) are coordinate-structured. Along dense directions the consistency is $\mathbf y^{w} = \mathbf x(\mathbf x^{\dagger}\mathbf w)$, whose `combine!` gives a linear term on $\mathbf y^{w}$ and a rank-two factor group joining $\mathbf x$ to the variable field's scalar, and the relations $`\mathbf w_{a}^{\dagger}\mathbf y^{w_{b}} = \overline{\mathbf w_{b}^{\dagger}\mathbf y^{w_{a}}}`$ between variable fields, which D1 decides how to hold.
- **The scaling of full level two** (the block plan's border and grouped path, batched coupling launches, the Lagrangian on the block path; notes §6 and §12) binds the subset-sum testbed, with its $n^{3}$ constraints, not selective photonic lifts, which H1 keeps in one block.

### 5.2 The rule over variable fields (H1)

- **The barrier.** The lifted constraints put the rule between blocks: the $(w, w)$ pairings make every $\mathbf y^{w}$ a rule block, and the $(0, w)$ pairings couple it to $\mathbf x$ through the rule. No coupling may join two rule blocks for the direct and Davidson methods (manual §7.2; notes §11, "Closure"), which throw a `RuleCouplingError`; methods that need only products are not restricted, but forgo the rule-side elimination. A `PortRule` has $\mathbf L_{1} = \mathbf I$, so a rule block's coordinates are its pixels, and a block holds one rule term: there are no variable fields.
- **The rule over variable fields** is the notes' postponed "many-to-one (Kronecker) couplings, as rules" (§3). Its *variable fields* $\mathbf x, \mathbf y^{w_{1}}, \dots, \mathbf y^{w_{m}}$ share the rule's pixels; it has ports $\mathbf I_{m+1}\otimes\mathbf L_{j}$ and at pixel $i$ the parameter
  ```math
    \tilde{\boldsymbol\Theta}_{i} = \sum_{j}\boldsymbol\Psi_{j}\otimes\boldsymbol\Theta_{j,i},
  ```
  of order $(m+1)r$, with $\boldsymbol\Theta_{j,i}$ the $r\times r$ parameter of constraint $j$ alone; the objective enters on variable field 0, $\mathbf x$. The homogenizing scalars $\mathbf x^{\dagger}\mathbf w_{c}$ stay on the package side, one per variable field, coupled to the rule's blocks through factor groups.
- **What follows:** every cross term through $\mathbf G_{0}$ is a pixelwise entry of one parameter, so the closure holds as written; `absorb!` writes Schur updates of order $(m+1)r$; `TwoPathDavidson`'s rule side sees $r\to(m+1)r$; and a product applies the rule to the $m + 1$ variable fields, batched. Choosing few directions is what keeps this cheap: the parameter holds $((m+1)r)^{2}$ numbers per pixel.
- **Leaning** (2026-12-15, the group's, before any build). Eliminations happen only on the package's variables, never inside the rule, so one rule acts on every variable field at once; and a block stays one variable, as in the rest of the block structure. The layout splits into a *rule component* and a *package component*, and within each, every variable field has blocks of its own:
  - The rule component holds a block for each variable field, $\mathbf x$'s first, each over the rule's pixels, and one rule term over all of them, its ports $\mathbf I_{m+1}\otimes\mathbf L_{j}$ acting on each block (port 1 each block's own coordinates): a `RuleTerm` takes a component's blocks where it takes one block now. With the component's blocks adjacent, a port product on every variable field is one batched product on their contiguous rows (FFTs over columns), with no gather.
  - Its parameter is of order $(m + 1)r$ per pixel, a row and a column for each port of each block of the component, stored in full rather than as $\sum_{j}\boldsymbol\Psi_{j}\otimes\boldsymbol\Theta_{j}$: eliminations write updates of no such form, and in full the closure holds as written. The improper part $\mathbf K$ is of the same order.
  - The package component holds the package's variables of each variable field in blocks of their own (its homogenizing scalar, its lifted package variables), coupled to the rule component pointwise and through factor groups, as now.
  - The closure: a component of the package's pointwise part touches one pixel of one rule, now at any block of its rule component (pixel $i$ of each of its blocks is one pixel) and any port, and its elimination writes the parameter's entries at that pixel across the blocks it touches. The realification's channels, a complex pixel's real and imaginary rows, stay inside each block as now.
  - Growth and retirement are the block structure's own: a new variable field enters by `embed`, with a block in each component, the rule term's component and its parameter growing with it; one retires by `retract`, its rows and columns of the parameter leaving with its blocks, and, with values fixed, its cross terms through the rule moved into $\mathbf b$, as `retract` moves the couplings'.
  - Constraints are added within the rule (the group's condition): a new constraint is a family, or instances of one, whose representatives write into the parameter, as families do now (`combineParameters!`), with no change of layout; the lifted pairings of a constraint already there are entries of the same parameter. Only a constraint that needs a port the rule lacks, an operator other than its $\mathbf L_{j}$, amends the rule itself: $r$ grows, and the parameter's order with it.
  - From outside it is one rule; inside, the solve and check machinery needs new internals: a rule term over several blocks wherever the code takes a term's one block (the rule structure, the products, the eliminations, the bordered system, the block plan, which keeps a rule component in one chunk); the per-pixel updates across blocks (`_absorbChannelPairs!` converts a pixel's real and imaginary rows only); `TwoPathDavidson`'s rule side at order $(m + 1)r$; the preconditioner; and couplings between two blocks of one rule component, which the rule refuses now and could read as its parameter's entries on port 1.
- **Still open:** the rule preconditioner at a parameter that couples variable fields, whether the photonic preconditioners extend from $r\times r$ blocks as they stand or need the structure $\sum_{j}\boldsymbol\Psi_{j}\otimes\boldsymbol\Theta_{j}$; and how a lifted family's representatives keep their parameters. In full each would hold $n((m+1)r)^{2}$ numbers for one pair of variable fields, so they want the structured form, one pair's block or $\boldsymbol\Psi\otimes\boldsymbol\Theta$, combined into the full parameter only where the Lagrangian assembles its quadratic (`combineParameters!` across the two kinds). To check when building: the meaning of port 1, `_ruleStructure`'s closure test, and $\mathbf K$ at the same order.
- **Considered first and set aside:** one rule block holding every variable field as more rows of each pixel, as the realification holds a complex pixel's real and imaginary rows. It changes fewer internals, but a block would hold several variables, against the rest of the block structure, and growth and retirement would happen inside a block, beyond `embed` and `retract`.

### 5.3 The envelope's field-side piece, and its bound

- The perspective envelope $`M_{i}^{2}\rho_{i} - \lVert\mathbf p_{i}\rVert^{2}\geq 0`$ of a binary density $\rho_{i}$ and the polarization $\mathbf p_{i}$ is built, as a `PointwiseFamily` across fields (notes §3; manual §6).
- **The field-side piece** is not: the same family placed on a rule's ports, with the port values $`(\mathbf p_{i}, (\mathbf G_{0}\mathbf p)_{i})`$ in place of $\mathbf p_{i}$, states the envelope's second piece, $`\lVert\mathbf E_{i} - \mathbf p_{i}/\chi_{i}\rVert^{2}\leq\Phi_{i}^{2}(1 - \rho_{i})`$ with $`\mathbf E = \mathbf E_{\text{inc}} + \mathbf G_{0}\mathbf p`$. It is a second-tier constraint, whose `errors!` need the slot's forward port values. It waited for the rules on mixed layouts, built since 2026-12-14.
- **The bound $M_{i}$.** $\lvert\chi_{i}\rvert\Phi_{i}$, with $\Phi_{i}$ a bound on the field, is loose for the extreme susceptibilities of RF problems; a direct bound on the polarization serves better. Open.

### 5.4 Counts for photonic rules beyond the dense real side

- **Built** (notes §11, "Counts at an improper reduced parameter"): through the lens, $`\mathrm{In}(\mathbf A_{\mathcal V} - \sigma) = 2\,\mathrm{In}_{\mathbb C}(\mathbf R - \sigma) + \mathrm{In}(\mathbf S(\sigma))`$, with $\mathbf S(\sigma)$ the Schur complement on the density, dense, factored where its rows fit `ruleSchurLimit`.
- **$\mathbf S(\sigma)$ certified by products** beyond the limit: each product is a forward port product, a solve with the rule's factorization and an adjoint port product. Not built.
- **Exact counts for FDFD rules** (stage 6). They come from the augmented system of the notes' §12 when $\boldsymbol\Lambda^{-1}$ is a trigonometric polynomial (an FDFD Green function, the inverse of a stencil): there $\mathbf F^{\dagger}\boldsymbol\Lambda^{-1}\mathbf F$ is sparse, $\mathbf P$ an incidence block and $\mathbf X$ diagonal, so one sparse factorization counts exactly. With a real density, the density is extra sparse unknowns and the system is realified, still sparse and interleaved: a rule's realified factorization, a rule with `hasImproperFactorization` that the package takes as it is, counting $`\mathbf A_{\mathcal V}`$ whole with no dense $\mathbf S(\sigma)$. It needs a sparse indefinite factorization that reports a true inertia: the multifrontal engine of the notes' §5, or MUMPS on the real form. Whether MUMPS's complex mode covers Hermitian matrices looks settled against it, on old evidence (PETSc's test `ex192.c` turns Hermitian matrices into complex symmetric ones before MUMPS 5.0.0, and SLEPc's maintainer reported in February 2018 that MUMPS gives no inertia in complex arithmetic); a real core produces the real form natively.
- **A one-sided test from the two diagonals.** A constant $\mathbf E$ with $c\leq 0$ and a symbol $`a + 2\mathrm{Re}(b\lambda(\theta)) + c\lvert\lambda(\theta)\rvert^{2}\geq 0`$ gives $`i_{-}(\mathbf R)\leq\sum_{x}i_{-}(\boldsymbol\Theta(x) - \mathbf E)`$. On a 1D toy it certified uniform and near-uniform parameters and failed at 10 to 20% of spatial variation where $\lambda_{\min}(\mathbf R)$ was still 0.46: a cheap pre-check away from the wall, not a count at it. Not built.
- **Integral-equation rules (Gila).** A volume-integral Green function has no stencil inverse. Certified counts would need a rank-structured $\mathbf L\mathbf D\mathbf L^{\dagger}$ with a certified compression error $\delta$, giving counts outside a window of width $\delta$ by Weyl's inequalities; its ranks grow with the electrical size. Or counts from a surrogate: an FDFD surrogate bounds the counts of $`\mathbf R_{\text{IE}}`$ to within $`\delta = \lVert\mathbf R_{\text{IE}} - \mathbf R_{\text{FD}}\rVert`$; counting exactly at every shift, it gives the number $k$ of eigenvalues in doubt and a lower bound $`\rho\leq\lambda_{k+1}(\mathbf R_{\text{IE}})`$, and Lehmann–Goerisch lower bounds from $k$ Ritz vectors, with $\rho$ and products only, settle those in doubt (the index problem of Goerisch and Plum's homotopy method). The crux is $\delta$: the notes' §12 toy had the plain surrogate's window at least sixty times the wall distance. An idea, with nothing built.

## 6. Carried from the earlier plans, off the path

### 6.1 Rules (**Q**; from `rules.md`)

**Certificates without a factorization.** `TwoPathDavidson` certifies a negative eigenvalue only; Lanczos's confirming run and the split certificate verify a slot whose rules are known by their products, on their premise of a Krylov space carried to invariance from random directions (notes §7, §11). The routes that certify otherwise, with a stated probability or from bounds:

- **A preconditioned filter** for `filteredCertificate` (built without one, notes §11). On $\mathbf A\mathbf M^{-1}$, self-adjoint in the $\mathbf M^{-1}$ inner product, the filter's degree would follow $\sqrt{\kappa}$ of the preconditioned spectrum; but Kuczyński and Woźniakowski's bound needs a start uniform in that inner product, $\mathbf M^{1/2}\mathbf g$, which `ldiv!` alone cannot give, and a Gaussian start in the plain inner product weakens the bound by a factor tied to $\mathrm{cond}(\mathbf M)$.
- **The capped count**, the **Frobenius budget** and **propagation** of a certificate from one multiplier point to nearby ones (Weyl, with the change of $`\mathbf A_{\boldsymbol\lambda}`$ bounded through the rules' norm bounds). They trust `portNormBound` and `operatorNormBound`, which an estimate must never replace; the filtered certificate needs no trusted norm (a wrong `upper` makes it inconclusive, never false).

**Preconditioners and their policies.**

- **Decoupling preconditioner builders.** Jacobi's for a port rule is built (from `portDiagonal` and `portColumnNorms`). Left: sparse approximate inverses of the reduced rule block (path 1) and of the rule at its own parameter with the coupling correction (path 2), built from a rule's sparse model (the FDFD stencil and the absorbing closure of the notes' §12) rather than by each rule's author; the toy's spectral preconditioner, at about two thirds of Jacobi's solves, bounds what they can gain there.
- **Rebuild policies.** When the dual loop moves the multipliers, the preconditioner (and a rule factorization) at the old parameter may serve again: the lazy refactorization of the notes' §12 is the candidate. `TwoPathDavidson` rebuilds the path-1 preconditioner at every iteration; keeping it while $\theta$ moves by less than a fraction of the gap is the first saving to measure.

**Rules and parameters.**

- **A Green rule's own symbol witnesses** (the hook, `ruleWitnesses`, is built): plane waves at the extremes of the symbol of a block-Toeplitz Green function. On the toy `TwoPathDavidson` takes 15 to 35 iterations from random starts, which bounds the gain; with graded multipliers the low modes are local, so it is likely less.
- **Rule offsets**, taken as the diagonal takes them: $`-(\mathbf x - \mathbf o)^{\dagger}\mathbf R(\boldsymbol\vartheta)(\mathbf x - \mathbf o)`$, so that a rule's square need not be expanded.
- **The realified $4\times 4$ model** for real densities: superseded by mixed fields (to confirm, §3).
- **Not planned:** $`\lVert\mathbf G_{0}\rVert`$ from the symbol of its circulant embedding, dropped on 2026-11-26 at the group's direction, since it helps only in cases of little interest to the group; a rule's author supplies the norm bounds.

**Solvers.**

- **The energy split of the coupled bordered system** for the Lagrangian's Hessian: with rule parts the direct method takes the solve-based form (`:solve`), which can lose digits along dominant factored directions; the split needs the rule block's energy from the rule's solves, and its cancellation report.
- **Counts from factorizations that perturb pivots**: today they solve but give no count; a recount with a stricter pivot threshold, or the filtered certificate, would give one.
- **Lanczos's rule rows** are scaled by a constant, $1/\sqrt{\lVert\mathbf R\rVert}$, rather than by the rule's preconditioner: a congruence by the preconditioner would speed `PreconditionedLanczos` and `SplitLanczos` on rules known by their products.

**`ShiftInvertDavidson`** (experimental; notes §11, "The group's call").

- **The factored regime on a real problem** decides whether it stays: two factorizations against `DirectEigen`'s 4 to 25 on the toy, with the augmented system's sparse factorization (§5.4). If it does not hold there, the method goes, its measurements kept in the notes.
- **Across a dual loop:** the shift's factorization (or border) kept while the multipliers move by less than a fraction of the gap.
- **The start's tolerance** is relative to $\lVert\mathbf A\rVert$, loose for graded spectra; one relative to the bottom of the spectrum, or a start that stops once the lowest pair is resolved, would follow the spectrum. On the toy's dual loop 3 of 2592 checks ended above $\lambda_{\min}$, one at a vector whose weight on the rule rows exceeded `ownWeight`, which `TwoPathDavidson` then accepted unverified.
- **On a GPU** MINRES makes four transfers per iteration; a fused reduction of its two column dots would cut the downloads to one.
- **Clusters at the bottom of $\mathbf A$**: a block expansion if a cluster is slow.

**Experiments.**

- **The 2D toy** (`experiments/photonicToy.jl`): a sparse factorization with inertia of the augmented system, preconditioner policies across dual iterations, an integral-equation $`\mathbf G_{0}`$, larger regions.
- **Gila** (D5): a `PortRule` around GilaElectromagnetics' Green-function operator (its products and adjoint, and a `portNormBound`), checked with `checkRule` on the GPU. `checkRule`'s coupled checks and the reference rules' factorizations run on the host by design; a rule for production factors on its own device or not at all.

### 6.2 Mixed fields (**Q**; from `mixedFields.md`)

- **$\mathbf J$-copies in `ShiftInvertDavidson`'s projections and the Krylov methods**: their single product would need splitting between the complex blocks and the real ones (notes §11, "J without copies").
- **The real-side route without a factorization.** Each product of $\mathbf S(\sigma)$ needs a solve with the rule block; with MINRES inside (Gila) that is the cost of the route. Whether a package-side variant of `TwoPathDavidson`, the Rayleigh functional of $\mathbf S(\sigma)$ on a real density basis, pays near weakly split pairs is to be measured.
- **What $\mathbf J$ without copies gains on real problems**: it cannot lose, so a measurement, not a decision.
- **A workspace for the realified rule's products and preconditioner**, which allocate their gathers (4% of a MINRES solve at $m = 1600$, more for an FFT rule at $10^{6}$); **block plans' chunk templates** take no phases (correct, slower); and two speed-ups of the phases' per-call work (notes §9).

### 6.3 The barrier model (**Q**; from `barrierModel.md`)

Five questions, each measured on 2026-12-12 and none blocking (notes §10):

- **Packing's drift** on coupled problems: how often to re-test, and when dissolving pays. No pack formed on any coupled instance, so there was no drift to measure.
- **Which pack to freeze** when the constituents fill the memory: the largest (built) or the one whose constituents' complement has the highest Ritz values. No run filled the memory with constituents.
- **Matching for the indicators**: sorted Ritz values (built) or overlaps; and problems without strict complementarity. The count by sorted values equalled the dense optimum's face in 18 of 28 runs and never exceeded it.
- **The cluster test's resolution**: $`\alpha_{\star}`$ fixed (built) or normalized by the step's coupling $\eta$, which was not formed.
- **Ranking the memory** by products (Ritz values, built) or by energies (solves).

### 6.4 Block plans (**Q**; from `blockDecomposition.md`)

- **To measure:** a block-structured Lagrangian in a dual loop with a border (a knapsack's capacity across the items; level two under D1); tasks on a larger machine, and on CUDA how far the streams overlap many small chunks and whether batching the chunks of one shape into single launches pays (`blockTasks.jl` with a border).
- **Later:** the iterative methods' use of a plan, each chunk's factorization as a block preconditioner.
- **From the review of PR #26:** `embed` keeps `L.eigenMethod` rather than choosing it again by the embedded structure; fresh allocations and runtime inference cost about a third of a chunk's call at $10^{4}$ chunks; an `:auto` that weighs the method (`DirectEigen` gains from splitting far earlier).

### 6.5 The dual solve on the iterative methods (**P**; from `iterativeDualSolve.md`)

Built and measured: the deflated solves, the split certificate carried from point to point (I1), the half of I2 that refines a correction that matters, T1 and T7 (the playground's notes §5, "Products alone", and §6). The switches left, each leaving the direct runs bit for bit:

- **I2, the certified dual in the stop.** The stop's tests add the certificate's correction to $\mathbf R$: the solve converges on $\mathbf R + \text{correction}\leq\varepsilon_{\text{gap}}s$, and before a stage shrinks at the floor the point's certificate is refined.
- **I4, the solve's own verdict.** Conjugate gradients that meet a direction of negative curvature beyond rounding return it (`:negativeCurvature`): a trial whose solve says so is refused without a check, and the direction is a candidate source.
- **I5, inexact inner solves**: tolerances tied to the inner solve's own stop and to Armijo's test, and the Hessian by `hessian!`'s quadrature where the cap can do without the span.

| | hypothesis | tested by | if false |
|---|---|---|---|
| H1 | **Validity.** With any pair of methods, no certified dual below the reference's lower end, and at every best point the exact $\mathbf A$ (BigFloat) is positive definite. | every test | a defect: find whether the margin or Quadratics' bracket is at fault before anything else |
| H3 | **Certified points stay certified** under I1: no `:resolution` ending that the direct run does not have, and refused trials within 1.5 times the direct run's. | T2 | the margin must scale with the check's resolution (T2's second arm) |
| H4 | **The certified ends.** Under I2 the best certified dual is within $3\varepsilon_{\text{gap}}s$ of the reference on C1 to C3; at the corner it is not, with a products-only check, and the limit is the bracket's lower end. | T3 | the solver reports the raw dual with the correction beside it and stops `:rounding` |
| H5 | **The floor.** Asked for $\varepsilon_{\text{gap}} = 0$, the solver ends `:rounding` without spending its budget, at a certified gap the solves' accuracy sets. | T3 | a rounding allowance for inexact solves: $\varrho$ from `gradientError` and `energyError` |
| H7 | **The direction stays cheap**: as many products as with the direct methods (within two), its solves' iterations per column not growing as $\theta\to 0$. | T4 | the notes' "measured and not proved" becomes a limit, with its size |
| H8 | **The solve's verdict is sound and useful** (I4): no trial called `:negativeCurvature` is certified inside by `DirectEigen`, and it saves at least a quarter of the refused trials' checks. | T5 | a false positive is a defect of Quadratics' curvature test; a small saving drops I4 |
| H9 | **Inexact solves cost less and change nothing** (I5): at least a third fewer products at the same ends, and no stage that stalls. | T6 | tighten the forcing terms until the ends hold, and record the constant |
| H10 | **Scaling.** Products per solve column grow no faster than $\sqrt{n}$ from $n = 16$ to 128 on C1 and C2, and the checks' share stays below a half. | T4 | the port's cost model is the checks' or the columns', whichever grows |

- **The tests.** T2: I1 against the solver before it with Lanczos checks, then with the margin raised to the check's own resolution; the checks made at points already certified, and the two brackets of each failure. T3: I1 and I2 at $`\varepsilon_{\text{gap}}\in\lbrace 10^{-6}, 10^{-10}, 0\rbrace`$; the certified gap before and after refinement, the correction's two factors against the exact $\lambda_{\min}$. T4: the deflated solves against plain ones, products per column against the distance to the wall, at $n = 64$ and 128. T5: I4 with a `DirectEigen` referee of every trial the solve refuses. T6: I5 on the best of the others, each tolerance ten times looser and tighter. Instances and references are the campaign's (`experiments/dualSolveReferences.jl`); the direct runs of every phase must be the campaign's bit for bit; `experiments/iterativeDualSolve.jl` holds the phases built. The unit of work is the product of $\mathbf A$ with a vector, by purpose (`LedgerRow.products`), which `workDone` should report beside the columns. Property tests come with each switch, at $n\leq 10$: under I1 no certified point is checked twice, and under I4 no refused trial is certified inside by the direct check.
- **Order:** the rest of I2 with T3, and T2; then T4; then I4 and I5.
- **Open question: blocks of right-hand sides.** A block method that shares the Krylov space across the $1 + K$ columns of a product is the next lever after the deflation.
- **For the port to dolphindes** this decides whether a step may be gated by an iterative check at all (H3), what bound may be reported after inexact solves (H4), and which products dominate (H10).

### 6.6 Level two of subset sum: what is left (**P**; from `liftedDualSolve.md`)

Built: the program (`liftedSubsetSum`), its references (`experiments/liftedReference.jl`) and the solve at $n = 3$ and 4, with what they found (the playground's notes §6, "Level two of subset sum"). Left, after D1:

- The stress test at $n = 5$ and 7: the bound within $\varepsilon_{\text{gap}}$ of 0 and never below the relaxation's value by more than its tolerance (soundness, level two's value being 0 there).
- Random instances at $n$ from 3 to 7 and $\kappa = 0.5$ and 1: the bound within $\varepsilon_{\text{gap}}$ of the relaxation's value and at least the exact optimum.
- Every certificate at the stops, with the gap's decomposition $`\mathtt D - \mathtt D_{\star}\leq 3(\mathbf R + \delta) + 4\varrho`$ against the relaxation's value.
- Measured: the passes, solve columns, checks and seconds against $n$, with the ledger's split, and against the block plan's paths with a border.

### 6.7 The notes' own lists

The two notes keep lists of what is postponed or open that were never plans, and stay where they are: Quadratics' §3 ("Postponed"), §9 ("Levers measured and not taken, and what is open"), §10 ("Postponed"), §12 (dense parts, the photonic Hessian's open list) and §1 (the verlan question: how far a linear wall-source budget goes before rank is needed); the playground's §8.

## 7. Questions the reviews left open

No review answered them; each waits for a yes or a no.

- **`retract`** (Quadratics PR #28): the name, kept over "projection", which in optimization usually means maximizing the other blocks out.
- **`ruleSchurLimit`** (PR #28): public, an option of the three direct methods and of `ShiftInvertDavidson`; the name, and the default of 2048.
- **`hasImproperPreconditioner`** (PR #27): public; the name, and the default `false`.
- **"Channels"** (PR #28): the plan's word for variable fields until 2026-12-15; the code keeps it for a realified pixel's real and imaginary rows (`_ruleChannels`). Renaming them is a pure refactor.
- **A chunk that `DirectEigen` excludes by its bracket** adds the rank its bracket knew to `coreRank`, none where its compression depends on the shift (PR #28; notes §9, "Mixed chunks").
- **`retract(L)` untested** (PR #28): with an objective of another element type or device, of a mixed Lagrangian, and with a family over several blocks that the retraction reorders.
- **The lock-in's projection regime** (the playground's PR #33; its notes §3): worth building where the corner's restorations cap?
- **`WallPolicy.reserve` = 1** (PR #33) would let the corner's $n - 1$ faces fit ($n\leq 12$); the default stays at Quadratics' 2.
- **A public coverage query** in Quadratics (PR #33): the playground's `_coverage` mirrors Quadratics' private one without the packs' blind weights; a public query, or a call of `updateBarrier!`, would keep one rule in one place.

## 8. The retired plans

Deleted on 2026-12-16 with this consolidation. Each reads in git at the last commit of `main` that held it: `git show f34efa6:docs/plans/<file>` in Quadratics, `git show 34e8125:docs/plans/<file>` in subSetSum-playground. The notes cite them by these names where they record what was built from them.

| plan | repository | what it planned | where its built decisions are |
|---|---|---|---|
| `barrierModel.md` | Quadratics | wall sources as a barrier model (2026-11-30) | notes §1, §10; manual §6.6; left: §6.3 |
| `blockDecomposition.md` | Quadratics | the direct methods by a block plan (2026-12-11) | notes §6, §9, §10; left: §6.4 |
| `mixedFields.md` | Quadratics | mixed real and complex quadratics (2026-12-13) | notes §3 (its mathematics, its decisions R1 to R8 and the designs set aside, moved on 2026-12-16), §5, §6, §11; manual §4.6, §6, §7.6; left: §5.3, §5.4, §6.2 |
| `multiplierHierarchy.md` | Quadratics | the four barriers to the multiplier hierarchy (2026-12-13) | notes §4 and §10 (H2, H3); left: §1, §3, §5.1, §5.2 |
| `rules.md` | Quadratics | rule parts, what was not built (2026-11-25 on) | notes §11; left: §6.1 |
| `iterativeDualSolve.md` | subSetSum-playground | the dual solve on the iterative methods (2026-12-08) | the playground's notes §5, §6; left: §6.5 |
| `liftedDualSolve.md` | subSetSum-playground | level two of subset sum through the dual solve (2026-12-11) | the playground's notes §6, "Level two of subset sum"; left: D1, §6.6 |

Plans retired earlier read the same way: Quadratics' `experiments.md` (`git show f86104a^:docs/plans/experiments.md`) and `review.md` (`git show b501e73^:docs/plans/review.md`), and the playground's `dualSolvePolicy.md`, `innerOuterBoundary.md` and `ringMemory.md` (at `9a8655a`).
