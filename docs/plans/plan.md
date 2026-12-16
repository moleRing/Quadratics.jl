# The plan: what is built, what is left, and in what order

*Consolidated on 2026-12-16 from the seven plans of the two repositories: Quadratics' `barrierModel.md`, `blockDecomposition.md`, `mixedFields.md`, `multiplierHierarchy.md` and `rules.md`, and subSetSum-playground's `iterativeDualSolve.md` and `liftedDualSolve.md`.
Read against Quadratics' `main` at `f34efa6` and the playground's at `34e8125`: what is called built or not built below was checked in the code that day, not copied from the plans.
This is the one plan of both repositories. An item is marked **Q** (Quadratics) or **P** (subSetSum-playground); "the notes" are Quadratics' `docs/developer-notes.md` and "the playground's notes" the other repository's.
An item that is built moves its decisions into its repository's notes and leaves this file; a decision of §3 is recorded where it is built.
The decisions of §3 are Sean's, of 2026-12-16, and §4.0 is the work package of the round they open.
The seven plans read in git (§8); what they held that was built is in the notes.*

## 0. In short

- **Level one is built and measured.** Quadratics has its quadratics on blocks of either field with diagonal, low-rank, pointwise and rule parts, their solves and definiteness checks with certificates by direct methods and by products, block plans, and the Lagrangian with its barrier model. The playground has the dual solve, by the direct methods and by products alone, with its feasibility phase, and level two of subset sum as one fixed program.
- **The multiplier hierarchy (§1) has its parts and no program.** Of its four barriers, growth and retirement (H2: `embed`, `retract`) and the pairings per constraint (H3: `pairings!`) are built, the rule over variable fields (H1) has a design and no code, and consistency along dense directions (H4) is open. Nothing yet lifts a constraint along a chosen direction, chooses a direction from a dual solution, or grows and retires a lifted program: the dual solve takes any family since 2026-12-16 (W9: complex and mixed data, rule families, a device), and calls neither `embed` nor `retract`.
- **The decisions are made** (§3, 2026-12-16): among them, a lift's identities are held exactly and in place, with no multipliers (D1, §5.5), the scalars of a lift are substituted (D2), the dual solve takes any family (D3), and the rule over variable fields is built as the group leaned (D4).
- **The road** (Sean, 2026-12-16): (1) complete Quadratics; (2) test hierarchy designs on subset sum; (3) iterate Quadratics; (4) toy photonics; (5) iterate Quadratics; (6) real photonics. This round is (1), with both repositories made ready for (2): the work package is §4.0, in order, each item with what ends it.
- **The baseline is not green** (§4.1). The nightly runs of both repositories fail, and two tests of the playground's default tier fail against Quadratics' `main`. This round clears the code errors and leaves the values that tests hold to the end of its edits, since they will move.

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
| **Q** H2, growth and retirement | built: `embed`, `retract(q, blocks; at)`, `retract(L, blocks; …)`. Not built: Schur elimination of a block (§4.3) | notes §4, "Retraction"; §10 |
| **Q** H3, pairings per constraint | built: `pairings!(P, x, Y)` and `pairings!(P, L, k, f)`; a rule family's own function is left to it (§4.3) | notes §10, "Pairings per constraint" |
| **Q** H1, the rule over variable fields | not built; the design of §5.2, in this round (W13) | |
| **Q**, **P** H4, consistency along dense directions | not built; in this round (W10, W11) | §5.1, §5.5 |
| **P** the dual solve | built and measured on one block, by the direct methods and by products; real data, its full dual's algebra on the host | the playground's notes §1 to §6 |
| **P** level two of subset sum | built as `liftedSubsetSum`; solved at $n = 3$ and 4 to a floor; $n = 5$ and 7 and the random instances not measured against anything but that floor | the playground's notes §6, "Level two of subset sum" |
| **P** the dual solve on the iterative methods | built: deflated solves, the split certificate carried from point to point, refined corrections, T1 and T7. Open: T2, the rest of I2 with T3, T4, I4 with T5, I5 with T6 (§6.5) | the playground's notes §5, §6 |
| **P** the hierarchy's loop | nothing: no selective lift, no choice of directions, no growth or retirement in a solve | §4.2 |
| **P** a photonic design program | nothing: the toy (`experiments/photonicToy.jl`) is the photonic Hessian's shape at synthetic multipliers, and `photonicInstance` (the earlier studies' harness) a program of fixed susceptibility with scalar constraints; neither has a real density, and the dual solve takes no complex data | §4.3 |

## 3. Decisions

Made by Sean on 2026-12-16, on the options this plan set out that day. A decision is recorded here until it is built, and then where it is built.

**The road.** (1) Complete Quadratics; (2) test hierarchy designs on subset sum; (3) iterate Quadratics; (4) toy photonics; (5) iterate Quadratics; (6) real photonics. The goal of this round is a backend that is complete for working up the hierarchy, and both repositories in shape for the first tests of (2).

**D1. A lift's linear identities get no multipliers** (level two's floor, and H4).

- *Decided.* The identities among a lift's coordinates ($`y^{i}_{j} = y^{j}_{i}`$ and $`y^{i}_{i} = x_{i}`$ at level two; $`\mathbf w_{a}^{\dagger}\mathbf y^{w_{b}} = \overline{\mathbf w_{b}^{\dagger}\mathbf y^{w_{a}}}`$ between variable fields) are held exactly, one coordinate per independent monomial, by a principled mechanism: redundant multiplier directions that run off are eliminated, not penalized. The squares at a fixed weight are not taken; their measurements stay below as the record of why.
- *What was measured* (the playground's notes §6, "Level two of subset sum"). Level two's duplicates give nothing as linear equalities and are needed as squares; with squares no moment is strictly feasible, and in the dual solve the squares' multipliers grow without bound as the barrier shrinks, as $\mathbf R^{-1/2}$ on the stress test. The rounding $\varrho$ and the wall's margin grow with them, since a square is written into the pointwise part, whose entries are then of the multiplier's size. The solve ended $2\times 10^{-6}$ to $3\times 10^{-6}$ above level two's value on the stress test at $n = 3$ and $1.7\times 10^{-3}$ to $6.6\times 10^{-3}$ above it at $n = 4$.
- *Two checks of 2026-12-16*, on the notes' four instances at $n\leq 4$ (the stress test at $n = 3$ and the plan's three). Both are scratch scripts, not in the repository: W12 makes them an experiment with results.
  - *Dense relaxations* (Clarabel through JuMP): the dual with its multipliers held within $\pm B$. On the stress test the squared program's dual is not attained: it stays $0.45/B$ to $0.6/B$ above level two's value for $B$ from 10 to $10^{3}$, where the solver's accuracy ends. On the plan's three instances it is attained, to the solver's accuracy, with the squares' multipliers at 7 to 330, where the dual solve drives them to $10^{8}$ and beyond. With the duplicates held exactly (one coordinate per monomial) the dual is attained on all four, its largest multiplier 2 on the stress test and 34 to 61 on the others.
  - *The reading.* The growth is the barrier's path, whether or not the optimum is attained: a larger multiplier of a square costs the dual nothing and moves $`\mathbf A_{\boldsymbol\lambda}`$ away from the wall, so without a strictly feasible moment the dual's level sets are unbounded along the squares and the path follows them.
  - *The squares at a fixed weight* $B$: rank-one columns of the objective's low-rank part and no family, `liftedSubsetSum` otherwise as it is and nothing changed in either package (Quadratics at `f34efa6`). Through the dual solve ($`\varepsilon_{\text{gap}} = \varepsilon_{\text{feas}} = 10^{-10}`$), the certified bound above level two's value:

    | | the family of squares | $B = 10^{2}$ | $10^{4}$ | $10^{6}$ | $10^{8}$ | $10^{10}$ | $10^{12}$ |
    |---|---|---|---|---|---|---|---|
    | stress, $n = 3$ | $2.0\times 10^{-5}$ | $5.7\times 10^{-3}$ | $5.8\times 10^{-5}$ s | $6.6\times 10^{-7}$ s | $1.4\times 10^{-8}$ s | $1.7\times 10^{-10}$ | $4.1\times 10^{-9}$ |
    | plan, $n = 3$ | $1.1\times 10^{-7}$ | $7.8\times 10^{-12}$ | $3.2\times 10^{-11}$ | $1.2\times 10^{-11}$ | $2.6\times 10^{-11}$ | $4.6\times 10^{-11}$ | $7.3\times 10^{-11}$ |
    | plan, $n = 4$, $\mathbf s = (3, 5, 7, 11)$ | $4.2\times 10^{-4}$ | $2.5\times 10^{-2}$ s | $1.2\times 10^{-9}$ | $1.7\times 10^{-7}$ s | $2.9\times 10^{-5}$ s | $9.2\times 10^{-4}$ s | $2.4\times 10^{-6}$ |
    | plan, $n = 4$, $\mathbf s = (2, 3, 7, 9)$ | $4.8\times 10^{-3}$ | $3.1\times 10^{-4}$ | $4.0\times 10^{-8}$ s | $3.4\times 10^{-7}$ s | $7.2\times 10^{-4}$ | $4.9\times 10^{-6}$ s | $1.3\times 10^{-5}$ |

    An "s" marks a solve that ended `:stalled`, its moment's errors at $10^{-5}$ to $10^{-2}$ (the bound is certified all the same); the others ended `:converged` or `:rounding`, their moments feasible to $10^{-10}$. With the family the largest multiplier ends at $4\times 10^{7}$ to $3\times 10^{10}$ and $\varrho$ at $7\times 10^{-7}$ to $2\times 10^{-4}$; at a fixed weight they stay below $4\times 10^{4}$ and $2\times 10^{-10}$.
  - So the run-off is the squares' alone, and with them gone the solve reaches level two's value to $10^{-8}$ and better. But a weight is a patch: the stress test, whose dual is not attained, needs $10^{10}$, at $n = 4$ the bounds lose digits without order from $10^{6}$ on, and ten of the 24 solves stall.
- *How the package holds the subspace* (§5.5): in place, (b) below, decided the same day. The program is the same either way.
  - (a) **Merged coordinates**, $\mathbf V = \mathbf T\mathbf z$: the lifted program is written on one coordinate per monomial. The smallest system, and no new regime in any solver. But a variable field is then no longer a block (its merged coordinates live in other blocks), so the product families need written sides on scattered coordinates, which they lack; H1's layout, every variable field a whole block over the rule's pixels (§5.2), does not allow it; a new direction re-indexes the blocks already there; and the identities along dense directions have no coordinate to merge.
  - (b) **In place, by its normals**: the identities are columns $\mathbf F$ with $\mathbf F^{\dagger}\mathbf x + \boldsymbol\varphi = 0$ held exactly, a factor group whose core is infinite, which is a zero in the corner of the direct methods' bordered system, counted with $i_{+}(\boldsymbol\Lambda)$ (notes §6). The layout, the families, the block plans and H1's blocks stay; growth adds a block and its columns; dense identities are columns like any other. The price is a new part of a quadratic in every method (§5.5).
  - *Decided:* (b), for level two's duplicates too ($n(n + 1)/2$ sparse columns: 28 at $n = 7$): heavier to build, and the more flexible if done right. Merged coordinates stay available later as a saving for full coordinate lifts, if those are wanted at scale.

**D2. The lifted program along chosen directions: substitution.** The homogenizing scalars $t_{c} = \mathbf x^{\dagger}\mathbf w_{c}$ are substituted, not variables (§5.1). Which classes of lifted constraints a lift holds, and how directions are chosen, is the first question of the tests of (2), not of this round: the backend offers every class (the $(0, c)$ and $(c, c')$ pairings of a constraint, the definitions $\mathbf y^{w_{c}} = \mathbf x t_{c}$, the identities between variable fields), each switched on by the program that asks for it.

**D3. The dual solve takes any family** (the family protocol). Its algebra comes from a family's own operations (the playground's notes §8, "Quadratics-side operations"): the combined columns by an update of a scratch representative and `hMul!`, the pairings by `pairings!`, the factor from the barrier model's fields. Any `ConstraintFamily` then runs, complex and mixed ones and rule families among them, on a device. New kinds of `FamilySpec` for lifted families are not built.

**D4. The rule over variable fields is built as the group leaned** (§5.2), in this round, with its two open points settled as it is built.

**D5. Photonic programs are not in this round**: no design program for the toy, no field-side piece of the envelope, no engine for exact FDFD counts, no Gila test (§4.3, §5.3, §5.4). They are (4) and (6) of the road.

**Confirmed.**

- **The baseline** (§4.1): the records' clean-up, the housekeeping and the clear code errors are done in this round. The CI's failures that are values (a certificate above its bound, a tolerance, a time limit) wait for the round's end, since the values will move during it.
- **The dual solve on the iterative methods** (§6.5): all of its remainder in this round, I4 and I5 included, for what they may gain in speed.
- **What is parked stays parked** (§6), with one exception: a study of the barrier model (§6.3) is the last item of the round, since the dual solve stands on it. The realified $4\times 4$ model for real densities is dropped.
- **Names and defaults stay as they are**: `retract`; `ruleSchurLimit`, 2048; `hasImproperPreconditioner`, `false`; `WallPolicy.reserve`, 2. The code's "channels", a realified pixel's real and imaginary rows, are renamed after the realification (`realFic`). `retract(L)` is tested as fully as `retract(q)`, and Quadratics gets a public coverage query.
- **Housekeeping**: the repositories' addresses move to `verlan-inverse-design`, and the experiments' pin to `main`. The experiment branches that were never merged, deleted on 2026-12-15, were still on GitHub: they are merged into the playground with their history (W3), so its pull request takes a merge commit, not a squash.
- **This file's home** is Quadratics' `docs/plans/plan.md`, for both repositories.

## 4. The work, in order

### 4.0 This round's work package (**Q**, **P**)

Round (1) of the road (§3): Quadratics completed for the hierarchy, and both repositories ready for the tests of (2). The items run in this order, each ending with its tests, its documentation in the manual and the notes, and its entry leaving this plan.

**The round's rules.**

- *Certificates to rounding* (Quadratics' `CLAUDE.md`). A pure refactor stays bit for bit under the harness (`bitIdentity.jl compare`); a change that moves results sizes its moves (`moves`) and records them in the notes' §9. The dual solve's campaign is the same record for the playground: its direct runs are compared with W2's.
- *Tests.* A new part of a quadratic, or a new family, enters the stress generators and the dense references of the tests (`stressQuadratic`, `denseHomogeneous`, `denseMixed`) and loops over the tiers' lists (`BACKENDS`, `B.eltypes`), JLArrays with scalar indexing disabled among them. References share no code with what they check.
- *The baseline's failing tests* (§4.1, items 1 to 4) are known and are not fixed as values in this round; a new failure is the round's.
- *Speed and inference* are looked at wherever the work passes: what is found is measured before it is changed, and a change is a pure refactor under the harness (W8).
- *Two repositories.* Commits are pushed item by item on `claude/determined-pascal-b1xfgt` in both. While the round runs, the playground's branch takes Quadratics from the branch of that name (`[sources]`); it returns to `main`, and the experiments' pin moves a second time, when Quadratics' pull request is merged (W16).

**Baseline and housekeeping.** Built and gone from this list, their findings in the notes of their repository: W1 (the addresses), W3 (the records: the experiment branches deleted on 2026-12-15 were recovered from GitHub and merged with their history; the playground's `experiments/README.md` lists what they hold), W4 (a rule block singular at a shift, which made `DirectEigen` throw: the notes' §11), W5 (`realFic`), W6 (`wallCoverage`, the barrier model's coverage test asked from outside, which the playground's wall calls: the notes' §10), W7 (`retract(L)` tested against the original's stored parts, which found and closed a gap in its default room for wall sources: the notes' §10) and W9 (the dual solve on the family protocol, for any family, complex and mixed data among them: the playground's notes §3 and §6, with what the change moved on the campaign's 165 solves).

1. **W2. The pin, and the round's "before"** (**P**; §4.1, item 6). On 2026-12-16 the experiments' Manifest moved to Quadratics' `main`, the harness's moves from the old pin sized and recorded (the notes' §9), and the dual solve's campaign was recorded at that pin (`experiments/dualSolveMoves.jl`, 165 solves: W9's "before"); with W9 the pin moved on to the round's branch (`de9656b`), and with W10 to its commit of the Lagrangian on $\mathcal{S}$ (`7acd278`), which the playground's measurements of the held programs used. Left: the benchmarks at the pin on a calm machine, the record that W8's fixes are measured against.
2. **W8. Inference and speed** (**Q**, **P**). Each fix is a pure refactor, with its benchmark before and after in the notes' §9. The audit of 2026-12-16 (the public calls inferred for concrete arguments, a dual solve's compiled signatures scanned for run-time dispatch, profiles and allocation counts of the dual solve on four instances; no error of correctness found) left this list, most valuable first:
   - *Time to a first result.* Neither package has a precompile workload: a cold session's first `solve(q)` compiles for one to one and a half minutes, a first dual solve for several. A measured workload (PrecompileTools) is proposed before it is taken: what it costs at precompilation and in load time against what it saves, on Julia 1.10 and 1.13.
   - *BLAS threads.* With OpenBLAS's default of two threads a small dual solve is two to three times slower on a loaded machine (39 % of a corner solve's samples in thread management around triangular solves of order under a hundred). The experiments' harness sets one thread once that is measured on a calm machine; the packages set nothing process-wide.
   - *Host column sums* (`_columnSums`, `src/linalg/arrays.jl`) form an $n\times m$ array for a sum over its columns: all of conjugate gradients' allocation and 40 % of `certificates`' on product families. A way that forms none and is identical to the bit (for $n\ge 17$ on Julia 1.13.5, where Base's pairwise sum has the same blocking) is to be confirmed from Base's source on every supported version before it replaces it.
   - *`_scratch`* (`src/workspace.jl`) is not specialized on its number of dimensions (`dims::Integer...` passed on): 3.1 µs and 1.9 KB of run-time inference at every call that is not inlined; `workspaceArray` alike.
   - *Allocation in the dual solve*: 27 MiB a solve at $n = 10$ to 245 MiB at $n = 32$, a tenth of the time in the collector; the sites are `rowMaxima` of the equilibration, `_sharedRuns`, `_restrictedPencil` and the host copies of §8 of the playground's notes.
   - *`certificates` on an unchanged slot* is computed again by the outer loop's callers (2 to 3 % of a solve): the state keeps the last one with the slot's stage.
   - *Return types the compiler cannot see*: `definiteCheck` gives `EigenResult` (abstract), `solve` a `SolveResult{TX} where TX`, `evaluate`, `pair` and `hPair` `Real` with couplings, `errors!` an `AbstractMatrix`. None is in a loop that repeats; each costs a dispatch at its caller.
   - *The Lanczos checks with couplings* allocate 111 MiB a call at $n = 10^{4}$ (about thirteen $n$-vectors per product), not explained.
   - *The equalities' projector* is formed at each use, $\mathbf F^{\dagger}\mathbf F$ and its factorization for every solve and certificate of a held slot (W10): it belongs with the slot's setup, or with the Lagrangian, whose equalities do not change.
   - Done with W9: the dual solve's state and its moment's factor are typed by their Lagrangian and methods, and the lock-in's step no longer boxes its trial.

**The backend for the hierarchy.**

3. **W10. A lift's identities held exactly** (**Q**, with the dual solve's part in **P**; D1, §5.5). Built on 2026-12-16: the equalities as a part of a quadratic, held by the direct methods and, through the restricted quadratic, by conjugate gradients and the Lanczos checks (the notes' §2 and §6, "Equalities", and §7, "Equalities by products"); the Lagrangian on the subspace, with `embed` and `retract`, its certificates stated there and the equalities' own error reported (the notes' §10, "Equalities: the program on $\mathcal{S}$"); and in the playground the dual solve on a held program, level two of subset sum on its identities, and a detector of run-off (its notes' §3, "A program held to equalities" and "Run-off", and §6, "The identities held"). A held program runs through the dual solve by products too: level two at $n = 3$ on its identities converges at $`\varepsilon_{\text{gap}} = 10^{-6}`$ by conjugate gradients and the split certificate, to the direct methods' bound, and ends `:resolution` at $10^{-10}$ (the playground's notes §6, "By products"). **Found by CI on Julia 1.10.14 and not yet looked at**: there the solve of level two on its identities at $n = 3$ and $`\varepsilon_{\text{gap}} = 10^{-10}`$ does not end `:converged` and the squares' run-off is found at another stage, so six checks of the playground's level-two testset fail on 1.10 where all pass on 1.13.5 (its notes' §6); what the solve ends with there, and what the tests may assert on both versions, comes first. Left besides, all of it checks: the rest of Quadratics' default tier and the two identity harnesses on the tree with the by-products hooks; `docs/checkManual.jl`; the extended tier of the files the equalities touch.
4. **W11. Families of lifted copies along directions** (**Q**; D2, §5.1): the $(0, c)$ and $(c, c')$ pairings of a diagonal or pointwise family with substituted scalars, the definitions, and the identities between variable fields through W10; against dense references in BigFloat, and in the stress generators. Under way since 2026-12-16, on real data: `LiftedFamily(base, w, w′)` (the pairing of two columns of the lift's moment under each constraint of a `DiagonalFamily` or `PointwiseFamily`: `w = nothing` for the point's column, `w == w′` for a field's column with itself) and `DefinitionFamily(w)` (the constraints $`y_{i} = x_{i}(\mathbf{w}^{\intercal}\mathbf{x})`$ that define a variable field), with their representatives, updates, combine rules, point errors and the closed forms of the pairings, cross pairings, derivatives and gradient norms (`src/qcqp/families.jl`, `walls.jl`, `underlying.jl`; the types in `src/types.jl`). Tested in `test/test_lifted.jl` against the copies formed densely from first principles in BigFloat, $`\hat{\mathbf P}_{i} = \tfrac12(\mathbf H_{a}^{\intercal}\hat{\mathbf Q}_{i}\mathbf H_{b} + \mathbf H_{b}^{\intercal}\hat{\mathbf Q}_{i}\mathbf H_{a})`$ with $\mathbf H$ the map from the family's variable to each homogeneous column: the representative, the combine rule and the fixed columns on the tiers' backends, a lift in a Lagrangian (the slot's quadratic and every operation of the families), lifted points, and a randomized campaign (`liftedProbe`); the manual's §6.1 and the notes' §10 ("Lifted copies") describe them. Left: a lift in a Lagrangian with its identities held (the identities are the builder's `Equalities`; W12's builder is where they meet the families), the families in `test_stress.jl`'s Lagrangian campaigns if the probe of their own file is not enough, and complex data, whose copies are improper with the scalars substituted (§5.1) and go through the realified layout as real factor groups on the rows.
5. **W12. Level two, and a lift along given directions, through the dual solve** (**P**; §4.2, §6.6). Level two on W10, at $n$ from 3 to 7 and on the random instances, to $\varepsilon_{\text{gap}}$ of its references; the two checks of D1 as an experiment with results; a builder of the lifted program along given directions; a direction added by `embed` and retired by `retract` within a solve, from the multipliers and wall sources it has.
6. **W13. The rule over variable fields** (**Q**; D4, §5.2): the rule component and its parameter of order $(m + 1)r$, the closure, the eliminations, `TwoPathDavidson`'s rule side, the block plan, the preconditioner, growth and retirement, a rule family's lifted copies and its own `pairings!`; against dense references on the toy's shape.
7. **W14. The dual solve on the iterative methods** (**P**; §6.5): the rest of I2 with T3, T2, T4, I4 with T5, I5 with T6, each hypothesis of the table with its verdict.
8. **W15. The barrier model** (**Q**, **P**; §6.3): its five questions measured where the round's programs make them bite (the corner, level two, a lift along directions), and what else the study finds of the model's part in the dual solve; a default changes on evidence only.
9. **W16. The round's end** (**Q**, **P**). The manual and the notes in step, the mixed-fields mathematics in the supporting material (§4.1, item 7), this plan pruned to what is left; then, after the round's edits, the values of §4.1 and the CI.

**What ends the round**: one test that holds it together.

- Subset sum lifted along given directions, two coordinates and two dense ones, built from Quadratics' families alone, is solved by the dual solve, by the direct methods and by products: the certified bound within $\varepsilon_{\text{gap}}$ of the dense relaxation of the same program and never below the exact optimum, the moment feasible to $\varepsilon_{\text{feas}}$, every certificate at the stops.
- A direction added and retired within one solve ends at the static solves' bounds.
- The same lifted structure over a rule, on the toy's shape, passes its solves, counts and certificates against the dense reference.
- All of it on JLArrays with scalar indexing disabled.

### 4.1 The baseline (**Q**, **P**)

Found on 2026-12-16. Its code error (W4), the addresses (W1) and the records (W3) are done; items 1 to 5 are the values that tests hold and the CI, for after the round's edits; item 6 is W2 and item 7 W16.
CI on pushes and pull requests is green in both repositories; the nightly runs are not, and have not been since at least 2026-12-09, their failures changing as pull requests fixed some and brought others.

1. **Q, the extended tier: a BigFloat result outside its tolerance.** `test/test_lagrangianNeeds.jl:663`, "parallel columns collapse into one: exact columns, exact results" in `Complex{BigFloat}`: the solution's relative error is $5.2\times 10^{-69}$ where the test allows $1.7\times 10^{-74}$. It reproduces on `main`, and first failed in the nightly of 2026-12-14, after PRs #25 to #27.
2. **Q, the nightly on Julia 1.10** was cancelled at the six-hour limit on 2026-12-14 (three hours the night before): the extended tier is split or trimmed there, or its limit raised.
3. **P, the default tier against Quadratics' `main`: a certificate above its bound.** `test/test_dual.jl:1040` and `:1084` (knap6, the bound by products and the carried certificate): `point.correction <= correctionBound(state, point)` reads $3.06\times 10^{-12}$ against $1.33\times 10^{-12}$. It passes against Quadratics at `4177718` (before PR #25) and fails, with the same bits, at `46643dd` (PR #25) and at every merge since. The playground's default tier runs on its own pushes only, so nothing ran it after Quadratics moved. On the round's branch it passes since the dual solve's algebra moved to the families' operations (W9, 2026-12-16), by a move at the rounding level and not by a decision: the bound's margin is still to be derived, or the test set to what it can hold.
4. **P, the extended tier: level two's bound.** `test/test_dual.jl:1695`: the stress test at $n = 3$ ends $2.0\times 10^{-5}$ above $-\tfrac14$ where the test allows $2.5\times 10^{-6}$ and the notes record $2\times 10^{-6}$ to $3\times 10^{-6}$. It has failed at every nightly since its first, 2026-12-13. It is the floor of D1 at another value: to find which change moved it, and to hold the test to what D1 decides.
5. **A run of the playground's tests when Quadratics moves.** A job of Quadratics' CI that runs the playground's default tier against the branch, or the playground's nightly reported where it is seen: item 3 went unseen for three days.
6. **The experiments' pin** was Quadratics at `cb3bd9f` (PR #19), nine pull requests behind `main`; it is `main` since 2026-12-16, the harness's moves recorded in the notes' §9 (W2). The benchmarks against the pinned record are left, and the pin moves once more when the round's pull request is merged (W16).
7. **The mixed-fields mathematics in the supporting material.** The notes hold it since 2026-12-16 (§3, "The mathematics of mixed fields"), moved from the plan as it was; `docs/supportingMaterial.tex` is where the proofs the checks rest on belong (the counts by field, the elimination's improper part).

### 4.2 The hierarchy on subset sum (**P**, with **Q**)

*In this round*, the backend: the identities held exactly (W10), the families of lifted copies (W11), and level two with a lift along given directions through the dual solve (W12), on the dual solve's family protocol (W9).

*The next round*, (2) of the road: the tests of the hierarchy's designs.

1. **The reference study**: what a lift holds. The selective lift along $m$ directions as a dense moment relaxation, by Clarabel through JuMP, in the experiments' environment: `experiments/liftedReference.jl` extended, or a script beside it.
   - Instances: the hierarchy's stress test, random subset-sum and number-partitioning instances at $\kappa = 0.5$ and 1 (design notes §3), a knapsack, at $n$ from 6 to a few tens; exact answers by `subsetSumExact`.
   - Classes of constraints switched on one at a time, as in level two's table: the $(0, c)$ pairings, the $(c, c)$ and $(c, c')$ pairings, the definitions, the identities between variable fields.
   - Directions: the optimum's own (an oracle, the most a choice can gain), the top eigenvectors of the level-one moment's covariance, the lock-in's moment, the coordinates of largest variance, and random ones as the control; $m$ from 1 to 4.
   - Reported: the bound against $m$ for each rule and class, which classes carry the strength, and the values the solver's tests take as constants.
2. **The choice of directions from a level-one solution**, measured against the oracle of step 1: the moment's factor $[\mathbf x\ \hat{\mathbf Y}]$ and its covariance, the lock-in's moment, and the pairings per constraint, point–wall, wall–wall or both (`pairings!` gives both: the first row of $\mathbf P$ and the block below it).
3. **The adaptive loop's policy**, on W12's mechanics: when a direction enters and when one retires (its lifted multipliers staying at zero) or is frozen at its moment's value; warm starts against solves from scratch; a stop on the bound's gain per direction.
4. **Measured**: the selective lift at $n$ of 16 to 64 against exact answers, the solves and seconds against $m$, with the ledger's split between Quadratics' calls and the host's algebra; a report script with one verdict per question, as `dualPolicyReport.jl` gives.

### 4.3 The hierarchy on photonic programs (**Q**, **P**)

(4) and (6) of the road. Two of its steps are in this round, because the backend is not complete without them: the dual solve on the family protocol (W9), with complex and mixed data, rule families and a device; and the rule over variable fields (W13, §5.2), with a rule family's own `pairings!`, from each column's forward port values ($K + 1$ port products) and pixelwise sums per region. The rest waits:

1. **The toy's design program**: a real density, the envelope and its field-side piece (§5.3); level one solved and checked against a dense reference.
2. **The lifted photonic program** along $m$ directions, and the loop of §4.2 on it.
3. **Exact counts beyond `ruleSchurLimit`** (§5.4), and `ShiftInvertDavidson`'s test in the factored regime: which engine factors the realified augmented system with a true inertia, MUMPS on the real form or the package's multifrontal engine (notes §5), decided when a photonic run needs it.
4. **Gila**: a `PortRule` around GilaElectromagnetics' Green function, checked with `checkRule` on a GPU (§6.1).
5. **Schur elimination of a block of auxiliaries** (H2's remainder; notes §3, "Postponed"): in a Lagrangian the block's part moves with the multipliers, so eliminating it is the solve's work, which the direct methods do already.

## 5. Designs for that work

### 5.1 Lifted copies and consistency along directions (H4)

- **The lifted copy of a constraint.** For $`q_{j} = c_{j} + 2\,\mathrm{Re}(\mathbf b_{j}^{\dagger}\mathbf x) - \mathbf x^{\dagger}\mathbf A_{j}\mathbf x`$ and moment columns $\tilde{\mathbf y}^{c} = (t_{c}, \mathbf y^{c})$, $t_{c} = \mathbf x^{\dagger}\mathbf w_{c}$,
  ```math
    \tilde{\mathbf y}^{c\dagger}\tilde{\mathbf A}_{j}\tilde{\mathbf y}^{c'} = c_{j}\,\bar t_{c}t_{c'} + \bar t_{c}\,\mathbf b_{j}^{\dagger}\mathbf y^{c'} + \mathbf y^{c\dagger}\mathbf b_{j}\,t_{c'} - \mathbf y^{c\dagger}\mathbf A_{j}\mathbf y^{c'} .
  ```
  For a pointwise family ($\mathbf A_{j}$ a weight on coordinate $j$) the three kinds of term are a product of two scalars, a product of a scalar with a linear form of a variable field whose vector the representative writes ($`\sum_{j}r_{j}\mathbf b_{j}`$: a product family's written side, its fixed side $\mathbf w_{c}$ on $\mathbf x$ when the scalar is substituted), and a pointwise coupling between the variable fields $c$ and $c'$, a diagonal when $c = c'$. One multiplier per constraint and pairing holds the three together, so it is one family, not three: none of the built-in families is it, and W11 builds it, with the scalars substituted (D2). For complex data a substituted scalar makes a lifted copy improper, $`\bar t_{c}\,\mathbf b_{j}^{\dagger}\mathbf y^{c'}`$ being a product of two linear forms: the mixed-fields machinery's case (notes §3).
- **The built-in level-two families** (`DiagonalFamily`, `DifferenceFamily`, `ProductFamily`, 2026-12-11) are coordinate-structured. Along dense directions the consistency is $\mathbf y^{w} = \mathbf x(\mathbf x^{\dagger}\mathbf w)$, whose `combine!` gives a linear term on $\mathbf y^{w}$ and a rank-two factor group joining $\mathbf x$ to the variable field's scalar, and the relations $`\mathbf w_{a}^{\dagger}\mathbf y^{w_{b}} = \overline{\mathbf w_{b}^{\dagger}\mathbf y^{w_{a}}}`$ between variable fields, which are held exactly (D1, §5.5).
- **The scaling of full level two** (the block plan's border and grouped path, batched coupling launches, the Lagrangian on the block path; notes §6 and §12) binds the subset-sum testbed, with its $n^{3}$ constraints, not selective photonic lifts, which H1 keeps in one block.

### 5.2 The rule over variable fields (H1)

- **The barrier.** The lifted constraints put the rule between blocks: the $(w, w)$ pairings make every $\mathbf y^{w}$ a rule block, and the $(0, w)$ pairings couple it to $\mathbf x$ through the rule. No coupling may join two rule blocks for the direct and Davidson methods (manual §7.2; notes §11, "Closure"), which throw a `RuleCouplingError`; methods that need only products are not restricted, but forgo the rule-side elimination. A `PortRule` has $\mathbf L_{1} = \mathbf I$, so a rule block's coordinates are its pixels, and a block holds one rule term: there are no variable fields.
- **The rule over variable fields** is the notes' postponed "many-to-one (Kronecker) couplings, as rules" (§3). Its *variable fields* $\mathbf x, \mathbf y^{w_{1}}, \dots, \mathbf y^{w_{m}}$ share the rule's pixels; it has ports $\mathbf I_{m+1}\otimes\mathbf L_{j}$ and at pixel $i$ the parameter
  ```math
    \tilde{\boldsymbol\Theta}_{i} = \sum_{j}\boldsymbol\Psi_{j}\otimes\boldsymbol\Theta_{j,i},
  ```
  of order $(m+1)r$, with $\boldsymbol\Theta_{j,i}$ the $r\times r$ parameter of constraint $j$ alone; the objective enters on variable field 0, $\mathbf x$. The homogenizing scalars $\mathbf x^{\dagger}\mathbf w_{c}$ stay on the package side, one per variable field, coupled to the rule's blocks through factor groups.
- **What follows:** every cross term through $\mathbf G_{0}$ is a pixelwise entry of one parameter, so the closure holds as written; `absorb!` writes Schur updates of order $(m+1)r$; `TwoPathDavidson`'s rule side sees $r\to(m+1)r$; and a product applies the rule to the $m + 1$ variable fields, batched. Choosing few directions is what keeps this cheap: the parameter holds $((m+1)r)^{2}$ numbers per pixel.
- **The design** (the group's leaning of 2026-12-15, before any build; taken as the design on 2026-12-16, D4). Eliminations happen only on the package's variables, never inside the rule, so one rule acts on every variable field at once; and a block stays one variable, as in the rest of the block structure. The layout splits into a *rule component* and a *package component*, and within each, every variable field has blocks of its own:
  - The rule component holds a block for each variable field, $\mathbf x$'s first, each over the rule's pixels, and one rule term over all of them, its ports $\mathbf I_{m+1}\otimes\mathbf L_{j}$ acting on each block (port 1 each block's own coordinates): a `RuleTerm` takes a component's blocks where it takes one block now. With the component's blocks adjacent, a port product on every variable field is one batched product on their contiguous rows (FFTs over columns), with no gather.
  - Its parameter is of order $(m + 1)r$ per pixel, a row and a column for each port of each block of the component, stored in full rather than as $\sum_{j}\boldsymbol\Psi_{j}\otimes\boldsymbol\Theta_{j}$: eliminations write updates of no such form, and in full the closure holds as written. The improper part $\mathbf K$ is of the same order.
  - The package component holds the package's variables of each variable field in blocks of their own (its homogenizing scalar, its lifted package variables), coupled to the rule component pointwise and through factor groups, as now.
  - The closure: a component of the package's pointwise part touches one pixel of one rule, now at any block of its rule component (pixel $i$ of each of its blocks is one pixel) and any port, and its elimination writes the parameter's entries at that pixel across the blocks it touches. The realification's rows, a complex pixel's real and imaginary ones, stay inside each block as now.
  - Growth and retirement are the block structure's own: a new variable field enters by `embed`, with a block in each component, the rule term's component and its parameter growing with it; one retires by `retract`, its rows and columns of the parameter leaving with its blocks, and, with values fixed, its cross terms through the rule moved into $\mathbf b$, as `retract` moves the couplings'.
  - Constraints are added within the rule (the group's condition): a new constraint is a family, or instances of one, whose representatives write into the parameter, as families do now (`combineParameters!`), with no change of layout; the lifted pairings of a constraint already there are entries of the same parameter. Only a constraint that needs a port the rule lacks, an operator other than its $\mathbf L_{j}$, amends the rule itself: $r$ grows, and the parameter's order with it.
  - From outside it is one rule; inside, the solve and check machinery needs new internals: a rule term over several blocks wherever the code takes a term's one block (the rule structure, the products, the eliminations, the bordered system, the block plan, which keeps a rule component in one chunk); the per-pixel updates across blocks (`_absorbRealFicPairs!` converts a pixel's real and imaginary rows only); `TwoPathDavidson`'s rule side at order $(m + 1)r$; the preconditioner; and couplings between two blocks of one rule component, which the rule refuses now and could read as its parameter's entries on port 1.
- **With the scalars substituted** (D2) a variable field has no homogenizing scalar among the package's variables: a lifted copy's product of a scalar with a linear form is a factor group on the rule component's blocks, its fixed side $\mathbf w_{c}$ on $\mathbf x$'s block. The package component is then what a program adds of its own.
- **Still open, settled as it is built:** the rule preconditioner at a parameter that couples variable fields, whether the photonic preconditioners extend from $r\times r$ blocks as they stand or need the structure $\sum_{j}\boldsymbol\Psi_{j}\otimes\boldsymbol\Theta_{j}$; and how a lifted family's representatives keep their parameters. In full each would hold $n((m+1)r)^{2}$ numbers for one pair of variable fields, so they want the structured form, one pair's block or $\boldsymbol\Psi\otimes\boldsymbol\Theta$, combined into the full parameter only where the Lagrangian assembles its quadratic (`combineParameters!` across the two kinds). To check when building: the meaning of port 1, `_ruleStructure`'s closure test, and $\mathbf K$ at the same order.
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

### 5.5 A lift's identities, held exactly (D1)

- **Two kinds of redundant direction.** Write $`\hat{\mathbf A}_{k}`$ for a constraint's homogeneous matrix. Along a multiplier direction $\boldsymbol\nu$ with $`\sum_{k}\nu_{k}\hat{\mathbf A}_{k} = 0`$ the dual is constant: dependent constraints, a flat direction, in which a Newton step of least norm does not move. Along one whose combination is a square, positive semidefinite and not zero, the dual never rises and $`\mathbf A_{\boldsymbol\lambda}`$ only leaves the wall: a run-off direction. One exists exactly when no moment is strictly feasible, every feasible moment having the square's range in its kernel, and the infimum along it is the program on that kernel.
- **The principle** (decided). A lifted program is posed on the subspace $\mathcal S$ that its linear identities leave, one coordinate per independent monomial, and an identity has no multiplier: this is facial reduction, done once and exactly, where a square with a multiplier approaches it along a path that never arrives.
- **Identities are the builder's.** The reduction is sound only for an identity that holds exactly at every lifted feasible point: a subspace found numerically could cut feasible points off, and the bound with them. So a lift states its identities with its blocks: the relations between variable fields, $`\mathbf w_{a}^{\dagger}\mathbf y^{w_{b}} = \overline{\mathbf w_{b}^{\dagger}\mathbf y^{w_{a}}}`$ (the duplicates $`y^{i}_{j} = y^{j}_{i}`$ along coordinates), and a base constraint that is linear in the lifted coordinates ($`y^{i}_{i} = x_{i}`$, from $`x_{i}^{2} = x_{i}`$). A linear equality of the original program is one of the same kind, with an offset.
- **Held in place** ((b) of D1, decided). The equalities are a part of the quadratic: columns $\mathbf F$ on their blocks, with offsets $\boldsymbol\varphi$, and $\mathbf F^{\dagger}\mathbf x + \boldsymbol\varphi = 0$.
  - *Built* (2026-12-16; the notes' §2 and §6, "Equalities", and §10, "Equalities: the program on $\mathcal S$"): an equality group is a factor group with a mark and a zero core (`Equalities`), carried by everything that carries a group; a method holds equalities or refuses them; the direct methods hold them, the columns in the bordered system with a zero corner, the certificates on $\mathcal S$ with the equalities' own error beside them. The Lagrangian holds them with its objective: every slot's quadratic has them through its sum, no family writes them, its certificates are stated on $\mathcal S$ (the residuals projected, the correction with the terms that a point off $\mathcal S$ by rounding leaves), its wall sources are kept on the directions, `embed` carries them with their blocks and `retract` drops those that reach a block that leaves.
  - *The dual solve*, built too (**P**; its notes' §3, "A program held to equalities", and §6, "The identities held"): the cap's span, the restoration's step and the wall model's room on $\mathcal S$, and level two of subset sum on its identities, which converges at $n = 3$ where the squares ran off.
  - *Products and the iterative methods*, built too (the notes' §7, "Equalities by products"): the restricted quadratic $`q_{\mathcal S}(\mathbf z) = q(\mathbf x_{0} + \mathbf P\mathbf z) - \sigma\lVert(\mathbf I - \mathbf P)\mathbf z\rVert^{2}`$, an ordinary quadratic on which conjugate gradients, the Lanczos checks, the split certificate and the Hessian's quadrature run unchanged, its parts those of $q$ with the factor columns projected and one correction group on the equalities' columns. A held program through the dual solve by products is left to run (W10).
  - *Left to later:* equalities with a block plan's chunked path (the whole path runs) and on a rule's blocks (W13), and a mixed Lagrangian's equalities, whose quadratics hold them and whose certificates on $\mathcal S$ are not tested; each is refused by name until built.
- **Merged coordinates** ((a) of D1, not taken): the same program on $\mathbf V = \mathbf T\mathbf z$, written by its builder. It needs product families with written sides on scattered coordinates and leaves the solvers as they are; it has no form for dense identities or under H1's layout.
- **A detector of run-off in the dual solve** (built, **P**; its notes' §3, "Run-off"). At a stage's end the multipliers that ran over the stage give a family's candidate direction, and one direct solve tests whether its combination is a negative square on $\mathcal S$; a direction found is noted by its families' names, and an end on the arithmetic's floor is then named for it. The detector never reduces by itself: identities are the builder's. What it leaves: a helper that gives the builder the identity of a direction found (the kernel of its operator on $\mathcal S$, with the linear part's shift) as columns to check and hold, with W12; the test for mixed programs and rule parts.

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
- **Not planned:** $`\lVert\mathbf G_{0}\rVert`$ from the symbol of its circulant embedding, dropped on 2026-11-26 at the group's direction, since it helps only in cases of little interest to the group; a rule's author supplies the norm bounds.

**Solvers.**

- **The energy split of the coupled bordered system** for the Lagrangian's Hessian: with rule parts the direct method takes the solve-based form (`:solve`), which can lose digits along dominant factored directions; the split needs the rule block's energy from the rule's solves, and its cancellation report.
- **Counts from factorizations that perturb pivots**: today they solve but give no count; a recount with a stricter pivot threshold, or the filtered certificate, would give one.
- **A rule block singular at the solve's shift** (notes §11): `DirectSolve` reports the elimination's breakdown as `:singular`, though $\mathbf A$ may be positive definite. A setup at a shift moved by $\sqrt{\varepsilon}$ of the scale with refinement on the true residual, as a factorization that perturbs its pivots gives, or the block's null vectors moved into the border, would solve it.
- **Lanczos's rule rows** are scaled by a constant, $1/\sqrt{\lVert\mathbf R\rVert}$, rather than by the rule's preconditioner: a congruence by the preconditioner would speed `PreconditionedLanczos` and `SplitLanczos` on rules known by their products.

**`ShiftInvertDavidson`** (experimental; notes §11, "The group's call").

- **The factored regime on a real problem** decides whether it stays: two factorizations against `DirectEigen`'s 4 to 25 on the toy, with the augmented system's sparse factorization (§5.4). If it does not hold there, the method goes, its measurements kept in the notes.
- **Across a dual loop:** the shift's factorization (or border) kept while the multipliers move by less than a fraction of the gap.
- **The start's tolerance** is relative to $\lVert\mathbf A\rVert$, loose for graded spectra; one relative to the bottom of the spectrum, or a start that stops once the lowest pair is resolved, would follow the spectrum. On the toy's dual loop 3 of 2592 checks ended above $\lambda_{\min}$, one at a vector whose weight on the rule rows exceeded `ownWeight`, which `TwoPathDavidson` then accepted unverified.
- **On a GPU** MINRES makes four transfers per iteration; a fused reduction of its two column dots would cut the downloads to one.
- **Clusters at the bottom of $\mathbf A$**: a block expansion if a cluster is slow.

**Experiments.**

- **The 2D toy** (`experiments/photonicToy.jl`): a sparse factorization with inertia of the augmented system, preconditioner policies across dual iterations, an integral-equation $`\mathbf G_{0}`$, larger regions.
- **Gila** (§4.3): a `PortRule` around GilaElectromagnetics' Green-function operator (its products and adjoint, and a `portNormBound`), checked with `checkRule` on the GPU. `checkRule`'s coupled checks and the reference rules' factorizations run on the host by design; a rule for production factors on its own device or not at all.

### 6.2 Mixed fields (**Q**; from `mixedFields.md`)

- **$\mathbf J$-copies in `ShiftInvertDavidson`'s projections and the Krylov methods**: their single product would need splitting between the complex blocks and the real ones (notes §11, "J without copies").
- **The real-side route without a factorization.** Each product of $\mathbf S(\sigma)$ needs a solve with the rule block; with MINRES inside (Gila) that is the cost of the route. Whether a package-side variant of `TwoPathDavidson`, the Rayleigh functional of $\mathbf S(\sigma)$ on a real density basis, pays near weakly split pairs is to be measured.
- **What $\mathbf J$ without copies gains on real problems**: it cannot lose, so a measurement, not a decision.
- **A workspace for the realified rule's products and preconditioner**, which allocate their gathers (4% of a MINRES solve at $m = 1600$, more for an FFT rule at $10^{6}$); **block plans' chunk templates** take no phases (correct, slower); and two speed-ups of the phases' per-call work (notes §9).

### 6.3 The barrier model (**Q**; from `barrierModel.md`)

Five questions, each measured on 2026-12-12 and none blocking (notes §10). Their measurements ran on branches that were deleted and are recovered since (W3: the playground's `experiments/README.md`). A study of the model is the last item of this round (W15), on the programs the round builds:

- **Packing's drift** on coupled problems: how often to re-test, and when dissolving pays. No pack formed on any coupled instance, so there was no drift to measure.
- **Which pack to freeze** when the constituents fill the memory: the largest (built) or the one whose constituents' complement has the highest Ritz values. No run filled the memory with constituents.
- **Matching for the indicators**: sorted Ritz values (built) or overlaps; and problems without strict complementarity. The count by sorted values equalled the dense optimum's face in 18 of 28 runs and never exceeded it.
- **The cluster test's resolution**: $`\alpha_{\star}`$ fixed (built) or normalized by the step's coupling $\eta$, which was not formed.
- **Ranking the memory** by products (Ritz values, built) or by energies (solves).

And two findings of this round for the study's list (the playground's notes §5, "The room in a small space", and §6, "The identities held"):

- **The reserve in a small space.** Where the memory is all $d$ directions the dual solve's policy lets the reserve give way to the sources, down to one column (`_wallRoom`), because level two at $n = 3$ on its identities needs five sources of six directions. Quadratics' own rule, `memoryCapacity` at least `wallCapacity` + `reserve`, stands: whether the last column can go too, and what a full model's compaction needs of it, is to audit.
- **Level two's floor at $n = 4$.** On its identities the two instances end `:rounding` $8\times 10^{-9}$ and $1.2\times 10^{-8}$ above their value, at the wall's floor with multipliers of $4\times 10^{2}$ to $3\times 10^{3}$ and eight sources of nine, where $n = 3$ converges to $10^{-11}$: whether that floor is the margin's or the model's.

### 6.4 Block plans (**Q**; from `blockDecomposition.md`)

- **To measure:** a block-structured Lagrangian in a dual loop with a border (a knapsack's capacity across the items; level two under D1); tasks on a larger machine, and on CUDA how far the streams overlap many small chunks and whether batching the chunks of one shape into single launches pays (`blockTasks.jl` with a border).
- **Later:** the iterative methods' use of a plan, each chunk's factorization as a block preconditioner.
- **From the review of PR #26:** `embed` keeps `L.eigenMethod` rather than choosing it again by the embedded structure; fresh allocations and runtime inference cost about a third of a chunk's call at $10^{4}$ chunks; an `:auto` that weighs the method (`DirectEigen` gains from splitting far earlier).

### 6.5 The dual solve on the iterative methods (**P**; from `iterativeDualSolve.md`)

Built and measured: the deflated solves, the split certificate carried from point to point (I1), the half of I2 that refines a correction that matters, T1 and T7 (the playground's notes §5, "Products alone", and §6). All that is left is in this round (W14), on the family protocol (W9). The switches left, each leaving the direct runs bit for bit:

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

Built: the program (`liftedSubsetSum`), its references (`experiments/liftedReference.jl`) and the solve at $n = 3$ and 4, with what they found (the playground's notes §6, "Level two of subset sum"); and, with W10, the program on its identities (`duplicates = :identities`, the default), which converges at $n = 3$ within $3\times 10^{-11}$ of its value and ends within $1.2\times 10^{-8}$ at $n = 4$ (the same notes, "The identities held"). Left, in this round (W12):

- The stress test at $n = 5$ and 7: the bound within $\varepsilon_{\text{gap}}$ of 0 and never below the relaxation's value by more than its tolerance (soundness, level two's value being 0 there).
- Random instances at $n$ from 3 to 7 and $\kappa = 0.5$ and 1: the bound within $\varepsilon_{\text{gap}}$ of the relaxation's value and at least the exact optimum.
- Every certificate at the stops, with the gap's decomposition $`\mathtt D - \mathtt D_{\star}\leq 3(\mathbf R + \delta) + 4\varrho`$ against the relaxation's value.
- Measured: the passes, solve columns, checks and seconds against $n$, with the ledger's split, and against the block plan's paths with a border.

### 6.7 The notes' own lists

The two notes keep lists of what is postponed or open that were never plans, and stay where they are: Quadratics' §3 ("Postponed"), §9 ("Levers measured and not taken, and what is open"), §10 ("Postponed"), §12 (dense parts, the photonic Hessian's open list) and §1 (the verlan question: how far a linear wall-source budget goes before rank is needed); the playground's §8.

## 7. Questions the reviews left open

Answered on 2026-12-16 (§3, "Confirmed"): the names `retract`, `ruleSchurLimit` and `hasImproperPreconditioner` and their defaults stay, as does `WallPolicy.reserve` at 2; the "channels" are renamed (W5), `retract(L)` is tested in full (W7), and the coverage query is built (W6). Two wait:

- **A chunk that `DirectEigen` excludes by its bracket** adds the rank its bracket knew to `coreRank`, none where its compression depends on the shift (PR #28; notes §9, "Mixed chunks").
- **The lock-in's projection regime** (the playground's PR #33; its notes §3): worth building where the corner's restorations cap?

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
