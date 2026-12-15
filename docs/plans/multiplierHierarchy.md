# The multiplier hierarchy: the barriers between the package and it

*Split on 2026-12-14 from the plan of 2026-12-13, "Mixed real and complex quadratics, and the multiplier hierarchy" (its §11), whose first part is `docs/plans/mixedFields.md`; section numbers below refer to that plan.*

*Against PR #25 at head `2df1443`, the evening of 2026-12-13. Status: plan; H3 is built (2026-12-14), and H2 but for Schur elimination (2026-12-15); the rest is not.*

**The name.** The Shor bound is level one: the plain Lagrange dual of the QCQP, which photonic duality bounds already are. The climb above it is the **multiplier hierarchy**: its lifted constraints promote each constraint's Lagrange multiplier from a number to a low-degree polynomial in the field.

- Write $`q_{j}(\mathbf x) = \tilde{\mathbf x}^{\dagger}\tilde{\mathbf A}_{j}\tilde{\mathbf x}`$ homogeneously, $\tilde{\mathbf x} = (1, \mathbf x)$, and lift with moment columns $`\tilde{\mathbf y}^{c} = b_{c}(\mathbf x)\,\tilde{\mathbf x}`$, where $\mathbf b = (1, \mathbf x^{\dagger}\mathbf w_{1}, \dots, \mathbf x^{\dagger}\mathbf w_{m})$ for chosen directions $\mathbf w_{1}, \dots, \mathbf w_{m}$. So $\tilde{\mathbf y}^{0} = \tilde{\mathbf x}$, and the field part of $\tilde{\mathbf y}^{c}$ is $\mathbf y^{w_{c}} = \mathbf x(\mathbf x^{\dagger}\mathbf w_{c})$. The multipliers of $q_{j}$'s lifted copies form a Hermitian matrix $\boldsymbol\Psi_{j}$ of order $m + 1$, and at lifted points
  ```math
    \sum_{c,c'}(\boldsymbol\Psi_{j})_{cc'}\,\tilde{\mathbf y}^{c\dagger}\tilde{\mathbf A}_{j}\tilde{\mathbf y}^{c'} = p_{j}(\mathbf x)\,q_{j}(\mathbf x),\qquad p_{j} = \mathbf b^{\dagger}\boldsymbol\Psi_{j}\mathbf b ,
  ```
  so $\boldsymbol\Psi_{j}$ is the Gram matrix of $q_{j}$'s polynomial multiplier in the basis $\mathbf b$.
- At $m = 0$, $\boldsymbol\Psi_{j}$ is the scalar multiplier and the bound is Shor's. The scattering constraints are equalities, so $\boldsymbol\Psi_{j}$ may be any Hermitian matrix; an inequality would need $\boldsymbol\Psi_{j}\succeq 0$, a sum-of-squares multiplier.
- Verlan's solution-weighted constraints (its eqs. (12)–(13)) are entries of this sum: $`f^{w}_{j} = (\mathbf x^{\dagger}\mathbf w)q_{j}`$, $`f^{w}_{*j} = (\mathbf w^{\dagger}\mathbf x)q_{j}`$ and $`s^{wv}_{j} = (\mathbf x^{\dagger}\mathbf w)(\mathbf v^{\dagger}\mathbf x)q_{j}`$ are the $`(0, w)`$, $`(w, 0)`$ and $`(v, w)`$ pairings, the $`(c, c')`$ pairing being $`\tilde{\mathbf y}^{c\dagger}\tilde{\mathbf A}_{j}\tilde{\mathbf y}^{c'}`$. Moment columns carry Hermitian moments only, so all of them are proper.

**Where it sits.**

- Tightening the Lagrangian dual with constraints implied by the original ones is Shor's own idea, from 1987 on, for polynomial minimization and for quadratic and Boolean quadratic problems (*Cybernetics* 23 (1987) 731–734, doi:10.1007/BF01070233; doi:10.1007/BF00122430).
- Lasserre's hierarchies make it systematic. His comparison of the LP and SDP hierarchies traces the multiply-then-lift idea to Adams and Sherali (1986) and Shor (1987) (*Math. Oper. Res.* 27 (2002)). The multiplier side is the sum-of-squares hierarchy, which Parrilo and Sturmfels credit to Shor and Parrilo (arXiv:math/0103170).
- Affine, then quadratic, functions as multipliers for QCQPs, with most SDP relaxations recovered as duals of the affine case: arXiv:1902.08861 (*J. Global Optim.*, 2022).
- Adaptive selection has a precedent in Molzahn and Hiskens' moment relaxations of optimal power flow, where an iterative heuristic decides where the higher-order constraints go (arXiv:1404.5071).
- What is new here: directions chosen from the dual solution (the walls' variance and lock-in), the dual, matrix-free form with wall sources, and solution-weighted constraints along field directions.

**What is in place.** `embed` grows a Lagrangian with new moments (developer notes §10); the level-two families for subset sum; rule families and port couplings (developer notes §11); factor groups with rows on rule blocks.

**H1. The Green function between blocks.**

- The lifted constraints put the rule between blocks: the $(w, w)$ pairings make every $\mathbf y^{w}$ a rule block, and the $(0, w)$ pairings couple it to $\mathbf x$ through the rule.
- PR #25 rules this out for the direct and Davidson methods: no coupling may join two rule blocks (manual §7.2; developer notes §11, "Closure"), and those methods throw a `RuleCouplingError`. Methods that need only products are not restricted, but they forgo the rule-side elimination. A `PortRule` has $\mathbf L_{1} = \mathbf I$, so a rule block's coordinates are its pixels, and a block holds one rule term: there are no channels.
- **The channelled rule** is developer notes §3's postponed "many-to-one (Kronecker) couplings, as rules" (also `docs/plans/rules.md`). One block $\mathbf V = [\mathbf x\ \mathbf y^{w_{1}}\cdots\mathbf y^{w_{m}}]$, stored pixel-major with $m + 1$ channels, has ports $\mathbf I_{m+1}\otimes\mathbf L_{j}$ and at pixel $i$ the parameter
  ```math
    \tilde{\boldsymbol\Theta}_{i} = \sum_{j}\boldsymbol\Psi_{j}\otimes\boldsymbol\Theta_{j,i},
  ```
  of order $(m+1)r$, with $\boldsymbol\Theta_{j,i}$ the $r\times r$ parameter of constraint $j$ alone; the objective enters on channel 0. The homogenizing scalars $\mathbf x^{\dagger}\mathbf w_{c}$ stay on the package side, one per channel, coupled to the block through factor groups.
- What follows: every cross term through $\mathbf G_{0}$ is a pixelwise entry of one parameter, so the closure holds as written; `absorb!` writes Schur updates of order $(m+1)r$; `TwoPathDavidson`'s rule side sees $r\to(m+1)r$; and a product applies the rule to the $m + 1$ channels, batched.
- To build or check: the meaning of port 1 (a block's own coordinates, now $m + 1$ channels), `_ruleStructure`'s closure test, the improper slot $\mathbf K$ at the same order (§3.7), and the rule preconditioner at a parameter that couples channels (§7).
- Choosing few directions is what keeps this cheap: the parameter holds $((m+1)r)^{2}$ numbers per pixel.

**H2. A Lagrangian grows but never shrinks.**

- `embed` (developer notes §10) places a Lagrangian into a larger layout as new moments enter. Its inverse, the retraction, was postponed (developer notes §3): a sub-quadratic, with a block of auxiliaries fixed or Schur-eliminated.
- An adaptive loop needs both directions: retiring a direction whose lifted multipliers stay at zero, or freezing one at its moment value, keeps $m$ small.
- On the channelled block, retiring a channel deletes its rows and columns of every $\boldsymbol\Psi_{j}$, its homogenizing scalar, and the families written on it; at the Lagrangian, their multipliers and the wall sources' rows go with it.
- Schur elimination keeps counts by Haynsworth's additivity, as `absorb!` does.
- **Built**, the retraction, on 2026-12-15 (developer notes §4, "Retraction", and §10): `retract(q, blocks; at)`, a quadratic on some of its blocks with the others fixed at zero or at a point (their values into $c$, the couplings to them into $\mathbf b$, a group's measurements of them into its offsets), and `retract(L, blocks; …)`, the inverse of `embed`, which drops the families on the blocks that leave with their multipliers and keeps the wall sources' rows on the blocks kept. Retiring a moment's block is extracting the others; freezing it, the same with its objective fixed at its moment value. Schur elimination is not built: in a Lagrangian it is the solve's work, the block's part moving with the multipliers (the notes give the reasons).

**H3. Cross terms per constraint.** Built on 2026-12-14: the family protocol's optional fifth function `pairings!(P, x, Y)` and the Lagrangian's `pairings!(P, L, k, f)`, the point–wall and wall–wall pairings of the moment's columns with each underlying constraint, in closed form for the built-in families and by a scaled polarization of `errors!` otherwise. Its convention, closed forms and precision are in the developer notes (§10, "Pairings per constraint"). What it leaves to the rule families is their own function, from each column's forward port values ($K + 1$ port products) and pixelwise sums per region, as proposed here.

**H4. Consistency along dense directions, and the scaling of full level two.**

- The built-in level-two families (`DiagonalFamily`, `DifferenceFamily`, `ProductFamily`, built 2026-12-11 for subset sum) are coordinate-structured. Lifting along dense directions needs families of one's own: the consistency $\mathbf y^{w} = \mathbf x(\mathbf x^{\dagger}\mathbf w)$, whose `combine!` gives a linear term on $\mathbf y^{w}$ and a rank-two factor group joining $\mathbf x$ to the channel's scalar, and the linear equalities $\mathbf w_{a}^{\dagger}\mathbf y^{w_{b}} = \overline{\mathbf w_{b}^{\dagger}\mathbf y^{w_{a}}}$ between channels. A custom `ConstraintFamily` serves; a built-in one can follow once the form settles.
- The scaling of full level two (the block plan's border and grouped path, batched coupling launches, the Lagrangian on the block path; `docs/plans/blockDecomposition.md`, developer notes §12) binds the subset-sum testbed, with its $n^{3}$ constraints, not selective photonic lifts, which H1 keeps in one block.
