# Mixed real and complex quadratics: plan

*From the discussions of 2026-12-13, against PR #25 (head `ba6dc28`, "Merge the LBLᴴ worker's branch"). Status: stage 1 (§13, tasks 1 to 7), the families and Lagrangians of stage 3 (part of task 9) and stage 4 (task 10) built on 2026-12-14 and described in developer notes §3 and manual §4.6 and §6; the rest is plan. This version is built around the real core agreed later that day (real vectors and algorithms, data in their natural fields), with the questions it then closed (interleaving, natural storage, counts by field, the `form` keyword, $`\mathbf J`$ without copies, the complex relaxation dropped) and the pointwise family across fields (R8, §9). The two designs set aside, complex storage and realification at construction, are summarized in §10. The checks quoted are scratch NumPy runs of the session on dense instances, to be repeated by the package's tests. Its §11, added that evening against PR #25's head `2df1443` (which only made `TwoPathDavidson`'s check from given systems a function of its own), lists the four other barriers between the package and the multiplier hierarchy and records the name adopted for it; it is `docs/plans/multiplierHierarchy.md` since 2026-12-14, when §12 below was added: the design as refined before building, and the tasks.*

Developer notes §3 lists "mixed real and complex blocks" as postponed. This plan covers what it takes. The ground rules are the ones set in the discussion:

- every block has a **field**, $\mathbb R$ or $\mathbb C$, and the variable has one precision, `RealT`;
- a **self block** $(k, k)$ has the field of its block;
- an **off-diagonal block** between a real and a complex block mixes them;
- **the model stays mixed.** Variables, constraints, lifts, data and the user's own code are real or complex as the physics wants; only the algorithm is realified.

## 0. Summary

**One fact drives everything.** On the space of admissible points,

```math
  \mathcal V = \bigoplus_{k}\mathbb F_{k}^{n_{k}},\qquad \langle\mathbf x, \mathbf y\rangle = \mathrm{Re}(\mathbf x^{\dagger}\mathbf y),
```

the operator of a mixed quadratic is **$\mathbb R$-linear, not $\mathbb C$-linear**. With $\boldsymbol\Pi$ the projection that takes the real part on the real blocks, it is $\mathbf A_{\mathcal V} = \boldsymbol\Pi\mathbf A\boldsymbol\Pi$ restricted to $\mathcal V$. As soon as one real coordinate meets one complex coordinate, $`\mathbf A_{\mathcal V}(i\mathbf v)\neq i\,\mathbf A_{\mathcal V}\mathbf v`$. Three consequences follow.

1. **Definiteness, counts and the dual are those of $\mathbf A_{\mathcal V}$**, counted in real dimensions. The all-complex embedding used today is a relaxation of the real variable: its cone of multipliers is smaller and its dual larger (§1.2).
2. **Every coefficient a method forms from inner products must be real** on the real blocks. Complex coefficients on vectors of $\mathcal V$ give false violations (§1.3).
3. **Eliminating a real coordinate into a complex one produces a conjugate-linear (improper) term**, which no complex factorization can hold (§1.4).

**The design: realify the algorithm, not the model.** A mixed quadratic's vectors are real, of order $n_{\mathbb R} = n_{r} + 2n_{z}$, its complex blocks interleaved; its data keep their field. Every algorithm that combines vectors is the Float64 path that every battery of the default tier already runs. Complex arithmetic remains where it belongs:

- in the data: complex parts are stored complex and act on complex views of the interleaved blocks through today's complex machinery, unchanged, so a proper piece (one whose operator commutes with $\mathbf J$, multiplication by $i$) is simply a complex object (§1.6);
- in the user's own code, rules and family callbacks, which read the same views and write their own complex data;
- in the coefficients of every Rayleigh–Ritz, which use $\mathbf J$ without copies (§1.6).

Results stay realified, and a conversion function gives their complex view.

**Why.** A slip in a complex-storage design (a forgotten $\boldsymbol\Pi$, a complex coefficient) gives a plausible wrong number, like the false violation of §1.3. The same slip in a real core puts a complex value where a real one belongs, and fails with an error. The real core also needs less code: the projections and the coefficient helper of the first design go, and the improper part survives only as data (§10).

**Decisions proposed** (§2):

| | decision |
|---|---|
| R1 | A mixed quadratic's vectors are real: `BlockLayout` carries the fields, and complex blocks are interleaved. Pure real and pure complex quadratics are unchanged, bit for bit. |
| R2 | Data keep their field: complex data are stored complex and act on complex views; the `form` keyword makes a complex part proper or improper. The split order is notation only. |
| R3 | Counts carry their field: complex and real dimensions are kept apart, with exact conversions only. |
| R4 | Rules and families get complex views of their blocks, and nothing else: no adapters, no shadows. |
| R5 | Results stay realified; `complexView` and `realified` convert. |
| R6 | Properness is a structural flag; proper pieces are complex objects and run the complex machinery as is. |
| R7 | $\mathbf J$ without copies: Rayleigh–Ritz takes complex coefficients, assembled from forward port values. |
| R8 | A built-in family of pointwise constraints across fields, for the density's perspective envelope. |

**Where the work is.**

| layer | size | kind |
|---|---|---|
| layout, construction, conversions | M | fields, interleaved vectors, natural storage, the `form` keyword, complex views |
| evaluation, products, placement, sums | M | kernels for the parts that span both fields; field-compatible layouts |
| pointwise part | S | mixed components realified per component, with phase normalization of pairs |
| direct methods, block plans | M | mixed chunks realified lazily for the real pipeline; proper chunks complex; counts by field |
| iterative methods, certificates | S | Rayleigh–Ritz from port values |
| rules | M | complex views, the improper part as data, factorizations by properness |
| Lagrangian, walls, barrier model | M | families on complex views, the pointwise family across fields |
| tests | M | an independent mixed reference, the mixed generator, the complex-path oracle |

**The block plan as the division point.** The plan's chunks decide where complex and real direct methods run: a proper chunk runs the complex machinery, every other chunk the real one. In photonics a Lagrangian's slot is one mixed `:whole` chunk, so the complex machinery acts at the rule instead (§4).

**Beyond mixed fields** (`docs/plans/multiplierHierarchy.md`). Four other barriers stand between PR #25 and the multiplier hierarchy, the climb above the Shor bound:

| | barrier | size | kind |
|---|---|---|---|
| H1 | the Green function between blocks | L | a channelled (Kronecker) rule: the lifted fields as channels of one rule block, with per-pixel parameter $\sum_{j}\boldsymbol\Psi_{j}\otimes\boldsymbol\Theta_{j}$ |
| H2 | a Lagrangian grows but never shrinks | M | extracting a sub-quadratic; fixing or Schur-eliminating auxiliaries |
| H3 | no cross terms per constraint | S | an optional family function for point–wall and wall–wall pairings, in closed form: built on 2026-12-14 (`pairings!`, developer notes §10) |
| H4 | consistency along dense directions; the scaling of full level two | S | families of one's own; the scaling is planned in `docs/plans/blockDecomposition.md` |

## 1. The mathematics

### 1.1 The form on $\mathcal V$

Write $\mathbf x = (\mathbf r, \mathbf z)$ for the real and complex blocks.

```math
  q(\mathbf x) = c + 2\,\mathrm{Re}(\mathbf b^{\dagger}\mathbf x) - \mathbf x^{\dagger}\mathbf A\mathbf x
  = c + 2\langle\mathbf b, \mathbf x\rangle - \mathbf r^{\intercal}\mathrm{Re}(\mathbf A_{rr})\mathbf r - 2\,\mathrm{Re}(\mathbf r^{\intercal}\mathbf A_{rz}\mathbf z) - \mathbf z^{\dagger}\mathbf A_{zz}\mathbf z,\qquad \mathbf x\in\mathcal V .
```

Three things are invisible on $\mathcal V$:

- $`\mathrm{Im}\,\mathbf b`$ on the real blocks;
- the imaginary (antisymmetric) part of $\mathbf A_{rr}$;
- the imaginary part of the diagonal's offsets on the real blocks. These move the constant only: $(x - o)^{2}$ with $o$ complex adds $`(\mathrm{Im}\,o)^{2}`$.

The products need one projection: for $\mathbf x\in\mathcal V$,

```math
  \mathbf A_{\mathcal V}\mathbf x = \boldsymbol\Pi\mathbf A\mathbf x:\qquad (\mathbf A_{\mathcal V}\mathbf x)_{r} = \mathrm{Re}(\mathbf A_{rr}\mathbf r + \mathbf A_{rz}\mathbf z),\qquad (\mathbf A_{\mathcal V}\mathbf x)_{z} = \mathbf A_{rz}^{\dagger}\mathbf r + \mathbf A_{zz}\mathbf z,
```

and $\mathbf A_{\mathcal V}$ is self-adjoint for $\langle\cdot,\cdot\rangle$. The adjoint of $\mathbf z\mapsto\mathrm{Re}(\mathbf A_{rz}\mathbf z)$ is $\mathbf r\mapsto\mathbf A_{rz}^{\dagger}\mathbf r$, complex-valued and $\mathbb R$-linear in $\mathbf r$. In the real core this projection is a property of the storage: a part that writes a real block must take the real part, or the write fails (R2).

The realification $\mathbf y\in\mathbb R^{n_{\mathbb R}}$, with $n_{\mathbb R} = n_{r} + 2n_{z}$, is an isometry of $\mathcal V$ onto $\mathbb R^{n_{\mathbb R}}$. The split order $`(\mathbf r, \mathrm{Re}\,\mathbf z, \mathrm{Im}\,\mathbf z)`$ is how to write it on paper; storage and every application use the interleaved order (R1, R2). $\mathbf A_{\mathcal V}$ becomes a real symmetric matrix of order $n_{\mathbb R}$, and every statement below is a statement about it. This is what makes the proofs of `supportingMaterial.tex` (Sylvester, Haynsworth) apply verbatim, and what the real core's algorithms see.

### 1.2 Definiteness, counts and the dual

- **The cone is larger, the dual smaller.** $\mathcal V\subset\mathbb C^{n}$, so $\lambda_{\min}(\mathbf A_{\mathcal V})\geq\lambda_{\min}(\mathbf A)$, and the dual on $\mathcal V$, $\mathtt D_{\mathcal V} = c + \langle\mathbf b, \mathbf A_{\mathcal V}^{-1}\mathbf b\rangle$, is at most the complex one. The check shifted $\mathbf A$ to $\lambda_{\min}(\mathbf A) = -0.103$ with $\lambda_{\min}(\mathbf A_{\mathcal V}) = +0.103$: a multiplier point that the all-complex embedding calls `:violated` is certified on $\mathcal V$. At a common definite point the duals were $3.065$ on $\mathcal V$ against $3.109$ complex. The density treated as complex is therefore a relaxation of the real density: November's reality gap, measured from the dual side.
- **Counts are in real dimensions.** A complex block alone counts each eigenvalue twice (3 complex, 6 realified in the check). A mixed quadratic's `negativeCount`, `InertiaCount` windows, `coreRank` and Haynsworth terms are therefore counted on $\mathbb R^{n_{\mathbb R}}$, and a proper piece inside a mixed quadratic contributes twice its complex count (R3).
- **The stationary point is not the complex one projected.** $\boldsymbol\Pi(\mathbf A^{-1}\mathbf b)$ missed $\mathbf x_{\mathcal V}$ by 12% in the check. A complex solve followed by a projection is wrong, not merely inexact.

### 1.3 Real coefficients, and why the core is real

- **Conjugate gradients and single-vector Lanczos already use real coefficients** ($\lVert\mathbf r\rVert^{2}$, $\mathbf p^{\dagger}\mathbf A\mathbf p$, real $\alpha_{j}$ and $\beta_{j}$). With projected products, conjugate gradients solve $\mathbf A_{\mathcal V}\mathbf x = \mathbf b$ (11 iterations to $2.6\times 10^{-16}$ in the check); without the projection they converge to $\mathbf A^{-1}\mathbf b$, 20% away, with imaginary parts of 0.12 on the real blocks.
- **Everything with a projected matrix needs coefficients that keep the real blocks real**: block Lanczos, SVQB, Rayleigh–Ritz, deflation's coarse matrix, the split certificate's Grams, Davidson's projected problems and the barrier model's pencils. Vectors that are independent over $\mathbb R$ can be dependent over $\mathbb C$: in the check, $[\mathbf e_{r}, \boldsymbol\Pi\mathbf v, \boldsymbol\Pi(i\mathbf v)]$ has a complex Gram matrix of condition $5\times 10^{16}$. On that subspace of $\mathcal V$, complex Rayleigh–Ritz returned $-0.103 = \lambda_{\min}(\mathbf A)$, a false violation, where real Rayleigh–Ritz returned $0.113\geq\lambda_{\min}(\mathbf A_{\mathcal V}) = 0.103$.
- **In a real core this is automatic.** The vectors are real, so every coefficient is real by type: none of these call sites changes, and none can be forgotten. Complex coefficients return only deliberately, through $\boldsymbol\Pi$, where they pay (R7).

### 1.4 Which way an elimination goes

Eliminating the **complex** coordinates onto the real ones gives a real symmetric Schur complement:

```math
  \mathbf S_{r} = \mathbf A_{rr} - \mathrm{Re}\big(\mathbf A_{rz}\mathbf A_{zz}^{-1}\mathbf A_{zr}\big)
```

(to $1.1\times 10^{-16}$ against the realified Schur complement in the check).

Eliminating the **real** ones onto the complex ones does not stay proper. The realified Schur complement on $\mathbf z$ was 1.8 away from the realification of any Hermitian matrix. One coordinate shows why: $`d\,r^{2} + 2r\,\mathrm{Re}(\xi u) + a\lvert u\rvert^{2}`$, minimized over the real $r$, leaves

```math
  \Big(a - \frac{\lvert\xi\rvert^{2}}{2d}\Big)\lvert u\rvert^{2} - \frac{1}{2d}\,\mathrm{Re}\big(\xi^{2}u^{2}\big),
```

because $\mathrm{Re}(w)^{2} = \tfrac12\lvert w\rvert^{2} + \tfrac12\mathrm{Re}(w^{2})$ (checked to the last digit: 1.59595). A real coordinate removes only half the coupling from the proper part and leaves the other half conjugate-linear. At a pixel with port values $\mathbf u\in\mathbb C^{r}$ and a real coordinate coupled through the row $\mathbf h$:

```math
  \Delta\boldsymbol\Theta = -\frac{\mathbf h^{\dagger}\mathbf h}{2d},\qquad \Delta\mathbf K = -\frac{\mathbf h^{\intercal}\mathbf h}{2d},
```

for the widely-linear form $\mathbf u^{\dagger}\boldsymbol\Theta\mathbf u + \mathrm{Re}(\mathbf u^{\intercal}\mathbf K\mathbf u)$, whose operator is $\mathbf R\mathbf u = \boldsymbol\Theta\mathbf u + \bar{\mathbf K}\bar{\mathbf u}$, self-adjoint for $\langle\cdot,\cdot\rangle$ exactly when $\mathbf K^{\intercal} = \mathbf K$.

No coordinate change avoids this: a real variable eliminated into a complex one is conjugate-linear by nature. With complex data stored complex, the result is stored as $(\boldsymbol\Theta, \mathbf K)$, the improper part as data (§3.7); no algorithm sees it, since the vectors are real. It matters only where a complex factorization would take it, at a rule. The eigenpair methods and the solves can avoid that elimination altogether, by Schur factors: each diagonal block factored at its own parameter, the coupling applied by products. Exact counts of the whole operator need one of the two Schur complements, and the complex-onto-real one is real (§8).

### 1.5 Pairs survive realification

A pair coupling with $\xi = \lvert\xi\rvert e^{i\phi}$ becomes real under the unitary change $z_{j}\leftarrow e^{-i\phi}z_{j}$. Each complex coordinate lies in at most one pair, so the phases are independent.

- **Real–complex pair:** $`-2r\lvert\xi\rvert\mathrm{Re}\,z'`$, one real pair plus a free coordinate $`\mathrm{Im}\,z'`$.
- **Complex–complex pair:** $`-2\lvert\xi\rvert(\mathrm{Re}\,z_{i}\mathrm{Re}\,z_{j}' + \mathrm{Im}\,z_{i}\mathrm{Im}\,z_{j}')`$, two real pairs.

Without the phases, realifying a mixed component turns every complex pair in it into a four-coordinate component and sends it to the multifrontal path.

### 1.6 $\mathbf J$ and the realified lens

- **Where $\mathbf J$ breaks.** Complex parts and rules as users write them are proper: a Hermitian part and a $\mathbb C$-linear rule at a Hermitian parameter commute with $\mathbf J$. Only couplings to real blocks, the eliminations through them, and improper parts written on purpose (R2) break $\mathbf J$, and all of them are pointwise. Every expensive operation, a port or operator product, commutes with $\mathbf J$.
- **The lens.** A proper piece is stored complex, so the complex machinery runs on it as is, and its results are exact for the realified operator:
  - a complex $\mathbf L\mathbf D\mathbf L^{\dagger}$ realifies to $\mathbf L_{\mathbb R}\mathbf D_{\mathbb R}\mathbf L_{\mathbb R}^{\intercal}$, so counts double exactly (19 complex, 38 realified in a check) and solves go through the views, with no factor of two in flops or memory;
  - each complex eigenvector $\mathbf v$ gives the realified pair $(\mathbf v, i\mathbf v)$.
- **Near-pairs.** A mixed operator has no $\mathbf J$ and no exact doubling, but a weak density coupling $\varepsilon$ splits each pair of the proper part only at second order.
  - In a scratch check (40 pixels, a random complex symmetric $\mathbf G$), the bottom split was $`2.79\,\varepsilon^{2}`$ from $\varepsilon = 10^{-1}$ to $3\times 10^{-3}$, and the $\mathbf J$-copy of the bottom vector's complex part lay within $`1.2\,\varepsilon`$ of the bottom pair's span.
  - A Kato–Temple margin beats Weyl's only once $\lVert\mathbf r\rVert$ falls below a quarter of the split. This is a property of $\mathbf A_{\mathcal V}$, the same in any design.
- **$\mathbf J$ without copies.** Energies need only forward port values, and a forward port product commutes with $\mathbf J$: $\mathbf L(\mathbf J\mathbf x) = \mathbf J(\mathbf L\mathbf x)$.
  - Rayleigh–Ritz over $`\boldsymbol\Pi(\mathrm{span}_{\mathbb C}\mathbf V)`$, the basis taken with complex coefficients on its complex blocks and real ones on its real blocks, therefore needs only the port values of $\mathbf V$. The space has twice the real dimension of $`\mathrm{span}_{\mathbb R}\mathbf V`$ at no extra Green-function product (the projected matrices agreed with explicit products to $6\times 10^{-16}$).
  - A kept Ritz vector's residual costs one adjoint port product: its forward port values are combinations of those of $\mathbf V$ (checked to $5\times 10^{-14}$).
  - Only a method that needs the product of every basis vector, a Krylov recurrence, pays for a $\mathbf J$-copy. Split the pointwise parameter into its parts that commute and anticommute with $\mathbf J$, $\boldsymbol\Theta = \boldsymbol\Theta_{p} + \boldsymbol\Theta_{i}$ (in complex storage, $\boldsymbol\Theta$ and $\mathbf K$). With $\mathbf a = \mathbf L^{\intercal}\boldsymbol\Theta_{p}\mathbf L\mathbf x$ and $\mathbf b = \mathbf L^{\intercal}\boldsymbol\Theta_{i}\mathbf L\mathbf x$, $\mathbf R\mathbf x = \mathbf a + \mathbf b$ and $\mathbf R(\mathbf J\mathbf x) = \mathbf J(\mathbf a - \mathbf b)$ (checked to $5\times 10^{-13}$). The copy shares the forward product: three port products per pair instead of four, two at a proper parameter.
- **The real side zooms in on a near-pair.** Eliminating the proper block onto the real side (real symmetric, §1.4) touches the complex block only through complex solves, which commute with $\mathbf J$. A weakly split pair lives mostly on the complex block: its weight on the real side is $O(\varepsilon^{2})$, like its split, so in the Schur complement $\mathbf S(\sigma)$ the pair is well separated. In the toy, with $\sigma$ a tenth of the split below the bottom, the pair's relative gap (split over spectral width) was $2.0\times 10^{-6}$ in $\mathbf A_{\mathcal V}$ and $0.375$ in $\mathbf S(\sigma)$ at $\varepsilon = 10^{-2}$; it stayed $0.375$ at $\varepsilon = 10^{-1}$ and $10^{-3}$.

## 2. Decisions

**R1. A mixed quadratic's vectors are real.**

- `BlockLayout(sizes; fields)` records each block's field. A complex block of $n_{k}$ coordinates occupies $2n_{k}$ real entries of every vector, interleaved: the real and imaginary parts of each coordinate side by side. Interleaving is decided. A pixel's coordinates stay contiguous, and the block reads as complex through `reinterpret`, with no copy (§3.5).
- A mixed quadratic's vectors are `RealT` arrays of length $n_{\mathbb R}$, whatever the field of its data (R2), and `blockRange` gives real ranges.
- Pure real quadratics are unchanged. Pure complex quadratics stay `Quadratic{Complex{RealT}}` on today's complex path, bit for bit.
- The model stays mixed (ground rules): which blocks, constraints and lifts are complex is the user's choice. Lifted auxiliaries enter as real or complex blocks (`embed` with fields), and a complex lift with Hermitian moments costs the same reals once interleaved.

**R2. Data keep their field.** Each part is stored as given, in its natural field, and acts on the vector through views.

- **Complex data are stored complex** and applied, by today's complex machinery, to the complex view of the blocks they act on. On the interleaved entries a proper matrix $\mathbf M$ acts as
  ```math
    \mathrm{Re}\,\mathbf M\otimes\mathbf I_{2} + \mathrm{Im}\,\mathbf M\otimes\mathbf J_{2},\qquad \mathbf J_{2} = \begin{bmatrix}0 & -1\\ 1 & 0\end{bmatrix},
  ```
  which is $\mathbf M$ acting on the view, so no realified copy is ever formed. The split order of §1.1 is notation only. A realified matrix exists only inside a real factorization of a mixed component or chunk (§3.3–3.4), built in the same interleaved order, which also hands a sparse factorization each complex entry as one local $2\times 2$ block.
- **The `form` keyword** (`:proper`, the default, or `:improper`) says what complex data are:
  - a matrix $\mathbf M$ as the Hermitian form $\mathbf z^{\dagger}\mathbf M\mathbf z$, or as $\mathrm{Re}(\mathbf z^{\intercal}\mathbf M\mathbf z)$ with $\mathbf M$ complex symmetric, whose operator $\mathbf z\mapsto\bar{\mathbf M}\bar{\mathbf z}$ acts on the interleaved entries as $`\mathrm{Re}\,\mathbf M\otimes\mathbf Z_{2} - \mathrm{Im}\,\mathbf M\otimes\mathbf X_{2}`$ ($\mathbf Z_{2} = \mathrm{diag}(1, -1)$, $\mathbf X_{2}$ the swap);
  - a rule as $\mathbb C$-linear, or as conjugate-linear ($\mathbf z\mapsto\mathbf M\bar{\mathbf z}$).

  It sets the properness flag (R6). Improper data go to the improper slot of their part: a port parameter's $\mathbf K$ beside its $\boldsymbol\Theta$ (§3.7).
- **Diagonals** are real: a real value on a complex coordinate weights $\lvert z\rvert^{2}$ and scales both of its entries. Offsets and linear terms are stored interleaved, like vectors.
- **Factor groups.** A group on complex blocks stays complex, rank $r$, in every product. A group whose support spans both fields is stored complex and writes the real part on its real rows (§1.1's $\boldsymbol\Pi$). Its $2r$ realified columns $`[\mathbf U_{\mathbb R}, (i\mathbf U)_{\mathbb R}]`$ appear only in the bordered system of a mixed chunk, where they are its true real rank on $\mathcal V$. Real vectors of $\mathcal V$ (wall sources, fields) are real groups, rank one each.
- **Pointwise couplings.** A complex–complex value $\xi$ acts on the views. A real–complex value acts as $\mathrm{Re}(\xi z)$ on the real side and $\bar\xi r$ on the complex side. Realified $2\times 2$ and $1\times 2$ blocks appear only in a mixed component's factorization, phase-normalized where they form pairs (§1.5).
- **Rule terms.** The rule's port parameter stays complex: $\boldsymbol\Theta$ Hermitian per pixel, and $\mathbf K$ complex symmetric where it is improper. A real block's coupling to a port is a real–complex coupling, as above.
- **Validation.** Real blocks take real data; complex data are checked against their form (real diagonal values and Hermitian cores and parameters for `:proper`, complex symmetric data for `:improper`). `_quadraticParts` refuses otherwise with an `ArgumentError` that names the block and the part.
- **Types.** A part's field may differ from the vectors': real parts are real, and complex parts and parts that span both fields are complex. How the types carry it is the implementation's choice (§7).

**R3. Counts carry their field.**

- A count in complex dimensions and a count in real dimensions are different quantities, and every result says which. Pure complex quadratics and proper pieces count in complex dimensions; mixed quadratics count in real dimensions.
- The only conversions are exact. A proper piece's real count is twice its complex count (the lens), and Haynsworth composes the two kinds without mixing them: $`\mathrm{In}(\mathbf A_{\mathcal V} - \sigma) = 2\,\mathrm{In}_{\mathbb C}(\mathbf R - \sigma) + \mathrm{In}(\mathbf S(\sigma))`$ (§8).
- Kept apart, they keep guarantees checkable: a proper part contributes an even real count, and a count assembled across the lens records what came from each side.
- `SolveResult`, `EigenResult`, `InertiaCount` and `ruleInertia` carry the field. Pure complex quadratics count as today, bit for bit.

**R4. Complex views, and nothing else.** The conversion the package owes users is that their complex code runs unchanged. With interleaved vectors and natural storage, rules and families need no adapter and no shadow: a complex block of $\mathbf x$ or $\hat{\mathbf Y}$ reads as complex through `reinterpret`, with no copy, and their data are already complex.

- **Rules.** `applyOperator!`, `applyPort!` and `applyPortAdjoint!` receive complex views and run as written. `operatorDiagonal`, `portDiagonal`, `portColumnNorms`, `portNormBound`, `operatorNormBound`, `rulePreconditioner` and `ruleWitnesses` keep their complex meaning, since the parameters they serve are complex; a complex witness $\mathbf v$ brings $i\mathbf v$ along through R7. The rule's factorization is called at a proper parameter only (R6). A rule declared `form = :improper` is conjugate-linear, and its products conjugate on the way in.
- **Families.** `errors!` and `crossPairings!` read complex views of the rows of $\mathbf x$ and $\hat{\mathbf Y}$ on the family's blocks; `update!` and `combine!` write complex data into complex parts, as they do today. The built-in families and the pointwise family of R8 do the same.
- **Parts that span both fields** are converted by the package's own kernels at the block boundary (R2): the real part on real rows, a zero imaginary part read from real ones.

**R5. Results stay realified; conversions are functions.**

- Solutions, eigenvectors, fields, wall directions and moments are returned in the realified layout. `complexView(q, x)` (proposed) gives the complex blocks as complex arrays, and `realified(q, z)` maps back.
- Public entry points take realified arrays. A complex array passed where a real one belongs fails with an error, never with a wrong number.
- A mixed moment carries a pseudo-covariance ($\mathrm E[\mathbf z\mathbf z^{\intercal}]$ in complex terms) beside the covariance, and its complex view returns both: the pseudo-covariance is what a real density adds and the complex relaxation discards.

**R6. Properness is structural, and proper pieces are complex objects.**

- Every part and every rule parameter carries a flag: proper when its operator commutes with $\mathbf J$. Construction sets it from the data and the `form` keyword. A coupling to a real block, `absorb!` eliminating real coordinates into complex ports (it writes $\mathbf K$), and improper data clear it. It is never a numerical test.
- A proper piece is stored complex, so the complex machinery runs on it as is: the realified lens (§1.6) is the default, not a mechanism.
- Where it acts: a proper chunk of a package-only quadratic runs today's complex direct methods (§4). In photonics the slot is one mixed chunk, so it acts at the rule: its factorization and preconditioner at its own parameter, which is proper, by the Schur-factor route of §3.7, and its counts through Haynsworth (§8).

**R7. $\mathbf J$ without copies.**

- Every Rayleigh–Ritz takes complex coefficients on the complex blocks and real ones on the real blocks: it projects onto $`\boldsymbol\Pi(\mathrm{span}_{\mathbb C}\mathbf V)`$. Its matrix is assembled from energies, which need only the forward port values of $\mathbf V$, and those commute with $\mathbf J$ (§1.6).
  - The space doubles at no Green-function cost. Adjoints are spent only on the residuals of the Ritz vectors kept, one each, as now.
  - This covers the Davidson-type methods (`TwoPathDavidson`, `ShiftInvertDavidson`'s projections) and any other Rayleigh–Ritz on the operator. By Courant–Fischer it is never worse than the real span.
- Krylov-type methods need the product of every basis vector, so there a $\mathbf J$-copy is explicit: one adjoint port product, three port products per pair instead of four, two at a proper parameter. The split certificate's cluster carries one near a weakly split pair.
- Near a weakly split pair, the Schur complement onto the real side separates the pair outright (§1.6, §8).

**R8. Pointwise families across fields.** The constraint type that motivated mixed fields (§9).

- A built-in family (`PointwiseFamily`, proposed) of $n$ constraints, constraint $i$ supported on pixel $i$ of each of its blocks, real or complex: $q_{i} = c_{i} + 2\mathbf b_{i}^{\intercal}\mathbf u_{i} - \mathbf u_{i}^{\intercal}\mathbf A_{i}\mathbf u_{i}$ on the pixel's coordinates $\mathbf u_{i}$. Its data are stored in their natural fields and read by `form`.
- Its representative is a pointwise part (diagonals and couplings at each pixel), so the direct methods factor it by components; `errors!` and `crossPairings!` have closed forms per pixel.
- Placed on a rule's ports instead of a block, the same family states constraints on the field at each pixel (§9).

## 3. Changes by layer

### 3.1 Layout, types and construction (`src/types.jl`, `src/blocks.jl`, `src/quadratic.jl`)

- **`BlockLayout`** gains `fields`, with offsets counted in real entries. The fields are part of the structure, compared by `_pattern`, a `SumPlan` and a `BlockPlan`.
- **Accessors:** `blockField(q, k)`, `isMixed(q)`, and the complex size of a complex block.
- **Constructors** take parts in their natural fields with the `form` keyword (R2), store them as given, and set the properness flags (R6). `_quadraticParts` validates.
- **`_completeSquares`** runs on the groups of one field as today. For a group spanning both fields the shift must keep $\mathbf b' = \mathbf b - \mathbf U\mathbf C\mathbf t$ in $\mathcal V$, a least-squares problem over $\mathbb R$; the first version skips the completion for such groups, as `completeSquares = false` does, and says so in the docstring.
- **`_asEltype`, `copy`, `adapt`, `show`** carry the fields and each part's own type; `show` reports $n_{r}$, $n_{z}$ and $n_{\mathbb R}$.

### 3.2 Evaluation, products, placement and sums (`src/quadratic.jl`, `src/placement.jl`)

- **Parts of one field run today's code:** real parts on real blocks, complex parts on the complex views of complex blocks.
- **Parts that span both fields get kernels of their own:** they read a real block with a zero imaginary part and write the real part on real rows. These are the only new kernels, and a missing real part fails, since a complex value with a nonzero imaginary part cannot be written into a real array.
- `place`, `weightedSum`, `embed`, `_checkDestination` and `_patternTypes` require layouts whose fields agree, and placing a part keeps its field.
- `embed` takes fields for its new blocks, so auxiliaries enter real or complex as the model wants (R1).

### 3.3 The pointwise part (`src/pointwise.jl`)

- **Components of one field factor as today:** real ones by the real code, complex ones by the complex code (the closed-form pairs `_pairEigen` and `_eigen2`, and the multifrontal $\mathbf L\mathbf B\mathbf L^{\dagger}$).
- **A mixed component is realified**, in interleaved order and phase-normalized (§1.5), and factored by the real code. Its count is in real dimensions.

### 3.4 Direct methods and block plans (`src/solve/`, `src/blockPlan.jl`)

- `BlockPlan` classifies chunks as proper or not, from the flags.
- A proper chunk runs today's complex pipeline as is. Its counts stay in complex dimensions and compose doubled (R3).
- A mixed chunk is realified lazily into the factorization's own storage, interleaved: its structure once per plan, its values at each call. Complex groups enter it as their $2r$ realified columns. The real pipeline (factor basis, compression, bordered system, counts, bisection, inverse iteration, refinement) then runs unchanged.
- `certificates(L, k; refine = true)` solves once more in twice the precision: the pure-Julia Double64 pipeline on the real system, which it already supports.

### 3.5 Linear algebra, devices, workspaces (`src/linalg/`, `src/workspace.jl`)

- No change to the Rust bridge or to the backends' routines.
- New view helpers: complex views of interleaved blocks through `reinterpret`, which CUDA and JLArrays support for contiguous arrays, and their inverse.
- Views are zero-copy. An external library that needs aligned complex arrays, such as an FFT plan made on aligned buffers, gets a copy where a block starts at an odd real offset; embedding rules copy into their own buffers anyway.
- Workspaces gain real roles for the realified setups of mixed chunks, keyed by element type as every role is.

### 3.6 Iterative methods and certificates (`src/solve/iterative.jl`, `src/splitCertificate.jl`, `src/certificate.jl`, `src/solve/hessian.jl`)

- The real algorithms stay as they are: conjugate gradients, deflation, Lanczos and `PreconditionedLanczos`, the split certificate and `CarriedSplit`, `filteredCertificate` (the real case's Kuczyński–Woźniakowski bound, with dimension $n_{\mathbb R}$) and the Hessian's quadrature.
- Rayleigh–Ritz from port values (R7): the projected matrices are assembled from energies over $`\boldsymbol\Pi(\mathrm{span}_{\mathbb C}\mathbf V)`$. The Krylov-type methods carry an explicit $\mathbf J$-copy where a cluster needs one.

### 3.7 Rule parts (`src/rules/`)

- **Parameters.** `PortParameter` and `DiagonalParameter` stay complex on complex blocks: $\boldsymbol\Theta$ Hermitian per pixel, and an improper part $\mathbf K$ (complex symmetric per pixel; absent by default, so that today's code runs unchanged) written by `absorb!` and by `form = :improper` data. The package's port product applies $\boldsymbol\Theta\circ\mathbf L\mathbf x + \bar{\mathbf K}\circ\overline{\mathbf L\mathbf x}$ to the port values it computes anyway.
- **Absorption.** `absorb!` and `_reducedParameter` write the Schur update of §1.4: $\Delta\boldsymbol\Theta$ into $\boldsymbol\Theta$, and $\Delta\mathbf K$ into $\mathbf K$ when real coordinates are eliminated into complex ports. The flag records it (R6).
- **Factorizations by properness.**
  - At a proper parameter the rule's complex factorization serves as is; `ruleInertia` reports its complex count (R3).
  - At an improper parameter a factorization serves only if the rule declares a realified one, as FDFD's real augmented system can (§8). Otherwise MINRES takes the rule's place, or the method uses Schur factors.
- **Schur factors.** The eigenpair methods and the solves factor the rule at its own proper parameter and the package side by its direct method, and couple them by products, so the rule's complex factorization stays in use. Of the two whole Schur complements, $\mathbf T(\sigma) = \mathbf A_{xx} - \sigma - \mathbf C(\mathbf Q - \sigma)^{-1}\mathbf C^{\dagger}$ on the rule block is improper, and $\mathbf S(\sigma) = \mathbf Q - \sigma - \mathbf C^{\dagger}(\mathbf A_{xx} - \sigma)^{-1}\mathbf C$ on the density is real but dense; they are each other's Woodbury capacitance. Counts go through $\mathbf S(\sigma)$ (§8).
- **MINRES** gets the rule's preconditioner at $\boldsymbol\Theta$, the proper part of an improper parameter, which is admissible. Its cost near the wall is open (§7).
- **`TwoPathDavidson`** runs its real algorithm. Its projected problem $g(\sigma)$ is taken over $`\boldsymbol\Pi(\mathrm{span}_{\mathbb C}\mathbf V)`$ from port values (R7). Path 2 (`:blockwise`) works at the rule's own parameter, which is proper, so the complex preconditioner serves as is. Path 1 (`:reduced`) passes $\boldsymbol\Theta$ of $\boldsymbol\vartheta_{\text{eff}}$.
- **`ShiftInvertDavidson`** expands through the Schur-factor factorization, with its projections from port values. Its exact route at $\boldsymbol\vartheta_{\text{eff}}$ is open only to a rule with a realified factorization.
- **`checkRule`** runs on complex views: self-adjointness in the real inner product, real-to-real on real blocks, the improper part's symmetry, and the conjugation of a rule declared improper.

### 3.8 The Lagrangian (`src/qcqp/`)

- Families write complex data into complex parts and read complex views, as today (R4). A `DifferenceFamily` between a real and a complex coordinate is a part that spans both fields (§3.2).
- The pointwise family across fields (R8) is new (§9).
- Slots, walls and the barrier model run as for any real Lagrangian:
  - wall directions are real vectors of $\mathcal V$ (`addWallSource!`, `wallDirection`);
  - `recombineWallSources!` takes a real $\mathbf T$;
  - Grams and pencils are real;
  - `_patakiRank` already picks the real bound $p(p + 1)/2\leq m + 1$ from the element type.
- The moment's complex view returns covariance and pseudo-covariance (R5).

### 3.9 What does not change

- Pure real and pure complex quadratics, bit for bit.
- The Rust bridge, the faer and LAPACK routines, the multifrontal factorization and the dense eigensolvers.
- The complex machinery on complex data: parts, rules and families run on complex views as written.
- The algorithms on a mixed quadratic's vectors: they are the real path, with complex coefficients only in Rayleigh–Ritz (R7).

## 4. The block plan as the division point

- The plan's chunks decide where the complex and the real direct methods run. A proper chunk runs the complex machinery as is; a mixed chunk is realified lazily for the real one; counts compose by field, the proper chunks' doubled.
- Two features of PR #25 keep the plan from dividing the photonic case:
  - **a Lagrangian's evaluation slots solve on `:whole`** (their Hessian and checks read the whole setup's bordered system; the energy split by chunks is listed as open in developer notes §6);
  - **a quadratic with rule parts is refused `:blocks`.**

  The density and the rule therefore form one mixed chunk, and the complex machinery acts at the rule (R6, §3.7), not through the plan.
- Holding a plan in the Lagrangian, with the energy split by chunks, would bring proper chunks to package-only Lagrangians (subset sum with complex auxiliaries, say). It is independent of this plan.

## 5. Tests and references

- **Two dense references**, both built by loops in BigFloat:
  - `denseHomogeneous(q)` extended to read complex parts through their realification: it checks the solvers;
  - `denseMixed(data)` (proposed), the realified homogeneous matrix built from the mixed data before construction, both forms included: it checks storage, views and the kernels for parts that span both fields, independently of the code under test.
- **The complex-path oracle.** A pure complex quadratic with its vectors realified and run on the real core must give every eigenvalue twice, every count doubled, and the same solves through the views, against today's complex path.
- **The lens and $\mathbf J$.**
  - Haynsworth through the lens, $`2\,\mathrm{In}_{\mathbb C}(\mathbf R - \sigma) + \mathrm{In}(\mathbf S(\sigma))`$, against the realified count, at shifts across the spectrum.
  - Rayleigh–Ritz from port values against explicit products, and a kept vector's residual from one adjoint (R7).
- **The stress generator** (`stressQuadratic`) draws fields per block, with real–complex pairs, groups across fields, improper pointwise data and pointwise families across fields.
- **Batteries.** One new file, `test_mixed.jl`, loops over `BACKENDS` with real vector element types.
  - Mixed quadratics have real vectors, so the default tier's ComplexF64 run does not apply. The default tier runs them on the CPU, and the extended tier adds JLArrays.
  - It covers construction and validation with both forms, the views and conversions, the kernels for parts that span both fields, both solve methods, every eigen method, proper and mixed chunks with counts by field, and a Lagrangian with a real density, a complex rule and the pointwise family across fields.
  - It runs the false-violation case of §1.3 as a regression.
- **The rule conformance kit** gains a mixed case: a complex `DensePortRule` on complex views, with a real package block on its ports, checked against `denseMixed`, and an improper one.
- **Bit-identity** for one-field quadratics, recorded in developer notes §9.

## 6. Order of work

Each stage leaves the package releasable, with one-field quadratics bit for bit.

1. **Layout, storage and conversions** (§3.1–3.2): fields, interleaved vectors, natural storage with the `form` keyword, the views, the kernels for parts that span both fields, and both references. A mixed quadratic then evaluates and solves by products.
2. **Direct methods** (§3.3–3.4): mixed components and mixed chunks realified lazily, proper chunks complex, counts by field. This gives the exact references for everything else on mixed problems.
3. **Rules and families on complex views** (§3.7–3.8), with the improper part as data and the conformance case. The photonic toy of developer notes §12 then runs with a genuinely real density, by products: MINRES, `TwoPathDavidson`, the split certificate. Built on 2026-12-14 (§13, §14).
4. **The pointwise family across fields** (R8, §9): the density's envelope on the photonic toy, exact for the first time.
5. **The lens at the rule and $\mathbf J$ without copies** (R6, R7): Haynsworth counts by field, Rayleigh–Ritz from port values. The rule's own factorization at proper parameters, its counts doubled, came with stage 3 (§14).
6. **Exact counts for FDFD rules**: the augmented system on the real form, with MUMPS (§8).
7. **Measured options**: the real-side route near weakly split pairs, and the preconditioner at improper parameters.

The hierarchy's barriers (`docs/plans/multiplierHierarchy.md`) form a second track, independent of the stages above except where noted.

8. **Cross terms per constraint** (H3): small and independent, and the first one needed, since the playground's lock-in experiments on subset sum can use it at once. Built on 2026-12-14 (`pairings!`; developer notes §10, "Pairings per constraint"), the pointwise family's closed form with it.
9. **Shrinking** (H2): extracting a sub-quadratic, fixing and Schur-eliminating auxiliaries, and the Lagrangian's inverse of `embed`.
10. **The channelled rule** (H1), after stage 3, with the improper slot $\mathbf K$ in its parameter from the start.
11. **Consistency along dense directions** (H4), on the channelled block. The scaling of full level two follows `docs/plans/blockDecomposition.md`.

## 7. Open questions

- **How the types carry a part's field.** Per-part element types (real parts real, complex parts complex), or complex data held in interleaved real arrays and reinterpreted, the same bytes. The second keeps one storage type per quadratic; the first keeps today's complex arrays as they are.
- **MINRES at an improper parameter** (answered 2026-12-14). A preconditioner built at $\boldsymbol\Theta$ ignores $\mathbf K$: measured on the photonic shape, a spectral one took 9 to 26 iterations near the wall where the one at the improper parameter took 1 or 2, while a diagonal one took about as many either way. `rulePreconditioner` takes an `ImproperParameter` where `hasImproperPreconditioner` says so (developer notes §11).
- **The real-side route without a factorization.** Each product of $\mathbf S(\sigma)$ needs a solve with the rule block. With a factorization (FDFD, or a proper complex one) that is cheap; with MINRES inside (Gila) it is the cost of the route. Whether a package-side variant of `TwoPathDavidson`, the Rayleigh functional of $\mathbf S(\sigma)$ on a real density basis, pays near weakly split pairs is to be measured.
- **What $\mathbf J$ without copies gains** on real problems: it cannot lose (R7), so this is a measurement, not a decision.
- **The envelope's bound $M_{i}$** for RF problems (§9).
- **The rule preconditioner at a channelled parameter** (H1). Its per-pixel blocks, of order $(m+1)r$, couple the channels. Whether the photonic preconditioners extend from $r\times r$ blocks as they stand, or need the structure $\sum_{j}\boldsymbol\Psi_{j}\otimes\boldsymbol\Theta_{j}$, is to be checked.
- **Which pairings select directions** (H3): point–wall, wall–wall or both, to be measured in the playground; `pairings!` gives both (P's first row and the block below it), so the measurement fixes the selection, not the interface.

Closed later on 2026-12-13: interleaving (R1); natural storage, with the split order as notation only (R2); counts by field (R3); the `form` keyword for improper data (R2); $\mathbf J$ without copies (R7); the complex relaxation, dropped (§8); and, that evening, the name of the hierarchy (`docs/plans/multiplierHierarchy.md`).

## 8. Counts for photonic rules

The rules are $\mathbf X^{-1} - \mathbf G$ or $\mathbf I - \mathbf X\mathbf G$ with $\mathbf X$ diagonal and $\mathbf G = \mathbf P^{\intercal}\mathbf F^{\dagger}\boldsymbol\Lambda\mathbf F\mathbf P$ (discussion of 2026-12-13).

**What the two diagonals give.**

- They do not determine the inertia: an operator diagonal in the pixel basis plus one diagonal in the Fourier basis is a discrete Schrödinger operator, whose bottom eigenvalue is not a function of the two diagonals.
- They give the bulk count, by Szegő and the generalized locally Toeplitz theory: the fraction of $(x, \theta)$ where $\kappa(x, \theta) = \boldsymbol\Phi(\theta)^{\dagger}\boldsymbol\Theta(x)\boldsymbol\Phi(\theta)$ lies below $\sigma$, to $o(n)$. That is not the edge a definiteness check needs.
- They give a certified one-sided test. A constant $\mathbf E$ with $c\leq 0$ and a symbol $a + 2\mathrm{Re}(b\lambda(\theta)) + c\lvert\lambda(\theta)\rvert^{2}\geq 0$ gives $i_{-}(\mathbf R)\leq\sum_{x}i_{-}(\boldsymbol\Theta(x) - \mathbf E)$. On a 1D toy (128-pixel box, 40-pixel region, lossy Helmholtz symbol) it certified uniform and near-uniform parameters, and failed at 10–20% spatial variation where $\lambda_{\min}(\mathbf R)$ was still 0.46: a cheap pre-check away from the wall, not a count at it.

**Through the lens.** With the rule factored at its own, proper, parameter, Haynsworth on the rule block gives

```math
  \mathrm{In}(\mathbf A_{\mathcal V} - \sigma) = 2\,\mathrm{In}_{\mathbb C}(\mathbf R - \sigma) + \mathrm{In}(\mathbf S(\sigma)),
```

with $\mathbf S(\sigma)$ the Schur complement on the density, real symmetric because the elimination is complex onto real (§1.4), and the two counts in their own fields (R3). The identity held at all 60 shifts tried across the toy's spectrum, at three coupling strengths, with the rule block's real count always even.

- $\mathbf S(\sigma)$ is dense on the density. It is factored when the real side is small, and certified by products otherwise; each product is a forward port product, a solve with the rule's factorization and an adjoint port product.
- Near a weakly split pair the route also separates the pair (§1.6): relative gap $2.0\times 10^{-6}$ in $\mathbf A_{\mathcal V}$ against $0.375$ in $\mathbf S(\sigma)$ in the toy.

**The complex relaxation is dropped.** Treating the density as complex certifies $\mathbf A_{\mathcal V}\succeq\sigma$ only where the all-complex $\mathbf A$ is definite: Cauchy interlacing gives $`2\,i_{-}(\mathbf A - \sigma) - n_{r}\leq i_{-}(\mathbf A_{\mathcal V} - \sigma)\leq 2\,i_{-}(\mathbf A - \sigma)`$, with no violation in 3900 random shifts of 300 instances.

- The lens route certifies wherever $\mathbf A_{\mathcal V}\succ\sigma$ (there $\mathbf R - \sigma\succ 0$ and $\mathbf S(\sigma)\succ 0$), so wherever the relaxation does, and also in the region the mixed treatment gains, where the dual's optimum lies and the relaxation fails.
- Without a factorization neither route counts, and product certificates on $\mathbf A_{\mathcal V}$ are at least as strong as on $\mathbf A$, since $\lambda_{\min}(\mathbf A_{\mathcal V})\geq\lambda_{\min}(\mathbf A)$.
- The relaxation's dual stays a diagnostic of the reality gap, built as a pure complex quadratic from the same data; it needs no function of its own.

**Exact counts for FDFD rules.**

- They come from the augmented system of developer notes §12 when $\boldsymbol\Lambda^{-1}$ is a trigonometric polynomial (an FDFD Green function, the inverse of a stencil). There $\mathbf F^{\dagger}\boldsymbol\Lambda^{-1}\mathbf F$ is sparse, $\mathbf P$ an incidence block and $\mathbf X$ diagonal, so one sparse factorization counts exactly.
- With a real density, the density is extra sparse unknowns and the system is realified, still sparse and interleaved: this is a rule's realified factorization (§3.7), and it counts $\mathbf A_{\mathcal V}$ whole, with no dense $\mathbf S(\sigma)$.
- It needs a sparse indefinite factorization that reports a true inertia. §12 of the notes names the multifrontal engine of their §5 and "MUMPS on the real form". The check that their §9 leaves open, whether MUMPS's complex mode covers Hermitian matrices, looks settled against it, though on old evidence: PETSc's test `ex192.c` turns Hermitian matrices into complex symmetric ones before handing them to MUMPS 5.0.0, and SLEPc's maintainer reported in February 2018 that MUMPS gives no inertia in complex arithmetic. A real core produces the real form natively.

**Integral-equation rules (Gila).**

- A volume-integral Green function has no stencil inverse. Certified counts would need a rank-structured $\mathbf L\mathbf D\mathbf L^{\dagger}$ with a certified compression error $\delta$, giving counts outside a window of width $\delta$ by Weyl's inequalities. Its ranks grow with the electrical size, so whether it pays at the target sizes is open.
- **Counts from a surrogate** (later on 2026-12-13).
  - The augmented system is the discrete Birman–Schwinger principle. In the lossless case, Haynsworth's additivity on both diagonal blocks of $[\mathbf M_{0}\ \mathbf P^{\dagger};\ \mathbf P\ \mathbf X^{-1}]$ gives $i_{-}(\mathbf X^{-1} - \mathbf G) = i_{-}(\mathbf M_{0} - \mathbf P^{\dagger}\mathbf X\mathbf P) - i_{-}(\mathbf M_{0}) + i_{-}(\mathbf X^{-1})$ for $\mathbf G = \mathbf P\mathbf M_{0}^{-1}\mathbf P^{\dagger}$: the integral operator's count is the number of negative modes the structure adds to the Maxwell operator, plus $\mathbf X$'s own.
  - The count transfers exactly only when $\mathbf G$ is the inverse of a finite sparse operator. Gila's $\mathbf G$ is a Galerkin matrix, the projection of the continuum inverse, so its inverse is the continuum Maxwell operator with every sub-voxel and exterior unknown eliminated: a Schur complement that no finite sparse matrix reproduces.
  - What transfers is a surrogate's count. An FDFD surrogate bounds the counts of $\mathbf R_{\text{IE}}$ to within $\delta = \lVert\mathbf R_{\text{IE}} - \mathbf R_{\text{FD}}\rVert$, by Weyl's inequalities. Near-field differences cost nothing: they enter the $\mathbf X^{-1}$ block as sparse corrections and stay exact.
  - Because the surrogate counts exactly at every shift, it gives the number $k$ of eigenvalues in doubt, and a lower bound $\rho\leq\lambda_{k+1}(\mathbf R_{\text{IE}})$: the surrogate's $\lambda_{k+1}$, found by bisection on counts, minus $\delta$.
  - Lehmann–Goerisch lower bounds from $k$ Ritz vectors of $\mathbf R_{\text{IE}}$, with $\rho$ and products only, then settle the eigenvalues in doubt. This is the index problem that Goerisch and Plum's homotopy method solves from a comparison operator; a homotopy proper is needed only when $\delta$ is large.
  - The crux is $\delta$. §12's integral-equation toy had the surrogate's $\lambda_{\min}$ at $-5\times 10^{-3}\lVert\mathbf A\rVert$ where $\mathbf A$ had $+8\times 10^{-5}\lVert\mathbf A\rVert$, so the plain surrogate's window was at least sixty times the wall distance. A precorrected or higher-order surrogate would have to close it, and its dispersion error still grows with electrical size.

## 9. The missing constraint type: pointwise families across fields

**The constraint.** A binary density $\rho_{i}$ and the polarization $\mathbf p_{i}$ at pixel $i$ satisfy the perspective (big-M) envelope

```math
  M_{i}^{2}\rho_{i} - \lVert\mathbf p_{i}\rVert^{2}\geq 0,
```

linear in the real $\rho_{i}$ and a proper quadratic in the complex $\mathbf p_{i}$. With $\rho_{i}^{2} = \rho_{i}$ it is the square of $\lVert\mathbf p_{i}\rVert\leq M_{i}\rho_{i}$ (discussion of 2026-12-13).

- **It is not redundant.** In today's formulation the support condition holds only on average; the envelope enforces it pixel by pixel.
- **It is wall-friendly.** Its quadratic part is $-\lVert\mathbf p_{i}\rVert^{2}$, so its multiplier $\lambda_{i}\geq 0$ adds $\lambda_{i}$ to the polarization's diagonal, toward definiteness, and $\lambda_{i}M_{i}^{2}/2$ to the density's linear term.
- **The bound $M_{i}$.** $\lvert\chi_{i}\rvert\Phi_{i}$, with $\Phi_{i}$ a bound on the field, is loose for the extreme susceptibilities of RF problems; a direct bound on the polarization serves better.
- **Today** it is buildable only as a custom `ConstraintFamily` on a complex quadratic, with the density relaxed to complex. Mixed fields make it exact.

**As a family (R8).** Per pixel: $c_{i} = 0$; a real linear coefficient $M_{i}^{2}/2$ on $\rho_{i}$; and a real unit weight on $\mathbf p_{i}$, the Hermitian form $\lVert\mathbf p_{i}\rVert^{2}$.

- The representative $\sum_{i}\lambda_{i}\mathbf A_{i}$ is a real diagonal on the polarization, and the density enters only linearly: the envelope adds no coupling, so the pointwise part's components are unchanged. The general family allows couplings such as $`\rho_{i}\,\mathrm{Re}(\mathbf h_{i}^{\dagger}\mathbf p_{i})`$, which do join a pixel's coordinates and span both fields.
- `errors!` per pixel, on the complex views: $E_{i,1} = M_{i}^{2}\rho_{i} - \lVert\mathbf p_{i}\rVert^{2}$, and $E_{i,1+k} = -\lVert\mathbf y_{k,i}\rVert^{2}$ with $\mathbf y_{k,i}$ the field's polarization at pixel $i$.
- Its quadratic part is proper on the polarization and absent on the density, so its flag stays set (R6): a slot with this family and proper rules keeps every complex piece proper.

**The field-side piece.** The same family placed on a rule's ports, with the port values $`(\mathbf p_{i}, (\mathbf G_{0}\mathbf p)_{i})`$ in place of $\mathbf p_{i}$, states the envelope's second piece, $\lVert\mathbf E_{i} - \mathbf p_{i}/\chi_{i}\rVert^{2}\leq\Phi_{i}^{2}(1 - \rho_{i})$ with $\mathbf E = \mathbf E_{\text{inc}} + \mathbf G_{0}\mathbf p$. It is a second-tier constraint, whose `errors!` need the slot's forward port values.

## 10. The designs set aside

**Complex storage** (the first design of 2026-12-13) kept vectors and data flat and complex:

- `BlockLayout` with fields, and real blocks holding exactly real values;
- $\boldsymbol\Pi$ applied wherever a product could break that;
- every coefficient through one helper taking real parts (about 25 call sites);
- real Grams in the Lagrangian and the barrier model;
- port parameters with an improper part $\mathbf K$.

Its one advantage was that callbacks and results stayed complex with no conversion. It was replaced for three reasons:

- **Its failures are silent.** A forgotten $\boldsymbol\Pi$ or a complex coefficient gives a plausible wrong number (§1.3); in the real core the same slip fails with an error.
- **It touches every inner product and recombination**, where the real core reuses the Float64 path that every battery already runs.
- **It needs code the real core does not:** the projections and the coefficient helper. Its improper part $\mathbf K$ survives, as data only (§3.7).

**Realification at construction** (the first draft of the real core) realified every part when built, so that data and vectors were alike real. It cost a complex shadow for every custom family that writes its parameters, realified copies of complex groups and parameters at twice their size, and the complex machinery bypassed where it would have served. Storing complex data as complex (R2) keeps that machinery as is. Its costs are the kernels for parts that span both fields (§3.2), $\mathbf K$ as data (§3.7), and the lazy realification of mixed chunks for the real direct methods (§3.4), which the factorization's own storage would need in any case.

**The objections to realification, revisited:**

- *Every rule wrapped:* nothing is wrapped; rules run on complex views (R4).
- *Complex couplings as $`2\times 2`$ blocks:* only inside a mixed component's factorization, phase-normalized so that pairs stay pairs (§1.5).
- *Doubled ranks of complex factor groups:* complex groups stay rank $r$ in every product. Their $2r$ realified columns appear only in a mixed chunk's bordered system, their true real rank on $\mathcal V$, which the complex-storage design paid too. The native low-rank objects of a mixed problem (wall sources, fields) are real vectors, rank one each.
- *Users seeing interleaved reals:* reading them is no burden, and `complexView` gives the complex view. What users must not have to do is rewrite complex code, and the views see to that.
- *The flat complex vector of the workspaces, `Lifted`, the slots and the GPU rules:* in a real core there is none to break; they run real, as in every Float64 battery.
- *The memory of real blocks stored complex* (about 14% for a 3D photonic problem) is saved outright.

## 12. The design as refined before building (2026-12-14)

Read against the code of PR #26 (head `fc23a44`), the decisions of §2 hold; what follows fixes what they left to the implementation, §7's first question among it, and orders the work so that every stage is checked against the one before.

**Natural storage, and the realification as the bridge to the algorithms.**

- A mixed quadratic stores its parts in their fields (R2), and its pairings and products (`evaluate`, `pair`, `hPair`, `hMul!`, `applyA!`) act on them as they are: real parts on the realified rows, complex parts on the complex coordinates of their blocks, gathered from the interleaved rows and written back with $\boldsymbol\Pi$ (the real part on real rows and on the homogeneous row).
- Every method that reads the structure rather than products runs on the quadratic's realification: the direct methods and block plans, the iterative methods' preconditioners, deflation spaces and congruences, `normBound`, `spectrumBounds`, `traceInner` and `homogeneousMatrix`.
  The realification is a plain real quadratic on the realified layout, made per call from the stored values: each complex factor group becomes its $2r$ realified columns, $`\mathbf U_{\mathbb R}' = [\mathbf U_{\mathbb R}\ (i\mathbf U)_{\mathbb R}]`$ with $`\boldsymbol\beta_{\mathbb R} = (\mathrm{Re}\,\boldsymbol\beta, \mathrm{Im}\,\boldsymbol\beta)`$ and $`\mathbf C_{\mathbb R} = [\mathrm{Re}\,\mathbf C\ \ {-\mathrm{Im}\,\mathbf C};\ \mathrm{Im}\,\mathbf C\ \ \mathrm{Re}\,\mathbf C]`$, and each complex coupling the real couplings of its $2\times 2$ or $1\times 2$ blocks.
  Its structures (the pointwise structure of the realified couplings) are built once, with the quadratic, as structure-only data may be (developer notes §9).
- This is §3.4's lazy realification of mixed chunks, applied to every chunk and every method.
  It runs every algorithm on a mixed quadratic by the Float64 path that every battery runs, from the first stage; the realified vectors are the mixed quadratic's own, so results need no conversion, and counts are in real dimensions (R3) by construction.
  The lens (R6, proper pieces kept complex) and the phase normalization of pairs (§1.5) become optimizations of the realification, each measured against the plain one.
- The cost: a realified complex group holds twice the memory of its complex storage for the duration of a call; the products, on the natural storage, do not pay it.

**The layout.**

- `BlockLayout(sizes; fields)` takes each block's coordinates $n_{k}$ and its field, and stores as `sizes` the rows a block occupies in a vector, $n_{k}$ or $2n_{k}$, so that `blockRange`, the stackings of supports and every helper over rows are the realified layout's, unchanged; `blockSize(q, k)` gives coordinates.
  A layout without fields is today's, its blocks of the quadratic's field.
- A quadratic's `n` is the length of its vectors, $n_{\mathbb R}$ for a mixed one, checked against the blocks.

**How parts are given, and their fields** (§7's first question).

- Per-part element types: real parts are real arrays and complex parts complex arrays, which user code reads and writes as it does today (R4).
- Parts are given in the natural coordinates of their blocks: one entry per coordinate, complex values on complex blocks.
  A vector part ($\mathbf b$, an offset's centre) or a diagonal ($\mathbf D$, an offset's weights) may instead be given on the realified rows, two real entries per complex coordinate, which its length says ($n_{\mathbb R}$ against $\sum_{k}n_{k}$, which coincide only without complex blocks, where the two readings agree); a diagonal given per coordinate weights $\lvert z\rvert^{2}$ and fills both entries.
- A factor group's field is its data's: complex data are a complex group on the coordinates of its support; real data on the coordinates of a support with a complex block are converted to complex, a proper group with real coefficients; real data on the realified rows of its support are a real group there, improper on complex blocks.
- A coupling joins coordinates. It is complex when either of its blocks is complex (a real $\xi$ there is converted) and real between two real blocks, where an imaginary part would be invisible and is refused.
- `form = :improper` is deferred: improper data are real parts on the realified rows (a diagonal with unequal entries on a pair, a real group on a complex block), and the rule parameter's improper part $\mathbf K$ comes with the rules (stage 3), as data written by `absorb!`.
- Validation refuses, naming the block and the part, imaginary parts on real blocks, complex data on realified rows, and cores that are not Hermitian.

**Pure complex quadratics and the all-complex mixed one.**
A pure complex quadratic keeps its type and its path, bit for bit.
`realified(q)` of one is the mixed quadratic with every block complex ($\mathbf b$ realified, $\mathbf D$ on both entries of each pair, groups and couplings as they are): the complex-path oracle of §5, and the form in which a complex term enters a mixed sum, placed into complex blocks.

**Rule parts** stay refused on mixed quadratics until stage 3, with an error that says so.

## 13. Tasks

In order; each leaves the package releasable, with one-field quadratics bit for bit.

1. **Layout and conversions:** fields; `blockField`, `isMixed`, `blockSize`; `realified` and `complexView` of vectors; the gather of complex coordinates and the scatter with $\boldsymbol\Pi$, by broadcasts over strided views (checked on JLArrays with scalar indexing disabled).
2. **Construction:** $n_{\mathbb R}$; the real element type; the parts as in §12, validated; groups merging by support and field; the realified couplings' pointwise structure; completed squares on real groups only; `copy`, `adapt` and `show` ($n_{r}$, $n_{z}$, $n_{\mathbb R}$); `realified(q)` of a pure complex quadratic.
3. **Products and the realification:** the native kernels of complex groups and couplings in the pairings and products; the realification; the norm bounds, spectrum bounds, trace inner product and dense form through it.
4. **The algorithms:** every structural entry point (`solve`, `solve!`, `definiteCheck`, `definiteCheck!`, the setups a Lagrangian's slots keep, `blockPlan`, `filteredCertificate`) through the realification, block plans made from it.
5. **Sums and placement:** sum plans over mixed terms, keyed by field; `place` and `embed` with fields.
6. **References and tests:** `denseMixed`, written from §1 alone; `denseHomogeneous` through the realification; `test_mixed.jl`; the complex-path oracle; the false violation of §1.3; fields in the stress generator; the bit-identity harness.
7. **Documents:** the manual's section and the notes'; the parts of this plan that are built move there.
8. **Stage 2b, the lens:** phase-normalized pairs in the realification, and proper chunks on the complex direct methods, each measured.
9. **Stage 3:** rules on complex views; the realified rule and its parameter with $\mathbf K$; the direct and Davidson methods with them; `checkRule`'s mixed cases; families and the Lagrangian on mixed layouts; the photonic toy with a real density.
10. **Stage 4:** the pointwise family across fields.
11. Stages 5 to 7, as in §6.

**Built** (2026-12-14): tasks 1 to 7 and 10, and of task 9 the families and the Lagrangian on mixed layouts, as §12 has them, with these decisions.

- `filteredCertificate` reads products only, so it runs on the stored parts; every other structural entry point goes through the realification.
- The setups a Lagrangian's slots keep came with stage 3's families: a slot keeps its quadratic's realification, made at each assembly, and its solves, checks and kept setup run on it.
- Families of every field enter a mixed Lagrangian (stage 3, without rules): a pure complex family keeps its type and functions, and the Lagrangian hands it the complex coordinates of its blocks and realifies what its terms return, so a complex Lagrangian embeds unchanged (`embed(L, sizes, into; fields)`).
- The pointwise family (stage 4) has any number of blocks, constraint $i$ on the $i$-th coordinate of each, as R8 has it: `PointwiseFamily(n; fields, c, b, d, couplings)`, with a block for each component of a vector field. Its data are given per coordinate in their fields, which the constructors tell apart from rows by length, so the `form` keyword of §3.1 was not needed. Its field-side piece on a rule's ports (§9) waits for the rules of stage 3, as does the photonic toy with a real density.
- The stress campaigns have a mixed one (`test_stress.jl`): the reference's random data (`randomMixedData` in `test/mixedReference.jl`: offsets in both forms, groups on coordinates and on rows across fields, couplings of every pair of fields with real and complex values) with the generator's hard features (`hardMixedData`: graded, zero and constant diagonals, parallel, opposite and graded columns, singular and indefinite cores) at the scales 1 and $10^{\pm 100}$, against `denseMixed`, built from the data alone, whose entry-by-entry route it returns, the polarization only checking it (at $10^{-100}$ the polarization of a value loses the entries beside a linear part of one). `denseHomogeneous` reads no fields: the batteries apply it to the realification. The stress generator's other features for mixed quadratics (rule parts, shifts near the wall) wait for stage 3's rules.
- The review of stage 1 found rule parts entering a mixed quadratic through a sum, which the realification then dropped; sums, `embed` and the realification refuse them now (developer notes §3, "Not yet").
- The review of the Lagrangians on mixed layouts (stage 3a, the pointwise family, H3's merge) checked every operation against dense realified references, on the CPU and JLArrays, and found three edge cases, each fixed with a test: `embed` of a mixed Lagrangian into a layout without fields with its objective given, a pointwise family of one block on device data, and real data of a complex type on real blocks alone.

**Built** later on 2026-12-14: task 9's rules, stage 3b, as §14 has them (developer notes §11, "Rules on mixed layouts"; manual §7.6), with these decisions.

- A rule of either field sits on a complex block, its parameter stored in $\mathbb C$ (a real rule there acts on the complex coordinates); a real block takes a real rule.
- The improper part of a real coordinate's elimination is $`-\bar a^{2}/(2d)`$, with $a$ the coupling as seen from the rule's side: §14.2's $`-\xi^{2}/(2d)`$ holds for one orientation of the coupling only.
- A stored $\mathbf K$ is never dropped: the eliminations' part is accumulated apart, zeroed at proper pixels, then added.
- A rule says by `hasImproperPreconditioner` (by default `hasImproperFactorization`) whether its preconditioner takes improper parameters, and is preconditioned at the proper part otherwise: §7's question, measured (developer notes §11).
- `checkRule` runs a complex rule as a mixed quadratic takes it, and the tests run the photonic shape in both forms, the reference's random data with rules (`randomMixedData(…; rules = true)`) and a stress campaign with them.

**Not built**, in the order of §6, each recorded with what it needs:

- **Task 8, stage 2b, the lens** (measured optimizations of the realification; designed in §14.6): phase-normalized pairs, so that a complex pair is two real pairs (closed form) instead of a component of four rows (the sparse path); and proper chunks on the complex direct methods, half the realified dimension. Neither changes a result beyond rounding; each wants a measurement against the plain realification first, on the photonic toy's shape and on level one with a complex field.
- **Task 11, stages 5 to 7**: the counts by Haynsworth's additivity for a rule that factors proper parameters only, at an improper reduced parameter (§8: today the counting methods refuse there, §14), and $\mathbf J$ without copies (R6, R7); the FDFD rule itself, its augmented system realified and factored with a true inertia, a rule with `hasImproperFactorization` that the package takes as it is (§8, §14); the measured options of stage 7.
- **The multiplier hierarchy's H1, H2 and H4** (`docs/plans/multiplierHierarchy.md`; H3 is built): the channelled rule after stage 3, shrinking a Lagrangian (the inverse of `embed`), and the consistency families along dense directions.

## 14. Stages 2b and 3b: rules on mixed layouts and the lens (2026-12-14)

Read against the code at `b283e5e`, with the photonic problem in its two forms beside it (discussion of 2026-12-14, and dolphindes at `783d230`):

- **3D, volume integral.** The Green function $\mathbf G$ is dense and applied by products (FFTs): the rule is complex and known by products only, with no factorization at any parameter.
- **2D, FDFD.** $\mathbf G_{0} = \mathbf P\mathbf M^{-1}\mathbf P^{\intercal}$ with a sparse stencil $\mathbf M$: the rule can factor, through the augmented sparse system (§8), and with a real density also at the improper parameters that eliminating it produces, through the realified augmented system.

Both must run every method their information allows, with certificates. The design below serves both with one mechanism; what differs is only what the rule provides (§14.4).

### 14.1 What a complex rule is in the realification

- A rule term on a complex block of a mixed quadratic is the user's complex rule, its parameter over the block's $m$ coordinates (pixels), stored complex: a `PortParameter` in $\mathbb C$, a `DiagonalParameter` real as always. A real rule may sit on a block of either field (on a complex block it acts on the complex view with real coefficients, a proper operator); a complex rule on a real block is refused.
- The realification, a plain real quadratic (§12), holds it as a real rule on the block's $2m$ rows: the internal `_RealifiedRule(rule)`. Its products gather the complex coordinates of its rows, apply the rule, and write back real and imaginary parts (gathers, not `reinterpret`, so that devices serve). Its ports are the realified $`\hat{\mathbf L}_{j}`$, its norms the rule's.
- Its parameter there is an `ImproperParameter(ϑ, K)`: the rule's own parameter $\boldsymbol\vartheta$ (proper: $\boldsymbol\Theta$) and an improper part $\mathbf K$, complex symmetric per pixel, $m\times r\times r$, empty until an elimination writes it. The form is $`\mathbf x^{\dagger}\mathbf R(\boldsymbol\vartheta)\mathbf x + \mathrm{Re}\sum_{jl}(\mathbf L_{j}\mathbf x)^{\intercal}\mathrm{Diag}(\mathbf K_{jl})(\mathbf L_{l}\mathbf x)`$, the operator $`\mathbf R(\boldsymbol\vartheta)\mathbf x + \sum_{jl}\mathbf L_{j}^{\dagger}(\bar{\mathbf K}_{jl}\circ\overline{\mathbf L_{l}\mathbf x})`$, self-adjoint for $\mathrm{Re}\langle\cdot,\cdot\rangle$ (§1.4).
- Why a realified rule rather than a complex rule inside the real core: every structural method then runs unchanged on a real quadratic, its recurrences, projections and Grams real by type (§1.3), MINRES on the rule block included, while the rule's own complex machinery (products, preconditioner, factorization, witnesses) serves through the wrapper.

### 14.2 The closure with channels

- A realified rule's pixel is a complex coordinate, two rows: channel 1 (real part) and channel 2 (imaginary part). A component that touches both channels of one pixel touches one pixel.
- `_ruleStructure` takes each rule's channels $c$ (1 for a plain rule, 2 for a realified one): pixel $\lceil\rho/c\rceil$ for row $\rho$, port-channel $J = c(j - 1) + \text{channel}$. The realified couplings to a rule are split by channel (the `:reRe` and `:twist` parts by rows), so that each has one; couplings between package blocks are realified as in stage 1, bit for bit.
- The eliminations give per-pixel real updates on pairs of port-channels. For a realified rule they are gathered per pair of ports $(j, l)$, the $2\times 2$ block $\mathbf S_{jl} = [s_{rr}\ s_{ri};\ s_{ir}\ s_{ii}]$, and converted:
  ```math
    \Delta\boldsymbol\Theta_{jl} = \tfrac12\big(s_{rr} + s_{ii} + i(s_{ir} - s_{ri})\big),\qquad \Delta\mathbf K_{jl} = \tfrac12\big(s_{rr} - s_{ii} - i(s_{ri} + s_{ir})\big),
  ```
  $\Delta\boldsymbol\Theta$ into the rule's own parameter by its `absorb!`, $\Delta\mathbf K$ into $\mathbf K$. A real coordinate with coupling $\xi$ gives $`-\lvert\xi\rvert^{2}/(2d)`$ and $`-\xi^{2}/(2d)`$, §1.4's update. The rule block's diagonal enters the same way: equal rows go into $\boldsymbol\Theta$ exactly.
- The direct methods' loops over ports gather per-pixel values per channel and apply each port's adjoint once for both channels (one Green-function product per port, as for a plain rule).

### 14.3 Properness

- A pixel is **proper** when every component that touches it is complex and its factor basis pairs its pivots: each complex pivot on both rows of a coordinate, bitwise, so that the partition's small set never splits a pair. Singletons (complex coordinates without package couplings) are paired when the diagonal is equal on their rows; with the lens (§14.6), so are complex pairs. Components on the sparse path are not: their pixels are improper.
- The diagonal's equality on the rows of complex coordinates is checked once per realification; with improper data anywhere, every pixel is improper for that call.
- At proper pixels $\mathbf K$ is set to zero after the eliminations: they are $\mathbf J$-commuting in exact arithmetic, and the computed $\mathbf K$ is their rounding (the order of a pixel's sums alone breaks it). Elsewhere $\mathbf K$ stays as computed; a real coordinate always leaves $`\lvert\Delta\mathbf K\rvert = \lvert\Delta\boldsymbol\Theta\rvert`$, so the test is structural, never numerical (R6).
- A reduced parameter is proper when its $\mathbf K$ is zero.

### 14.4 The routes, by what the rule provides

| the rule provides | $\boldsymbol\vartheta_{\text{eff}}$ proper | $\boldsymbol\vartheta_{\text{eff}}$ improper |
|---|---|---|
| a factorization of improper parameters too (FDFD's realified augmented system; the reference rules) | its complex factorization, counts doubled | its realified factorization, counts in real dimensions |
| a factorization of proper parameters only | its complex factorization, counts doubled | MINRES in its place; no counts |
| products only (the volume-integral rule) | MINRES; no counts | MINRES; no counts |

- `DirectSolve` solves on every row; `DirectEigen` and `InertiaCount` count where the table has counts, and otherwise refuse, naming the routes that work (with an improper elimination and a rule that factors proper parameters only, the refusal says so: the Schur-factor counts of §8 are stage 5).
- `TwoPathDavidson`: path 1 at $\boldsymbol\vartheta_{\text{eff}}(\theta)$, the rule's preconditioner at it (by default its preconditioner at the proper part, admissible for the real-linear operator); path 2 at the rule's own parameter, proper. `ShiftInvertDavidson` takes the exact route where the rule factors at its reduced parameters, and the MINRES border otherwise. `PreconditionedLanczos`, `SplitLanczos`, the split certificate, conjugate gradients and `filteredCertificate` need products and preconditioners only.
- MINRES runs on the realification's real vectors, so its coefficients are real by type; its preconditioner is complex-linear and positive definite, so positive definite for $\mathrm{Re}\langle\cdot,\cdot\rangle$.

### 14.5 The interface for rules that factor improper parameters (FDFD)

- `ImproperParameter(ϑ, K)` is public, with its fields `proper` and `K`; a rule meets it only if it asks to.
- `hasImproperFactorization(rule)`, a trait, `false` by default, says that `ruleFactorization(rule, ϑ::ImproperParameter, σ)` factors the realified operator: `ldiv!` solves the widely-linear system on complex vectors, `ruleInertia` counts in real dimensions (summing to $2m$), `perturbedPivots` and `backwardError` as for any factorization.
- `rulePreconditioner(rule, ϑ::ImproperParameter, σ)` falls back to the rule's preconditioner at `ϑ.proper`; a rule may give a better one.
- The reference rules provide both, from the dense realified matrix (eigendecomposition for solves, Bunch–Kaufman for counts): the oracle against which an FDFD rule's augmented factorization is checked, by `checkRule`, which runs the improper cases for complex rules.
- The FDFD rule itself (the augmented system, realified and factored with its inertia, by the multifrontal engine of developer notes §5 or another) is stage 6 (§6): with this interface it is a rule like any other, and nothing in the package changes for it.

### 14.6 The lens, stage 2b

- **Phase-normalized pairs** (§1.5), in the realification's pointwise factorization:
  - a complex–complex pair is two real pairs, $`(\mathrm{Re}\,z_{i}, \mathrm{Re}\,z_{j}')`$ and $`(\mathrm{Im}\,z_{i}, \mathrm{Im}\,z_{j}')`$, with $`z_{j}' = e^{i\varphi}z_{j}`$ for $`\xi = \lvert\xi\rvert e^{i\varphi}`$: one closed form for both, so their pivots are paired bitwise;
  - a real–complex pair is one real pair, the real coordinate with $`\mathrm{Re}\,z'`$, $`z' = e^{\pm i\varphi}z`$, and the free row $`\mathrm{Im}\,z'`$.
  The phase is a step of $\mathbf T$, $\mathbf T = \boldsymbol\Phi^{\dagger}\mathbf Q$ with $\boldsymbol\Phi$ the phases' $2\times 2$ rotations on the coordinates' rows, applied by broadcasts on the device. It replaces components of four and three rows on the sparse path with the closed form, and needs equal diagonal entries on the rows of those coordinates; with improper data, the call factors the plain realified structure, built when first needed.
- **Proper chunks on the complex direct methods**: measured first, as the realification's cost against the complex path on the all-complex oracle (`realified(q)` against `q`), on the photonic shape and on level one with a complex field; built if the measurement pays, and recorded otherwise.

### 14.7 Mixed quadratics with rules

- Construction: rule terms on blocks of their field (§14.1); couplings to rule ports from blocks of either field, complex where either block is.
- Products, pairings and energies of the mixed quadratic act on its stored parts, the rules on the complex coordinates of their blocks, through the rule structure of its coordinates (as for the couplings, §12).
- `realified(q)` of a pure complex quadratic with rules, sums, `place` and `embed` carry rule terms onto complex blocks, their rules shared and parameters combined as for one field.
- The Lagrangian: rule terms on complex blocks of a mixed objective or family; a slot realifies at each assembly, as now; the rules' kept norms are those of the rules the realified ones wrap.

### 14.8 Tests

- The dense reference, `denseMixed`, takes rule terms: the dense realified rule from the rule's data, and $\mathbf K$.
- The all-complex oracle: `realified(q)` of a complex quadratic with rules gives the complex path's results, counts doubled.
- The photonic shape with a real density, with `DensePortRule` as FDFD's stand-in (it factors improper parameters) and as the volume-integral rule's (factorization withheld): solves, counts, $\lambda_{\min}$ and certificates against the dense realified reference; the refusals where the table of §14.4 has no counts; on JLArrays as well.
- `checkRule`'s improper cases; the stress campaigns' mixed generator with rule terms; the bit-identity and rule harnesses unchanged for one-field quadratics.
