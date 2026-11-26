# Quadratics manual

Quadratics builds the quadratics of quadratically constrained programs (QCQPs) with their structure kept apart, solves with them and checks their definiteness with certificates, and combines them into Lagrangians whose duals it evaluates with the certificates of the dual.
This manual describes the interface: first the layout of the package and the big picture, then every public name in the order the package was built up, each with an example.
The design, its reasons and its measurements are in the developer notes (`docs/developer-notes.md`), cited below as "developer notes §n".

Every example runs as written, in order within its section, after

```julia
import Quadratics as Quad
using LinearAlgebra
```

## 1. Overview

### Layout

```
Quadratics/
  Project.toml        the package (Adapt, Compat, DoubleFloats, GPUArraysCore, …)
  src/
    Quadratics.jl     the module: includes, and the public interface by file
    types.jl          every struct and abstract type
    quadratic.jl      the quadratic type, evaluation, the homogeneous form
    blocks.jl         block layouts, rule labels, pointwise couplings
    placement.jl      placement and weighted sums, sum plans
    pointwise.jl      the pointwise part D + Ξ and its factorization
    solve.jl          solves and definiteness checks
    workspace.jl      workspaces: storage reused across calls
    linalg/           the linear algebra pipelines (faer, LAPACK, GPU, Julia)
    rules/            rule parts: the interface, the reference rules, the
                      solvers with rules, the conformance kit
    qcqp/             the Lagrangian: families, the type, evaluation slots
  test/               the tests (runtests.jl runs them)
  docs/               this manual, the developer notes, supportingMaterial.tex
  deps/build.jl       builds the faer bridge (Pkg.build)
  rust/               the faer bridge, a Rust library behind a C ABI
```

The package depends on a Rust library for its default CPU linear algebra (faer); `Pkg.build("Quadratics")` compiles it and needs Rust's `cargo`.
Without it, select the LAPACK route, which needs nothing built: set `QUADRATICS_CPU_BACKEND=lapack` before loading the package, or call `Quad.setCPUBackend!(Quad.LapackBackend())` (§3.3).
It supports Julia 1.10 and later.

**Conventions.**
Maximization throughout: a quadratic is maximized, a constraint reads $q(\mathbf{x})\geq 0$ or $q(\mathbf{x}) = 0$, and the dual is minimized.
Nothing is exported: the module declares its interface `public`, and callers qualify names (`Quad.solve(q)`) or import what they use (`using Quadratics: Quadratic, solve`).
Every type and operation works with GPU arrays (CUDA's `CuArray`, or `JLArray` for testing); all arrays of a quadratic live on one device (§2.6).

### The big picture

A QCQP maximizes a quadratic subject to quadratic constraints,

```math
  \max_{\mathbf{x}}\; q_{0}(\mathbf{x}) \quad\text{s.t.}\quad q_{j}(\mathbf{x})\geq 0\ \text{(or} = 0\text{)}, \qquad q(\mathbf{x}) = c + 2\operatorname{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \mathbf{x}^{\dagger}\mathbf{A}\mathbf{x}.
```

Its Lagrangian $q_{\boldsymbol{\lambda}} = q_{0} + \sum_{j}\lambda_{j}q_{j}$ is again a quadratic.
Where its quadratic part is concave ($\mathbf{A}_{\boldsymbol{\lambda}}\succ 0$, with $\lambda_{j}\geq 0$ for the inequalities), its maximum is the dual function

```math
  \mathtt{D}(\boldsymbol{\lambda}) = q_{\boldsymbol{\lambda}}(\mathbf{x}_{\circledast}), \qquad \mathbf{A}_{\boldsymbol{\lambda}}\mathbf{x}_{\circledast} = \mathbf{b}_{\boldsymbol{\lambda}},
```

an upper bound on the primal optimum, which a dual solver minimizes over $\boldsymbol{\lambda}$.
A dual solver needs, at every multiplier point: the Lagrangian assembled from its terms; the stationary point $\mathbf{x}_{\circledast}$ from a solve with $\mathbf{A}_{\boldsymbol{\lambda}}$; whether $\mathbf{A}_{\boldsymbol{\lambda}}\succ 0$, since the bound holds only there; and the derivatives, $\partial\mathtt{D}/\partial\lambda_{j} = q_{j}(\mathbf{x}_{\circledast})$.
Near the boundary of the feasible multipliers (the PSD wall) it also adds *wall sources* $\mathbf{w}_{k}$, whose fields $\mathbf{y}_{k} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{k}$ give the primal moment matrix rank (developer notes §1).

Quadratics provides all of it, in layers:

1. **Quadratics** (§2): constant, linear, diagonal, factored and pointwise-coupled parts kept apart, so that squares such as $-\lvert\mathbf{s}^{\intercal}\mathbf{x} - v\rvert^{2}$ are stored as squares and never expanded, and every operation uses the structure.
2. **Solves and definiteness checks** (§3) with certificates: direct methods that work through the structure (and count eigenvalues exactly), iterative methods that need only products, and the linear algebra underneath.
3. **Blocks, couplings and placement** (§4): the variable split into blocks (a design variable and its auxiliaries), with terms built on their own blocks and placed into a larger container.
4. **What a dual step needs** (§5): workspaces, in-place and combined solves, sum plans that reassemble a Lagrangian without rebuilding its structure, and the cheap checks.
5. **The Lagrangian** (§6): constraint families with representatives and compressed constraints, evaluation slots that hold the Lagrangian at several multiplier points at once, wall sources, and the certificates, gradients, point errors and Hessians of the dual.
6. **Rule parts** (§7): operators known only through their own code (a Green function), each on a block of its own and coupled to the other parts; the solves, checks and Lagrangians with them, and the conformance kit that a new rule passes first.

A dual program built on it alternates the operations of §6.
In outline, with the evaluation slots holding two trial points (the policies, which multipliers to try, when to accept and when to check, belong to the program, not to the package):

```julia
s, v = [3.0, 5.0, 7.0], 10.0
objective = Quad.Quadratic(3; lowRank = Quad.LowRank(s, -v))   # −(sᵀx − v)²
binary = Quad.DiagonalFamily(zeros(3), fill(0.5, 3), ones(3);
                             label = :equality)                # xᵢ(1 − xᵢ) = 0
L = Quad.Lagrangian(objective, binary; multipliers = [20.0])
for (k, λ) in ((1, 20.0), (2, 10.0))          # two trial points, one per slot
    Quad.setMultipliers!(L, k, [λ, 0.0])
    Quad.assemble!(L, k)                      # L at the slot's multipliers
    Quad.solve!(L, k)                         # x⊛, and the fields of the walls
end
best = argmin(k -> Quad.certificates(L, k).dual, 1:2)   # a policy's choice
Quad.accept!(L, best)
Quad.definiteCheck!(L, best)                  # the label: :verified or not
c = Quad.certificates(L, best)
c.dual, c.certified                           # the bound D(λ), and whether it is certified
Quad.gradient!(zeros(2), L, best)             # ∂D̆/∂(λ, ν), for the next step
```

## 2. Quadratics

### 2.1 `Quadratic` and its parts

`Quadratic{T}(n; c, b, D, lowRank, couplings, blockSizes, labels, completeSquares = true)` builds

```math
  q(\mathbf{x}) = c + 2\operatorname{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \mathbf{x}^{\dagger}\mathbf{D}\mathbf{x} - \sum_{g}\boldsymbol{\zeta}_{g}^{\dagger}\mathbf{C}_{g}\boldsymbol{\zeta}_{g} - \mathbf{x}^{\dagger}\boldsymbol{\Xi}\mathbf{x}, \qquad \boldsymbol{\zeta}_{g} = \mathbf{U}_{g}^{\dagger}\mathbf{x} + \boldsymbol{\beta}_{g},
```

so that the quadratic part is $-\mathbf{x}^{\dagger}\mathbf{A}\mathbf{x}$ with $\mathbf{A} = \mathbf{D} + \boldsymbol{\Xi} + \sum_{g}\mathbf{U}_{g}\mathbf{C}_{g}\mathbf{U}_{g}^{\dagger}$.
Every part is optional: `c` a number, `b` a vector, `D` the diagonal (a vector, a `Diagonal`, or `OffsetDiagonal` parts), `lowRank` the factored part (one `LowRank` or a vector of them, the *factor groups*), `couplings` the pointwise couplings between blocks (§4.2).
`T` is the element type; without it, it is promoted from the parts.

```julia
q = Quad.Quadratic(3; c = 1.0, b = [1.0, 0.0, -1.0], D = [2.0, 1.0, 1.0])
x = [1.0, 2.0, 3.0]
Quad.evaluate(q, x)        # 1 + 2(1 − 3) − (2 + 4 + 9) = -18.0
```

`LowRank(U, β, C; support)` is a factor group: directions $\mathbf{U}$ ($n\times r$), offsets $\boldsymbol{\beta}$ (one per direction) and a Hermitian core $\mathbf{C}$ ($r\times r$); `LowRank(u, β = 0, α = 1)` is the rank-one group $\alpha\thinspace \lvert\mathbf{u}^{\dagger}\mathbf{x} + \beta\rvert^{2}$.
A square is stored as a square, with its centre in the offsets: the subset-sum objective $-\lvert\mathbf{s}^{\intercal}\mathbf{x} - v\rvert^{2}$ is

```julia
s, v = [3.0, 5.0, 7.0], 10.0
objective = Quad.Quadratic(3; lowRank = Quad.LowRank(s, -v))
Quad.evaluate(objective, [1.0, 0.0, 1.0])     # −(3 + 7 − 10)² = -0.0
Quad.evaluate(objective, [0.0, 1.0, 0.0])     # −(5 − 10)² = -25.0
```

which never forms $v^{2}$: in Float64 an expanded $-v^{2}$ is already rounded when it is stored once $v$ exceeds $2^{26.5}$ (developer notes §2).

`LowRank(pairs; weights, blockSizes)` builds a factor group from products of linear or affine forms, $\sum_{k}\alpha_{k}\operatorname{Re}[\overline{(\mathbf{u}_{k}^{\dagger}\mathbf{x} + \beta_{u})}(\mathbf{v}_{k}^{\dagger}\mathbf{x} + \beta_{v})]$ entering $\mathbf{A}$ (so the quadratic gains $-\alpha_{k}$ times the product), each side a vector or a pair `(vector, offset)`; sides that are the same array share a column.
The interval constraint $(\mathbf{1}^{\intercal}\mathbf{x} - l)(u - \mathbf{1}^{\intercal}\mathbf{x})\geq 0$:

```julia
l, u = 1.0, 2.0
interval = Quad.Quadratic(3; lowRank = Quad.LowRank(
    [((ones(3), -l), (-ones(3), u))]; weights = [-1]))
Quad.evaluate(interval, [1.0, 0.5, 0.0])      # (1.5 − 1)(2 − 1.5) = 0.25
```

`OffsetDiagonal(d, o; support)` is a diagonal part centred at $\mathbf{o}$, $-(\mathbf{x} - \mathbf{o})^{\dagger}\operatorname{diag}(\mathbf{d})(\mathbf{x} - \mathbf{o})$, for pointwise terms that are squares about a centre, such as the box $(x_{i} - l)(u - x_{i}) = \left(\tfrac{u - l}{2}\right)^{2} - \left(x_{i} - \tfrac{l + u}{2}\right)^{2}$:

```julia
box = Quad.Quadratic(3; c = 3 * 0.25,
                     D = Quad.OffsetDiagonal(ones(3), fill(0.5, 3)))
Quad.evaluate(box, [0.0, 1.0, 0.5])           # 0 + 0 + 0.25 = 0.25
```

`ComplexQuadratic(n; …)` is a quadratic of complex $\mathbf{x}$ (the form is Hermitian and $q$ real), `Quadratic{Complex{T}}` with real data allowed:

```julia
cq = Quad.ComplexQuadratic(2; b = [0.5im, 1.0im], D = [1.0, 3.0])
Quad.evaluate(cq, [1.0 + 1.0im, 0.5im])       # 2·1.0 − (2 + 0.75) = -0.75
```

**Completed squares.** The keyword constructor moves a constant and linear part that complete a factor group's square into the group's offsets, so a square expanded by hand is stored as a square again; `completeSquares = false` keeps the parts as given.
`q.c` and `q.b` are then the stored parts, and `constantTerm(q)` and `linearTerm(q)` the quadratic's own constant and linear coefficient, whatever the storage:

```julia
expanded = Quad.Quadratic(3; c = -v^2, b = v .* s,
                          lowRank = Quad.LowRank([(s, s)]))
expanded.c, only(expanded.lowRank).β          # (0.0, [-10.0]): completed
Quad.constantTerm(expanded)                   # -100.0
Quad.linearTerm(objective)                    # v·s = [30.0, 50.0, 70.0]
```

### 2.2 Evaluation: `evaluate` and `pair`

`evaluate(q, x)` is $q(\mathbf{x})$, part by part.
`pair(q, x, Y)` pairs $q$ with the moment matrix of a point and its fields, $\mathbf{X} = \mathbf{x}\mathbf{x}^{\dagger} + \sum_{k}\mathbf{y}_{k}\mathbf{y}_{k}^{\dagger}$ ($\mathbf{y}_{k}$ the columns of `Y`):

```math
  \operatorname{pair}(q, \mathbf{x}, \mathbf{Y}) = c + 2\operatorname{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \operatorname{Tr}(\mathbf{A}\mathbf{X}).
```

For a constraint this is the point error $e_{j}(\mathbf{X})$, the derivative of the penalized dual; for the objective, the Shor value (developer notes §1).
`pair(q, x, nothing) == evaluate(q, x)`.

```julia
Y = [0.1 0.0; 0.0 0.2; 0.3 0.1]
Quad.pair(q, x, Y)                    # −18 − Σₖ yₖᵀ D yₖ = -18.16
Quad.pair(q, x, nothing) == Quad.evaluate(q, x)    # true
```

### 2.3 The homogeneous form

With $\hat{\mathbf{x}} = (1, \mathbf{x})$, $q(\mathbf{x}) = \hat{\mathbf{x}}^{\dagger}\hat{\mathbf{Q}}\hat{\mathbf{x}}$ for the lifted matrix $\hat{\mathbf{Q}} = [c,\ \mathbf{b}^{\dagger};\ \mathbf{b},\ -\mathbf{A}]$ (with the offsets in its border).
These lower-level names work with it without forming it:

- `Lifted(top, body)`, `lift(x)`, `lift(x, Y)`: lifted arrays, a homogeneous row and a body; `lift(x, Y)` is $[\hat{\mathbf{x}}\ \hat{\mathbf{y}}_{1} \dots]$ with $\hat{\mathbf{y}}_{k} = (0, \mathbf{y}_{k})$.
- `hPair(q, F̂)` is $\operatorname{Tr}(\hat{\mathbf{F}}^{\dagger}\hat{\mathbf{Q}}\hat{\mathbf{F}})$, so `hPair(q, lift(x, Y)) == pair(q, x, Y)`.
- `hMul(q, F̂)` and `hMul!(Ĝ, q, F̂)` are $\hat{\mathbf{Q}}\hat{\mathbf{F}}$, the primitive of the iterative methods; its body at `lift(x)` is half the gradient of $q$.
- `liftedFactor(group)` is the lifted direction block $\hat{\mathbf{U}} = [\boldsymbol{\beta}^{\dagger};\ \mathbf{U}]$ of a factor group.
- `traceInner(q1, q2)` is $\operatorname{Tr}(\hat{\mathbf{Q}}_{1}\hat{\mathbf{Q}}_{2})$, which depends on coordinates (developer notes §2).
- `homogeneousMatrix(q)` forms $\hat{\mathbf{Q}}$ densely, for tests and small examples.

```julia
F̂ = Quad.lift(x, Y)
Quad.hPair(q, F̂) ≈ Quad.pair(q, x, Y)                    # true
vec(Quad.hMul(q, Quad.lift(x)).body)          # b − Dx = [-1.0, -2.0, -4.0]
Quad.traceInner(q, q) ≈ tr(Quad.homogeneousMatrix(q)^2)   # true
```

### 2.4 The operator: `applyA` and `normBound`

`applyA(q, V)` and `applyA!(out, q, V)` are $\mathbf{A}\mathbf{V}$, the only access the iterative methods have to $\mathbf{A}$ (rule parts enter it through their own products, §7).
`normBound(q)` bounds $\lVert\mathbf{A}\rVert_{2}$ by the parts: $\lVert\mathbf{D} + \boldsymbol{\Xi}\rVert$ from row sums plus $\max_{g}\lVert\mathbf{C}_{g}\rVert$ times $\lambda_{\max}$ of the Gram matrix of the stacked directions; the solvers scale their tolerances by it.

```julia
Quad.applyA(objective, [1.0, 0.0, 0.0])       # s·s₁ = [9.0, 15.0, 21.0]
Quad.normBound(objective)                     # ‖s‖² = 83.0
```

### 2.5 Combination: `weightedSum`, `scale`

`weightedSum(α, qs)` is $\sum_{k}\alpha_{k}q_{k}$, formed in one pass; the weights are real and act on the cores only, so directions and offsets are copied, never rounded.
`weightedSum!(dest, α, qs)` overwrites a destination of matching structure, for reassembling at new weights.
`scale(α, q)` and `scale!(α, q)` are the one-term case; `+`, `-` and `*` by a real number work too, on quadratics of one layout.

The Lagrangian of subset sum at level zero, $-\lvert\mathbf{s}^{\intercal}\mathbf{x} - v\rvert^{2} + \sum_{i}\lambda_{i}x_{i}(1 - x_{i})$, with $\mathbf{b} = \boldsymbol{\lambda}/2$ and $\mathbf{D} = \operatorname{diag}(\boldsymbol{\lambda})$:

```julia
λ = [20.0, 20.0, 20.0]
constraints = Quad.Quadratic(3; b = λ ./ 2, D = λ)
L0 = Quad.weightedSum([1.0, 1.0], [objective, constraints])
Quad.evaluate(L0, [1.0, 0.0, 1.0])            # at a solution: 0 + 0 = 0.0
Quad.weightedSum!(L0, [1.0, 0.5], [objective, constraints])  # λ/2, in place
Quad.evaluate(Quad.scale(2.0, q), x)          # 2q(x) = -36.0
```

### 2.6 Devices: `adapt`

Every array of a quadratic is a type parameter, so a quadratic lives on the GPU when its arrays do; `adapt(CuArray, q)` moves it there and `adapt(Array, q)` back (`Quad.adapt` is Adapt.jl's).
All arrays of a quadratic live on one device: an argument on another device is copied to the quadratic's, and the parts of something new meet on the GPU, each with a warning the first time it happens in a session (developer notes §9).
JLArrays, GPUArrays' reference backend on the CPU, runs the same code without a GPU:

```julia
using JLArrays
qd = Quad.adapt(JLArray, q)
Quad.evaluate(qd, JLArray(x))                 # -18.0, computed by GPU kernels
```

## 3. Solves and definiteness checks

### 3.1 `solve`: the stationary point and the fields

`solve(q; method, workspace)` is the stationary point $\mathbf{x}_{\circledast} = \mathbf{A}^{-1}(\mathbf{b} - \sum_{g}\mathbf{U}_{g}\mathbf{C}_{g}\boldsymbol{\beta}_{g})$, the maximizer when $\mathbf{A}\succ 0$; `solve(q, W; …)` is $\mathbf{A}^{-1}\mathbf{W}$, the fields of the wall sources (the columns of `W`).
They return a `SolveResult`: `x` (the solution), `status` (`:converged`, `:notConcave` when $\mathbf{A}$ has a negative eigenvalue, `:singular`, or for conjugate gradients `:negativeCurvature` and `:maxIterations`), `residual` (the normwise backward error), `iterations`, `products` (products of $\mathbf{A}$ with a vector), `direction` (a direction of negative curvature that conjugate gradients found, or `nothing`), `negativeCount` (the number of negative eigenvalues of $\mathbf{A}$, from the direct method), `factorizationError` (with couplings, §4.2) and `coreRank`.

The methods are objects whose fields are the tolerances, with defaults scaled to the element type:

- `DirectSolve(T; smallDiagonal, coreTolerance, singularTolerance, refinementSteps, statusCounts, pointwise)`: through the structure, with the eigenvalue counts that give the status (developer notes §6). The default.
- `ConjugateGradient(T; tolerance, maxIterations, preconditioner)`: products only, preconditioned by $\lvert\mathbf{D}\rvert$ by default.

With rule parts `DirectSolve` takes three more options, `ruleTolerance`, `ruleIterations` and `ruleRefinementSteps`, for the rules without a factorization (§7.3).

```julia
λ = [20.0, 20.0, 20.0]
L0 = Quad.weightedSum([1.0, 1.0], [objective,
                                    Quad.Quadratic(3; b = λ ./ 2, D = λ)])
result = Quad.solve(L0)
result.status, result.negativeCount           # (:converged, 0)
dual = Quad.evaluate(L0, result.x)            # D(λ) = 13.79…, a bound on 0
cg = Quad.solve(L0; method = Quad.ConjugateGradient())
cg.x ≈ result.x, cg.iterations                # (true, 2): rank r takes r + 1
fields = Quad.solve(L0, [1.0 0.0; 0.0 1.0; 0.0 0.0])
fields.x                                      # A⁻¹W, 3 × 2
```

### 3.2 `definiteCheck`: the minimum eigenvalue

`definiteCheck(q; method, warmStart, workspace)` is the minimum eigenvalue of $\mathbf{A}$ and its eigenvector: $q$ is concave exactly when $\mathbf{A}\succeq 0$, and the eigenvector at the wall is the wall direction, a candidate wall source.
It returns an `EigenResult`: `λ`, `w` (a unit eigenvector), `residual` ($\lVert\mathbf{A}\mathbf{w} - \lambda\mathbf{w}\rVert/\lVert\mathbf{A}\rVert$), `status` (`:converged`, `:stagnated` or `:maxIterations`; `InertiaCount`'s below), `iterations`, `products`, `negativeCount`, `factorizationError`, `coreRank` and `bracket`, the bounds on $\lambda_{\min}$ that the method certifies.

- `DirectEigen(T; tolerance, maxBisections, inverseIterations, …)`: bisection on exact eigenvalue counts, then inverse iteration; $\lambda_{\min}$ to relative accuracy even on graded problems (developer notes §6). The default.
- `PreconditionedLanczos(T; blockSize, tolerance, krylovDimension, maxIterations, preconditioner)`: products only, with a congruence built from the structure and a confirming run that certifies nothing lies below.
- `TwoPathDavidson(T; …)`: for quadratics with rule parts, from the rules' products and preconditioners (§7.3).

```julia
check = Quad.definiteCheck(L0)
check.λ > 0, check.bracket                    # (true, (lo, hi)) with lo > 0
lanczos = Quad.definiteCheck(L0; method = Quad.PreconditionedLanczos())
lanczos.λ ≈ check.λ                           # true
indefinite = Quad.weightedSum([1.0, 1.0], [objective,
                              Quad.Quadratic(3; D = [-30.0, 20.0, 20.0])])
Quad.definiteCheck(indefinite).λ < 0          # true: not concave
```

### 3.3 The linear algebra underneath

The dense work that remains once the structure is used (small factorizations, products with the directions) goes through one interface: `multiply` and `multiply!`, `innerProduct`, `solveLU`, `choleskySolve`, `isPositiveDefinite`, `hermitianEigen` and `hermitianInertia`.
Each takes an optional first argument, the backend, chosen otherwise by `linearAlgebraBackend(arrays...)` from the arrays and element types:

- `FaerBackend`: CPU arrays of machine floats, through the Rust library (the default);
- `LapackBackend`: the same through Julia's LinearAlgebra (BLAS and LAPACK);
- `DeviceBackend`: GPU arrays (products on the device, small factorizations on the host);
- `JuliaBackend`: everything else, in particular the high-precision tiers `Double64` (double-double, about 32 digits; DoubleFloats.jl's type, reachable as `Quad.Double64`) and `BigFloat`, by plain loops, as an independent reference.

`setCPUBackend!(backend)` chooses between faer and LAPACK for the whole process, and `cpuBackend()` says which is in use.

```julia
Quad.cpuBackend()                              # FaerBackend() by default
Quad.linearAlgebraBackend(rand(3, 3)) isa Quad.FaerBackend          # true
Quad.linearAlgebraBackend(rand(Quad.Double64, 3, 3))   # JuliaBackend()
Quad.hermitianInertia([1.0 0 0; 0 -2.0 0; 0 0 0])     # (i₊, i₋, i₀) = (1, 1, 1)
A = [4.0 1.0; 1.0 3.0]
Quad.solveLU(A, [1.0, 2.0]) ≈ A \ [1.0, 2.0]  # true
Quad.multiply(Quad.JuliaBackend(), A, A) == A * A   # true
```

A quadratic in `Double64` or `BigFloat` takes the reference pipeline throughout, which is how the tests check the machine-float results:

```julia
q64 = Quad.Quadratic{Quad.Double64}(3; c = 1, b = [1, 0, -1], D = [2, 1, 1])
Quad.solve(q64).x                             # [0.5, 0.0, -1.0] in Double64
```

## 4. Blocks, couplings and placement

### 4.1 Blocks and factor groups on blocks

The variable splits into blocks, one per optimization variable (a design variable and its auxiliaries): `blockSizes` in the constructor, one block by default.
`x`, `b` and `D` stay flat over all blocks; `blockCount`, `blockRange` and `blockView` address them, and `BlockLayout` is the layout itself (`q.layout`).
A factor group lives on some of the blocks, its `support`: its directions hold only those blocks' rows, stacked in block order.

```julia
qb = Quad.Quadratic(5; D = ones(5), blockSizes = [3, 2],
                    lowRank = Quad.LowRank([1.0, 2.0], 0.0; support = [2]))
Quad.blockCount(qb), Quad.blockRange(qb, 2)   # (2, 4:5)
xb = collect(1.0:5.0)
Quad.blockView(xb, qb, 2)                     # [4.0, 5.0]
Quad.evaluate(qb, xb)                         # −Σxᵢ² − (4 + 10)² = -251.0
```

### 4.2 Pointwise couplings

`PointwiseCoupling(k, l, rows, cols, ξ)` couples blocks $k\neq l$ entry by entry, $\mathbf{A}_{kl}[r_{i}, c_{i}] = \xi_{i}$ and the mirror $\overline{\xi_{i}}$; `PointwiseCoupling(k, l, ξ)` is the identity map, as when an auxiliary copy $\mathbf{y}$ of $\mathbf{x}$ is coupled to it.
Couplings form components with the diagonal, and the solvers factor the pointwise part $\mathbf{P} = \mathbf{D} + \boldsymbol{\Xi}$ as $\mathbf{P} - \sigma = \mathbf{T}\mathbf{D}_{T}\mathbf{T}^{\dagger}$ (pairs in closed form, larger components by a sparse factorization; developer notes §5), with its backward error reported as `factorizationError`.
`PointwiseStructure` is the structure of the components, built with the quadratic (`q.pointwise`), and `PointwiseFactorization(; pivotThreshold)` the option of every method that sets the factorization's pivoting.
With rule parts a coupling may attach to a rule's outputs, `PointwiseCoupling(…; ports)` (§7.2).

```julia
qc = Quad.Quadratic(6; b = ones(6), D = [2.0, 2, 2, 1, 1, 1],
                    blockSizes = [3, 3],
                    couplings = Quad.PointwiseCoupling(1, 2, fill(0.5, 3)))
qc.pointwise                                  # 3 pairs
rc = Quad.solve(qc)
rc.x ≈ Quad.homogeneousMatrix(qc)[2:end, 2:end] \ -ones(6)   # true (A x = b)
rc.factorizationError < 1e-15                 # true
```

### 4.3 Rule labels

`labels`, a symmetric $K\times K$ matrix of `:matrix` and `:rule`, marks the blocks that carry rule parts, operators known only through user code (the Green-function blocks of photonics; §7).
A block with a rule term is labelled `:rule` by the constructor; a `:rule` label without one, or off the diagonal, makes every operation throw `RuleUndefinedError`, naming the block pair and the fix (constructors, accessors, `copy`, `adapt` and `show` work).

```julia
ruled = Quad.Quadratic(4; D = ones(4), blockSizes = [2, 2],
                       labels = [:rule :matrix; :matrix :matrix])
try Quad.evaluate(ruled, ones(4)) catch err; err isa Quad.RuleUndefinedError end
```

### 4.4 Placement: `place`, `weightedSum` into a container, `embed`

A term is built on its own blocks and placed into a larger container: `place(q, into)` makes block $k$ of $q$ block `into[k]` of the container (lazily), and `weightedSum(α, terms; blockSizes)` sums plain and placed terms on the layout `blockSizes`.
Directions and offsets are copied into their new rows exactly, nothing is padded, and equal supports and coupling patterns merge.
`embed(q, blockSizes, into)` is the one-term case.

```julia
onY = Quad.place(objective, [2])              # the objective on block 2
container = Quad.weightedSum([1.0, 1.0],
                             [onY, Quad.Quadratic(5; D = ones(5),
                                                  blockSizes = [2, 3])];
                             blockSizes = [2, 3])
only(container.lowRank).support               # [2]
Quad.evaluate(container, [0.0, 0.0, 1.0, 0.0, 1.0])   # −0 − 2 = -2.0
Quad.embed(objective, [2, 3], [2]).layout.sizes        # [2, 3]
```

## 5. What a dual step needs

### 5.1 Workspaces

`Workspace()` holds the arrays of size $n$ that the methods fill, kept by role, element type, size and device, so that calls of different shapes share one workspace and a dual loop allocates once.
Nothing numerical carries over between calls (the results are bit for bit those of a fresh workspace), and what a call returns is always a new array.
`workspaceArray(workspace, role, like, T, dims...)` is the accessor, for a caller's own storage (the Lagrangian keeps its arrays under roles that start with `:lagrangian`).

```julia
ws = Quad.Workspace()
once = Quad.solve(L0; workspace = ws)
again = Quad.solve(L0; workspace = ws)        # reuses the storage
once.x == again.x                             # true
buffer = Quad.workspaceArray(ws, (:mine, :buffer), zeros(3), Float64, 3, 2)
fill!(buffer, 0)                              # it comes uninitialized
size(buffer)                                  # (3, 2)
```

### 5.2 In-place and combined solves: `solve!`, `definiteCheck!`

`solve!(x, q)`, `solve!(Y, q, W)` and `solve!(x, Y, q, W)` solve into the caller's arrays (views included); the last gives $\mathbf{x}_{\circledast}$ and the fields from one setup, as a dual step needs them.
They return the `SolveResult`s, `(stationary, fields)` for the combined solve, bit for bit those of `solve(q)` and `solve(q, W)`.
`definiteCheck!(w, q)` writes the eigenvector into `w`.

```julia
xs, Ys = zeros(3), zeros(3, 2)
W = [1.0 0.0; 0.0 1.0; 0.0 0.0]
stationary, fieldResult = Quad.solve!(xs, Ys, L0, W)
xs == Quad.solve(L0).x && Ys == Quad.solve(L0, W).x    # true
w = zeros(3)
Quad.definiteCheck!(w, L0).λ == Quad.definiteCheck(L0).λ   # true
```

### 5.3 Sum plans: `sumPlan`, `SumPlan`

`sumPlan(terms; blockSizes, fixedColumns)` builds the structure of a sum once; `weightedSum(α, plan)` and `weightedSum!(dest, α, plan)` then reassemble at new weights without rebuilding anything, reading the values the terms hold at the call.
`fixedColumns` declares, per term, the columns of its factor groups that are never written after the plan is built (`:all`, `nothing`, or column lists); equal fixed columns of different terms merge exactly into one, with the cores summed.

```julia
twice = Quad.Quadratic(3; lowRank = Quad.LowRank(s, -v))       # the same square
plan = Quad.sumPlan([objective, twice]; fixedColumns = [:all, :all])
merged = Quad.weightedSum([1.0, 1.0], plan)
size(only(merged.lowRank).U)                  # (3, 1): one column, not two
Quad.evaluate(merged, [0.0, 1.0, 0.0])        # −2·25 = -50.0
Quad.weightedSum!(merged, [1.0, 2.0], plan)   # reassembled at new weights
```

### 5.4 Cheap checks: `statusCounts`, `InertiaCount`, `coreRank`, `bracket`

- `DirectSolve(T; statusCounts = false)` skips the two eigenvalue counts behind the status and reports the count at zero only (`negativeCount`), with $\mathbf{x}$ bit for bit; a dual step that checks definiteness separately takes it.
- `InertiaCount(T; singularTolerance, …)` is the definite check by counts alone: one or two counts around zero, the status `:definite`, `:singular` or `:notConcave`, and no eigenvector; much cheaper than `DirectEigen` when no wall direction is needed.
- `coreRank` (in both results) is the rank of the compressed factored part the direct methods kept; `bracket` (in an `EigenResult`) the certified bounds on $\lambda_{\min}$.

```julia
quick = Quad.solve(L0; method = Quad.DirectSolve(Float64; statusCounts = false))
quick.x == Quad.solve(L0).x, quick.negativeCount     # (true, 0)
Quad.definiteCheck(L0; method = Quad.InertiaCount()).status   # :definite
counts = Quad.definiteCheck(indefinite; method = Quad.InertiaCount())
counts.status                                 # :notConcave
Quad.solve(L0).coreRank                       # 1
```

## 6. The Lagrangian

The Lagrangian of an objective $q_{0}$ and $F$ constraint families,

```math
  \mathcal{L}(\boldsymbol{\lambda}, \boldsymbol{\nu}) = q_{0} + \sum_{f}\left(\lambda_{f}R_{f} + \nu_{f}Q_{f}\right),
```

holds the storage for assembling, solving and checking it at several multiplier points at once, with the certificates of the dual (developer notes §10).
A family holds many underlying constraints of one structure, stood in for by one representative quadratic $R_{f}$ with one global multiplier $\lambda_{f}$; folds accumulate past representatives into a compressed constraint $Q_{f}$ with its own multiplier $\nu_{f}$.
The multipliers are laid out $\lambda_{1}, \dots, \lambda_{F}, \nu_{1}, \dots, \nu_{F}$.

### 6.1 Constraint families

- `DiagonalFamily(c₀, b₀, d₀; label, into, weights)`: $n$ pointwise constraints $q_{i}(\mathbf{x}) = c_{0i} + 2\operatorname{Re}(\overline{b_{0i}}x_{i}) - d_{0i}\lvert x_{i}\rvert^{2}$ on one block; the representative for a real vector $\mathbf{r}$ is $\sum_{i}r_{i}q_{i}$ (`weights` sets the first $\mathbf{r}$).
- `ProductFamily(s, t, a, α; label, into, weights)`: $q_{i}(\mathbf{x}) = \operatorname{Re}[\overline{(s_{i}x_{i} + t_{i})}(\mathbf{a}^{\dagger}\mathbf{x} + \alpha)]$, each coordinate's affine form times one fixed affine form; the representative is a rank-2 outer product.
- `ScalarConstraint(q; label, into)`: one constraint as a family of one, with no compressed constraint.
- `ConstraintFamily(representative, update!, combine!, errors!; count, label, into, fixedColumns)`: any other structure, from its three functions.

`label` is `:equality` or `:inequality`, and `into` places the family's blocks into the Lagrangian's (as `place` does).

```julia
n = 3
binary = Quad.DiagonalFamily(zeros(n), fill(0.5, n), ones(n);
                             label = :equality)      # xᵢ(1 − xᵢ) = 0
lower = Quad.ProductFamily(ones(n), zeros(n), ones(n), -1.0;
                           label = :inequality)      # xᵢ(1ᵀx − 1) ≥ 0
between = Quad.ScalarConstraint(Quad.Quadratic(n; lowRank = Quad.LowRank(
    [((ones(n), -1.0), (-ones(n), 2.0))]; weights = [-1]));
    label = :inequality)                             # (1ᵀx − 1)(2 − 1ᵀx) ≥ 0
binary isa Quad.DiagonalFamily, binary.count         # (true, 3)
```

### 6.2 `Lagrangian` and its accessors

`Lagrangian(objective, families; multipliers, evalSlots = 2, workspaces = 1, wallCapacity = 0, solveMethod, eigenMethod)` holds `evalSlots` evaluation slots (each its own multipliers, copies of the families' structures and assembled quadratic), `workspaces` workspaces for the operations on slots, and room for `wallCapacity` wall sources; `multipliers` are the initial $\lambda_{f}$, and the $\nu_{f}$ start at zero (inactive until a fold).
The accessors: `currentEvalSlot(L)`, `quadratic(L, k)`, `moments(L, k)` ($\mathbf{x}$ and the fields of slot $k$), `multipliers(L, k)`, `activeMultipliers(L)`, `labels(L)`, `definiteness(L, k)` (`:unverified`, `:violated`, `:verified` or `:singular`), `wallDirection(L, k)`, `wallSources(L)` and `hessianReport(L, k)` (§6.3).

```julia
L = Quad.Lagrangian(objective, (binary, lower, between);
                    multipliers = [20.0, 1.0, 1.0], wallCapacity = 2)
Quad.multipliers(L, 1)                # [20.0, 1.0, 1.0, 0.0, 0.0, 0.0]
Quad.activeMultipliers(L)             # λ active, ν inactive until a fold
Quad.labels(L)                        # [:equality, :inequality, :inequality, …]
Quad.definiteness(L, 1)               # :unverified
```

### 6.3 Operations on an evaluation slot

A slot moves through `setMultipliers!(L, k, m)` (stage `:multipliers`), `assemble!(L, k)` (stage `:assembled`: the slot's quadratic at its multipliers, by its sum plan) and `solve!(L, k)` (stage `:solved`: $\mathbf{x}$ and the fields of the wall sources, from one setup); using a slot before the stage an operation needs throws `StaleEvalSlotError`.
`definiteCheck!(L, k)` is the only operation that labels a slot `:verified` or `:singular`.
A solved slot gives:

- `certificates(L, k)`, a `DualCertificates`: the dual value `dual` $= \mathtt{D}(\boldsymbol{\lambda})$, the wall-source energy `energy` $= \mathbf{R}$, the penalized dual, the Shor value, the gap term `gap` $= \boldsymbol{\lambda}^{\intercal}\mathbf{e}$, the point errors `pointErrors` $= \lVert\mathbf{e}\rVert_{\infty}$, the `defect` of the identity that ties them, the label, whether the multipliers are in the cone, `certified` (a bound only then), and the solve's and the check's certificates;
- `gradient!(g, L, k)`: the gradient of the penalized dual in the $2F$ multipliers;
- `errors!(E, L, k, f)`: the point errors of family $f$'s underlying constraints, $n_{f}\times(1 + K)$;
- `hessian!(H, L, k)` and `hessianTimes!(Hv, L, k, v)`: the Hessian, and its product with a vector, matrix-free.
  A direct method forms the Hessian by the energy split of its bordered system.
  Conjugate gradients (`method = ConjugateGradient()`) solve for its columns only as far as it needs and bracket it by Gauss quadrature to the relative `tolerance` (by default the method's own), $\lvert H_{ij} - H^{\star}_{ij}\rvert\leq$ `tolerance`$\cdot\sqrt{H_{ii}H_{jj}}$ for the exact $\mathbf{H}^{\star}$; the bounds rest on a lower bound on the smallest eigenvalue of the preconditioned $\mathbf{A}_{\boldsymbol{\lambda}}$, which an inertia count with the options of a direct `eigenMethod` (by default the Lagrangian's) certifies.
  `hessianReport(L, k)` says how the last `hessian!` formed it, a `HessianReport` with its `form` (`:energy`, `:quadrature`, or `:solve` with rule parts, §7.5), its `status` and its `cancellation` factor: the entries' rounding errors are about `cancellation`·ε on the scale of the diagonal (for the energy split, $\sum\lvert\text{energies}\rvert/\lvert\sum\text{energies}\rvert$ over the terms, 1 when the pointwise part $\mathbf{D} + \boldsymbol{\Xi}$ and the cores $\mathbf{C}_{g}$ are positive definite).
  For the quadrature it also gives the `errorBound` reached, the `bounds` per multiplier, the certified `eigenvalueBound` and the `iterations`; the status `:stagnated` says that rounding along stiff factored directions stalled the iterates above the tolerance, and the bounds then estimate the error (developer notes §10).

Every operation takes `workspace = k`; operations on distinct slots in distinct workspaces may run concurrently (`Threads.@spawn`), with the results of the same calls in sequence.
A direct solve keeps its setup with the slot while it is solved (the compression, the factorization of the pointwise part, the bordered system), so that the Hessian and the direct definite checks build none of it again; the slot owns that storage, one setup's worth per slot.

```julia
Quad.assemble!(L, 1)
stationary, fieldResults = Quad.solve!(L, 1)
Quad.definiteCheck!(L, 1).λ > 0       # true
Quad.definiteness(L, 1)               # :verified
c = Quad.certificates(L, 1)
c.dual, c.certified                   # (D(λ), true)
g = Quad.gradient!(zeros(6), L, 1)    # zero for the inactive ν
E = Quad.errors!(zeros(n, 1), L, 1, 1)        # xᵢ(1 − xᵢ) at x⊛
H = Quad.hessian!(zeros(6, 6), L, 1)
Quad.hessianReport(L, 1).form         # :energy, the direct method's form
Quad.hessianTimes!(zeros(6), L, 1, ones(6)) ≈ H * [ones(3); zeros(3)]   # true
Hcg = Quad.hessian!(zeros(6, 6), L, 1; method = Quad.ConjugateGradient(),
                    tolerance = 1e-10)
r = Quad.hessianReport(L, 1)
r.form, r.status, r.errorBound <= 1e-10   # (:quadrature, :converged, true)
try Quad.certificates(L, 2) catch err; err isa Quad.StaleEvalSlotError end
```

### 6.4 Operations on shared state

These run serially (no operation on a slot may run meanwhile), and every one that changes the Lagrangian copies the current slot's multipliers into the others and resets them to `:multipliers` and `:unverified`:

- `updateRepresentative!(L, f, r)`: write a new vector into family $f$'s representative (by its update function);
- `compress!(L; families)`: fold the representatives into the compressed constraints, $Q_{f}\leftarrow\nu_{f}Q_{f} + \lambda_{f}R_{f}$, $\nu_{f}\leftarrow 1$, $\lambda_{f}\leftarrow 0$, which leaves the dual value unchanged;
- `addWallSource!(L, w; μ)`, `removeWallSource!(L, k)` and `setWallMagnitudes!(L, μ)`: the wall sources, kept as unit directions with magnitudes, so that shrinking the magnitudes needs no new solve;
- `accept!(L, k)`: make slot $k$ current (only an index changes);
- `embed(L, blockSizes, into; objective, families, multipliers, …)`: the Lagrangian in a larger layout, as when new moments enter as auxiliary variables.

```julia
before = Quad.certificates(L, 1).dual
Quad.compress!(L)                              # fold every family
Quad.multipliers(L, 1)                         # [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
Quad.assemble!(L, 1); Quad.solve!(L, 1)
Quad.certificates(L, 1).dual ≈ before          # true: folding moves nothing
Quad.updateRepresentative!(L, 1, [1.0, 2.0, 3.0])   # a new vector r
Quad.addWallSource!(L, [1.0, -1.0, 0.0]; μ = 0.1)
Quad.setMultipliers!(L, 1, [10.0, 0.5, 1.0, 1.0, 1.0, 0.0])
Quad.assemble!(L, 1); Quad.solve!(L, 1)
Quad.certificates(L, 1).energy > 0             # true: R of the wall source
Quad.setWallMagnitudes!(L, [0.01])             # no new solve needed
Quad.accept!(L, 2); Quad.currentEvalSlot(L)    # 2
bigger = Quad.embed(L, [3, 2], [1])            # an auxiliary block of 2
Quad.multipliers(bigger, 1) == Quad.multipliers(L, 1)    # true
```

## 7. Rule parts

A rule part is $-\mathbf{x}_{b}^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})\mathbf{x}_{b}$ on one block $b$, in addition to the block's stored parts: a family of Hermitian operators, linear in a parameter $\boldsymbol{\vartheta}$, known only through its own code, such as the Green-function blocks of photonics.
The rule holds what does not change (an operator, its plans and buffers); the parameter holds what the multipliers move and lives in the quadratic, so that weighted sums and Lagrangians combine parameters, $\lambda\mathbf{R}(\boldsymbol{\vartheta}_{1}) + \nu\mathbf{R}(\boldsymbol{\vartheta}_{2}) = \mathbf{R}(\lambda\boldsymbol{\vartheta}_{1} + \nu\boldsymbol{\vartheta}_{2})$ (developer notes §11).

### 7.1 Rules and their parameters

A rule is one of three kinds, each with what it must implement:

- `OperatorRule`: $\mathbf{R}(\boldsymbol{\vartheta}) = w\mathbf{R}_{0} + \operatorname{Diagonal}(\mathbf{d})$ with $\boldsymbol{\vartheta}$ = `DiagonalParameter(w, d)` (`DiagonalParameter(d)` for $w = 1$); implement `applyOperator!(Y, rule, X)`, $\mathbf{Y} = \mathbf{R}_{0}\mathbf{X}$.
- `PortRule`: $\mathbf{R}(\boldsymbol{\vartheta}) = \sum_{jl}\mathbf{L}_{j}^{\dagger}\operatorname{Diagonal}(\boldsymbol{\vartheta}_{jl})\mathbf{L}_{l}$ over $r$ ports, $\mathbf{L}_{1} = \mathbf{I}$, with $\boldsymbol{\vartheta}$ = `PortParameter(blocks)`, `blocks[i, :, :]` the Hermitian $r\times r$ block of pixel $i$; implement `portCount(rule)`, `applyPort!(Y, rule, j, X)` and `applyPortAdjoint!(Y, rule, j, X)` for $j\geq 2$. This is the photonic form, $\mathbf{L}_{2} = \mathbf{G}_{0}$ with every material and multiplier dependence in $\boldsymbol{\vartheta}$.
- Any other `RulePart`: implement `applyRule!(Y, rule, ϑ, X)` and the parameter's protocol, `parameterSize`, `absorbsPorts`, `absorb!` and `combineParameters!` (a `RuleParameter`, with `copy` and `Adapt.adapt_structure`).

`applyRule!(Y, rule, ϑ, X)` applies any rule, $\mathbf{Y} = \mathbf{R}(\boldsymbol{\vartheta})\mathbf{X}$; `ruleNormBound(rule, ϑ)` bounds $\lVert\mathbf{R}(\boldsymbol{\vartheta})\rVert_{2}$ from the rule's bounds (`operatorNormBound`, `portNormBound`; estimated from products where it gives none); `absorb!(ϑ, j, l, v)` adds $\mathbf{L}_{j}^{\dagger}\operatorname{Diagonal}(\mathbf{v})\mathbf{L}_{l}$ and its adjoint, and `combineParameters!(dest, α, sources)` forms $\sum_{t}\alpha_{t}\boldsymbol{\vartheta}_{t}$.
Optional methods unlock more routes, each behind a trait that is false by default: `rulePreconditioner(rule, ϑ, σ)`, a positive definite $\mathbf{M}\approx\lvert\mathbf{R}(\boldsymbol{\vartheta}) - \sigma\rvert$ given as any object with `ldiv!` (by default Jacobi's when the rule gives its diagonals: `operatorDiagonal` for an operator rule, `portDiagonal(rule, j)` and `portColumnNorms(rule, j)` for a port rule, which for a Green function one probe at a central pixel gives); `ruleFactorization(rule, ϑ, σ)` with `hasRuleFactorization(rule) = true`, a factorization of $\mathbf{R}(\boldsymbol{\vartheta}) - \sigma$ with `ldiv!`, `ruleInertia` and `perturbedPivots` (and optionally `backwardError`); and `ruleWitnesses(rule, ϑ, count)`, candidate vectors for the bottom of $\mathbf{R}(\boldsymbol{\vartheta})$'s spectrum (plane waves at the extremes of a translation-invariant operator's symbol, say), from which `TwoPathDavidson` starts.
`DenseRule(R₀)` and `DensePortRule(L₂, …)` are the reference rules: dense matrices with every optional method, each withheld on request (`factorization = false`; `preconditioner = :spectral`, `:diagonal` or `:identity`), for tests and small examples.

```julia
R₀ = [2.0 1.0 0.0; 1.0 2.0 1.0; 0.0 1.0 2.0]
rule = Quad.DenseRule(R₀)                     # the reference OperatorRule
ϑ = Quad.DiagonalParameter(0.5, ones(3))      # R(ϑ) = 0.5·R₀ + I
Quad.applyRule!(zeros(3), rule, ϑ, [1.0, 0.0, 0.0])   # [2.0, 0.5, 0.0]
Quad.ruleNormBound(rule, ϑ)                   # 0.5(2 + √2) + 1 = 2.707…
G₀ = [0.0 0.2 0.0; 0.2 0.0 0.2; 0.0 0.2 0.0]  # a stand-in for a Green function
port = Quad.DensePortRule(G₀)                 # the ports I and G₀
blocks = zeros(3, 2, 2)
blocks[:, 1, 1] .= 2.0                        # 2|xᵢ|²
blocks[:, 1, 2] .= 0.5                        # + Re(conj(xᵢ)(G₀x)ᵢ)
blocks[:, 2, 1] .= 0.5
ϑp = Quad.PortParameter(blocks)               # R(ϑp) = 2I + G₀
Quad.applyRule!(zeros(3), port, ϑp, [1.0, 0.0, 0.0])  # [2.0, 0.2, 0.0]
```

### 7.2 Rule terms in a quadratic

`RuleTerm(block, rule, ϑ)` puts a rule on a block: `rules` in the constructor, one term or a vector of them, at most one per block, and the block is labelled `:rule`.
The parameter is copied and converted to the quadratic's element type; the rule is shared by `copy`, `weightedSum` and `place`, and terms that a sum puts on one block must share their rule, whose parameters then combine: the same object, or rules equal by `==` (the reference rules compare their matrices, so that terms moved to a device one by one, each with a copy of the rule, still combine; build the terms of a rule of your own with one object, or define `==` for it).
Couplings attach to a rule's input as to any block, and to a port rule's outputs with `ports`: `PointwiseCoupling(k, l, rows, cols, ξ; ports = (1, 2))` couples coordinate $r_{i}$ of block $k$ to $(\mathbf{L}_{2}\mathbf{x}_{l})_{c_{i}}$, as a density couples to its field $\mathbf{G}_{0}\mathbf{p}$.
`evaluate`, `pair`, `hPair`, `hMul`, `applyA`, `normBound`, `weightedSum` and `place` take the rule parts through their products; `traceInner` throws `RuleUnsupportedError`, since a rule gives products, not entries.
For the solvers, each component of the couplings among the other blocks may touch at most one pixel of one rule, through ports its parameter absorbs (a `RuleCouplingError` names what does not compose; products, pairings and sums work regardless).

```julia
coupling = Quad.PointwiseCoupling(2, 1, [1, 2], [1, 2], [0.3, 0.3];
                                  ports = (1, 2))  # yᵢ ↔ (G₀x)ᵢ
qp = Quad.Quadratic(5; b = ones(5), D = [0.0, 0.0, 0.0, 1.0, 1.0],
                    blockSizes = [3, 2], couplings = coupling,
                    rules = Quad.RuleTerm(1, port, ϑp))
qp.labels                                     # [:rule :matrix; :matrix :matrix]
Quad.evaluate(qp, ones(5))                    # 10 − 6 − 0.8 − 2 − 0.36 ≈ 0.84
Ap = Matrix(Quad.applyA(qp, Matrix(1.0I, 5, 5)))   # the dense A, by products
Quad.evaluate(qp, ones(5)) ≈ 10 - sum(Ap)     # true
```

### 7.3 Solves and checks with rule parts

- `solve(q)` with `DirectSolve` eliminates the other blocks exactly into the rule's parameter and solves the rule block with its factorization when it has one: exact solves, and exact eigenvalue counts for the status and `negativeCount`.
  A rule without a factorization is solved instead by MINRES preconditioned with its `rulePreconditioner`, to `ruleTolerance` ($\sqrt{\varepsilon}$) within `ruleIterations` (1000), inside up to `ruleRefinementSteps` (10) steps of refinement on the true residual; such a solve has no counts (`negativeCount === nothing`).
- `definiteCheck(q)` with `DirectEigen`, and `InertiaCount`, need the rules' factorizations.
  `TwoPathDavidson(T; tolerance, maxIterations, paths, …)` needs only the rules' products and preconditioners: generalized Davidson on the rule blocks, with the other blocks eliminated exactly, its directions from the rule's preconditioner at its reduced parameter (`:reduced`), at its own (`:blockwise`) or both (`:both`, the default).
  Its bracket is `(-Inf, λ)`: from products it certifies a negative eigenvalue, never definiteness.
- `filteredCertificate(q; lower, upper = normBound(q), failureProbability = 1e-10)` certifies definiteness from products, with a probability: that $\mathbf{A}$ has no eigenvalue at or below zero, except with probability `failureProbability` over its random start, by Lanczos on a Chebyshev filter that is small on $[$`lower`, `upper`$]$ and large on $(-\infty, 0]$ (a `CertificateReport`; developer notes §11).
  `lower` and `upper` are tentative, a fraction of the $\lambda$ above and the norm bound: a wrong one makes the check inconclusive, never false.
  It costs about $1.3\sqrt{u/\ell}$ products per Lanczos step, about twenty steps, and labels nothing yet.
- `ConjugateGradient` and `PreconditionedLanczos` work as without rules, their preconditioners taking each rule's on its rows.

```julia
rp = Quad.solve(qp)
rp.status, rp.negativeCount                   # (:converged, 0)
rp.x ≈ Ap \ ones(5)                           # true
Quad.definiteCheck(qp).λ ≈ eigmin(Symmetric(Ap))   # true
productsOnly = Quad.Quadratic(5; b = ones(5), D = [0.0, 0.0, 0.0, 1.0, 1.0],
                              blockSizes = [3, 2], couplings = coupling,
                              rules = Quad.RuleTerm(1, Quad.DensePortRule(
                                  G₀; factorization = false), ϑp))
rs = Quad.solve(productsOnly)
rs.x ≈ rp.x, rs.negativeCount                 # (true, nothing)
dp = Quad.definiteCheck(productsOnly; method = Quad.TwoPathDavidson())
dp.λ ≈ eigmin(Symmetric(Ap)), dp.bracket[1]   # (true, -Inf)
Quad.filteredCertificate(productsOnly; lower = dp.λ / 2).certified   # true
```

### 7.4 Writing a rule: `checkRule`

A new rule is a subtype and its products; `checkRule(rule, ϑ; σ)` then checks it against references built from its own products and returns a `RuleReport`: Hermitian products, linearity in $\boldsymbol{\vartheta}$, the updates `absorb!` makes, the ports' adjoints, the preconditioner (Hermitian, positive definite, a fixed linear map), the norm bound, the factorization's residual and inertia, and the rule in a small coupled quadratic, solved, counted and checked by the methods above against the dense quadratic.
Run it on every new rule, on the device it will run on, before the rule enters a quadratic.
Each optional method then opens more: a preconditioner speeds MINRES and `TwoPathDavidson`, and a factorization (a sparse direct solver's, through `ldiv!`) brings exact solves, counts and `DirectEigen`.

```julia
# The 1D Laplacian tridiag(−1, 2, −1), matrix-free, by broadcasts alone (so
# that it runs on a GPU too).
struct Laplacian1D <: Quad.OperatorRule end
function Quad.applyOperator!(Y, ::Laplacian1D, X)
    n = size(X, 1)
    Y .= 2 .* X
    view(Y, 2:n, :) .-= view(X, 1:n-1, :)
    view(Y, 1:n-1, :) .-= view(X, 2:n, :)
    return Y
end
Quad.operatorNormBound(::Laplacian1D) = 4.0   # optional: ‖R₀‖₂ ≤ 4
# Optional: Jacobi's preconditioner |2w + d − σ|, floored, as a Diagonal.
Quad.rulePreconditioner(::Laplacian1D, ϑ, σ) =
    Diagonal(max.(abs.(2 .* ϑ.weight .+ ϑ.d .- σ), 1e-12))
ϑl = Quad.DiagonalParameter(1.0, fill(0.5, 8))     # R = R₀ + 0.5I
report = Quad.checkRule(Laplacian1D(), ϑl)
report.passed                                 # true
lap = Quad.Quadratic(10; b = ones(10), D = [zeros(8); 1.0; 1.0],
                     blockSizes = [8, 2],
                     rules = Quad.RuleTerm(1, Laplacian1D(), ϑl),
                     couplings = Quad.PointwiseCoupling(2, 1, [1, 2], [1, 8],
                                                        [0.2, 0.2]))
Quad.solve(lap).status                        # :converged (by MINRES)
Quad.definiteCheck(lap; method = Quad.TwoPathDavidson()).λ   # 0.6148…
# (2 − 2cos(π/9) + 0.5 = 0.6206 for the rule block alone)
```

### 7.5 Rules in a Lagrangian

A family whose representative carries a rule term needs nothing new: its `update!` writes the parameter, its `combine!` combines parameters with `combineParameters!` (which reads its sources before writing, so `T === Q` is safe), and every term on one block, the objective's included, shares the block's rule.
With rule parts the direct method forms the Hessian by one solve with its columns (`hessianReport(L, k).form === :solve`), and a Lagrangian whose rules give only products takes `eigenMethod = TwoPathDavidson()` for its definite checks, which label a slot `:violated` when they find a negative eigenvalue and otherwise leave it `:unverified`: from products, a positive $\lambda$ certifies nothing.

```julia
ϑ₀ = zeros(3, 2, 2)                           # qᵢ = c₀ᵢ − Re(conj(xᵢ)(G₀x)ᵢ)
ϑ₀[:, 1, 2] .= 0.5
ϑ₀[:, 2, 1] .= 0.5
c₀ = fill(0.1, 3)
representative = Quad.Quadratic(3; c = sum(c₀), rules = Quad.RuleTerm(
    1, port, Quad.PortParameter(ϑ₀)))         # the rule of the objective
localUpdate!(R, r) = (R.c = sum(r .* c₀); only(R.rules).ϑ.blocks .= r .* ϑ₀; R)
function localCombine!(T, λ, R, ν, Q)
    T.c = λ * R.c + ν * Q.c
    Quad.combineParameters!(only(T.rules).ϑ, [λ, ν],
                            [only(R.rules).ϑ, only(Q.rules).ϑ])
    return T
end
function localErrors!(E, x, Y)
    E[:, 1] .= c₀ .- real.(conj.(x) .* (G₀ * x))
    E[:, 2:end] .= .-real.(conj.(Y) .* (G₀ * Y))
    return E
end
energy = Quad.ConstraintFamily(representative, localUpdate!, localCombine!,
                               localErrors!; count = 3, label = :equality,
                               into = [1])
Lr = Quad.Lagrangian(qp, energy; multipliers = [0.2])
Quad.assemble!(Lr, 1)
Quad.solve!(Lr, 1)
Quad.definiteCheck!(Lr, 1); Quad.definiteness(Lr, 1)    # :verified
Quad.certificates(Lr, 1).certified            # true
Quad.hessian!(zeros(2, 2), Lr, 1)[1, 1] > 0   # true
Quad.hessianReport(Lr, 1).form                # :solve
```
