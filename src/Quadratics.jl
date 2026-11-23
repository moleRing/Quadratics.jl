"""
    Quadratics

An environment for quadratically constrained programs and their duals:
quadratics with diagonal, low-rank and rule parts, with their blocks, couplings
and weighted sums; the solves and definiteness checks of the dual with their
certificates; and the Lagrangian of an objective and constraint families,
assembled, solved and checked in evaluation slots at several multiplier points
at once, with its certificates, gradients, point errors and Hessians
(`src/qcqp/`). The math is in `docs/design-notes.md` and `docs/subsetSum.tex`.

The module exports nothing and declares its interface `public`, so callers
qualify names or import what they use:

    import Quadratics as Quad
    result = Quad.solve(q)

    using Quadratics: Quadratic, solve

Conventions:

- Maximization throughout: quadratics are written `c + 2 Re(bᴴx) − xᴴAx`, the
  primal is maximized and the dual minimized, as in dolphindes.
- Names follow the notes: camelCase for functions and variables, Greek letters
  where the notes use them, capitals for matrices and operators, wₖ for the
  wall sources and yₖ = A_λ⁻¹wₖ for their fields.
- Every type and operation works with GPU arrays: arrays are type parameters,
  and operations use broadcasts, reductions and matrix products, never scalar
  indexing. All arrays of a quadratic live on one device; an argument on
  another device is copied to the quadratic's, with a warning, since such
  copies on every call degrade performance.
- The variable splits into blocks, one per optimization variable (the design
  variable and its auxiliaries): factored parts live in factor groups on block
  supports, pointwise couplings join blocks, smaller quadratics are placed into
  larger ones by weighted sums, and the solvers work in the factor basis of the
  pointwise part, P − σ = T D_T Tᴴ (sparse Bunch–Kaufman).
- Solving with A and checking its definiteness (`solve`, `definiteCheck`) come
  in direct methods, which use the structure and are the ground truth, and
  iterative ones, which only multiply by A (`applyA!`); every result carries
  its certificates.
- Structure first (diagonal and low-rank parts), then three linear algebra
  pipelines behind one interface (`src/linalg/`): faer, called from Rust, for
  CPU arrays of machine floats; the vendor libraries for GPU arrays; and plain
  Julia for everything else, in particular the high-precision tiers Double64
  (double-double, DoubleFloats.jl's) and BigFloat, kept as an independent
  reference.
- Every struct is defined in `src/types.jl`; each source file puts its core
  functions first and the helpers they share after them.
"""
module Quadratics

using Adapt
using Compat: @compat
using DoubleFloats: Double64
using GPUArraysCore: AbstractGPUArray, AnyGPUArray
using Libdl
using LinearAlgebra
using Random: AbstractRNG, Xoshiro, randn, randn!
using SuiteSparse_jll: libamd

include("types.jl")                 # every struct and abstract type
include("linalg/backends.jl")
include("linalg/faer.jl")
include("linalg/lapack.jl")
include("linalg/julia.jl")
include("linalg/device.jl")
include("workspace.jl")
include("blocks.jl")
include("quadratic.jl")
include("placement.jl")
include("pointwise.jl")
include("solve.jl")
include("qcqp/families.jl")          # the Lagrangian: constraint families,
include("qcqp/lagrangian.jl")        # the type and its shared state,
include("qcqp/evalSlots.jl")         # the operations on an evaluation slot

# =============================================================================
# The public interface
# =============================================================================
#
# What the module is for: building quadratics (objectives, constraints and
# Lagrangians), evaluating and combining them, and the dual solves with their
# certificates. These names are meant to stay. Nothing is exported: the names
# are declared public (`@compat public`, from Compat.jl, a no-op on Julia 1.10,
# which has no `public`), and callers qualify them or import what they use.
# The comment above each group says where it is defined; every type it names
# is in src/types.jl.

# Quadratics and their parts.
#   Quadratic, ComplexQuadratic, LowRank, OffsetDiagonal   src/quadratic.jl
#   PointwiseCoupling (constructor)                        src/blocks.jl
@compat public Quadratic, ComplexQuadratic, LowRank, OffsetDiagonal, PointwiseCoupling

# The blocks of the variable.                             src/blocks.jl
@compat public blockCount, blockRange, blockView

# Evaluation: the value q(x), the pairing with the moment matrix of a point and
# the fields of its wall sources, and the constant and linear coefficient of q
# as a polynomial, whatever its storage.                  src/quadratic.jl
@compat public evaluate, pair, constantTerm, linearTerm

# Combination: weighted sums (Lagrangians) and their plans, scaling, placement
# into a larger set of blocks.                            src/placement.jl
@compat public weightedSum, weightedSum!, sumPlan, SumPlan, scale, scale!, place, embed

# Solving with A and checking its definiteness, with certificates.
#   solve(!), definiteCheck(!), the methods, their results src/solve.jl
#   PointwiseFactorization (an option of every method)     src/pointwise.jl
#   Workspace, workspaceArray (storage reused across calls) src/workspace.jl
@compat public solve, solve!, definiteCheck, definiteCheck!
@compat public DirectSolve, ConjugateGradient, DirectEigen, PreconditionedLanczos, InertiaCount, PointwiseFactorization
@compat public SolveResult, EigenResult, Workspace, workspaceArray

# The Lagrangian L(λ, ν) = q₀ + Σ_f (λ_f R_f + ν_f Q_f) of an objective and
# constraint families.
#   constraint families and the built-in structures       src/qcqp/families.jl
#   the type, its accessors, the operations on its shared state, and embedding
#   it into a larger layout (embed, above)                src/qcqp/lagrangian.jl
#   the operations on an evaluation slot, solve! and definiteCheck! among them
#                                                         src/qcqp/evalSlots.jl
@compat public ConstraintFamily, DiagonalFamily, ProductFamily, ScalarConstraint
@compat public Lagrangian, StaleEvalSlotError
@compat public currentEvalSlot, quadratic, moments, multipliers, activeMultipliers, labels, definiteness,
               wallDirection, wallSources
@compat public updateRepresentative!, compress!, addWallSource!, removeWallSource!, setWallMagnitudes!, accept!
@compat public setMultipliers!, assemble!, certificates, DualCertificates, gradient!, errors!, hessian!,
               hessianTimes!

# Moving a quadratic, or any array, between host and device: Adapt.adapt,
# reachable as Quadratics.adapt (the methods for this module's types are in
# src/quadratic.jl and src/blocks.jl).
@compat public adapt

# The double-double precision tier, DoubleFloats.jl's Double64.
@compat public Double64

# The linear algebra backend for CPU arrays: faer (the default) or LAPACK.
#                                                         src/linalg/backends.jl
@compat public setCPUBackend!, cpuBackend, FaerBackend, LapackBackend

# =============================================================================
# Lower-level names
# =============================================================================
#
# The machinery under the interface, public for the tests, the experiments and
# the port to dolphindes. It may change as the solvers do.

# The homogeneous form: lifted arrays, their pairing and the product with Q̂, the
# trace inner product, and the dense Q̂ (tests and small examples only).
#                                                         src/quadratic.jl
@compat public Lifted, lift, liftedFactor, hPair, hMul, hMul!, traceInner, homogeneousMatrix

# The operator A, the primitive of the iterative methods, and the bound on ‖A‖
# that scales the tolerances.                             src/quadratic.jl
@compat public applyA, applyA!, normBound

# The structure behind blocks, rules and the pointwise part.
#   BlockLayout, RuleUndefinedError                        src/blocks.jl
#   PointwiseStructure                                     src/pointwise.jl
@compat public BlockLayout, RuleUndefinedError, PointwiseStructure

# The abstract types of the methods.                      src/types.jl
@compat public SolveMethod, EigenMethod

# The linear algebra pipelines, behind one interface.     src/linalg/
@compat public LinearAlgebraBackend, DeviceBackend, JuliaBackend, linearAlgebraBackend
@compat public multiply, multiply!, innerProduct, solveLU, choleskySolve, isPositiveDefinite, hermitianEigen,
               hermitianInertia

# The CPU backend named by QUADRATICS_CPU_BACKEND, if any, when the module loads.
__init__()::Nothing = (_cpuBackend[] = _cpuBackendFromEnvironment(); nothing)

end # module
