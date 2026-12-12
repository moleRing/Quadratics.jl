# Quadratics exports nothing: the tests import what they use, and reach
# internals as Quadratics._name.
import Quadratics
using Quadratics: BlockLayout, CarriedSplit, ComplexQuadratic,
    ConjugateGradient,
    DeviceBackend, DirectEigen, DirectSolve, Double64, FaerBackend,
    JuliaBackend, LUFactorization, LapackBackend, Lifted, LowRank,
    PointwiseCoupling, PointwiseFactorization, PointwiseStructure,
    PreconditionedLanczos, Quadratic, RuleUndefinedError, SplitLanczos,
    Workspace, applyA,
    applyA!, blockCount, blockRange, blockView, choleskySolve, cpuBackend,
    definiteCheck, embed, evaluate, factorLU, hMul, hMul!, hPair,
    hasNormBound, hermitianEigen, hermitianEigenvalues, hermitianInertia,
    homogeneousMatrix, innerProduct, isPositiveDefinite, lift,
    linearAlgebraBackend, multiply, multiply!, normBound, pair, place, scale,
    scale!, setCPUBackend!, solve, solveLU, spectrumBounds, traceInner,
    weightedSum,
    weightedSum!, solve!, definiteCheck!, sumPlan, SumPlan, InertiaCount,
    workspaceArray, constantTerm, linearTerm, OffsetDiagonal, blockPlan,
    BlockPlan
using Adapt
using JLArrays
using LinearAlgebra
using Random
using Test

# JLArrays is GPUArrays' reference backend: it runs on the CPU but behaves like
# a GPU array. With scalar indexing disallowed, any code path that would be
# slow or illegal on a real GPU throws.
JLArrays.allowscalar(false)

# A real GPU, opted into with QUADRATICS_CUDA=true: CUDA's CuArray joins the
# backends (test_quadratic.jl), with scalar indexing disallowed by the line
# above (the switch is GPUArrays', shared by every backend). CUDA.jl is not a
# test dependency, so that CI never installs it: run the tests from an
# environment that has it besides Quadratics and the test dependencies,
#     QUADRATICS_CUDA=true julia --project=ENV test/runtests.jl
const CUDA_TESTS = get(ENV, "QUADRATICS_CUDA", "false") == "true"
CUDA_TESTS && @eval using CUDA
CUDA_TESTS && !CUDA.functional() &&
    error("QUADRATICS_CUDA=true, but CUDA is not functional here")

@info "Test tier: " *
      (get(ENV, "QUADRATICS_EXTENDED", "false") == "true" ? "extended" :
                                                            "default") *
      " (set QUADRATICS_EXTENDED=true for the extended tier)"
CUDA_TESTS && @info "CuArray backend on $(CUDA.name(CUDA.device()))"

@testset "Quadratics" begin
    include("test_quadratic.jl")       # defines the shared helpers (rnd, …)
    include("test_blocks.jl")
    include("test_pointwise.jl")
    include("test_linalg.jl")          # defines the structured families
    include("test_solve.jl")
    include("test_blockedSolve.jl")
    include("test_blockPlan.jl")       # block plans and the block path
    include("test_lagrangianNeeds.jl") # in-place solves, sum plans, counts
    include("test_lagrangian.jl")      # families and the Lagrangian
    include("test_barrierModel.jl")    # the wall sources' barrier model
    include("test_rules.jl")           # rule parts (defines their helpers)
    include("test_ruleSolve.jl")       # the solvers with rule parts
    include("test_conformance.jl")     # the conformance kit for rules
    include("test_ruleLagrangian.jl")  # the Lagrangian with rule parts
    include("test_ruleParameter.jl")   # a rule with a parameter of its own
    include("test_certificate.jl")     # the filtered one-sided certificate
    include("test_stress.jl")          # randomized campaigns, dense references
    include("test_manual.jl")          # the manual's examples
end
