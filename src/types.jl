# The types of the package in one place: every struct and abstract type, with
# its fields, and the type aliases they use. How each is built and used is
# documented with its constructors and operations, in the file named in its
# section. Types without a leading underscore are public; the others hold the
# internal state of the algorithms. The sections follow the order in which the
# types build on each other:
#
#   1. Linear algebra backends     src/linalg/
#   2. Workspaces                  src/workspace.jl
#   3. Blocks and couplings        src/blocks.jl
#   4. Quadratics                  src/quadratic.jl
#   5. Placement                   src/placement.jl
#   6. The pointwise part          src/pointwise.jl
#   7. Solve and definiteCheck     src/solve.jl
#   8. Constraint families         src/qcqp/families.jl
#   9. The Lagrangian              src/qcqp/lagrangian.jl, src/qcqp/evalSlots.jl

# =============================================================================
# 1. Linear algebra backends (src/linalg/)
# =============================================================================

"""
    LinearAlgebraBackend

The implementation that a linear algebra routine runs on: [`FaerBackend`](@ref)
or [`LapackBackend`](@ref) for CPU arrays of machine floats (see
[`setCPUBackend!`](@ref)), [`DeviceBackend`](@ref) for GPU arrays, or
[`JuliaBackend`](@ref). Every routine ([`multiply!`](@ref),
[`innerProduct`](@ref), [`solveLU`](@ref), [`choleskySolve`](@ref),
[`isPositiveDefinite`](@ref), [`hermitianEigen`](@ref),
[`hermitianInertia`](@ref)) picks one with [`linearAlgebraBackend`](@ref), and
also accepts one as its first argument, to compare pipelines on the same input.
"""
abstract type LinearAlgebraBackend end

"""
    FaerBackend()

faer, called from Rust, for CPU arrays of Float32, Float64, ComplexF32 and
ComplexF64: the default for them. Arrays and strided views are passed by
pointer and strides, without copies, and faer runs sequentially, so results
are reproducible run to run. faer's own double-double type (`fx128`) is not
used: it is broken in faer 0.24.4 (developer notes §8), so double-double runs
on [`JuliaBackend`](@ref).
"""
struct FaerBackend <: LinearAlgebraBackend end

"""
    LapackBackend()

Julia's LinearAlgebra for CPU arrays of Float32, Float64, ComplexF32 and
ComplexF64: BLAS for the products and LAPACK for the factorizations (`getrf`,
`potrf`, `syevr`/`heevr`, `sytrf`/`hetrf`) through libblastrampoline, so
OpenBLAS by default and MKL when MKL.jl is loaded, and SuiteSparse's AMD for
the orderings of the sparse factorization. The parallel route to
[`FaerBackend`](@ref), selected with [`setCPUBackend!`](@ref), with nothing to
build; its results agree with faer's to rounding. BLAS's thread count is
process-wide (`BLAS.set_num_threads`): with several computations running in
Julia threads, set it to 1.
"""
struct LapackBackend <: LinearAlgebraBackend end

"""
    DeviceBackend()

GPU arrays. Products go through `mul!`, which the GPU packages implement with
the vendor libraries (CUBLAS for CUDA). Factorizations are only needed for
small matrices (the r × r systems of the factored parts), so they are copied
to the host, solved there and copied back.
"""
struct DeviceBackend <: LinearAlgebraBackend end

"""
    JuliaBackend()

Plain Julia loops for any element type: the pipeline of the two
high-precision tiers, `Double64` and `Complex{Double64}` (double-double, about
32 digits, from DoubleFloats.jl) and BigFloat. Products, LU with partial
pivoting, Cholesky, Bunch–Kaufman inertia and the cyclic Jacobi method for
Hermitian eigendecompositions, written independently of faer and of
LinearAlgebra's factorizations as a reference for testing; it also accepts
machine floats, for comparing pipelines.
"""
struct JuliaBackend <: LinearAlgebraBackend end

# The element types that faer and LAPACK take.
const FaerTypes = Union{Float32, Float64, ComplexF32, ComplexF64}

# Internal: a strided view for faer, its data pointer, shape, strides in
# elements, and conjugation.
struct _FaerView{T}
    pointer::Ptr{T}
    rows::Int
    cols::Int
    rowStride::Int
    colStride::Int
    conjugate::Bool
end

# =============================================================================
# 2. Workspaces (src/workspace.jl)
# =============================================================================

# Storage that the solvers reuse across calls instead of allocating arrays of
# size n, kept by role, element type, size and device. Constructor and
# documentation: src/workspace.jl.
struct Workspace
    arrays::Dict{Any, Any}
end

# =============================================================================
# 3. Blocks and couplings (src/blocks.jl)
# =============================================================================

"""
    BlockLayout(sizes)

The split of x ∈ 𝔽ⁿ into K blocks, x = (x₁, …, x_K): the block sizes nₖ (all
positive) and their offsets oₖ = n₁ + … + nₖ₋₁, so that block k is
`x[oₖ+1 : oₖ+nₖ]`. Held on the host. A quadratic with n = 0 has no blocks.
Use [`blockCount`](@ref), [`blockRange`](@ref) and [`blockView`](@ref) rather
than the fields.
"""
struct BlockLayout
    sizes::Vector{Int}
    offsets::Vector{Int}
    function BlockLayout(sizes::AbstractVector{<:Integer})::BlockLayout
        all(>(0), sizes) || throw(ArgumentError(
            "block sizes must be positive; got $(collect(sizes))"))
        sizesCopy = collect(Int, sizes)
        offsets = isempty(sizesCopy) ? Int[] :
                  vcat(0, cumsum(sizesCopy)[1:end-1])
        return new(sizesCopy, offsets)
    end
end

"""
    RuleUndefinedError(k, l, operation)

Thrown by every operation on a quadratic whose block (k, l) is labelled
`:rule`: that block has a rule part (a matrix-free operator, such as the Green
function of photonic design) in addition to its stored parts, and rule-based
operations are not defined yet. Constructors, accessors, `copy`, `adapt` and
`show` do not throw.
"""
struct RuleUndefinedError <: Exception
    k::Int
    l::Int
    operation::String
end

# Pointwise entries of A between two blocks k < l by a one-to-one index map,
# A[blockRange(k)[rows[i]], blockRange(l)[cols[i]]] = ξ[i], and their
# Hermitian mirror, with the global indices of the gathers once placed in a
# quadratic. Constructors and documentation: src/blocks.jl.
struct PointwiseCoupling{T<:Number, TV<:AbstractVector{T}, TI}
    k::Int
    l::Int
    rows::Vector{Int}
    cols::Vector{Int}
    ξ::TV
    globalRows::TI   # oₖ .+ rows (a range, or on ξ's device); nothing unplaced
    globalCols::TI   # oₗ .+ cols
end

# =============================================================================
# 4. Quadratics (src/quadratic.jl)
# =============================================================================

# A factored part, −(Uᴴx + β)ᴴ C (Uᴴx + β): the directions U (the rows of the
# support's blocks only), one offset per direction β, the Hermitian core C,
# and the support, a list of blocks (nothing for every block). Constructors
# and documentation: src/quadratic.jl.
struct LowRank{T<:Number, TU<:AbstractMatrix{T}, TB<:AbstractVector{T},
               TC<:AbstractMatrix{T}}
    U::TU
    β::TB
    C::TC
    support::Union{Nothing, Vector{Int}}
    function LowRank{T}(U::AbstractMatrix, β::AbstractVector,
                        C::AbstractMatrix;
                        support = nothing)::LowRank{T} where {T<:Number}
        # Checked and copied as T, on one device (src/quadratic.jl).
        (; U, β, C, support) = _lowRankParts(T, U, β, C, support)
        return new{T, typeof(U), typeof(β), typeof(C)}(U, β, C, support)
    end
end

"""
    Lifted(top, body)

A lifted (homogeneous) array with m columns f̂ⱼ = (top[j], body[:, j]): `top`
is the length-m row of homogeneous coordinates and `body` the n × m rest. The
evaluation methods accept lifted arrays; a quadratic never stores one. Keeping
the homogeneous row apart means it never has to be indexed out of a GPU
array. See [`lift`](@ref) and [`liftedFactor`](@ref).
"""
struct Lifted{TT<:AbstractVector, TB<:AbstractMatrix}
    top::TT
    body::TB
    function Lifted(top::AbstractVector, body::AbstractMatrix)::Lifted
        # Checked, on one device (src/quadratic.jl).
        (; top, body) = _liftedParts(top, body)
        return new{typeof(top), typeof(body)}(top, body)
    end
end

# One side of an outer product (`LowRank(pairs; …)`), the affine form uᴴxₖ + β
# as (block k, or nothing for all of x; u; β).
const _AffineForm = Tuple{Union{Nothing, Int}, AbstractVector, Number}

# A diagonal part with offsets, −(x − o)ᴴ Diagonal(d) (x − o): the real
# entries d and the offsets o over the flat x (zero outside the support), and
# the support, a list of blocks (nothing for every block). Constructors and
# documentation: src/quadratic.jl.
struct OffsetDiagonal{TD<:AbstractVector{<:Real}, TO<:AbstractVector}
    d::TD
    o::TO
    support::Union{Nothing, Vector{Int}}
end

# A real-valued quadratic of x ∈ 𝔽ⁿ in the maximization convention,
#
#     q(x) = c + 2 Re(bᴴx) − Σ_t (x − o_t)ᴴD_t(x − o_t) − xᴴΞx
#            − (Uᴴx + β)ᴴC(Uᴴx + β),
#
# with its parts stored separately: the constant c; the linear part b, the
# real diagonal D of A and the factored part as factor groups, each `nothing`
# when absent; the diagonal's parts with offsets (`nothing` when every offset
# is zero, so that D is the whole diagonal part; otherwise OffsetDiagonals with
# distinct offsets whose entries sum to D); the block layout, the pointwise
# couplings Ξ between blocks and the rule labels; and the structure of the
# pointwise part D + Ξ. Constructors and documentation: src/quadratic.jl.
mutable struct Quadratic{T<:Number, RealT<:Real,
                         TB<:Union{Nothing, AbstractVector{T}},
                         TD<:Union{Nothing, Diagonal{RealT}},
                         TL<:Union{Nothing, Vector{<:LowRank{T}}},
                         TX<:Union{Nothing, Vector{<:PointwiseCoupling{T}}},
                         TP,
                         TO<:Union{Nothing, Vector{<:OffsetDiagonal}}}
    const n::Int
    c::RealT
    const b::TB
    const D::TD
    const lowRank::TL
    const layout::BlockLayout
    const couplings::TX
    const labels::Matrix{Symbol}
    const pointwise::TP   # nothing, or the couplings' PointwiseStructure
    const offsets::TO     # nothing, or the diagonal's parts (their d sum to D)
    function Quadratic{T}(n::Integer; c::Real = 0, b = nothing, D = nothing,
                          lowRank = nothing, blockSizes = nothing,
                          couplings = nothing, labels = nothing,
                          completeSquares::Bool = true
                          )::Quadratic{T} where {T<:Number}
        RealT = real(T)
        # Checked and copied as T, on one device (src/quadratic.jl).
        (; layout, labels, b, D, offsets, lowRank, couplings, pointwise) =
            _quadraticParts(T, n, b, D, lowRank, blockSizes, couplings,
                            labels)
        c = RealT(c)
        # The offsets of an expanded square (src/quadratic.jl).
        if completeSquares && b !== nothing && lowRank !== nothing
            c, b, lowRank = _completeSquares(c, b, lowRank, layout)
        end
        return new{T, RealT, typeof(b), typeof(D), typeof(lowRank),
                   typeof(couplings), typeof(pointwise), typeof(offsets)}(
            n, c, b, D, lowRank, layout, couplings, labels, pointwise,
            offsets)
    end
    # Internal: a quadratic with the layout, labels and pointwise structure of
    # `like` and new values for its parts, which have its structure (`copy`).
    # The structure holds no numbers, so it is shared rather than rebuilt.
    function Quadratic{T}(like::Quadratic, c::Real, b, D, lowRank, couplings,
                          offsets)::Quadratic{T} where {T<:Number}
        RealT = real(T)
        return new{T, RealT, typeof(b), typeof(D), typeof(lowRank),
                   typeof(couplings), typeof(like.pointwise),
                   typeof(offsets)}(
            like.n, RealT(c), b, D, lowRank, like.layout, couplings,
            like.labels, like.pointwise, offsets)
    end
end

# A quadratic of a complex variable: the same type, with element type
# Complex{RealT}. Constructor and documentation: src/quadratic.jl.
const ComplexQuadratic{RealT} = Quadratic{Complex{RealT}, RealT}

# =============================================================================
# 5. Placement (src/placement.jl)
# =============================================================================

# A quadratic placed into a container with more (or reordered) blocks: block k
# of `q` becomes block `into[k]`. Made by `place` (src/placement.jl).
struct PlacedQuadratic{Q<:Quadratic}
    q::Q
    into::Vector{Int}
end

# Internal: the exact merging of a factor group's fixed columns in a sum
# (src/placement.jl). Stacked column j of member m of the group becomes merged
# column columns[m][j]; merged column k is copied from column sources[k][2] of
# member sources[k][1], so the merged rank is length(sources). The merged core
# is Pᵀ blockdiag(αₜCₜ) P, P the 0/1 map from stacked to merged columns.
struct _ColumnMerge
    columns::Vector{Vector{Int}}
    sources::Vector{Tuple{Int, Int}}
end

# Pairs of row ranges, rows of one stacking against rows of another: the runs
# of blocks that two supports share (`_sharedRuns`, src/blocks.jl), and the
# row copies that re-sort a placed group's row blocks (src/placement.jl).
const _RangePairs = Vector{Tuple{UnitRange{Int}, UnitRange{Int}}}

# A member of a sum plan's factor group, (term, group, row copies), and a
# coupling pattern, (k, l, rows, cols) (src/placement.jl).
const _GroupMember = Tuple{Int, Int, _RangePairs}
const _CouplingPattern = Tuple{Int, Int, Vector{Int}, Vector{Int}}

"""
    SumPlan

The structure of a weighted sum Σₜ αₜqₜ of given terms, worked out once on the
host from the structures of the terms alone, never from the weights or the
values: what [`weightedSum`](@ref) and [`weightedSum!`](@ref) need to form the
sum, and what lets `weightedSum!` check its destination before writing
anything. Made by [`sumPlan`](@ref), which documents it; the methods of
`weightedSum` and `weightedSum!` that take terms make one per call.
"""
struct SumPlan
    layout::BlockLayout          # the container
    terms::Vector{Quadratic}     # the terms' quadratics (placed or not)
    maps::Vector{Vector{Int}}    # where each term's blocks go
    onContainer::Vector{Bool}    # the term is on the container's layout
    hasLinear::Bool
    hasDiagonal::Bool
    # The groups, one per distinct container support in order of first
    # appearance, each with its members in term order; a member's row copies
    # re-sort its row blocks when placement reorders them.
    groups::Vector{Tuple{Vector{Int}, Vector{_GroupMember}}}
    # For each group, how its stacked columns merge (nothing: none do).
    merges::Vector{Union{Nothing, _ColumnMerge}}
    # The coupling patterns in order of first appearance, each with its
    # members (term, coupling, reversed), reversed meaning that placement
    # swapped the blocks, so ξ enters conjugated.
    couplings::Vector{Tuple{_CouplingPattern, Vector{Tuple{Int, Int, Bool}}}}
    # The diagonal's parts with offsets when some term has offsets (empty
    # otherwise, the diagonal then summed whole): one per set of offsets that
    # agree wherever their supports overlap, in order of first appearance,
    # each with its support (container blocks) and members (term, part). The
    # offsets are compared when the plan is built and copied at every sum,
    # like fixed columns, so they must not change in between.
    offsets::Vector{Tuple{Vector{Int}, Vector{Tuple{Int, Int}}}}
end

# =============================================================================
# 6. The pointwise part (src/pointwise.jl)
# =============================================================================

# Internal: the structure, built with the quadratic from the coupling patterns.

# Index sets for gathers and scatters (`_indexSet`): a range where the indices
# are contiguous, and otherwise a device vector of type TI.
const _Indices{TI} = Union{UnitRange{Int}, TI}

# The pairs: the coordinates of each, first < second, as index sets (ranges
# for the pairs of an identity coupling between two blocks); and for each
# coupling, the entries of ξ that join a pair and the pairs they join (device
# vectors, used once per factorization), to assemble P's off-diagonal entries.
struct _Pairs{TI}
    first::_Indices{TI}
    second::_Indices{TI}
    entries::Vector{Tuple{TI, TI}}
end

# A front of the multifrontal factorization, over local variables numbered in
# (postordered) elimination order: the variables it eliminates (its columns),
# the static structure below them (its rows), its parent front (0 at a root)
# and children, and what it assembles, as positions in its static layout
# [columns; rows]: each child's rows, and the original off-diagonal entries of
# P it owns, (position of the row variable, of the column variable, coupling,
# index into ξ), where P[row, column] = ξ.
struct _Front
    columns::Vector{Int}
    rows::Vector{Int}
    parent::Int
    children::Vector{Int}
    childPositions::Vector{Vector{Int}}
    entries::Vector{NTuple{4, Int}}
end

# The sparse part: the components of three or more coordinates. Local
# variable v is global coordinate `coordinates[v]` (also on the device, for
# gathers and scatters); `component[v]` numbers its component. The fronts are
# listed children first, so each component's are consecutive, and `chunks`
# groups them into runs of whole components, the units that the factorization
# and its maps run in parallel, of `chunkSizes` variables each. `entries`
# lists P's off-diagonal entries by local variables, (row, column, coupling,
# index into ξ), for the certificate.
struct _SparseStructure{TI}
    coordinates::Vector{Int}
    deviceCoordinates::_Indices{TI}
    component::Vector{Int}
    components::Int
    fronts::Vector{_Front}
    chunks::Vector{UnitRange{Int}}
    chunkSizes::Vector{Int}
    entries::Vector{NTuple{4, Int}}
end

# A factor group in the factor basis: T⁻¹E_gU_g lives on the closure of the
# group's support, the blocks that share a component with it. Its rows are
# U_g's rows copied into place, then T⁻¹ on the pairs it touches (which pairs,
# and the rows of their first and second coordinates in the closure's
# stacking) and on the sparse components it touches (their local variables,
# on the host, and their rows in the stacking). `trivial` when it touches no
# coupled coordinate.
struct _GroupClosure{TI}
    support::Vector{Int}
    copies::_RangePairs
    pairColumns::_Indices{TI}
    pairFirstRows::_Indices{TI}
    pairSecondRows::_Indices{TI}
    sparseVariables::Vector{Int}
    sparseRows::_Indices{TI}
    trivial::Bool
end

"""
    PointwiseStructure

The structure of the pointwise part P = D + Ξ of a quadratic with couplings
(the field `q.pointwise`; `nothing` without couplings), built with the
quadratic from the coupling patterns and the factor groups' supports:

- the components that the couplings form: pairs, factored in closed form on
  the device, and larger components, factored by a sparse multifrontal LBLᴴ
  on the host, for which it holds the elimination order (approximate minimum
  degree) and the fronts, in chunks of whole components that the
  factorization and its maps work through on Julia's threads;
- for each factor group, its closure: the blocks that share a component with
  its support, where T⁻¹E_gU_g lives.

It holds no numbers. The solvers factor P − σ = T D_T Tᴴ at each shift they
need, as [`PointwiseFactorization`](@ref) describes (developer notes §5).
"""
struct PointwiseStructure{TI}
    largest::Int
    coupled::Int                 # the number of coupled coordinates
    pairs::_Pairs{TI}
    sparse::Union{Nothing, _SparseStructure{TI}}
    closures::Vector{_GroupClosure{TI}}
end

# How the solvers factor the pointwise part, P − σ = T D_T Tᴴ: the pivot
# threshold u of the sparse factorization. Constructor and documentation:
# src/pointwise.jl.
struct PointwiseFactorization
    pivotThreshold::Float64
    function PointwiseFactorization(pivotThreshold::Real
                                    )::PointwiseFactorization
        0 < pivotThreshold <= 1 || throw(ArgumentError(
            "pivotThreshold must be in (0, 1]; got $pivotThreshold"))
        return new(pivotThreshold)
    end
end

# Internal: the factorization of P − σ at one shift.

# The eigendecompositions of all pairs, as device vectors along the pairs: the
# eigenvalues of P on each (unshifted), the rotations (cs, sn, φ), and the
# largest backward error.
struct _PairEigen{TR, TV}
    μ₁::TR
    μ₂::TR
    cs::TR
    sn::TR
    φ::TV
    backwardError::Float64
end

# The factorization of the sparse part, T = L·blockdiag(Q) over the local
# variables, chunk by chunk, and D_T on all the local variables. The chunks
# share no variable, so each is factored and applied on its own, on Julia's
# threads, with the arithmetic of each row the same for any number of threads.
#
# In a chunk, L is stored by columns in elimination order, flat, so that one
# loop over it applies it: column j eliminates the variable pivots[j], and its
# multipliers below the unit diagonal are L[k] for rows rows[k],
# k in start[j]:start[j+1]-1. The fronts' explicit zeros are left out (adding
# a zero changes no nonzero entry). Then the eigenvectors of the chunk's
# diagonalized pivot blocks: the 2 × 2 pivots as (v₁, v₂, Q₁₁, Q₂₁, Q₁₂, Q₂₂),
# and the blocks left at roots as (variables, Q).
struct _SparseChunk{T}
    pivots::Vector{Int}
    start::Vector{Int}
    rows::Vector{Int}
    L::Vector{T}
    rotations::Vector{Tuple{Int, Int, T, T, T, T}}
    blocks::Vector{Tuple{Vector{Int}, Matrix{T}}}
end

struct _SparseFactor{T, RealT}
    chunks::Vector{_SparseChunk{T}}
    d::Vector{RealT}
end

# P − σ = T D_T Tᴴ over the flat x: D_T as a device vector `d` (d − σ on
# uncoupled coordinates), the pairs' eigendecompositions (shift-invariant, so
# reused for every σ of a call), the sparse part's factorization at σ (on the
# host), and the backward error.
struct _PointwiseFactor{TV, TP, TS}
    σ::Float64
    d::TV
    pairs::TP
    sparse::TS
    backwardError::Float64
end

# =============================================================================
# 7. Solve and definiteCheck (src/solve.jl)
# =============================================================================

"""
    SolveMethod

How [`solve`](@ref) applies A⁻¹: [`DirectSolve`](@ref) or
[`ConjugateGradient`](@ref).
"""
abstract type SolveMethod end

# The options of the direct solve. Constructor, defaults and documentation:
# src/solve.jl.
struct DirectSolve <: SolveMethod
    smallDiagonal::Float64
    coreTolerance::Float64
    singularTolerance::Float64
    refinementSteps::Int
    pointwise::PointwiseFactorization
    statusCounts::Bool
    function DirectSolve(smallDiagonal::Real, coreTolerance::Real,
                         singularTolerance::Real, refinementSteps::Integer,
                         pointwise::PointwiseFactorization,
                         statusCounts::Bool = true)::DirectSolve
        _checkNonnegative(; smallDiagonal, coreTolerance, singularTolerance,
                          refinementSteps)
        return new(smallDiagonal, coreTolerance, singularTolerance,
                   refinementSteps, pointwise, statusCounts)
    end
end

# The options of conjugate gradients. Constructor, defaults and
# documentation: src/solve.jl.
struct ConjugateGradient <: SolveMethod
    tolerance::Float64
    maxIterations::Int
    curvatureTolerance::Float64
    preconditioner::Symbol
    pointwise::PointwiseFactorization
    function ConjugateGradient(tolerance::Real, maxIterations::Integer,
                               curvatureTolerance::Real,
                               preconditioner::Symbol,
                               pointwise::PointwiseFactorization
                               )::ConjugateGradient
        _checkNonnegative(; tolerance, maxIterations, curvatureTolerance)
        _checkPreconditioner(preconditioner)
        return new(tolerance, maxIterations, curvatureTolerance,
                   preconditioner, pointwise)
    end
end

"""
    SolveResult

The result of [`solve`](@ref) and [`solve!`](@ref), with its certificates:

- `x`: x⊛, or A⁻¹W for `solve(q, W)` (the shape of W).
- `status`: `:converged`; `:notConcave` (direct: A has an eigenvalue below
  −singularTolerance·d_max, so x is a stationary point but not a maximizer);
  `:singular` (direct: an eigenvalue within singularTolerance·d_max of zero,
  or a breakdown, x then NaN); `:negativeCurvature` or `:maxIterations`
  (conjugate gradients).
- `residual`: the largest over columns of ‖e‖/(‖A‖‖x‖ + ‖rhs‖), the normwise
  backward error of the error e = rhs − Ax, computed from the parts of q (the
  factored form for x⊛), with ‖A‖ = `normBound(q)`.
- `iterations`: refinement steps (direct) or iterations (conjugate gradients).
- `products`: products of A with a single vector, the cost measure of the
  iterative methods (the direct methods count their residuals).
- `direction`: the unit direction of negative curvature (`:negativeCurvature`
  only), otherwise `nothing`.
- `negativeCount`: the number of negative eigenvalues of A (direct only),
  otherwise `nothing`.
- `factorizationError`: with couplings, the largest backward error of the
  factorizations P − σ = T D_T Tᴴ the method used; 0 when it used none.
- `coreRank`: the numerical rank of the factored part, the core eigenvalues
  the direct method kept (|Λᵢ| > coreTolerance·‖C‖); `nothing` for the
  iterative methods.
"""
struct SolveResult{TX, TD}
    x::TX
    status::Symbol
    residual::Float64
    iterations::Int
    products::Int
    direction::TD
    negativeCount::Union{Int, Nothing}
    factorizationError::Float64
    coreRank::Union{Int, Nothing}
end

"""
    EigenMethod

How [`definiteCheck`](@ref) checks the definiteness of A: by its minimum
eigenpair, with [`DirectEigen`](@ref), the ground truth, or
[`PreconditionedLanczos`](@ref), which only multiplies by A; or by inertia
counts alone, with [`InertiaCount`](@ref), which gives no eigenpair.
"""
abstract type EigenMethod end

# The options of the direct eigenvalue method. Constructor, defaults and
# documentation: src/solve.jl.
struct DirectEigen <: EigenMethod
    tolerance::Float64
    maxBisections::Int
    inverseIterations::Int
    smallDiagonal::Float64
    coreTolerance::Float64
    pointwise::PointwiseFactorization
    function DirectEigen(tolerance::Real, maxBisections::Integer,
                         inverseIterations::Integer, smallDiagonal::Real,
                         coreTolerance::Real,
                         pointwise::PointwiseFactorization)::DirectEigen
        _checkNonnegative(; tolerance, maxBisections, inverseIterations,
                          smallDiagonal, coreTolerance)
        return new(tolerance, maxBisections, inverseIterations,
                   smallDiagonal, coreTolerance, pointwise)
    end
end

# The options of preconditioned Lanczos. Constructor, defaults and
# documentation: src/solve.jl.
struct PreconditionedLanczos <: EigenMethod
    blockSize::Int
    tolerance::Float64
    krylovDimension::Int
    maxIterations::Int
    innerTolerance::Float64
    preconditioner::Symbol
    smallDiagonal::Float64
    pointwise::PointwiseFactorization
    function PreconditionedLanczos(blockSize::Integer, tolerance::Real,
                                   krylovDimension::Integer,
                                   maxIterations::Integer,
                                   innerTolerance::Real,
                                   preconditioner::Symbol,
                                   smallDiagonal::Real,
                                   pointwise::PointwiseFactorization
                                   )::PreconditionedLanczos
        blockSize >= 1 || throw(ArgumentError("blockSize must be at least 1"))
        krylovDimension >= 2 * blockSize || throw(ArgumentError(
            "krylovDimension must be at least 2·blockSize = " *
            "$(2 * blockSize)"))
        _checkNonnegative(; tolerance, maxIterations, innerTolerance,
                          smallDiagonal)
        _checkPreconditioner(preconditioner)
        return new(blockSize, tolerance, krylovDimension, maxIterations,
                   innerTolerance, preconditioner, smallDiagonal, pointwise)
    end
end

# The options of the definite check by inertia counts alone. Constructor,
# defaults and documentation: src/solve.jl.
struct InertiaCount <: EigenMethod
    singularTolerance::Float64
    smallDiagonal::Float64
    coreTolerance::Float64
    pointwise::PointwiseFactorization
    function InertiaCount(singularTolerance::Real, smallDiagonal::Real,
                          coreTolerance::Real,
                          pointwise::PointwiseFactorization)::InertiaCount
        _checkNonnegative(; singularTolerance, smallDiagonal, coreTolerance)
        return new(singularTolerance, smallDiagonal, coreTolerance, pointwise)
    end
end

"""
    EigenResult

The result of [`definiteCheck`](@ref) and [`definiteCheck!`](@ref), with its
certificates:

- `λ`: the minimum eigenvalue of A (direct: the midpoint of the bisection
  bracket; iterative: the Rayleigh quotient of `w`); `nothing` for
  [`InertiaCount`](@ref).
- `w`: a unit eigenvector, the wall direction; `nothing` for `InertiaCount`.
- `residual`: ‖Aw − λw‖/‖A‖, so some eigenvalue lies within ‖Aw − λw‖ of λ;
  that it is the minimum one is certified by inertia counts for the direct
  method and by the confirmed fixed point of the shift for preconditioned
  Lanczos. `NaN` for `InertiaCount`.
- `status`: `:converged`; `:stagnated` (preconditioned Lanczos: the shift is a
  confirmed fixed point, but ‖Aw − λw‖ stayed above the tolerance, which is
  below what the products resolve); or `:maxIterations`. For `InertiaCount`,
  the classification: `:definite`, `:singular` or `:notConcave`.
- `iterations`: counts of bisection, accelerated or not (direct), shift
  updates (iterative), or counts (`InertiaCount`).
- `products`: products of A with a single vector.
- `negativeCount`: the number of negative eigenvalues of A (direct only;
  `InertiaCount`: those below −singularTolerance·d_max), otherwise `nothing`.
- `factorizationError` and `coreRank`: as in [`SolveResult`](@ref).
- `bracket`: `(lower, upper)`, the bounds on λ_min that the method certifies,
  ±Inf where it certifies none. `DirectEigen`: the bisection bracket, count 0
  at `lower` and at least 1 at `upper`, so lower ≤ λ_min < upper to the
  rounding of the counts (λ itself, twice, for the trivial structures).
  `PreconditionedLanczos`: below, the shift of the confirming run, under
  which it found no eigenvalue (−Inf without a confirmed fixed point); above,
  λ, a Rayleigh quotient. `InertiaCount`: ±singularTolerance·d_max, as its
  counts place λ_min.
"""
struct EigenResult{TR, TW, TB}
    λ::TR
    w::TW
    residual::Float64
    status::Symbol
    iterations::Int
    products::Int
    negativeCount::Union{Int, Nothing}
    factorizationError::Float64
    coreRank::Union{Int, Nothing}
    bracket::Tuple{TB, TB}
end

# Internal: the direct methods' compressed structure and bordered systems.

# A factor group with its core compressed to an invertible diagonal,
# U ← UQ₊ and β ← Q₊ᴴβ (the compression, src/solve.jl).
struct _CompressedGroup{TU, TB}
    support::Vector{Int}
    U::TU                    # the rows of the support × p_g
    β::TB                    # p_g
    columns::UnitRange{Int}  # the group's columns in the stacked core Λ
end

struct _Compressed{RealT, TD, TP, TG, TL}
    layout::BlockLayout
    d::TD                    # n, real
    prototype::TP            # n × 0, on the device, of the factored eltype
    groups::Vector{TG}       # the groups that keep columns
    Λ::TL                    # p, real, on the device
    Λhost::Vector{RealT}     # the same, on the host
    normU²::RealT            # ‖U₊‖₂² of the stacked U₊
    normA::RealT             # normBound(q)
    dMax::RealT              # max|dᵢ| = ‖D‖, or normBound(q) for D = 0
end

# The split of the coordinates into the small set S, |dᵢ − center| ≤
# threshold, and the rest S̄, with what the bordered systems need of S on the
# host. One partition serves every shift σ with |dᵢ − σ| bounded away from
# zero on S̄.
struct _Partition{TM, TS, T, RealT}
    small::TM                # the mask of S
    S::TS                    # the indices of S
    US::Matrix{T}            # U_S, on the host
    dS::Vector{RealT}        # d_S, on the host
end

# The bordered system of A − σI: the coordinates of S stay in the system and
# those of S̄ are eliminated through the diagonal (src/solve.jl).
struct _BorderedSystem{TI, TS, TB, RealT}
    # 1/(dᵢ − σ) on S̄, 0 on S (nothing when only counting); workspace
    # storage, valid until the next system for solving is built.
    inverseDiagonal::TI
    S::TS                    # indices of S
    B::TB                    # the equilibrated matrix, on the host
    equilibration::Vector{RealT}
    negativeRest::Int        # #{i ∈ S̄: dᵢ < σ}
end

# The shifted systems A − σ of one call of a direct method, with what does not
# depend on the shift computed once (src/solve.jl).
struct _ShiftedSystems{Q, M, P, G, F, RealT}
    q::Q
    method::M
    workspace::Workspace
    pairs::P             # the pairs' eigendecompositions, or nothing
    onPairs::G           # each group's rows rotated on the pairs, or nothing
    fixed::F             # (factor, compressed) for every shift, or nothing
    normA::RealT         # normBound(q)
    scale::RealT         # the row-sum bound on ‖D + Ξ‖ (with couplings)
    dMax::RealT          # the diagonal scale d_max of the tolerances
    # The largest backward error so far, and the core eigenvalues kept (the
    # same at every shift).
    factorizationError::Base.RefValue{Float64}
    coreRank::Base.RefValue{Int}
end

# What every right-hand side of a direct solve shares, at σ = 0 (src/solve.jl):
# the shifted systems, the factorization of the pointwise part (nothing without
# couplings) and the compression in its factor basis, the partition into S and
# S̄ and the bordered system, with the count of negative eigenvalues and the
# status from the counts. A Lagrangian's evaluation slot keeps the setup of its
# last solve for its Hessian and its definite checks (src/qcqp/evalSlots.jl).
struct _DirectSetup{SS<:_ShiftedSystems, F, C<:_Compressed, P<:_Partition,
                    B<:_BorderedSystem}
    systems::SS
    factor::F
    compressed::C
    partition::P
    system::B
    negativeCount::Int
    status::Symbol
end

# Internal: preconditioned Lanczos.

# The congruence F of one Lanczos run at the shift σ: x = F x̃ and
# N = Fᴴ(A − σ)F (src/solve.jl).
struct _Congruence{Q, F, S, RealT}
    q::Q
    factor::F                    # the factorization of P − σ, or nothing
    scaling::S
    σ::RealT
end

# =============================================================================
# 8. Constraint families (src/qcqp/families.jl)
# =============================================================================

# A collection of underlying constraints that share one structure: the
# representative R (a quadratic on the family's own blocks), the functions
# that write a vector into it (update!), combine λR + νQ within the structure
# (combine!) and give the point errors of the underlying constraints
# (errors!), their number n_f (which sizes the point errors E_f,
# n_f × (1 + K)), the placement of the family's blocks, its label, and the
# columns that no function writes. A family without a combine function
# (FC = Nothing) is a scalar constraint: one constraint, entering as λR, with
# no compressed constraint. Constructors and documentation:
# src/qcqp/families.jl.
struct ConstraintFamily{Q<:Quadratic, FU, FC, FE, FX}
    representative::Q
    update!::FU
    combine!::FC
    errors!::FE
    count::Int                           # n_f
    into::Union{Nothing, Vector{Int}}    # nothing: the Lagrangian's first
    label::Symbol                        # :equality or :inequality
    fixedColumns::FX                     # an entry of sumPlan's fixedColumns
end

# The functions of the built-in structures, as callable structs that hold the
# family's data, so that `adapt` moves them with the Lagrangian.

# DiagonalFamily: qᵢ(x) = c₀ᵢ + 2 Re(conj(b₀ᵢ)xᵢ) − d₀ᵢ|xᵢ|².
struct _DiagonalUpdate{C, B, D}
    c₀::C
    b₀::B
    d₀::D
end
struct _DiagonalCombine end
struct _DiagonalErrors{C, B, D}
    c₀::C
    b₀::B
    d₀::D
end

# ProductFamily: qᵢ(x) = Re[conj(sᵢxᵢ + tᵢ)(aᴴx + α)].
struct _ProductUpdate{S, T}
    s::S
    t::T
end
struct _ProductCombine end
struct _ProductErrors{S, T, A, N<:Number}
    s::S
    t::T
    a::A
    α::N
end

# ScalarConstraint: one constraint q, whose point errors pair q with each
# column.
struct _ScalarUpdate end
struct _ScalarErrors{Q<:Quadratic}
    q::Q
end

# The built-in structures, as aliases of ConstraintFamily with their
# functions' types and the representative's element type T:
# `family isa DiagonalFamily` tests a family's structure,
# `family isa DiagonalFamily{Float32}` its element type too, and
# `DiagonalFamily{T}(…)` builds one in T.
const DiagonalFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_DiagonalUpdate,
                                           _DiagonalCombine, <:_DiagonalErrors}
const ProductFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_ProductUpdate,
                                          _ProductCombine, <:_ProductErrors}
const ScalarConstraint{T} = ConstraintFamily{<:Quadratic{T}, _ScalarUpdate,
                                             Nothing, <:_ScalarErrors}

# =============================================================================
# 9. The Lagrangian (src/qcqp/lagrangian.jl, src/qcqp/evalSlots.jl)
# =============================================================================

"""
    HessianReport

How the last [`hessian!`](@ref) on an evaluation slot formed its Hessian, and
what it can say about its accuracy ([`hessianReport`](@ref)):

- `form`: `:energy`, the direct method's energy split, or `:quadrature`,
  conjugate gradients with quadrature bounds (developer notes §10).
- `status`: `:converged`; `:singular` when the bordered system or A is
  singular, or `:negativeCurvature` when conjugate gradients find A not
  positive definite (H is then NaN); `:maxIterations` when conjugate
  gradients stop before the bounds meet the tolerance; `:stagnated` when
  they met it but rounding along stiff factored directions stalled the
  iterates above it, so that the drift between the recurrence and the true
  residuals exceeds the tolerance (developer notes §10). H is then the
  estimate reached.
- `cancellation`: the factor by which rounding is amplified, the entries'
  rounding errors being about `cancellation`·ε on the scale of the diagonal.
  For the energy split, its largest cancellation factor over the active
  terms, Σ|energies| / |Σ energies| ≥ 1 for each term's diagonal entry, 1
  when D, Λ and so A are positive definite; it does not see the bordered
  system's own conditioning, which dependent factored columns can spoil. For
  the quadrature, the largest condition of the inner products that form the
  diagonal, Σ|z|ᴴ|ĝ| / Σ zᴴĝ, large for columns along stiff factored
  directions, where the solves' z is nearly orthogonal to ĝ; sums of n
  terms, they round to about √n times it (developer notes §10).
- `residual`: the largest residual of the solves of the Hessian's columns
  ĝ, ‖ĝ − A_λz‖/(‖A_λ‖‖z‖ + ‖ĝ‖) from the true residuals; `NaN` for
  `:energy`, which solves nothing beyond the bordered system.
- `errorBound`: the relative accuracy of H, τ̂ = maxᵢ βᵢ/Hᵢᵢ, so that
  |Hᵢⱼ − H⋆ᵢⱼ| ≤ τ̂·√(HᵢᵢHⱼⱼ) for the exact Hessian H⋆, to which the rounding
  of the inner products adds about √n·`cancellation`·ε; `Inf` when no bound
  was certified; `NaN` for `:energy`. A bound with `:converged` and
  `:maxIterations`; with `:stagnated`, an estimate of the accuracy reached
  (within a factor of three of the errors measured, developer notes §10).
- `bounds`: the vector β on the 2F multipliers (zero for inactive ones):
  |H⋆ᵢⱼ − Hᵢⱼ| ≤ √(βᵢβⱼ), so |H⋆ᵢᵢ − Hᵢᵢ| ≤ βᵢ, in the same sense as
  `errorBound`; H is below H⋆ on the diagonal in exact arithmetic. Empty
  for `:energy`.
- `eigenvalueBound`: the lower bound μ on the smallest eigenvalue of the
  preconditioned A_λ that the bounds rest on, certified by an inertia count;
  0 when none was (the bounds are then `Inf`); `NaN` for `:energy`.
- `iterations`: the conjugate gradients' iterations; 0 for `:energy`.

No certificate depends on the Hessian: it chooses the next multipliers, and
the dual's certificates are recomputed wherever the step lands.
"""
struct HessianReport
    form::Symbol
    status::Symbol
    cancellation::Float64
    residual::Float64
    errorBound::Float64
    bounds::Vector{Float64}
    eigenvalueBound::Float64
    iterations::Int
end

# One evaluation slot of a Lagrangian: its multipliers (λ, ν), its copies T_f
# of the families' structures (nothing for scalar constraints, which enter by
# their representative), the assembled quadratic and the plan of its sum, the
# moment factor [x Ŷ] with Ŷ allocated for K_max sources, the wall direction,
# the results of its last solve and definite check, its definiteness label and
# its stage; the setup of its last direct solve, valid while it is solved, in
# storage of its own, and the report of its last Hessian. Built and documented
# in src/qcqp/lagrangian.jl.
mutable struct _EvalSlot{RealT<:Real, Q<:Quadratic, V<:AbstractVector,
                         M<:AbstractMatrix}
    const multipliers::Vector{RealT}     # λ₁, …, λ_F, ν₁, …, ν_F
    const copies::Vector{Union{Nothing, Quadratic}}
    const quadratic::Q
    const plan::SumPlan
    const x::V
    const Ŷ::M
    const wall::V
    hasWall::Bool
    stationary::Union{Nothing, SolveResult}
    fields::Union{Nothing, SolveResult}
    check::Union{Nothing, EigenResult}
    definiteness::Symbol    # :unverified, :violated, :verified or :singular
    stage::Symbol           # :multipliers, :assembled or :solved
    const setupWorkspace::Workspace      # the kept setup's arrays
    setup::Union{Nothing, _DirectSetup}
    hessian::Union{Nothing, HessianReport}
end

# What a workspace keeps for hessianTimes!: copies of the families'
# structures and a quadratic of the evaluation slots' structure, into which
# Q(v) = Σⱼ vⱼqⱼ is assembled.
struct _WorkspaceScratch{Q<:Quadratic}
    copies::Vector{Union{Nothing, Quadratic}}
    quadratic::Q
    plan::SumPlan
end

# The Lagrangian L(λ, ν) = q₀ + Σ_f (λ_f R_f + ν_f Q_f) of an objective and
# constraint families, assembled in evaluation slots at several multiplier
# points. It owns its storage: the objective and the families'
# representatives and compressed constraints (shared by the evaluation
# slots), the wall sources, the evaluation slots, and the workspaces the
# caller asked for, each with its scratch for hessianTimes!. Constructor and
# documentation: src/qcqp/lagrangian.jl.
mutable struct Lagrangian{T<:Number, RealT<:Real, Q<:Quadratic, S<:_EvalSlot,
                          M<:AbstractMatrix, SM, EM}
    const objective::Q
    const families::Vector{ConstraintFamily}
    const representatives::Vector{Quadratic}
    const compressed::Vector{Union{Nothing, Quadratic}}
    const folded::Vector{Bool}           # Q_f active: folded at least once
    const into::Vector{Vector{Int}}      # where each family's blocks go
    const evalSlots::Vector{S}
    current::Int
    const workspaces::Vector{Workspace}
    const scratch::Vector{Union{Nothing, _WorkspaceScratch}}
    const Ŵ::M                           # unit directions, n × K_max
    const μ::Vector{RealT}               # magnitudes of the K active sources
    const solveMethod::SM
    const eigenMethod::EM
end

"""
    StaleEvalSlotError(evalSlot, stage, needed, operation)

Thrown by an operation on an evaluation slot of a [`Lagrangian`](@ref) whose
stage is earlier than the one it needs: the slot's quadratic is valid only
once it is assembled at its multipliers (`:assembled`), and its moment factor
only once it is solved (`:solved`). Every change to the multipliers, a
representative or a compressed constraint sends a slot back to
`:multipliers`, and a new wall source sends a solved slot back to
`:assembled`.
"""
struct StaleEvalSlotError <: Exception
    evalSlot::Int
    stage::Symbol
    needed::Symbol
    operation::String
end

"""
    DualCertificates

The certificates of a solved evaluation slot of a [`Lagrangian`](@ref)
([`certificates`](@ref)), in the notation of the developer notes, §1:

- `dual`: the dual value D(λ) = q_λ(x⊛), the Lagrangian's stationary value.
- `energy`: the wall-source energy R = Σₖ μₖ² Re(ŵₖᴴŷₖ).
- `penalizedDual`: D̆ = D + R.
- `shor`: the Shor value P̆ = pair(q₀, x⊛, Y), with Y = Ŷ diag(μ).
- `gap`: the gap term λᵀe = Σ_f (λ_f g_f + ν_f g_{F+f}), g the gradient.
- `pointErrors`: ‖e‖∞, the largest point error of the underlying constraints
  of every family.
- `defect`: |D̆ − P̆ − λᵀe − 2R|, the defect of the identity
  D̆ − P̆ = λᵀe + 2R, zero to the accuracy of the solve: a check for free.
- `definiteness`: the slot's label, `:unverified`, `:violated`, `:verified`
  or `:singular`.
- `inCone`: every active inequality multiplier is nonnegative.
- `certified`: the label is `:verified` and the multipliers are in the cone,
  so D(λ) is a certified bound (for valid representatives and folds, which
  nothing checks); otherwise it is the stationary value only.
- `status`, `residual`, `factorizationError`, `coreRank`: the solve's: the
  first status that is not `:converged` (the stationary point's first), the
  larger residual and factorization error.
- `stationary`, `fields`: the two `SolveResult`s (`fields` is `nothing`
  without wall sources); `definiteCheck`: the slot's last `EigenResult`, or
  `nothing`.
"""
struct DualCertificates{R<:Real}
    dual::R
    energy::R
    penalizedDual::R
    shor::R
    gap::R
    pointErrors::R
    defect::R
    definiteness::Symbol
    inCone::Bool
    certified::Bool
    status::Symbol
    residual::Float64
    factorizationError::Float64
    coreRank::Union{Int, Nothing}
    stationary::SolveResult
    fields::Union{Nothing, SolveResult}
    definiteCheck::Union{Nothing, EigenResult}
end
