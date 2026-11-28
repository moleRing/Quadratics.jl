# The linear algebra pipelines: one interface, four implementations
# (developer notes §8). The types are in src/types.jl.
#
#   FaerBackend    CPU arrays of Float32, Float64, ComplexF32 or ComplexF64:
#                  faer, called from Rust (rust/, wrapped in faer.jl); the
#                  default.
#   LapackBackend  the same arrays through Julia's LinearAlgebra, BLAS and
#                  LAPACK (lapack.jl): the parallel route, chosen with
#                  `setCPUBackend!`.
#   DeviceBackend  GPU arrays: the vendor libraries through `mul!`, with small
#                  factorizations copied to the host (device.jl).
#   JuliaBackend   everything else, in particular the high-precision tiers
#                  Double64 (double-double) and BigFloat: plain Julia loops,
#                  written independently of faer and of LinearAlgebra's
#                  factorizations, so that they are a reference (julia.jl).
#
# Structure comes first: the quadratic type keeps diagonal and factored parts
# apart, so the dense work handed to these routines is r × n or r × r.
# Elementwise work (diagonal scalings, weighted sums) stays as broadcasts.

# The backend for CPU arrays of machine floats.
const _cpuBackend = Ref{Union{FaerBackend, LapackBackend}}(FaerBackend())

# -----------------------------------------------------------------------------
# Choosing the backend
# -----------------------------------------------------------------------------

"""
    setCPUBackend!(backend)

Select the backend for CPU arrays of Float32, Float64, ComplexF32 and
ComplexF64, [`FaerBackend`](@ref) (the default) or [`LapackBackend`](@ref),
and return the previous one. It is a process-wide setting, read by every call:
set it once, before computing, not per task. The environment variable
`QUADRATICS_CPU_BACKEND` (`faer` or `lapack`) sets it when the package loads;
[`cpuBackend`](@ref) returns the current one.
"""
function setCPUBackend!(backend::Union{FaerBackend, LapackBackend}
                        )::Union{FaerBackend, LapackBackend}
    previous = _cpuBackend[]
    _cpuBackend[] = backend
    return previous
end

"""
    cpuBackend()

The backend for CPU arrays of machine floats: `FaerBackend()` or
`LapackBackend()`, as set by [`setCPUBackend!`](@ref).
"""
cpuBackend()::Union{FaerBackend, LapackBackend} = _cpuBackend[]

"""
    linearAlgebraBackend(arrays...)

The backend for an operation on `arrays`: [`DeviceBackend`](@ref) if any is a
GPU array; the selected CPU backend ([`cpuBackend`](@ref)) if all are strided
CPU arrays (or adjoints and transposes of them) of one of the element types
Float32, Float64, ComplexF32 and ComplexF64; [`JuliaBackend`](@ref)
otherwise.
"""
function linearAlgebraBackend(arrays...)::LinearAlgebraBackend
    storages = map(_storage, arrays)
    any(a -> a isa AnyGPUArray, storages) && return DeviceBackend()
    T = eltype(first(storages))
    if T <: _FaerTypes && all(a -> a isa StridedArray && eltype(a) === T,
                             storages)
        return _cpuBackend[]
    end
    return JuliaBackend()
end

# -----------------------------------------------------------------------------
# Products
# -----------------------------------------------------------------------------

"""
    multiply!(C, A, B, α = true, β = false)
    multiply!(backend, C, A, B, α, β)

`C = α·A·B + β·C` for vectors and matrices, where `A` and `B` may be adjoints
or transposes (`U'`, `transpose(U)`) and `α`, `β` are real. As with `mul!`,
`β = 0` overwrites `C` without reading it.
"""
multiply!(C::AbstractVecOrMat, A::AbstractVecOrMat, B::AbstractVecOrMat,
          α::Real = true, β::Real = false)::AbstractVecOrMat =
    multiply!(linearAlgebraBackend(C, A, B), C, A, B, α, β)

"""
    multiply(A, B)
    multiply(backend, A, B)

The product `A·B` in a new array on the device of `B`; see
[`multiply!`](@ref).
"""
multiply(A::AbstractVecOrMat, B::AbstractVecOrMat)::AbstractVecOrMat =
    multiply(linearAlgebraBackend(A, B), A, B)

function multiply(backend::LinearAlgebraBackend, A::AbstractVecOrMat,
                  B::AbstractVecOrMat)::AbstractVecOrMat
    T = promote_type(eltype(A), eltype(B))
    C = B isa AbstractVector ? similar(_storage(B), T, size(A, 1)) :
                               similar(_storage(B), T, size(A, 1), size(B, 2))
    return multiply!(backend, C, A, B, true, false)
end

"""
    innerProduct(a, b)
    innerProduct(backend, a, b)

`aᴴb`, or `Σᵢⱼ conj(aᵢⱼ) bᵢⱼ` for matrices of the same size.
"""
innerProduct(a::AbstractArray, b::AbstractArray)::Number =
    innerProduct(linearAlgebraBackend(a, b), a, b)

# -----------------------------------------------------------------------------
# Solvers and eigendecompositions
# -----------------------------------------------------------------------------

"""
    solveLU(A, B)
    solveLU(backend, A, B)

`A⁻¹B` for a square `A`, by LU factorization with partial pivoting, in a new
array. Throws `SingularException` on an exactly zero pivot or a solution that
is not finite; it estimates no condition number, so a matrix singular only to
working precision gives a large, inaccurate solution.
"""
solveLU(A::AbstractMatrix, B::AbstractVecOrMat)::AbstractVecOrMat =
    solveLU(linearAlgebraBackend(A, B), A, B)

"""
    choleskySolve(A, B)
    choleskySolve(backend, A, B)

`A⁻¹B` for a Hermitian positive definite `A`, by Cholesky factorization, in a
new array. Only the lower triangle of `A` is read. Throws `PosDefException`
when `A` is not numerically positive definite.
"""
choleskySolve(A::AbstractMatrix, B::AbstractVecOrMat)::AbstractVecOrMat =
    choleskySolve(linearAlgebraBackend(A, B), A, B)

"""
    isPositiveDefinite(A)
    isPositiveDefinite(backend, A)

Whether the Cholesky factorization of the Hermitian matrix `A` (lower triangle
read) succeeds: the numerical test for the interior of the PSD cone.
"""
isPositiveDefinite(A::AbstractMatrix)::Bool =
    isPositiveDefinite(linearAlgebraBackend(A), A)

function isPositiveDefinite(backend::LinearAlgebraBackend,
                            A::AbstractMatrix)::Bool
    n = _checkSquare(A)
    rhs = similar(_storage(A), eltype(A), n)
    fill!(rhs, 0)
    try
        choleskySolve(backend, A, rhs)
        return true
    catch err
        err isa PosDefException || rethrow()
        return false
    end
end

"""
    hermitianEigen(A)
    hermitianEigen(backend, A)

The eigendecomposition of the Hermitian matrix `A` (lower triangle read):
`(values, vectors)`, the real eigenvalues in nondecreasing order and the
orthonormal eigenvectors as the columns of `vectors`, so `values[1]` and
`vectors[:, 1]` are the minimum eigenpair.
"""
hermitianEigen(A::AbstractMatrix)::Tuple{AbstractVector, AbstractMatrix} =
    hermitianEigen(linearAlgebraBackend(A), A)

"""
    hermitianInertia(A)
    hermitianInertia(backend, A)

The inertia `(i₊, i₋, i₀)` of the Hermitian matrix `A` (lower triangle read):
the numbers of its positive, negative and zero eigenvalues, from a
factorization PAPᵀ = LBLᴴ with symmetric pivoting (B block diagonal with
1 × 1 and 2 × 2 blocks; Bunch–Kaufman's partial pivoting in LAPACK and the
reference, faer's `PartialDiag`, which also searches the rest of the
diagonal) by Sylvester's law of inertia: each 1 × 1 block counts by its
sign and each 2 × 2 block by the signs of its two eigenvalues. About a ninth
of the work of [`hermitianEigen`](@ref), and as reliable: both are backward
stable, so the inertia is exact for a matrix within a small multiple of
ε‖A‖ of `A`.
"""
hermitianInertia(A::AbstractMatrix)::NTuple{3, Int} =
    hermitianInertia(linearAlgebraBackend(A), A)

# =============================================================================
# Helpers
# =============================================================================

function _cpuBackendFromEnvironment()::Union{FaerBackend, LapackBackend}
    choice = lowercase(get(ENV, "QUADRATICS_CPU_BACKEND", "faer"))
    choice in ("faer", "lapack") || error(
        "QUADRATICS_CPU_BACKEND must be \"faer\" or \"lapack\"; got " *
        "\"$choice\"")
    return choice == "lapack" ? LapackBackend() : FaerBackend()
end

# The array that holds the data of a (possibly transposed) operand.
_storage(A::Union{Adjoint, Transpose})::AbstractArray = parent(A)
_storage(A)::AbstractArray = A

# The operands of a product into C, copied where they share memory with C:
# no backend writes into an operand it is reading. Every multiply! takes them
# first, before C is touched.
function _unaliased(C::AbstractVecOrMat, A::AbstractVecOrMat,
                    B::AbstractVecOrMat)::Tuple
    Base.mightalias(C, _storage(A)) && (A = copy(A))
    Base.mightalias(C, _storage(B)) && (B = copy(B))
    return A, B
end

# A strided vector with the entries of a vector or matrix, in column order.
_asColumn(v::StridedVector)::AbstractVector = v
_asColumn(A::AbstractArray)::AbstractVector =
    A isa DenseArray ? vec(A) : vec(collect(A))

# The fill-reducing ordering of the sparse factorization, by the selected CPU
# backend (the two agree; see `_amdOrder` in faer.jl and lapack.jl).
_amdOrder(n::Integer, colPtr::AbstractVector{<:Integer},
          rowIdx::AbstractVector{<:Integer})::Vector{Int} =
    _amdOrder(cpuBackend(), n, colPtr, rowIdx)

function _checkProduct(C, A, B)::Nothing
    (size(A, 1) == size(C, 1) && size(A, 2) == size(B, 1) &&
     size(B, 2) == size(C, 2)) || throw(DimensionMismatch(
        "cannot store the product of a $(size(A, 1))×$(size(A, 2)) and a " *
        "$(size(B, 1))×$(size(B, 2)) array in a $(size(C, 1))×$(size(C, 2)) " *
        "array"))
    return nothing
end

_checkSameSize(a, b)::Bool = size(a) == size(b) || throw(DimensionMismatch(
    "the arrays have sizes $(size(a)) and $(size(b))"))

function _checkSquare(A)::Int
    size(A, 1) == size(A, 2) || throw(DimensionMismatch(
        "the matrix is $(size(A, 1))×$(size(A, 2)), not square"))
    return size(A, 1)
end

function _checkRightHandSide(A, B)::Nothing
    size(B, 1) == size(A, 1) || throw(DimensionMismatch(
        "the right-hand side has $(size(B, 1)) rows; the matrix is " *
        "$(size(A, 1))×$(size(A, 2))"))
    return nothing
end

# The inertia of a block diagonal Hermitian B with real diagonal `d` and
# subdiagonal `s`, a nonzero s[i] marking the 2 × 2 block at (i, i + 1).
function _blockInertia(d::AbstractVector{<:Real},
                       s::AbstractVector)::NTuple{3, Int}
    positive = negative = 0
    i = 1
    while i <= length(d)
        if i < length(d) && !iszero(s[i])
            μ₁, μ₂ = _eigen2(d[i], d[i+1], conj(s[i]))
            values, i = (μ₁, μ₂), i + 2
        else
            values, i = (d[i],), i + 1
        end
        positive += count(>(0), values)
        negative += count(<(0), values)
    end
    return positive, negative, length(d) - positive - negative
end

# The phase of x with unit modulus even for subnormal x: computed as
# x/|x|, a complex phase loses orthogonality there (developer notes §8).
_unitPhase(x::Real)::Real = sign(x)
_unitPhase(z::Complex)::Complex = cis(angle(z))

# Bunch and Kaufman's pivoting constant, (1 + √17)/8: it minimizes the bound
# on element growth per step.
(_bunchKaufmanα(::Type{RealT})::RealT) where {RealT} = (1 + sqrt(RealT(17))) / 8

# The eigendecomposition of the Hermitian [a ξ; conj(ξ) c] (a, c real), as a
# 2 × 2 Jacobi rotation: with ξ = |ξ|φ (|φ| = 1) and τ = (c − a)/(2|ξ|), t the
# smaller root of t² + 2τt − 1 = 0 gives the eigenvalues a − t|ξ| and c + t|ξ|
# (Rutishauser's formulas), and the eigenvectors
# Q = [cs sn; −conj(φ)sn conj(φ)cs], cs = 1/√(1 + t²), sn = t·cs.
# Returns (μ₁, μ₂, cs, sn, φ).
function _eigen2(a::RealT, c::RealT,
                 ξ::T)::Tuple{RealT, RealT, RealT, RealT, T} where {RealT<:Real,
                                                                   T<:Number}
    h = abs(ξ)
    iszero(h) && return (a, c, one(RealT), zero(RealT), one(T))
    # ξ/h is a unit phase to rounding unless ξ is subnormal, where its few
    # significant bits would leave |φ| ≠ 1 and Q not unitary.
    φ = h >= floatmin(RealT) ? ξ / h : _unitPhase(ξ)
    τ = (c - a) / (2h)
    t = (τ >= 0 ? one(RealT) : -one(RealT)) / (abs(τ) + sqrt(1 + τ^2))
    cs = 1 / sqrt(1 + t^2)
    return (a - t * h, c + t * h, cs, t * cs, φ)
end

# The Hermitian matrix that the lower triangle of A describes (CPU, Julia).
function _hermitianFromLower(A::AbstractMatrix)::Matrix
    n = _checkSquare(A)
    H = Matrix{eltype(A)}(undef, n, n)
    for j in 1:n
        H[j, j] = real(A[j, j])
        for i in j+1:n
            H[i, j] = A[i, j]
            H[j, i] = conj(A[i, j])
        end
    end
    return H
end
