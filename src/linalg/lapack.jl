# The LAPACK pipeline: CPU arrays of Float32, Float64, ComplexF32 and
# ComplexF64 through Julia's LinearAlgebra, that is BLAS and LAPACK behind
# libblastrampoline (OpenBLAS by default, MKL when MKL.jl is loaded), and
# SuiteSparse's AMD for the orderings of the sparse factorization. The
# parallel route to faer, selected with `setCPUBackend!`: for comparing the
# full stack on real problems, and for an install without Rust (developer
# notes §8).

# BLAS reads a matrix with unit stride down its columns; Julia's `mul!` sends
# anything else to its generic loops, much slower, without a word. Such
# operands are copied instead, and counted, so that the tests can check that
# the solvers' own calls never need a copy.
const _blasCopies = Threads.Atomic{Int}(0)

function multiply!(::LapackBackend, C::AbstractVecOrMat, A::AbstractVecOrMat,
                   B::AbstractVecOrMat, α::Real, β::Real)::AbstractVecOrMat
    _checkProduct(C, A, B)
    A, B = _unaliased(C, A, B)
    A, B = _blasOperand(A), _blasOperand(B)
    # A matrix-vector product stays one (gemv): B is a vector exactly when C
    # is.
    C isa AbstractVector && B isa AbstractMatrix && (B = vec(B))
    C isa AbstractMatrix && B isa AbstractVector && (B = reshape(B, :, 1))
    if _blasReady(C)
        mul!(C, A, B, α, β)
    else                              # write through a contiguous copy
        Threads.atomic_add!(_blasCopies, 1)
        out = iszero(β) ? similar(C, eltype(C), size(C)) : copy(C)
        copyto!(C, mul!(out, A, B, α, β))
    end
    return C
end

innerProduct(::LapackBackend, a::AbstractArray, b::AbstractArray)::Number =
    (_checkSameSize(a, b); dot(_asColumn(a), _asColumn(b)))

function factorLU(::LapackBackend, A::AbstractMatrix)::LUFactorization
    _checkSquare(A)
    F = lu(A; check = false)                    # getrf
    return LUFactorization(LapackBackend(), F.factors, F.ipiv, Int(F.info))
end

function _substitute!(::LapackBackend, F::LUFactorization,
                      X::AbstractVecOrMat)::AbstractVecOrMat
    isempty(X) && return X
    LAPACK.getrs!('N', F.factors, F.pivots, X)
    # As for faer: overflow means a singular matrix.
    all(isfinite, X) || throw(SingularException(0))
    return X
end

function choleskySolve(::LapackBackend, A::AbstractMatrix,
                       B::AbstractVecOrMat)::AbstractVecOrMat
    _checkSquare(A)
    _checkRightHandSide(A, B)
    X = _solutionLike(A, B)
    isempty(A) && return X
    F = cholesky(Hermitian(A, :L); check = false)
    issuccess(F) || throw(PosDefException(F.info))
    return ldiv!(F, X)
end

function hermitianEigen(::LapackBackend,
                        A::AbstractMatrix)::Tuple{Vector, Matrix}
    n = _checkSquare(A)
    n == 0 && return Vector{real(eltype(A))}(undef, 0),
                     Matrix{eltype(A)}(undef, 0, 0)
    F = eigen(Hermitian(A, :L))                 # syevr / heevr
    return F.values, F.vectors
end

function hermitianEigenvalues(::LapackBackend, A::AbstractMatrix)::Vector
    _checkSquare(A) == 0 && return Vector{real(eltype(A))}(undef, 0)
    return eigvals(Hermitian(A, :L))            # syevr / heevr, no vectors
end

# sytrf / hetrf (sytrf_rook / hetrf_rook where `rook`) on a copy of A's lower
# triangle, as `bunchkaufman` calls them: the factors as LAPACK leaves them,
# with its interchanges (`ipiv`), and B, block diagonal, from them.
function _factorLBLt(::LapackBackend, A::AbstractMatrix;
                     rook::Bool = false)::_LBLtFactorization
    n = _checkSquare(A)
    n == 0 && return _LBLtFactorization(LapackBackend(),
                                        Matrix{eltype(A)}(undef, 0, 0),
                                        (LinearAlgebra.BlasInt[], rook),
                                        (0, 0, 0), 0)
    F = bunchkaufman(Hermitian(A, :L), rook; check = false)
    D = F.D
    inertia, info = _blockInertia(real.(diag(D)), D.dl)
    return _LBLtFactorization(LapackBackend(), F.LD, (F.ipiv, rook), inertia,
                              info)
end

# sytrs / hetrs (or their rook forms) with the factors and interchanges.
function _substituteLBLt!(::LapackBackend, F::_LBLtFactorization{T},
                          X::AbstractVecOrMat)::AbstractVecOrMat where {T}
    isempty(X) && return X
    ipiv, rook = F.pivots
    if T <: Real
        rook ? LAPACK.sytrs_rook!('L', F.factors, ipiv, X) :
               LAPACK.sytrs!('L', F.factors, ipiv, X)
    else
        rook ? LAPACK.hetrs_rook!('L', F.factors, ipiv, X) :
               LAPACK.hetrs!('L', F.factors, ipiv, X)
    end
    return X
end

# Approximate minimum degree (SuiteSparse's AMD, of which faer's is a port:
# the orderings agreed on every pattern tried) for the pattern of A + Aᵀ, A
# given by 1-based compressed-column arrays. order[k] is the variable
# eliminated k-th.
function _amdOrder(::LapackBackend, n::Integer,
                   colPtr::AbstractVector{<:Integer},
                   rowIdx::AbstractVector{<:Integer})::Vector{Int}
    order = zeros(Int64, n)
    n == 0 && return Int.(order)
    status = ccall((:amd_l_order, libamd), Int64,
                   (Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Cdouble},
                    Ptr{Cdouble}),
                   n, Int64.(colPtr) .- 1, Int64.(rowIdx) .- 1, order, C_NULL,
                   C_NULL)
    status >= 0 || error("SuiteSparse's AMD failed (status $status)")
    return Int.(order) .+ 1
end

# =============================================================================
# Helpers
# =============================================================================

# An operand as BLAS reads it: with unit stride down its columns, or else a
# copy (counted in _blasCopies).
_blasOperand(A::Adjoint)::AbstractArray = adjoint(_blasOperand(parent(A)))
_blasOperand(A::Transpose)::AbstractArray =
    transpose(_blasOperand(parent(A)))
_blasOperand(A::AbstractArray)::AbstractArray =
    _blasReady(A) ? A : (Threads.atomic_add!(_blasCopies, 1); copy(A))

_blasReady(v::AbstractVector)::Bool = v isa StridedVector
_blasReady(A::AbstractMatrix)::Bool =
    A isa StridedMatrix &&
    (isempty(A) || (stride(A, 1) == 1 && stride(A, 2) >= max(size(A, 1), 1)))
