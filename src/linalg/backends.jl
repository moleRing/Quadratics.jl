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
    solveLU(F, B)

`A⁻¹B` for a square `A`, by LU factorization with partial pivoting, in a new
array; with a factorization `F` kept by [`factorLU`](@ref), without factoring
again. Throws `SingularException` on an exactly zero pivot, whatever `B` (an
empty one too), or a solution that is not finite; it estimates no condition
number, so a matrix singular only to working precision gives a large,
inaccurate solution. With `F`, the entries of `B` must convert to the
factorization's element type without loss, and a `B` on a device is solved
on the host.
"""
solveLU(A::AbstractMatrix, B::AbstractVecOrMat)::AbstractVecOrMat =
    solveLU(linearAlgebraBackend(A, B), A, B)

# faer and LAPACK alike: the shared checks, then a factorization and its
# substitutions, so that both report a zero pivot as the reference does.
function solveLU(backend::Union{FaerBackend, LapackBackend}, A::AbstractMatrix,
                 B::AbstractVecOrMat)::AbstractVecOrMat
    _checkSquare(A)
    _checkRightHandSide(A, B)
    isempty(A) && return _solutionLike(A, B)
    return solveLU(factorLU(backend, A), B)
end

function solveLU(F::LUFactorization{T},
                 B::AbstractVecOrMat)::AbstractVecOrMat where {T}
    _checkRightHandSide(F.factors, B)
    promote_type(T, eltype(B)) === T || throw(ArgumentError(
        "a right-hand side of element type $(eltype(B)) does not convert " *
        "to the factorization's, $T; factor the matrix in the wider type"))
    linearAlgebraBackend(B) isa DeviceBackend &&
        return _onDeviceOf(B, solveLU(F, Array(B)))
    F.info == 0 || throw(SingularException(F.info))
    # Each backend's substitutions overwrite a host array of F's element
    # type with the solution.
    return _substitute!(F.backend, F, _solutionLike(F.factors, B))
end

"""
    factorLU(A)
    factorLU(backend, A)

The LU factorization with partial pivoting of a square `A`, kept for the
solves of several right-hand sides: an [`LUFactorization`](@ref) `F`, with
which `solveLU(F, B)` is `solveLU(A, B)` bit for bit for a `B` of `A`'s
element type. `A` is not modified, and a matrix on a device is factored on
the host. A singular `A` does not throw here: the solves do.
"""
factorLU(A::AbstractMatrix)::LUFactorization =
    factorLU(linearAlgebraBackend(A), A)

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
    hermitianEigenvalues(A)
    hermitianEigenvalues(backend, A)

The eigenvalues of the Hermitian matrix `A` (lower triangle read), real and
in nondecreasing order, without the eigenvectors that
[`hermitianEigen`](@ref) forms, for a quantity that needs only them (‖U‖₂²
from a Gram matrix). In the Julia pipeline they are `hermitianEigen`'s bit
for bit; faer and LAPACK take routines of their own, which agree with it to
rounding.
"""
hermitianEigenvalues(A::AbstractMatrix)::AbstractVector =
    hermitianEigenvalues(linearAlgebraBackend(A), A)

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

# The inertia from the factorization that `_factorLBLt` keeps, on the host.
hermitianInertia(backend::Union{FaerBackend, LapackBackend, JuliaBackend},
                 A::AbstractMatrix)::NTuple{3, Int} =
    _factorLBLt(backend, A).inertia

# -----------------------------------------------------------------------------
# The LBLᴴ factorization kept for counts and solves (internal)
# -----------------------------------------------------------------------------

# _factorLBLt(A; rook = false), _factorLBLt(backend, A; rook = false): the
# factorization PAPᵀ = LBLᴴ of the Hermitian matrix A (lower triangle read)
# that `hermitianInertia` counts from, kept for its inertia (`F.inertia`)
# and for the solves of several right-hand sides (`_solveLBLt(F, B)`), so
# that one factorization serves a small system's count and every solve with
# it (developer notes §6). The pivoting is `hermitianInertia`'s, or rook
# pivoting where `rook` (faer's `Rook`, LAPACK's `hetrf_rook`; the reference
# pipeline has only partial pivoting). A is not modified, a matrix on a
# device is factored on the host, and a singular A does not throw here: the
# solves do.
_factorLBLt(A::AbstractMatrix; rook::Bool = false)::_LBLtFactorization =
    _factorLBLt(linearAlgebraBackend(A), A; rook)

# A⁻¹B with an LBLᴴ factorization F of A, in a new array (on B's device for
# a B on a device, solved on the host). B's entries must convert to F's
# element type without loss, or be complex for a real F, whose real and
# imaginary parts are then solved as one block of columns. Throws
# SingularException when B (the block diagonal) has an exactly zero
# eigenvalue, whatever the right-hand side, or the solution is not finite,
# as `solveLU` does.
function _solveLBLt(F::_LBLtFactorization{T},
                    B::AbstractVecOrMat)::AbstractVecOrMat where {T}
    _checkRightHandSide(F.factors, B)
    S = promote_type(T, eltype(B))
    split = T <: Real && S === complex(T)
    S === T || split || throw(ArgumentError(
        "a right-hand side of element type $(eltype(B)) does not convert " *
        "to the factorization's, $T; factor the matrix in the wider type"))
    linearAlgebraBackend(B) isa DeviceBackend &&
        return _onDeviceOf(B, _solveLBLt(F, Array(B)))
    F.info == 0 || throw(SingularException(F.info))
    if split                   # [real(B) imag(B)], solved by the real factors
        X = _substituteLBLt!(F.backend, F,
                             hcat(real.(_asColumns(B)), imag.(_asColumns(B))))
        k = size(X, 2) ÷ 2
        solution = complex.(view(X, :, 1:k), view(X, :, k+1:2k))
        B isa AbstractVector && (solution = vec(solution))
    else
        solution = _substituteLBLt!(F.backend, F, _solutionLike(F.factors, B))
    end
    all(isfinite, solution) || throw(SingularException(0))
    return solution
end

# B as a matrix of columns (a vector as one column), on the host.
_asColumns(B::AbstractVector)::AbstractMatrix = reshape(B, :, 1)
_asColumns(B::AbstractMatrix)::AbstractMatrix = B

# The lower triangle of A, zero above it, in a new matrix: the input of an
# LBLᴴ factorization in place.
function _lowerTriangle(A::AbstractMatrix)::Matrix
    n = _checkSquare(A)
    L = zeros(eltype(A), n, n)
    for j in 1:n, i in j:n
        L[i, j] = A[i, j]
    end
    return L
end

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

# The right-hand side, copied into an array of A's element type: what a
# solve overwrites with the solution and returns.
_solutionLike(A, B)::AbstractVecOrMat =
    copyto!(similar(B, eltype(A), size(B)), B)

# The inertia of a block diagonal Hermitian B with real diagonal `d` and
# subdiagonal `s`, a nonzero s[i] marking the 2 × 2 block at (i, i + 1), and
# the first row of a block with an exactly zero eigenvalue (0 for none).
function _blockInertia(d::AbstractVector{<:Real},
                       s::AbstractVector)::Tuple{NTuple{3, Int}, Int}
    positive = negative = 0
    singular = 0
    i = 1
    while i <= length(d)
        first = i
        if i < length(d) && !iszero(s[i])
            μ₁, μ₂ = _eigen2(d[i], d[i+1], conj(s[i]))
            values, i = (μ₁, μ₂), i + 2
        else
            values, i = (d[i],), i + 1
        end
        positive += count(>(0), values)
        negative += count(<(0), values)
        singular == 0 && any(iszero, values) && (singular = first)
    end
    return (positive, negative, length(d) - positive - negative), singular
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

# A factorization H = QΛQᴴ of a small Hermitian matrix on the host, accurate
# to the sizes of its entries rather than to ε‖H‖, with only the values it
# resolves: Bunch and Parlett's symmetric elimination with complete pivoting,
# H = Σₛ ℓₛδₛℓₛᴴ + S. Each step takes a 1 × 1 pivot, the largest diagonal
# entry of the Schur complement S, when it is at least α times S's largest
# off-diagonal entry, and otherwise the 2 × 2 pivot at that entry,
# diagonalized (`_accurateEigen2`); the last two rows are diagonalized as one
# 2 × 2 block. Every entry of S carries the magnitude of the terms it was
# formed from (the entries of H their own), and an entry at or below
# `tolerance` times its magnitude is zero to its rounding and set to zero:
# the elimination stops where S is zero, and the last block's smaller value
# is kept only when its determinant, formed to relative accuracy
# (`_determinant2`), is resolved the same way. Returns (Λ, Q), the values in
# nondecreasing order and Q m × p (developer notes §6).
function _pivotedFactor(H::AbstractMatrix{T},
                        tolerance::Real)::Tuple{Vector, Matrix{T}} where {T}
    RealT = real(T)
    m = size(H, 1)
    S = Matrix{T}(H)
    M = Matrix{RealT}(abs.(S))           # the magnitudes of S's terms
    α = _bunchKaufmanα(RealT)
    active = collect(1:m)
    values, columns = RealT[], Vector{T}[]
    while length(active) > 2
        _zeroUnresolved!(S, M, active, tolerance)
        k = active[argmax([abs(S[i, i]) for i in active])]
        γ, i, j = zero(RealT), 0, 0           # S's largest off-diagonal entry
        for (position, b) in enumerate(active), a in active[position+1:end]
            abs(S[a, b]) > γ && ((γ, i, j) = (abs(S[a, b]), a, b))
        end
        abs(S[k, k]) == 0 && γ == 0 && break  # S is zero
        if abs(S[k, k]) >= α * γ
            pivots, W, μ = [k], ones(T, 1, 1), [real(S[k, k])]
        else
            μ₁, μ₂, cs, sn, φ = _accurateEigen2(real(S[i, i]), real(S[j, j]),
                                                S[i, j])
            pivots, W, μ = [i, j], [cs sn; -conj(φ)*sn conj(φ)*cs], [μ₁, μ₂]
        end
        rest = setdiff(active, pivots)
        # S = [W; G μ⁻¹] μ [W; G μ⁻¹]ᴴ + S′ on the pivots and the rest, with
        # G = S_rest,pivots W and S′ = S_rest,rest − G μ⁻¹ Gᴴ, whose entries
        # add the magnitudes |G_at||G_bt|/|μ_t| of their terms to M.
        G = multiply(S[rest, pivots], W)
        for t in eachindex(μ)
            ℓ = zeros(T, m)
            ℓ[pivots] .= W[:, t]
            ℓ[rest] .= G[:, t] ./ μ[t]
            push!(values, μ[t])
            push!(columns, ℓ)
        end
        for (y, b) in enumerate(rest), x in y:length(rest)
            a = rest[x]
            S[a, b] -= sum(G[x, t] * conj(G[y, t]) / μ[t] for t in eachindex(μ))
            M[a, b] += sum(abs(G[x, t]) * abs(G[y, t]) / abs(μ[t])
                           for t in eachindex(μ))
            a == b && (S[a, a] = real(S[a, a]))
            S[b, a], M[b, a] = conj(S[a, b]), M[a, b]
        end
        active = rest
    end
    _zeroUnresolved!(S, M, active, tolerance)
    if length(active) == 2
        i, j = active
        a, c, ξ = real(S[i, i]), real(S[j, j]), S[i, j]
        μ₁, μ₂, cs, sn, φ = _accurateEigen2(a, c, ξ)
        # The determinant against its error to first order in the entries'
        # errors, at the scale `_accurateEigen2` forms it at.
        e = iszero(ξ) ? 0 : _scaleExponent(a, c, ξ)
        a′, c′, ξ′ = _atScale(a, e), _atScale(c, e), _atScale(ξ, e)
        if !iszero(ξ) && abs(_determinant2(a′, c′, ξ′)) <=
           tolerance * (abs(c′) * _atScale(M[i, i], e) +
                        abs(a′) * _atScale(M[j, j], e) +
                        2 * abs(ξ′) * _atScale(M[i, j], e))
            abs(μ₁) < abs(μ₂) ? (μ₁ = zero(RealT)) : (μ₂ = zero(RealT))
        end
        for (μ, w) in ((μ₁, (cs, -conj(φ) * sn)), (μ₂, (sn, conj(φ) * cs)))
            ℓ = zeros(T, m)
            ℓ[i], ℓ[j] = w
            push!(values, μ)
            push!(columns, ℓ)
        end
    elseif length(active) == 1
        ℓ = zeros(T, m)
        ℓ[only(active)] = one(T)
        push!(values, real(S[only(active), only(active)]))
        push!(columns, ℓ)
    end
    kept = filter(s -> _invertible(values[s]), eachindex(values))
    kept = kept[sortperm(values[kept])]
    Q = zeros(T, m, length(kept))
    for (column, s) in enumerate(kept)
        Q[:, column] .= columns[s]
    end
    return values[kept], Q
end

# The eigendecomposition of the Hermitian [a ξ; conj(ξ) c] as `_eigen2`'s,
# with both values to relative accuracy: the larger in magnitude from the
# rotation, and the other as det/λ, the determinant ac − |ξ|² formed by
# Kahan's fused multiply–adds (`_determinant2`) at a power-of-two scale where
# it neither overflows nor underflows. The rotation's c + t|ξ| is accurate
# only to ε|c| where it cancels; det/λ, to a few ε of itself.
function _accurateEigen2(a::RealT, c::RealT,
                         ξ::T)::Tuple{RealT, RealT, RealT, RealT,
                                      T} where {RealT<:Real, T<:Number}
    μ₁, μ₂, cs, sn, φ = _eigen2(a, c, ξ)
    iszero(ξ) && return (μ₁, μ₂, cs, sn, φ)            # exact
    e = _scaleExponent(a, c, ξ)
    det = _determinant2(_atScale(a, e), _atScale(c, e), _atScale(ξ, e))
    if abs(μ₁) >= abs(μ₂)
        μ₂ = ldexp(det / _atScale(μ₁, e), e)
    else
        μ₁ = ldexp(det / _atScale(μ₂, e), e)
    end
    return μ₁, μ₂, cs, sn, φ
end

# The exponent of the largest entry of [a ξ; conj(ξ) c] (ξ ≠ 0), and x·2⁻ᵉ,
# exact unless it underflows.
_scaleExponent(a::Real, c::Real, ξ::Number)::Int =
    exponent(max(abs(a), abs(c), abs(ξ)))
_atScale(x::Real, e::Integer)::Real = ldexp(x, -e)
_atScale(z::Complex, e::Integer)::Complex =
    complex(ldexp(real(z), -e), ldexp(imag(z), -e))

# The determinant ac − |ξ|² of the Hermitian [a ξ; conj(ξ) c] by Kahan's
# fused multiply–adds: the rounding error of each square, exact by an fma, is
# added back after ac − |ξ|² is formed with one rounding, so the result is
# accurate to a few ε of itself however much ac and |ξ|² cancel.
function _determinant2(a::RealT, c::RealT, ξ::Real)::RealT where {RealT<:Real}
    w = ξ * ξ
    e = fma(-ξ, ξ, w)                                  # w − ξ², exactly
    return fma(a, c, -w) + e
end

function _determinant2(a::RealT, c::RealT,
                       ξ::Complex)::RealT where {RealT<:Real}
    x, y = real(ξ), imag(ξ)
    wx, wy = x * x, y * y
    ex, ey = fma(-x, x, wx), fma(-y, y, wy)            # wx − x², wy − y²
    large, small = max(wx, wy), min(wx, wy)
    w = large + small
    ew = small - (w - large)                           # wx + wy − w, exactly
    return fma(a, c, -w) + ((ex + ey) - ew)
end

# Set the entries of S on `active` at or below `tolerance` times their
# magnitudes M to zero (`_pivotedFactor`).
function _zeroUnresolved!(S::AbstractMatrix, M::AbstractMatrix,
                          active::AbstractVector,
                          tolerance::Real)::AbstractMatrix
    for b in active, a in active
        abs(S[a, b]) <= tolerance * M[a, b] && (S[a, b] = zero(eltype(S)))
    end
    return S
end

# Whether a core value can be kept: nonzero, with a finite reciprocal, its
# entry −1/Λᵢ in the bordered systems.
_invertible(value::Real)::Bool = !iszero(value) && isfinite(inv(value))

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
