# The helpers that the direct and iterative methods share: arrays like
# others, column reductions, residuals and errors, orthonormalization
# and Rayleigh–Ritz, all of them safe on a GPU.

# =============================================================================
# Shared helpers (GPU safe)
# =============================================================================

(_zerosLike(proto, ::Type{T}, dims...)::AbstractArray{T}) where {T} =
    fill!(similar(proto, T, dims...), 0)

_asMatrix(V::AbstractVector)::AbstractMatrix = reshape(V, :, 1)
_asMatrix(V::AbstractMatrix)::AbstractMatrix = V

# The wall sources W as a dense matrix of the solve's element type (nothing
# for solve(q)): W itself when it is one, since it is only read, a converted
# copy otherwise.
function _columns(q::Quadratic, W)::Union{Nothing, AbstractMatrix}
    W === nothing && return nothing
    T = promote_type(eltype(q), eltype(W))
    return (W isa DenseArray && eltype(W) === T) ? _asMatrix(W) :
           _copyAs(T, _asMatrix(W))
end

# The eigenpair certificate ‖Aw − λw‖/‖A‖ of a unit vector w.
_eigenResidual(q::Quadratic, w, λ, normA)::Float64 =
    normA > 0 ? Float64(norm(applyA(q, w) .- λ .* w) / normA) : 0.0

# Column norms and column inner products, one scalar per column on the host.
_columnNorms(X::AbstractMatrix)::Vector{<:Real} =
    vec(Array(sqrt.(sum(abs2, _reducible(X); dims = 1))))
_columnDots(X::AbstractMatrix, Y::AbstractMatrix)::Vector =
    vec(Array(_columnSums(_innerTerm, X, Y)))
_columnAbsDots(X::AbstractMatrix, Y::AbstractMatrix)::Vector =
    vec(Array(_columnSums(_absTerm, X, Y)))

# The Rayleigh quotient xᴴ(Ax) of a unit column x, from x and the product Ax.
_rayleighQuotient(x::AbstractMatrix, Ax::AbstractMatrix)::Real =
    real(only(_columnDots(x, Ax)))

# A host vector as a 1 × m row on the device of `like`, for scaling columns.
_deviceRow(like, v::AbstractVector)::AbstractMatrix =
    _onDeviceOf(like, reshape(collect(v), 1, :))

# Random starting vectors: drawn on the host (in Float64, then converted, so
# that every precision sees the same numbers) and copied to the device.
(_randomBlock(rng, proto, ::Type{T}, n, k)::AbstractMatrix{T}) where {T} =
    _onDeviceOf(proto, T.(randn(rng, T <: Complex ? ComplexF64 : Float64,
                                n, k)))

# The residual of each column, its normwise backward error
# ‖eⱼ‖/(‖A‖‖xⱼ‖ + ‖rhsⱼ‖).
function _residuals(E, X, normA, rhsNorms)::Vector{<:Real}
    errorNorms = _columnNorms(E)
    scales = normA .* _columnNorms(X) .+ rhsNorms
    # A zero error is exact even when the scale is zero too (a zero column);
    # non-finite solutions stay non-finite and are reported as singular.
    return [iszero(e) ? zero(e) : e / scale
            for (e, scale) in zip(errorNorms, scales)]
end

# The errors E = rhs − A·X, computed from the parts of q into E (which must
# not alias X), of element type promote_type(eltype(q), eltype(X)). For
# `solve(q)` (W = nothing) this is b − Dx − UC(Uᴴx + β), half the gradient of
# q, in the factored form that keeps squared residuals exact, with the
# diagonal's offsets as −D_t(x − o_t); for `solve(q, W)` it is W − AX.
function _solveErrors!(E::AbstractMatrix, q::Quadratic, X::AbstractMatrix,
                       W)::AbstractMatrix
    W === nothing || return (applyA!(E, q, X); E .= W .- E)
    _pointwiseErrors!(E, q, X)
    if q.lowRank !== nothing
        for group in q.lowRank
            ζ = _measure(q.layout, group, X) .+ group.β
            _addFactorProduct!(E, q.layout, group, multiply(group.C, ζ), -1)
        end
    end
    q.rules === nothing || _applyRules!(E, q, X, -1)
    q.b === nothing || (E .+= q.b)
    return E
end

# −(D + Ξ)X into E, with the diagonal's offsets as −D_t(x − o_t), so that
# they stay with x (`_solveErrors!`).
function _pointwiseErrors!(E::AbstractMatrix, q::Quadratic,
                           X::AbstractMatrix)::AbstractMatrix
    if q.offsets !== nothing          # −D_t(x − o_t): the offsets kept with x
        fill!(E, 0)
        foreach(part -> (E .-= part.d .* (X .- part.o)), q.offsets)
    else
        q.D === nothing ? fill!(E, 0) : (E .= .-q.D.diag .* X)
    end
    q.couplings === nothing || _applyCouplings!(E, q, X, -1)
    return E
end

# The right-hand side b − UCβ of solve(q), formed explicitly (for the
# iterative methods and the scale of the residual only), into `rhs`; from
# `explicit`, b + Σₜ Dₜoₜ as `_explicitLinear(q)` gives it, when the caller
# has formed that already.
function _stationaryRightHandSide!(rhs::AbstractVector, q::Quadratic,
                                   explicit = missing)::AbstractVector
    if explicit === missing                   # b + Σₜ Dₜoₜ
        q.b === nothing ? fill!(rhs, 0) : copyto!(rhs, q.b)
        foreach(part -> (rhs .+= part.d .* part.o), something(q.offsets, ()))
    else                       # the same, already formed by _explicitLinear
        explicit === nothing ? fill!(rhs, 0) : copyto!(rhs, explicit)
    end
    if q.lowRank !== nothing
        for group in q.lowRank
            _addFactorProduct!(rhs, q.layout, group,
                               multiply(group.C, group.β), -1)
        end
    end
    return rhs
end

# The |D| preconditioner as the vector of its inverse entries, or nothing.
# With couplings these are the inverse entries of |D_T| from the
# factorization P = T D_T Tᴴ at σ = 0, the preconditioner being
# T⁻ᴴ|D_T|⁻¹T⁻¹.
function _diagonalPreconditioner(q::Quadratic, kind::Symbol, normA,
                                 factor = nothing
                                 )::Union{Nothing, AbstractVector}
    (kind === :none || iszero(normA)) && return nothing
    if factor === nothing
        q.D === nothing && return nothing
        magnitudes = abs.(q.D.diag)
    else
        magnitudes = abs.(factor.d)
    end
    return ifelse.(iszero.(magnitudes), inv(normA), inv.(magnitudes))
end

# The rank-dropping threshold of the orthonormalizations: a precision
# constant (the level at which directions are numerically dependent), not a
# tolerance.
(_dependenceThreshold(::Type{RealT})::RealT) where {RealT} = 100 * eps(RealT)

# Orthonormalize the columns of X by SVQB (Stathopoulos and Wu 2002): scale
# the columns to unit length, then with XᴴX = QΣQᴴ set X ← XQΣ^(−1/2), twice,
# for orthogonality to working precision. Directions with
# Σᵢ ≤ threshold·max Σ are numerically dependent and dropped, so the result
# may have fewer columns.
function _orthonormalize(X::AbstractMatrix)::AbstractMatrix
    RealT = real(eltype(X))
    threshold = _dependenceThreshold(RealT)
    for pass in 1:2
        size(X, 2) == 0 && break
        norms = _columnNorms(X)
        maximum(norms) > 0 || return X[:, 1:0]
        scaling = [ν > 0 ? inv(ν) : zero(ν) for ν in norms]
        σ, Q = hermitianEigen(Array(multiply(X', X)) .* scaling .*
                              transpose(scaling))
        keep = findall(>(threshold * maximum(σ)), σ)
        X = multiply(X, _onDeviceOf(X, scaling .* Q[:, keep] ./
                                       transpose(sqrt.(σ[keep]))))
    end
    return X
end

# The directions X orthonormalized against a basis V with orthonormal
# columns, for the Davidson methods' expansions: fewer columns than X has,
# or none, where they depend on V numerically. The normalization scales up
# what the projection left: of two nearly parallel directions it keeps their
# small difference, with the projection's rounding ε relative to X and so
# ε/δ relative to a difference of relative size δ; and against a basis that
# spans the whole space nothing but rounding is left at all. So the block is
# projected again while its overlap with V is above the type's resolution,
# and a column that stays there is dropped (it has nothing new). Without
# this the basis drifts from orthonormal, and a Ritz value from VᴴAV is then
# no Rayleigh quotient (developer notes §11).
function _orthonormalAgainst(V::AbstractMatrix,
                             X::AbstractMatrix)::AbstractMatrix
    new = _orthonormalize(_projectOut(_copyAs(eltype(V), X), V))
    threshold = _dependenceThreshold(real(eltype(V)))
    for pass in 1:2
        (size(new, 2) == 0 || _overlap(V, new) <= threshold) && break
        new = _orthonormalize(_projectOut(new, V))
    end
    (size(new, 2) == 0 || _overlap(V, new) <= threshold) && return new
    overlaps = vec(maximum(abs, Array(multiply(V', new)); dims = 1))
    return new[:, findall(<=(threshold), overlaps)]
end

# The largest |entry| of VᴴX for unit columns: how far X is from
# orthogonal to V.
_overlap(V::AbstractMatrix, X::AbstractMatrix)::Real =
    maximum(abs, Array(multiply(V', X)); init = zero(real(eltype(V))))

# Rayleigh–Ritz on a block V with orthonormal columns: the eigenpairs of the
# projected matrix Vᴴ(AV), on the host.
function _rayleighRitz(V::AbstractMatrix,
                       AV::AbstractMatrix)::Tuple{Vector, Matrix}
    H = Array(multiply(V', AV))
    return hermitianEigen((H + H') / 2)
end
