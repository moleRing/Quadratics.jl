# Equalities by products (developer notes §7, "Equalities by products"): how
# the iterative methods hold a quadratic to Fᴴx + φ = 0 (`Equalities`).
#
# Write G = FᴴF, P = I − F G⁻¹Fᴴ for the projector onto S's directions,
# Π = I − P for the one onto the equalities' span, and x₀ = −F G⁻¹φ for the
# point of least norm on S. The restricted quadratic of q is
#
#     q_S(z) = q(x₀ + Pz) − σ‖Πz‖²   (less a constant),
#
# an ordinary quadratic of z, with no equalities. Its operator
# A_S = PAP + σΠ is A on S's directions and σ on the equalities' span, two
# invariant subspaces, so that with σ ≥ ‖A‖
#
# - its maximizer z⋆ lies on the directions, and x₀ + z⋆ maximizes q over S;
# - A_S⁻¹(PW) are the fields of W on S, the columns of the constrained
#   inverse Z(ZᴴAZ)⁻¹ZᴴW for a basis Z of the directions;
# - its least eigenvalue and its vector are those of A on the directions.
#
# So an iterative method holds the equalities by running, as it is, on the
# restricted quadratic, and nothing inside it knows of them. The parts of
# q_S are q's own where the equalities leave them alone:
#
# - a factor group keeps its core and takes the columns PU_g with the
#   offsets β_g + U_gᴴx₀, exactly (U_gᴴ(x₀ + Pz) + β_g), so that a stiff
#   core stays the core of its own columns; a group that the equalities do
#   not meet (FᴴU_g = 0) stays as it is;
# - the pointwise part B = D + Ξ stays as it is, its offsets moved by x₀,
#   and the difference PBP − B + σΠ is one more factor group, on the
#   columns [F  BF/σ] with the core
#
#       ⎡ G⁻¹(FᴴBF)G⁻¹ + σG⁻¹   −σG⁻¹ ⎤
#       ⎣ −σG⁻¹                   0    ⎦ ;
#
# - the linear part is Pb − Πg − Ξx₀, with g = Σₜ Dₜ(oₜ − x₀) − Ξx₀ half
#   the gradient of the pointwise part at x₀ (the stored parts give
#   g + Ξx₀ along z, the restriction Pg).
#
# The constant is not kept: values are q's, at the point taken back to S.

# The restricted quadratic of q, held to equalities (see above), with its
# projector, σ = normBound(q) (1 for a zero operator) and normBound(q).
#
# Per factor group it takes one transfer each way (FᴴU_g to the host, the
# coefficients G⁻¹FᴴU_g back), and skips what is exactly zero: the rows of
# FᴴU_g of the equality groups that share no block with the group, and the
# subtraction of an equality group whose coefficients are zero. Neither
# changes a bit where the equalities' columns are finite: a product with a
# zero is then a zero, the measurements accumulate into +0, and adding ±0
# to the group's columns, which hold no −0 (they too are accumulated into
# +0), leaves them as they are. Except on the host in complex arithmetic:
# there faer's products turn +0 into −0 when they subtract a zero product
# (measured on 2026-12-16), so every subtraction is made.
function _restricted(q::Quadratic{T},
                     projector::EqualityProjector = _equalityProjector(q)
                     )::_Restricted where {T}
    RealT = real(T)
    n, layout = q.n, q.layout
    like = _prototype(q)
    m = last(last(projector.columns))
    onDevice(A) = _onDeviceOf(like, A)
    # F on every row, G⁻¹ on the host, and the shift x₀ (n × 1).
    F = _subtractEqualities!(_zerosLike(like, T, n, m), projector,
                             -Matrix{T}(I, m, m))
    Ginv = _gramSolve(projector, Matrix{T}(I, m, m))
    Ginv = (Ginv .+ Ginv') ./ 2
    φ = _equalityOffsets(projector)
    shifted = any(!iszero, φ)
    x₀ = _subtractEqualities!(_zerosLike(like, T, n, 1), projector,
                              reshape(Ginv * φ, :, 1))
    normA = RealT(normBound(q))
    σ = normA
    (isfinite(σ) && σ > 0) || (σ = one(RealT))

    # The factor groups: the columns onto the directions, the offsets
    # moved; a group the equalities do not meet as it is.
    exact = all(isfinite, projector.gram)
    skipZeros = exact && (T <: Real || _isOnDevice(like))
    identities = Dict{Int, AbstractMatrix}()          # I_r on the device
    groups = LowRank[]
    for group in something(q.lowRank, ())
        group.hard && continue
        r = size(group.U, 2)
        β = shifted ? group.β .+ vec(_measure(layout, group, x₀)) : group.β
        identity = get!(() -> onDevice(Matrix{T}(I, r, r)), identities, r)
        U = _addFactorProduct!(_zerosLike(like, T, n, r), layout, group,
                               identity, true)
        met = _equalityMeasure(projector, U, exact ? group.support : nothing)
        if all(iszero, met)                                   # FᴴU_g = 0
            push!(groups, shifted ? LowRank(group.U, β, group.C;
                                            support = group.support) : group)
        else
            _subtractEqualities!(U, projector, _gramSolve(projector, met);
                                 skipZeros)
            push!(groups, LowRank{T}(_GivenParts(), U, β, group.C, nothing,
                                     false))
        end
    end

    # The pointwise part's difference and σΠ, as one group.
    BF = _zerosLike(like, T, n, m)
    q.D === nothing || (BF .= q.D.diag .* F)
    q.couplings === nothing || _applyCouplings!(BF, q, F)
    FBF = Array(multiply(F', BF))
    top = Ginv * ((FBF .+ FBF') ./ 2) * Ginv .+ σ .* Ginv
    core = [top (-σ) .* Ginv; (-σ) .* Ginv zeros(T, m, m)]
    columns = _zerosLike(like, T, n, 2m)
    view(columns, :, 1:m) .= F
    view(columns, :, m+1:2m) .= BF ./ σ
    push!(groups, LowRank(columns, onDevice((core .+ core') ./ 2)))

    # The linear part, Pb − Πg − Ξx₀.
    b = _zerosLike(like, T, n, 1)
    q.b === nothing || (view(b, :, 1) .= q.b)
    _ontoEqualities!(b, projector, false)
    if q.offsets !== nothing || shifted
        g = _pointwiseErrors!(_zerosLike(like, T, n, 1), q, x₀)
        _subtractEqualities!(
            b, projector, _gramSolve(projector, _equalityMeasure(projector,
                                                                 g)))
        shifted && q.couplings !== nothing &&
            _applyCouplings!(b, q, x₀, -1)
    end

    restricted = Quadratic{T}(
        n; b = iszero(norm(b)) ? nothing : vec(b),
        D = _shiftedDiagonal(q, shifted ? vec(x₀) : nothing),
        lowRank = groups, couplings = q.couplings,
        blockSizes = layout.sizes)
    return _Restricted(restricted, projector, σ, normA, m)
end

# The diagonal of q as a function of z = x − x₀, to give a new quadratic:
# its parts with their offsets less x₀ (as they are for `x₀ === nothing`,
# no shift), an offset counting only where a part has an entry.
function _shiftedDiagonal(q::Quadratic, x₀)
    if q.offsets !== nothing
        x₀ === nothing && return q.offsets
        return [OffsetDiagonal(part.d,
                               ifelse.(iszero.(part.d), zero.(part.o),
                                       part.o .- x₀);
                               support = part.support)
                for part in q.offsets]
    end
    q.D === nothing && return nothing
    x₀ === nothing && return q.D.diag
    d = q.D.diag
    return OffsetDiagonal(d, ifelse.(iszero.(d), zero.(x₀), .-x₀))
end

# solve(q) (`W === nothing`) or solve(q, W) by an iterative method on a
# quadratic held to equalities: the same solve on the restricted quadratic,
# with the right-hand sides and the caller's directions taken onto S's
# directions, and the result taken back (`_heldResult`). `restricted`, q's
# restricted quadratic where the caller keeps it (a Lagrangian's evaluation
# slot), is formed here when nothing; the results are the same either way,
# its products with the pointwise part counted as when it is formed.
function _heldSolve!(method::SolveMethod, q::Quadratic, X::AbstractVecOrMat,
                     W, workspace::Workspace; deflation = nothing,
                     restricted::Union{Nothing, _Restricted} = nothing
                     )::SolveResult
    restricted === nothing && (restricted = _restricted(q))
    Wmatrix = _columns(q, W)
    inner = _solve!(method, restricted.quadratic, X,
                    _onDirections(restricted, Wmatrix), workspace;
                    deflation = _onDirections(restricted, deflation))
    return _heldResult(inner, q, restricted, X, Wmatrix, workspace,
                       restricted.products)
end

# The two solves of solve!(x, Y, q, W), as `_heldSolve!`.
function _heldSolveBoth!(method::SolveMethod, q::Quadratic,
                         x::AbstractVecOrMat, Y::AbstractVecOrMat, W,
                         workspace::Workspace; deflation = nothing,
                         restricted::Union{Nothing, _Restricted} = nothing
                         )::Tuple{SolveResult, SolveResult}
    restricted === nothing && (restricted = _restricted(q))
    Wmatrix = _columns(q, W)
    point, fields = _solveBoth!(
        method, restricted.quadratic, x, Y,
        _onDirections(restricted, Wmatrix), workspace;
        deflation = _onDirections(restricted, deflation))
    return _heldResult(point, q, restricted, x, nothing, workspace,
                       restricted.products),
           _heldResult(fields, q, restricted, Y, Wmatrix, workspace, 0)
end

# A definite check by an iterative method on a quadratic held to
# equalities: the same check on the restricted quadratic, from the warm
# start's part on S's directions. The eigenvalue, the bracket and the
# counts are those of A on the directions (σ ≥ ‖A‖ lies above them); the
# vector is taken onto the directions, a unit direction of S, with its
# residual ‖P(Aw) − λw‖/‖A‖ there and ‖Fᴴw‖∞ in `details.equalityError`,
# as the direct check gives them. `restricted` as for `_heldSolve!`.
function _heldCheck(method::EigenMethod, q::Quadratic{T}, warmStart,
                    rng::AbstractRNG, workspace::Workspace,
                    restricted::Union{Nothing, _Restricted} = nothing
                    )::EigenResult where {T}
    restricted === nothing && (restricted = _restricted(q))
    (; projector) = restricted
    start = warmStart === nothing ? nothing :
            _onDirections(restricted, _copyAs(T, _asMatrix(warmStart)))
    inner = _definiteCheck(method, restricted.quadratic, start, rng,
                           workspace)
    inner.w === nothing && return _withCounts(inner, 0, restricted.products)
    w = _ontoEqualities!(reshape(copy(inner.w), :, 1), projector, false)
    ρ = norm(w)
    if !(2ρ > 1)
        # The restricted operator's least eigenvalue is σ's, on the
        # equalities' span: A is σ on every direction of S, to the check's
        # resolution, and any of them is its vector.
        w = _ontoEqualities!(_randomBlock(rng, w, T, q.n, 1), projector,
                             false)
        ρ = norm(w)
    end
    w ./= ρ
    normA = restricted.normA
    Aw = _ontoEqualities!(applyA(q, w), projector, false)
    residual = normA > 0 ? Float64(norm(Aw .- inner.λ .* w) / normA) : 0.0
    details = merge(inner.details,
                    (; equalityError = _equalityError(w, projector, false)))
    return EigenResult(inner.λ, vec(w), residual, inner.status,
                       inner.iterations,
                       inner.products + 1 + restricted.products,
                       inner.negativeCount, inner.factorizationError,
                       inner.coreRank, inner.bracket, details,
                       inner.reformations)
end

# The columns of X (right-hand sides, a caller's directions, a warm start)
# on S's directions, in a copy; nothing for nothing. Columns on the host in
# a wider type than the quadratic's (a refinement's residuals in twice the
# working precision) are projected in their own.
_onDirections(::_Restricted, ::Nothing)::Nothing = nothing
_onDirections(restricted::_Restricted, X::AbstractVecOrMat)::AbstractMatrix =
    _ontoEqualities!(copy(_asMatrix(X)),
                     _projectorLike(restricted.projector, X), false)

# The projector for the columns of X: itself, or, for columns on the host
# in a wider type than its own (a refinement's residuals in twice the
# working precision), the one formed in theirs (`_projectorIn`), so that
# what it leaves along F is their rounding and not the working type's.
function _projectorLike(projector::EqualityProjector,
                        X::AbstractVecOrMat)::EqualityProjector
    TX, TG = eltype(X), eltype(projector.gram)
    wider = X isa Array && real(TX) !== real(TG) &&
            promote_type(TX, TG) === TX
    return wider ? _projectorIn(TX, projector) : projector
end

# The result of a solve of the restricted quadratic, taken back to q on S:
# the caller's array from z to x₀ + Pz (a field: Pz), and q's own
# certificates there as the direct solve states them: the residual of the
# error on S's directions, relative to ‖A‖‖x‖ + ‖rhs‖ with q's norms, and
# the equalities' own error. The status, the counts and a direction of
# negative curvature (taken onto the directions, where it is one of A's)
# are the inner solve's, with `setupProducts` more products.
function _heldResult(inner::SolveResult, q::Quadratic{T}, restricted,
                     Xout::AbstractVecOrMat, Wmatrix, workspace::Workspace,
                     setupProducts::Integer)::SolveResult where {T}
    offsets = Wmatrix === nothing
    X = _asMatrix(Xout)
    projector = _projectorLike(restricted.projector, X)
    _ontoEqualities!(X, projector, offsets)
    rhsNorms = offsets ?
        [norm(_stationaryRightHandSide!(
            _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q))] :
        _columnNorms(Wmatrix)
    E = _ontoEqualities!(
        _solveErrors!(_scratch(workspace, :heldErrors, X,
                               promote_type(T, eltype(X)), size(X)...),
                      q, X, Wmatrix), projector, false)
    residuals = _residuals(E, X, restricted.normA, rhsNorms)
    status = inner.status
    status === :converged && any(!isfinite, residuals) && (status = :singular)
    direction = inner.direction
    if direction !== nothing
        direction = vec(_ontoEqualities!(reshape(copy(direction), :, 1),
                                         projector, false))
        direction ./= norm(direction)
    end
    finite = all(isfinite, residuals)
    return SolveResult(Xout, status,
                       finite ? Float64(maximum(residuals; init = 0.0)) : Inf,
                       inner.iterations,
                       inner.products + size(X, 2) + setupProducts,
                       direction, inner.negativeCount,
                       inner.factorizationError, inner.coreRank,
                       finite ? _equalityError(X, projector, offsets) : Inf,
                       inner.reformations)
end
