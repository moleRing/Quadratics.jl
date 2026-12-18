# =============================================================================
# The wall's span eliminated
# =============================================================================

# The direct methods with the near-null space of A named by a caller (the
# keyword `wall` of solve and definiteCheck; developer notes §6, "The wall's
# span eliminated"; the plan's W17). With Z an orthonormal basis of its
# columns, W = AZ and Π = I − ZZᴴ, the structured path runs on
#
#     A′ = ΠAΠ + sZZᴴ = A + [Z W] [ZᴴW + sI  −I; −I  0] [Z W]ᴴ,
#
# A with one factor group of rank 2K on every block (`_wallQuadratic`),
# whose block on Z's complement, B = ΠAΠ, keeps A's spectrum but the wall's,
# and the span takes the K × K Schur complement S = ZᴴAZ − (ΠW)ᴴB⁺ΠW, its
# ZᴴAZ formed from the parts in the extended precision (`_extendedType`).
# A solve is x = Zy + X_R − X_W y with X_R = B⁺ΠR, X_W = B⁺ΠW and
# Sy = ZᴴR − (ΠW)ᴴX_R; a count below μ is #neg(B − μ) + #neg(S(μ))
# (Haynsworth), S's inertia certified with the error of the solve it takes
# (`_wallCount`).

# The span of `wall`'s columns (n × K, on q's device): its orthonormal basis
# and what the direct methods read of it (`_WallSpan`). The bound on ‖A‖ is
# the one q's own setup takes by `plan`'s path: on a block plan from the
# chunks' factored norms and the border's (`_chunkScales`, at most twice
# normBound(q)), which spares the Gram matrix of all of q's columns.
function _wallSpan(q::Quadratic{T}, wall::AbstractMatrix,
                   plan::Union{Nothing, BlockPlan})::_WallSpan where {T}
    RealT = real(T)
    Z = _wallBasis(q, wall)
    W = applyA!(similar(Z), q, Z)
    ΠW = W .- multiply(Z, multiply(Z', W))
    host = adapt(Array, q)
    plan = _planOf(q, plan)
    normA = RealT(_isChunked(plan) ? last(_chunkQuadratics(q, plan)).normA :
                                     normBound(q))
    return _WallSpan(Z, W, ΠW, _wallGram(host, Array(Z)), 2 * normA, normA,
                     host)
end

# A with the span's factor group, [Z W] with the core [ZᴴW + sI  −I; −I  0]
# on every block: A′ = ΠAΠ + sZZᴴ for an orthonormal Z and W = AZ. Merged
# into q's group on every block where it has one (a quadratic keeps one
# group per support).
function _wallQuadratic(q::Quadratic{T},
                        span::_WallSpan)::Quadratic{T} where {T}
    (; Z, W, s) = span
    K = size(Z, 2)
    ZW = Array(multiply(Z', W))
    identity = Matrix{T}(I, K, K)
    C = [(ZW .+ ZW') ./ 2 .+ s .* identity  -identity;
         -identity                           zeros(T, K, K)]
    U, β = hcat(Z, W), fill!(similar(Z, T, 2K), 0)
    blocks = collect(1:blockCount(q))
    groups = something(q.lowRank, LowRank{T}[])
    every = findfirst(group -> group.support == blocks && !group.hard, groups)
    added = if every === nothing
        [groups; LowRank(U, β, _onDeviceOf(U, C); support = blocks)]
    else
        g = groups[every]
        r = size(g.U, 2)
        core = zeros(T, r + 2K, r + 2K)
        core[1:r, 1:r] .= Array(g.C)
        core[r+1:end, r+1:end] .= C
        merged = _groupLike(T, g, hcat(g.U, U), vcat(g.β, β),
                            _onDeviceOf(g.U, core), blocks)
        [i == every ? merged : groups[i] for i in eachindex(groups)]
    end
    return Quadratic{T}(q, q.c, q.b, q.D, added, q.couplings, q.offsets,
                        q.rules)
end

# The direct solves' setup with the span eliminated (`_WallSetup`): the
# setup of A′ (by `plan`'s path, a block plan of A′'s own), X_W and S, and
# the count of negative eigenvalues and the status from the counts at 0 and
# ±window as the plain setup takes them (`_solveStatus`).
function _wallSetup(method::DirectSolve, q::Quadratic{T}, span::_WallSpan,
                    workspace::Workspace,
                    plan::Union{Nothing, BlockPlan})::_WallSetup where {T}
    RealT = real(T)
    quadratic = _wallQuadratic(q, span)
    inner = _directSetup(_withoutStatusCounts(method), quadratic,
                         _subWorkspace(workspace, :wallInner),
                         _wallPlan(quadratic, plan))
    (; Z, ΠW, ZAZ) = span
    XW = similar(ΠW, _setupEltype(inner, ΠW), size(ΠW))
    _setupSolve!(XW, inner, quadratic, ΠW, false,
                 _subWorkspace(workspace, :wallSolve))
    XW .-= multiply(Z, multiply(Z', XW))            # onto range(Π)
    G = Array(multiply(ΠW', XW))
    S = T.(ZAZ) .- (G .+ G') ./ 2
    shifts = _wallShifts(inner, quadratic, method,
                         _subWorkspace(workspace, :wallShifts))
    window = RealT(method.singularTolerance) * shifts.dMax
    countAt(σ)::_Count = _wallCount(shifts, span, σ)
    atZero = countAt(zero(RealT))
    negativeCount, status =
        method.statusCounts ? _solveStatus(atZero, countAt, window) :
                              (_certainValue(atZero), :converged)
    return _WallSetup(inner, quadratic, span, XW, S, lu(S; check = false),
                      shifts, negativeCount, status)
end

# What _directSolve! reads of a setup with the span (src/solve/direct.jl):
# A's bound, A′'s factorizations' backward error and core rank (the span's
# group among its columns), and the solve x = Zy + X_R − X_W y, X_R from A′
# with the right-hand side projected onto range(Π): A′⁻¹ maps range(Z) to
# itself, so the projection of the solution is the solution of the
# projection. For solve(q) (`offsets`), ZᴴR takes the stationary right-hand
# side formed with the groups' offsets.
_setupNormA(setup::_WallSetup)::Real = setup.span.normA
_setupFactorizationError(setup::_WallSetup)::Float64 =
    _setupFactorizationError(setup.inner)
_setupCoreRank(setup::_WallSetup)::Int = _setupCoreRank(setup.inner)
_setupReformations(setup::_WallSetup)::Int =
    _setupReformations(setup.inner)
_setupInexact(setup::_WallSetup)::Bool = _setupInexact(setup.inner)
_setupEltype(setup::_WallSetup, E::AbstractArray)::Type =
    promote_type(_setupEltype(setup.inner, E), eltype(setup.span.Z))
function _setupSolve!(X::AbstractMatrix, setup::_WallSetup, q::Quadratic,
                      rhs::AbstractMatrix, offsets::Bool,
                      workspace::Workspace)::AbstractMatrix
    (; inner, quadratic, span, XW, factorization) = setup
    (; Z, ΠW) = span
    issuccess(factorization) || throw(SingularException(0))
    XR = _setupSolve!(_scratch(workspace, :wallRhsSolve, X, eltype(X),
                               size(X)...), inner, quadratic, rhs, offsets,
                      workspace)
    XR .-= multiply(Z, multiply(Z', XR))
    R = !offsets ? rhs :
        _asMatrix(_stationaryRightHandSide!(
            _scratch(workspace, :wallStationary, X, eltype(X), size(X, 1)),
            q, vec(rhs)))
    y = factorization \ (Array(multiply(Z', R)) .- Array(multiply(ΠW', XR)))
    X .= XR .+ multiply(Z .- XW, _onDeviceOf(X, y))
    return X
end

# =============================================================================
# The counts and the check
# =============================================================================

# A direct definite check with the span eliminated: DirectEigen bisects on
# the counts of `_wallCount` from the span's Rayleigh quotient, and its
# vector is Ṽu, u S̃(λ)'s eigenvector of its eigenvalue nearest zero, the
# eigenvector of A where S(λ)u = 0 (`_wallSchur`); InertiaCount counts at
# ±window. `plan` is q's: A′ takes a plan of its own by its path.
function _wallCheck(method::Union{DirectEigen, InertiaCount},
                    q::Quadratic{T}, wall::AbstractMatrix, rng::AbstractRNG,
                    workspace::Workspace,
                    plan::Union{Nothing, BlockPlan})::EigenResult where {T}
    RealT = real(T)
    span = _wallSpan(q, wall, plan)
    quadratic = _wallQuadratic(q, span)
    shifts = _wallShifts(nothing, quadratic, method,
                         _subWorkspace(workspace, :wallShifts),
                         _wallPlan(quadratic, plan))
    below(σ)::_Count = _wallCount(shifts, span, σ)
    if method isa InertiaCount
        window = RealT(method.singularTolerance) * shifts.dMax
        above = below(window)
        counts, (status, bracket, negativeCount) =
            _noneBelow(above) ? (1, (:definite, (window, RealT(Inf)), 0)) :
            (2, _windowVerdict(above, below(-window), window))
        return EigenResult(nothing, nothing, NaN, status, counts, 0,
                           negativeCount, _wallError(shifts),
                           _wallRank(shifts), bracket)
    end
    tolerance = RealT(method.tolerance)
    resolved(lo, hi)::Bool =
        hi - lo <= tolerance * max(abs(lo), abs(hi), shifts.dMax)
    # λ_min ≤ the least eigenvalue of ZᴴAZ (Rayleigh–Ritz), and the lower end
    # widened below it until a count finds none.
    top = RealT(minimum(hermitianEigenvalues(JuliaBackend(), T.(span.ZAZ))))
    step = max(tolerance * shifts.dMax, floatmin(RealT))
    lo = _widen(top, -step, σ -> !_noneBelow(below(σ)))
    hi = _widen(top, step, σ -> !_someBelow(below(σ)))
    bracket = _CountBracket{RealT}(lo, hi, RealT[])
    bisections = 0
    while bisections < method.maxBisections
        σ = _nextShift(bracket, resolved)
        σ === nothing && break
        _record!(bracket, σ, below(σ))
        bisections += 1
    end
    lo, hi = bracket.lo, bracket.hi
    status = _nextShift(bracket, resolved) === nothing ? :converged :
                                                       :maxIterations
    λ = (lo + hi) / 2
    negativeCount = _negativeCount(below(zero(RealT)), lo)
    w = _wallVector(shifts, span, λ)
    Aw = applyA!(similar(w), q, w)
    residual = Float64(norm(Aw .- λ .* w) / span.normA)
    return EigenResult(λ, w, residual, status, bisections, 1, negativeCount,
                       _wallError(shifts), _wallRank(shifts), (lo, hi))
end

# The number of A's eigenvalues below μ (`_Count`): with δ = ε·normA, from
# A′'s structure at μ + δ the count of B's below μ + δ and Y = B⁺ΠW there
# (`_wallShifted`), and S(μ) from Y (`_wallSchur`): S = S̃ − rᴴ(B − μ)⁺r.
# Where none of B's lies below μ + δ, B − μ ⪰ δ and S ⪯ S̃ ⪯ S + (‖r‖²/δ)I;
# where the counts at μ ± δ agree, no eigenvalue of B lies within δ of μ and
# |S − S̃| ⪯ ‖r‖²/δ: S's inertia is certified outside those intervals, with
# the extended precision's own rounding. Otherwise the count is bounded by
# interlacing, B's count below μ and K more.
function _wallCount(shifts::_WallShifts, span::_WallSpan, μ::Real)::_Count
    RealT = typeof(span.s)
    K = size(span.Z, 2)
    δ = max(eps(RealT) * span.normA, floatmin(RealT))
    above, Y = _wallShifted(shifts, μ + δ, span.ΠW)
    if Y === nothing
        below, _ = _wallShifted(shifts, μ - δ, nothing)
        return _boundedCount(above.value, below.low, above.high + K)
    end
    (; λ, ρ², allowance) = _wallSchur(span, Y, μ)
    negative = count(<(0), λ)
    if above.low == above.high == 0
        return _Count(negative, count(<(-allowance), λ),
                      count(<(ρ² / δ + allowance), λ))
    end
    below, _ = _wallShifted(shifts, μ - δ, nothing)
    if above.low == above.high == below.low == below.high
        e = ρ² / δ + allowance
        b = above.value
        return _Count(b + negative, b + count(<(-e), λ), b + count(<(e), λ))
    end
    return _boundedCount(above.value + negative, below.low, above.high + K)
end

# A count with bounds, its value moved into them.
_boundedCount(value::Integer, low::Integer, high::Integer)::_Count =
    _Count(clamp(value, low, high), low, high)

# S̃ = Ṽᴴ(A − μ)Ṽ in the extended precision on the host, Ṽ = Z − P⊥Y with
# P⊥ = I − ZG⁻¹Zᴴ, G = ZᴴZ, the projector onto the complement of the stored
# Z: with V = Z − B_μ⁺P⊥(A − μ)Z, for which (A − μ)V lies in range(Z),
# S(μ) = Vᴴ(A − μ)V, and Ṽ − V lies in range(P⊥), so that
# S(μ) = S̃ − rᴴB_μ⁺r with r = P⊥(A − μ)Ṽ: second order in Y's error.
# Returns S̃'s eigenvalues, ‖r‖²_F, an allowance for the extended
# precision's rounding, S̃ and Ṽ.
function _wallSchur(span::_WallSpan, Y::AbstractMatrix, μ::Real)::NamedTuple
    (; Z, host, normA) = span
    T = eltype(Z)
    TE = _extendedType(T)
    return _extended(real(T)) do
        RE = real(TE)
        Ze = TE.(Array(Z))
        G = Ze' * Ze
        project(X) = X .- Ze * (G \ (Ze' * X))
        V = Ze .- project(TE.(Array(Y)))
        AV = applyA!(zeros(TE, size(V)...), host, V) .- RE(μ) .* V
        St = V' * AV
        St = (St .+ St') ./ 2
        r = project(AV)
        n, K = size(V)
        allowance = 8 * (n + K + 10) * eps(RE) *
                    (RE(normA) + abs(RE(μ))) * sum(abs2, V)
        return (; λ = hermitianEigenvalues(JuliaBackend(), St),
                ρ² = sum(abs2, r), allowance, S = St, V)
    end
end

# The eigenvector of λ (on q's device, of unit norm): Ṽu, u S̃(λ)'s
# eigenvector of its eigenvalue nearest zero (`_wallSchur`); from Z alone
# where A′ − λ does not solve.
function _wallVector(shifts::_WallShifts, span::_WallSpan,
                     λ::Real)::AbstractVector
    (; Z) = span
    RealT = typeof(span.s)
    δ = max(eps(RealT) * span.normA, floatmin(RealT))
    _, Y = _wallShifted(shifts, λ + δ, span.ΠW)
    Y === nothing && (Y = zero(Z))
    (; S, V) = _wallSchur(span, Y, λ)
    values, vectors = hermitianEigen(JuliaBackend(), S)
    w = eltype(Z).(V * vectors[:, argmin(abs.(values))])
    return _onDeviceOf(Z, w ./ norm(w))
end

# =============================================================================
# A′ at the shifts
# =============================================================================

# A′'s structure for the counts: from a solve's setup of A′ (`inner`), the
# systems of a later call at the same quadratic, which share what does not
# depend on the shift (`_ShiftedSystems(systems, method, workspace)`), or
# made for a check by `plan`'s path. In their own workspaces, so that the
# setup's solves keep theirs.
function _wallShifts(inner, quadratic::Quadratic{T}, method,
                     workspace::Workspace,
                     plan::Union{Nothing, BlockPlan} = nothing
                     )::_WallShifts where {T}
    RealT = real(T)
    if inner isa _DirectSetup
        systems = _ShiftedSystems(inner.systems, method,
                                  _subWorkspace(workspace, :whole))
        return _WallShifts(quadratic, method, Ref{Any}(systems), nothing,
                           RealT(systems.dMax), workspace)
    elseif inner isa _ChunkedSetup
        (; plan, quadratics, scales, border) = inner
        # (The chunks' workspaces made before the tasks, which would share
        # the dictionary that makes them.)
        workspaces = [_subWorkspace(workspace, (:chunk, c))
                      for c in eachindex(plan.chunks)]
        systems = _inRuns(plan) do c
            _ShiftedSystems(inner.setups[c].systems, method, workspaces[c])
        end
        return _WallShifts(quadratic, method, Ref{Any}(nothing),
                           (; plan, quadratics, scales, systems, border),
                           RealT(scales.dMax), workspace)
    end
    plan = something(plan, blockPlan(quadratic; path = :whole))
    if !_isChunked(plan)
        systems = _ShiftedSystems(quadratic, method,
                                  _subWorkspace(workspace, :whole), plan)
        return _WallShifts(quadratic, method, Ref{Any}(systems), nothing,
                           RealT(systems.dMax), workspace)
    end
    quadratics, scales = _chunkQuadratics(quadratic, plan)
    border = _borderParts(quadratic, plan, method, scales, quadratics)
    workspaces = [_subWorkspace(workspace, (:chunk, c))
                  for c in eachindex(plan.chunks)]
    systems = _inRuns(plan) do c
        _ShiftedSystems(quadratics[c], method, workspaces[c],
                        blockPlan(quadratics[c]; path = :whole); scales)
    end
    return _WallShifts(quadratic, method, Ref{Any}(nothing),
                       (; plan, quadratics, scales, systems, border),
                       RealT(scales.dMax), workspace)
end

# A′'s count below ν and, for `rhs`, the solve of (A′ − ν)X = rhs (nothing
# without rhs, or where A′ − ν is singular), from one structure at ν: the
# whole quadratic's bordered system, or the block plan's composition at ν
# (`_borderedShift`), and where a shift cannot be composed, the whole
# quadratic's (its systems made at the first such shift).
function _wallShifted(shifts::_WallShifts, ν::Real,
                      rhs)::Tuple{_Count, Union{Nothing, AbstractMatrix}}
    (; quadratic, method, chunked) = shifts
    if chunked !== nothing
        (; plan, quadratics, scales, systems, border) = chunked
        borderWorkspace = _subWorkspace(shifts.workspace, :border)
        shift = _borderedShift(border, quadratics, plan, method, scales, ν,
                               c -> systems[c], borderWorkspace)
        if shift !== nothing
            rhs === nothing && return shift.count, nothing
            X = similar(rhs, promote_type(eltype(quadratic), eltype(rhs)),
                        size(rhs))
            _composedSolve!(X, shift, border, quadratics, plan, quadratic,
                            rhs, false, [s.workspace for s in systems],
                            borderWorkspace)
            return shift.count, X
        end
        shifts.whole[] === nothing && (shifts.whole[] = _ShiftedSystems(
            quadratic, method, _subWorkspace(shifts.workspace, :whole),
            blockPlan(quadratic; path = :whole); scales))
    end
    systems = shifts.whole[]
    rhs === nothing && return _countBelow(systems, ν), nothing
    factor, compressed, σᵦ = _shifted(systems, ν)
    system = _solvingSystem(systems, factor, compressed, σᵦ, ν)
    count = _inertiaCount(compressed, system)
    X = similar(rhs, _shiftedEltype(factor, compressed, rhs), size(rhs))
    try
        _shiftedSolve!(X, factor, compressed, system, quadratic, rhs, false,
                       systems.workspace)
    catch err
        err isa SingularException || rethrow()
        return count, nothing
    end
    return count, X
end

# What a check with the span reports of A′'s structure: the largest backward
# error of its factorizations and its core rank (the span's columns among
# them).
function _wallError(shifts::_WallShifts)::Float64
    whole = shifts.whole[]
    error = whole === nothing ? 0.0 : whole.factorizationError[]
    shifts.chunked === nothing && return error
    return max(error, maximum(s -> s.factorizationError[],
                              shifts.chunked.systems; init = 0.0))
end
function _wallRank(shifts::_WallShifts)::Int
    whole = shifts.whole[]
    shifts.chunked === nothing && return max(whole.coreRank[], 0)
    (; plan, quadratics, systems, border) = shifts.chunked
    return sum(c -> _realDimension(plan.chunks[c], quadratics[c]) *
                    max(systems[c].coreRank[], 0),
               eachindex(systems); init = 0) +
           length(border.compressed.Λhost)
end

# =============================================================================
# Helpers
# =============================================================================

# An orthonormal basis of `wall`'s columns by Cholesky QR, twice (the second
# pass takes the first's error to rounding), on q's device; refused where the
# columns are not independent in the working precision.
function _wallBasis(q::Quadratic{T},
                    wall::AbstractMatrix)::AbstractMatrix where {T}
    T <: Complex || eltype(wall) <: Real || throw(ArgumentError(
        "wall: a real quadratic's wall is real; got $(eltype(wall))"))
    Z = similar(wall, T, size(wall))
    Z .= wall
    for pass in 1:2
        G = Array(multiply(Z', Z))
        F = cholesky(Hermitian((G .+ G') ./ 2); check = false)
        issuccess(F) || throw(ArgumentError(
            "wall: its $(size(Z, 2)) columns are not independent in " *
            "$(real(T))"))
        Z = multiply(Z, _onDeviceOf(Z, Matrix(inv(F.U))))
    end
    return Z
end

# ZᴴAZ from the stored parts of q on the host, in the extended precision.
function _wallGram(host::Quadratic{T}, Z::Matrix)::Matrix where {T}
    TE = _extendedType(promote_type(T, eltype(Z)))
    return _extended(real(T)) do
        Ze = TE.(Z)
        G = Ze' * applyA!(zeros(TE, size(Ze)...), host, Ze)
        (G .+ G') ./ 2
    end
end

# A′'s plan: the path of q's (the whole quadratic, or blocks), made for A′'s
# structure, whose group on every block q's plan does not know.
_wallPlan(quadratic::Quadratic, ::Nothing)::BlockPlan = blockPlan(quadratic)
_wallPlan(quadratic::Quadratic, plan::BlockPlan)::BlockPlan =
    blockPlan(quadratic; path = _isChunked(plan) ? :blocks : :whole)

# The wall's span for solve and definiteCheck (`wall`): nothing, or n rows
# and at most n columns, on the quadratic's device (copied there, with a
# warning, from elsewhere), as an n × K matrix; refused with rule parts and
# with equalities, which the elimination does not hold.
function _checkWall(q::Quadratic, wall, operation::String
                    )::Union{Nothing, AbstractMatrix}
    wall === nothing && return nothing
    size(wall, 1) == q.n || throw(DimensionMismatch(
        "wall has $(size(wall, 1)) rows; expected n = $(q.n)"))
    1 <= size(wall, 2) <= q.n || throw(DimensionMismatch(
        "wall has $(size(wall, 2)) columns; expected 1 to n = $(q.n)"))
    q.rules === nothing || throw(ArgumentError(
        "$operation: the wall's span is not eliminated with rule parts"))
    _hasEqualities(q) && throw(ArgumentError(
        "$operation: the wall's span is not eliminated with equalities"))
    wall = _matchDevice(_deviceArray(q), wall, operation, "wall")
    return wall isa AbstractVector ? reshape(wall, :, 1) : wall
end
