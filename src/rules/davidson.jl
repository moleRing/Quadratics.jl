# The minimal eigenpair of a quadratic with rule parts from the rules'
# products and preconditioners (developer notes §11): generalized Davidson
# on the rule side with the package side eliminated exactly, its directions
# from two preconditioners. The type (TwoPathDavidson) is in src/types.jl.
#
# Write A = [A_xx C; Cᴴ Q] with x the rule blocks and Q the whole package
# side (its pointwise part and the factor groups' rows there, which its own
# direct methods solve and count), and T(σ) = A_xx − σ − C(Q − σ)⁻¹Cᴴ. For
# σ < λ_min(Q), T is decreasing and concave (T′ ⪯ −I, T″ ⪯ 0), and for a
# rule-side orthonormal basis V the smallest root θ of
# g(σ) = λ_min(VᴴT(σ)V) is the Rayleigh–Ritz value of A over V ⊕ ℂ^{n_y}:
# the package side is always fully in the search space (Voss and Werner's
# Rayleigh functional; the projection step of nonlinear Arnoldi). Newton from
# an upper bound decreases to θ, with g′(σ) = −‖ũ‖² for the completed Ritz
# vector ũ = (u_x, −(Q − σ)⁻¹Cᴴu_x). ũ's residual has zero package rows, and
# its rule rows give the directions.

"""
    TwoPathDavidson(T = Float64; tolerance, maxIterations, blockSize,
                    basisSize, restartSize, paths, couplingCorrection,
                    newtonTolerance, newtonSteps, deflatedNewtonSteps,
                    packageTolerance, poleMargin, smallDiagonal,
                    coreTolerance, pointwise)

The minimum eigenvalue of A and its eigenvector for a quadratic with rule
parts, from the rules' products and preconditioners alone (developer notes
§11): generalized Davidson on the rule blocks, with the package side (the
other blocks, their couplings and the factor groups' rows there) eliminated
exactly by its direct methods. For a rule-side basis V, the extraction is the
smallest root θ of λ_min(VᴴT(σ)V) = 0, T(σ) = A_xx − σ − C(Q − σ)⁻¹Cᴴ, found
by Newton from an upper bound: the Rayleigh–Ritz value of A over V ⊕ ℂ^{n_y},
at k package solves per Newton step. The completed Ritz vector's residual has
zero package rows, and its rule rows r_x give up to two directions per step,
by the two paths of `paths`:

- `:reduced` (path 1): the rule's [`rulePreconditioner`](@ref) at its reduced
  parameter ϑ_eff(θ), the package side's pointwise part eliminated into it as
  in the direct methods;
- `:blockwise` (path 2): the rule's preconditioner at its own parameter, and
  with `couplingCorrection` its first coupling correction,
  M⁻¹r_x + M⁻¹C(Q − θ)⁻¹CᴴM⁻¹r_x;
- `:both` (the default): both, so that the extraction is never worse than
  either path alone.

λ is the Rayleigh quotient of the returned vector, from a product with A,
and the residual is measured against it. Products cannot certify that
nothing lies lower: `bracket` is (−Inf, λ), so a positive λ verifies
nothing, while a negative one certifies a negative eigenvalue (to the
rounding of one product), and on a Lagrangian's evaluation slot the label
is `:violated` or stays `:unverified` accordingly; use
[`DirectEigen`](@ref) with a rule that has a factorization for the
certified bracket. Newton needs σ < λ_min(Q), which the package's counts
check at every step; where the root lies close to the package's spectrum
(graded multipliers put it there), the exact count of the projected
matrix, by Haynsworth, brackets it on either side of the pole, and where
it sits at the pole itself (the bottom eigenvector of A the package's own)
the package's bottom eigenvector is deflated into the projected problem.
Only if neither converges (a cluster at the bottom of the package) does the
method continue as [`PreconditionedLanczos`](@ref) from its best vector.

Defaults, with ε = `eps(real(T))`: `tolerance = ε^(2/3)` (on
‖Aw − λw‖/‖A‖), `maxIterations = 200` (outer iterations), `blockSize = 2`
(the start, from the warm start's rule rows, the rules' witnesses and random
vectors), `basisSize = 30` and `restartSize = 4` (restarts keep the lowest
Ritz vectors of the projected T(θ), bordered when deflated),
`couplingCorrection = true`; for the root, `newtonTolerance = 10ε`
(relative to max(|σ|, the scale of A's diagonal)), `newtonSteps = 200` (the
steps of each search, Newton's and the bisection's) and
`deflatedNewtonSteps = 100` (Newton's, deflated); near the pole,
`packageTolerance = 1e-8` (the package's bisection for the lower bound on
λ_min(Q) that Newton starts from, relative, never below `DirectEigen`'s 4ε
of the problem's type) and `poleMargin = 1e-6` (the start lies below that
bound by its bracket's width or by poleMargin·max(|λ_min(Q)|, the scale of
A's diagonal), whichever is larger); and the options of the package's
direct solves, `smallDiagonal = √ε`, `coreTolerance = 100ε` and
`pointwise = PointwiseFactorization()`.
"""
TwoPathDavidson(T::Type{<:Number} = Float64;
                tolerance = eps(real(T))^(2 / 3), maxIterations = 200,
                blockSize = 2, basisSize = 30, restartSize = 4,
                paths = :both, couplingCorrection = true,
                newtonTolerance = 10 * eps(real(T)), newtonSteps = 200,
                deflatedNewtonSteps = 100, packageTolerance = 1e-8,
                poleMargin = 1e-6, smallDiagonal = sqrt(eps(real(T))),
                coreTolerance = 100 * eps(real(T)),
                pointwise = PointwiseFactorization())::TwoPathDavidson =
    TwoPathDavidson(tolerance, maxIterations, blockSize, basisSize,
                    restartSize, paths, couplingCorrection, newtonTolerance,
                    newtonSteps, deflatedNewtonSteps, packageTolerance,
                    poleMargin, smallDiagonal, coreTolerance, pointwise)

function _definiteCheck(method::TwoPathDavidson, q::Quadratic{T}, warmStart,
                        rng, workspace::Workspace)::EigenResult where {T}
    RealT = real(T)
    q.rules === nothing && throw(ArgumentError(
        "TwoPathDavidson is for quadratics with rule parts; use DirectEigen " *
        "or PreconditionedLanczos"))
    _checkComposable(q, "TwoPathDavidson")
    normA = normBound(q)
    target = RealT(method.tolerance) * normA      # in the problem's precision
    systems = _ShiftedSystems(q, method, workspace)
    side = _ruleSide(q, systems.rules)
    Qy = side.ny > 0 ? _packageQuadratic(q) : nothing
    Qsystems = Qy === nothing ? nothing :
               _ShiftedSystems(Qy, method,
                               _subWorkspace(workspace, :davidsonPackage))
    scale = systems.dMax

    V = _davidsonStart(q, side, method.blockSize, warmStart, rng)
    AV = _embeddedProducts(q, side, V)
    products = size(V, 2)
    θ = RealT(Inf)
    # A certified lower bound on λ_min(Q) (count 0 there), found once when an
    # upper bound lies in the package's spectrum: Newton starts there, below
    # the pole of (Q − σ)⁻¹.
    belowQ = nothing
    best = nothing
    # The package's bottom eigenpair (q₁, λ_Q), deflated once the root sits
    # at the package's pole (the bottom eigenvector of A the package's own).
    deflation = nothing
    # The largest backward error of the package's own direct checks (its
    # lower bound and its bottom eigenpair), for the certificate.
    packageError = Ref(0.0)
    status = :maxIterations
    iterations = 0
    while iterations < method.maxIterations
        iterations += 1
        H = Array(multiply(V', _denseRows(AV, side.rules)))
        H = (H + H') / 2
        CV = _denseRows(AV, side.package)
        upper = min(θ, RealT(first(hermitianEigen(H)[1])))
        σ₀ = upper
        if Qsystems !== nothing && _countBelow(Qsystems, σ₀) > 0
            belowQ === nothing &&
                (belowQ = _packageLowerBound(Qy, method, scale, workspace,
                                             packageError))
            σ₀ = min(σ₀, belowQ)
        end
        root = deflation === nothing ?
               _rayleighFunctionalRoot(H, CV, Qsystems, Qy, σ₀, upper, method,
                                       scale, workspace) :
               _deflatedRoot(H, CV, deflation, Qsystems, Qy, upper, method,
                             scale, workspace)
        if root === nothing && deflation === nothing && Qy !== nothing
            deflation = _packageBottom(Qy, method, scale, workspace,
                                       packageError)
            root = _deflatedRoot(H, CV, deflation, Qsystems, Qy, upper,
                                 method, scale, workspace)
        end
        if root !== nothing && deflation === nothing
            θ₀, c₀, Z₀ = root
            root = (θ₀, c₀,
                    side.ny > 0 ? .-multiply(Z₀, _onDeviceOf(Z₀,
                                                           reshape(c₀, :, 1))) :
                                  nothing, CV, Z₀)
        end
        if root === nothing                   # no convergence: Lanczos
            fallback = definiteCheck(q; method = PreconditionedLanczos(
                T; tolerance = method.tolerance),
                warmStart = best === nothing ? nothing : best, rng, workspace)
            return EigenResult(fallback.λ, fallback.w, fallback.residual,
                               fallback.status,
                               iterations + fallback.iterations,
                               products + fallback.products, nothing,
                               max(fallback.factorizationError,
                                   _davidsonError(systems, Qsystems,
                                                  deflation, packageError)),
                               nothing, fallback.bracket)
        end
        θ, c, y, CVr, Zr = root
        # The completed Ritz vector and its product, from the stored products
        # (A u_x) and one product without the rule terms (A u_y).
        u, Au = _completedVector(q, side, V, AV, c, y)
        ρ = _rayleighQuotient(u, Au)
        r = Au .- ρ .* u
        best = u
        if norm(r) <= target
            # Confirmed with a fresh product, which the reported λ uses.
            Au = applyA(q, u)
            products += 1
            norm(Au .- _rayleighQuotient(u, Au) .* u) <= target &&
                (status = :converged; break)
            r = Au .- _rayleighQuotient(u, Au) .* u
        end
        directions = _davidsonDirections(method, q, systems, side, Qsystems,
                                         Qy, _denseRows(r, side.rules), θ,
                                         workspace; deflation)
        if size(V, 2) + size(directions, 2) > method.basisSize
            # Deflated, the restart keeps the Ritz vector through the
            # border (CVᴴq₁, λ_Q) of the projected problem.
            border = deflation === nothing ? nothing :
                     (Array(multiply(CV', deflation[1])), deflation[2])
            V, AV = _davidsonRestart(V, AV, H, CVr, Zr, θ,
                                     method.restartSize; border)
        end
        new = _orthonormalize(_projectOut(directions, V))
        if size(new, 2) == 0
            status = :stagnated
            break
        end
        V = hcat(V, new)
        AV = hcat(AV, _embeddedProducts(q, side, new))
        products += size(new, 2)
    end
    Aw = applyA(q, best)
    λ = _rayleighQuotient(best, Aw)
    residual = normA > 0 ? Float64(norm(Aw .- λ .* best) / normA) : 0.0
    status === :stagnated && residual <= method.tolerance &&
        (status = :converged)
    return EigenResult(λ, vec(best), residual, status, iterations,
                       products + 1, nothing,
                       _davidsonError(systems, Qsystems, deflation,
                                      packageError), nothing,
                       (RealT(-Inf), λ))
end

# =============================================================================
# Helpers
# =============================================================================

# The rule side and the package side of q: their rows in the flat x (index
# sets on the device), their sizes, and each rule block's rows within the
# rule side.
function _ruleSide(q::Quadratic, base::_RuleBase)::NamedTuple
    ruleRows = reduce(vcat, (collect(rows) for rows in base.rows))
    packageRows = setdiff(1:q.n, ruleRows)
    like = _prototype(q)
    positions = UnitRange{Int}[]
    start = 0
    for rows in base.rows
        push!(positions, start+1:start+length(rows))
        start += length(rows)
    end
    return (rules = _indexSet(like, ruleRows),
            package = _indexSet(like, packageRows), nx = length(ruleRows),
            ny = length(packageRows), positions)
end

# The package side of q as a quadratic of its own: its blocks' diagonal and
# couplings, and each factor group's rows on them (support and rows
# restricted; offsets and cores unchanged). Its A is Q.
function _packageQuadratic(q::Quadratic{T})::Quadratic where {T}
    structure = q.ruleStructure
    packageBlocks = findall(==(0), structure.ruleOf)
    newIndex = zeros(Int, blockCount(q.layout))
    newIndex[packageBlocks] .= eachindex(packageBlocks)
    rows = _indexSet(_prototype(q), _globalRows(q.layout, packageBlocks))
    D = q.D === nothing ? nothing : q.D.diag[rows]
    couplings = [(x = q.couplings[c];
                  PointwiseCoupling(newIndex[x.k], newIndex[x.l], x.rows,
                                    x.cols, x.ξ))
                 for c in structure.packageCouplings]
    groups = LowRank[]
    for group in something(q.lowRank, ())
        kept = filter(k -> structure.ruleOf[k] == 0, group.support)
        isempty(kept) && continue
        start, _ = _stackingStarts(q.layout.sizes, group.support)
        local₀ = reduce(vcat, (collect(start[k]+1:start[k]+q.layout.sizes[k])
                               for k in kept))
        U = group.U[_indexSet(group.U, local₀), :]
        push!(groups, LowRank{T}(U, group.β, group.C;
                                 support = newIndex[kept]))
    end
    return Quadratic{T}(length(_globalRows(q.layout, packageBlocks));
                        D, lowRank = isempty(groups) ? nothing : groups,
                        couplings = isempty(couplings) ? nothing : couplings,
                        blockSizes = q.layout.sizes[packageBlocks],
                        completeSquares = false)
end

# The start: the warm start's rule rows, filled up with random vectors to the
# block size, orthonormal (nx × b).
function _davidsonStart(q::Quadratic{T}, side, blockSize, warmStart,
                        rng)::AbstractMatrix where {T}
    proto = _prototype(q)
    target = min(blockSize, side.nx)
    X = warmStart === nothing ? _zerosLike(proto, T, side.nx, 0) :
        _orthonormalize(_copyAs(T, _denseRows(_asMatrix(warmStart),
                                              side.rules)))
    # The rules' witnesses, each on its block's rows of the rule side.
    for (r, term) in enumerate(q.rules)
        size(X, 2) >= target && break
        W = ruleWitnesses(term.rule, term.ϑ, target - size(X, 2))
        (W === nothing || size(W, 2) == 0) && continue
        embedded = _zerosLike(proto, T, side.nx, size(W, 2))
        _rowView(embedded, side.positions[r]) .= W
        X = hcat(X, _orthonormalize(_projectOut(embedded, X)))
    end
    size(X, 2) > target && (X = X[:, 1:target])
    for attempt in 1:5
        size(X, 2) >= target && break
        X = hcat(X, _orthonormalize(_projectOut(
            _randomBlock(rng, proto, T, side.nx, target - size(X, 2)), X)))
    end
    return X
end

# A·embed(V) for a rule-side block V: the full products (one rule product
# per column), whose rule rows are A_xx V and package rows CᴴV.
function _embeddedProducts(q::Quadratic{T}, side,
                           V::AbstractMatrix)::AbstractMatrix where {T}
    X = fill!(similar(V, T, q.n, size(V, 2)), 0)
    _rowView(X, side.rules) .= V
    return applyA(q, X)
end

# out = (A − the rule terms)·V: the products without any rule term's R(ϑ)
# (the couplings on rule ports stay), for the coupling blocks C and Cᴴ.
function _productWithoutRules!(out::AbstractVecOrMat, q::Quadratic,
                               V::AbstractVecOrMat)::AbstractVecOrMat
    q.D === nothing ? fill!(out, 0) : (out .= q.D.diag .* V)
    q.couplings === nothing || _applyCouplings!(out, q, V)
    for group in something(q.lowRank, ())
        _addFactorProduct!(out, q.layout, group,
                           multiply(group.C, _measure(q.layout, group, V)),
                           true)
    end
    _applyPortCouplings!(out, q, V, true)
    return out
end

# The smallest root θ of g(σ) = λ_min(H − σI − CVᴴ(Q − σ)⁻¹CV), the
# Rayleigh–Ritz value of A over V ⊕ ℂ^{n_y}, as (θ, c, Z) with c the unit
# eigenvector at θ and Z = (Q − θ)⁻¹CV; without a package side, λ_min(H).
# Newton converges monotonically from the right of the root while left of
# the package's pole (g concave and decreasing there); elsewhere the root is
# bracketed by the exact count of the projected matrix
# P = [H CVᴴ; CV Q], which by Haynsworth is #{λ(Q) < σ} + i₋(VᴴT(σ)V) at any
# σ off Q's spectrum, on either side of the pole: Newton from the left
# overshoots and is taken only inside the bracket, and bisection on the count
# does the rest (where θ lies within the package's resolution of λ_min(Q),
# with graded multipliers, the start below the pole can lie left of θ). A
# root is accepted only where g vanishes to the method's tolerance: at the
# pole itself (a bottom eigenvector of A that is the package's own, barely
# coupled to V) the count changes with Q's, g does not vanish, and the
# completed vector is ill-conditioned, so nothing is returned and the caller
# deflates the package's bottom eigenvector (_deflatedRoot). Starts at σ₀
# (left of the pole), with `upper` ≥ θ; nothing if it does not converge.
function _rayleighFunctionalRoot(H::Matrix, CV::AbstractMatrix, Qsystems, Qy,
                                 σ₀::Real, upper::Real,
                                 method::TwoPathDavidson, scale::Real,
                                 workspace::Workspace)::Union{Nothing, Tuple}
    RealT = real(eltype(H))
    if Qsystems === nothing
        values, vectors = hermitianEigen(H)
        return RealT(values[1]), vectors[:, 1], CV
    end
    work = _subWorkspace(workspace, :rayleighFunctional)
    resolution(σ) = method.newtonTolerance * max(abs(σ), scale)
    vanishes(g) = abs(g) <= method.tolerance * scale
    lo, hi = RealT(-Inf), RealT(upper)
    σ = RealT(σ₀)
    left = nothing             # the last point left of the root and the pole
    for step in 1:method.newtonSteps
        factor, compressed, σᵦ = _shifted(Qsystems, σ, work)
        system = _solvingSystem(Qsystems, factor, compressed, σᵦ, σ)
        countQ = _inertiaCount(compressed, system)
        Z = similar(CV, _shiftedEltype(factor, compressed, CV))
        _solvedOffSpectrum!(Z, factor, compressed, system, Qy, CV, work) ||
            return nothing                 # σ on Q's spectrum, to rounding
        M = H - σ * I - Array(multiply(CV', Z))
        values, vectors = hermitianEigen((M + M') / 2)
        countP = countQ + count(<(0), values)
        countP == 0 ? (lo = max(lo, σ)) : (hi = min(hi, σ))
        if countQ == 0
            g, c = RealT(values[1]), vectors[:, 1]
            Zc = multiply(Z, _onDeviceOf(Z, reshape(c, :, 1)))
            σnext = σ + g / (1 + RealT(norm(Zc))^2)
            abs(σnext - σ) <= resolution(σ) &&
                return vanishes(g) ? (σ, c, Z) : nothing
            countP == 0 && (left = (σ, c, Z, g))
            if lo < σnext < hi
                σ = σnext
                continue
            end
        end
        if hi - lo <= resolution(hi)
            (left === nothing || !vanishes(left[4])) && return nothing
            return left[1], left[2], left[3]
        end
        σ = isfinite(lo) ? (lo + hi) / 2 : hi - max(abs(hi), RealT(scale))
    end
    return nothing
end

# The root with the package's bottom eigenvector q₁ deflated (λ_Q its
# eigenvalue), for when the root sits at the package's pole: the projected
# problem keeps α q₁ explicit,
#
#     T̃(σ) = [H − σ − (P⊥CV)ᴴZ⊥   CVᴴq₁; q₁ᴴCV   λ_Q − σ],
#     Z⊥ = P⊥(Q − σ)⁻¹P⊥CV,
#
# whose pole lies at λ₂(Q). The solves are with Q̃ = Q + τ q₁q₁ᴴ (τ > 0),
# which acts on q₁⊥ as Q does and is nonsingular up to λ₂(Q), by the
# package's own direct method; its count, zero below λ₂(Q), guards each
# step. θ ≤ λ_Q, so Newton from min(upper, λ_Q) starts right of the root and
# left of the pole, and converges monotonically (g̃′ = −1 − ‖Z⊥c‖²). A step
# to the right finds σ left of the root, where only rounding puts it (the
# last root, `upper`, can lie a rounding left of the root after a restart,
# which keeps the Ritz vector), and σ is then taken as at convergence: where
# g̃ vanishes to the tolerance. Returns (θ, c, y = α q₁ − Z⊥c, P⊥CV, Z⊥), or
# nothing (a cluster at the bottom of Q, which a block would deflate).
function _deflatedRoot(H::Matrix, CV::AbstractMatrix, deflation, Qsystems,
                       Qy, upper::Real, method::TwoPathDavidson, scale::Real,
                       workspace::Workspace)::Union{Nothing, Tuple}
    RealT = real(eltype(H))
    q₁, λQ, Qd, Qdsystems = deflation
    k = size(H, 1)
    b = Array(multiply(CV', q₁))                       # CVᴴq₁, k × 1
    PCV = CV .- multiply(q₁, _onDeviceOf(CV, Matrix(b')))
    work = _subWorkspace(workspace, :deflatedRoot)
    σ = min(RealT(upper), RealT(λQ))
    for step in 1:method.deflatedNewtonSteps
        factor, compressed, σᵦ = _shifted(Qdsystems, σ, work)
        system = _solvingSystem(Qdsystems, factor, compressed, σᵦ, σ)
        _inertiaCount(compressed, system) == 0 || return nothing
        Z = similar(PCV, _shiftedEltype(factor, compressed, PCV))
        # Singular: λ_Q is a multiple eigenvalue (a cluster to deflate).
        _solvedOffSpectrum!(Z, factor, compressed, system, Qd, PCV, work) ||
            return nothing
        Z .-= multiply(q₁, multiply(q₁', Z))           # P⊥
        M = [H - σ * I - Array(multiply(PCV', Z))  b;
             Matrix(b')                            RealT(λQ) - σ]
        values, vectors = hermitianEigen((M + M') / 2)
        g, c, α = RealT(values[1]), vectors[1:k, 1], vectors[k+1, 1]
        Zc = multiply(Z, _onDeviceOf(Z, reshape(c, :, 1)))
        σnext = σ + g / (1 + RealT(norm(Zc))^2)
        isfinite(σnext) || return nothing
        # Converged, or left of the root (a step to the right).
        if abs(σnext - σ) <= method.newtonTolerance * max(abs(σ), scale) ||
           σnext >= σ
            abs(g) <= method.tolerance * scale || return nothing
            return σ, c, α .* q₁ .- Zc, PCV, Z
        end
        σ = σnext
    end
    return nothing
end

# Z = (Q − σ)⁻¹B by the package's direct solve at the shift of `system`;
# false, Z untouched in meaning, when Q − σ is singular there.
function _solvedOffSpectrum!(Z::AbstractMatrix, factor, compressed, system,
                             Qy, B::AbstractMatrix, workspace::Workspace)::Bool
    try
        _shiftedSolve!(Z, factor, compressed, system, Qy, B, false, workspace)
    catch err
        err isa SingularException || rethrow()
        return false
    end
    return true
end

# The package's bottom eigenpair (q₁ as an n_y × 1 block, λ_Q), by its
# direct method, with the deflated package Q̃ = Q + τ q₁q₁ᴴ (τ = the scale,
# as a factor group across the package's blocks) and its shifted systems.
function _packageBottom(Qy::Quadratic{T}, method::TwoPathDavidson,
                        scale::Real, workspace::Workspace,
                        packageError::Base.RefValue{Float64})::Tuple where {T}
    check = definiteCheck(Qy; method = DirectEigen(
        T; smallDiagonal = method.smallDiagonal,
        coreTolerance = method.coreTolerance, pointwise = method.pointwise),
        workspace = _subWorkspace(workspace, :davidsonPackageBottom))
    packageError[] = max(packageError[], check.factorizationError)
    q₁ = reshape(check.w, :, 1)
    q₁ = q₁ ./ norm(q₁)
    τ = max(real(T)(scale), one(real(T)))
    shifted = Quadratic{T}(Qy.n; blockSizes = Qy.layout.sizes,
                           lowRank = LowRank{T}(q₁, _zerosLike(q₁, T, 1),
                                                _onDeviceOf(q₁, fill(T(τ), 1,
                                                                     1))))
    Qd = weightedSum([1, 1], [Qy, shifted])
    Qdsystems = _ShiftedSystems(Qd, method,
                                _subWorkspace(workspace, :davidsonDeflated))
    return q₁, real(T)(check.λ), Qd, Qdsystems
end

# A start for Newton below λ_min(Q): the lower end of the package's
# bisection bracket (count 0 there; by its direct method to the relative
# `packageTolerance`, never below DirectEigen's default 4ε of the problem's
# type), moved down by the bracket's width and `poleMargin` of the scale,
# since the lower end can lie within rounding of λ_min(Q), where Q − σ is
# singular to working precision and the solves with it are noise. Not a
# certificate of anything reported.
function _packageLowerBound(Qy::Quadratic{T}, method::TwoPathDavidson,
                            scale::Real, workspace::Workspace,
                            packageError::Base.RefValue{Float64}
                            )::real(T) where {T}
    RealT = real(T)
    check = definiteCheck(Qy; method = DirectEigen(
        T; tolerance = max(method.packageTolerance, 4 * eps(RealT)),
        smallDiagonal = method.smallDiagonal,
        coreTolerance = method.coreTolerance, pointwise = method.pointwise),
        workspace = _subWorkspace(workspace, :davidsonPackageBound))
    packageError[] = max(packageError[], check.factorizationError)
    lo, hi = RealT.(check.bracket)
    return lo - max(hi - lo,
                    RealT(method.poleMargin) * max(abs(lo), RealT(scale)))
end

# The completed Ritz vector ũ = (V c, y), unit, and its product
# A ũ = AV c + (A without rules)·(0, y), with y the package part (−Z c, or
# α q₁ − Z⊥c deflated; nothing without a package side).
function _completedVector(q::Quadratic{T}, side, V, AV, c,
                          y)::Tuple where {T}
    coefficients = _onDeviceOf(V, reshape(c, :, 1))
    u = fill!(similar(AV, promote_type(T, eltype(c)), q.n, 1), 0)
    _rowView(u, side.rules) .= multiply(V, coefficients)
    Au = multiply(AV, coefficients)
    if side.ny > 0
        uy = fill!(similar(u), 0)
        _rowView(uy, side.package) .= y
        u .+= uy
        Au .+= _productWithoutRules!(similar(u), q, uy)
    end
    ν = norm(u)
    return u ./ ν, Au ./ ν
end

# The directions of one step from the rule rows r_x of the residual, by the
# paths of the method, block by block of the rule side (nx × at most 2).
function _davidsonDirections(method::TwoPathDavidson, q::Quadratic{T},
                             systems, side, Qsystems, Qy, rx, θ,
                             workspace::Workspace;
                             deflation = nothing)::AbstractMatrix where {T}
    directions = similar(rx, T, side.nx, 0)
    if method.paths in (:both, :reduced)
        reduced = _reducedParameters(systems, θ,
                                     _subWorkspace(workspace, :davidsonReduced))
        directions = hcat(directions, _blockwisePreconditioned(
            q, side, rx, θ, r -> reduced[r]))
    end
    if method.paths in (:both, :blockwise)
        own(r) = (ϑ = copy(q.rules[r].ϑ);
                  q.D === nothing ||
                      absorb!(ϑ, 1, 1, q.D.diag[blockRange(q.layout,
                                                           q.rules[r].block)]);
                  ϑ)
        parameters = [own(r) for r in eachindex(q.rules)]
        t = _blockwisePreconditioned(q, side, rx, θ, r -> parameters[r])
        if method.couplingCorrection && Qsystems !== nothing
            correction = _couplingCorrection(q, side, Qsystems, Qy, t, θ,
                                             workspace; deflation)
            correction === nothing ||
                (t = t .+ _blockwisePreconditioned(q, side, correction, θ,
                                                   r -> parameters[r]))
        end
        directions = hcat(directions, t)
    end
    return directions
end

# M⁻¹X block by block of the rule side, each rule's preconditioner at the
# parameter `parameter(r)` and the shift θ.
function _blockwisePreconditioned(q::Quadratic, side, X::AbstractMatrix, θ,
                                  parameter)::AbstractMatrix
    out = similar(X)
    for (r, term) in enumerate(q.rules)
        positions = side.positions[r]
        M = rulePreconditioner(term.rule, parameter(r), θ)
        block = similar(X, length(positions), size(X, 2))
        ldiv!(block, M, copy(view(X, positions, :)))
        view(out, positions, :) .= block
    end
    return out
end

# C(Q − θ)⁻¹Cᴴt for a rule-side block t (the rule rows of the products
# without rule terms around a package solve at θ); nothing when θ is not
# below λ_min(Q).
function _couplingCorrection(q::Quadratic{T}, side, Qsystems, Qy, t, θ,
                             workspace::Workspace; deflation = nothing
                             )::Union{Nothing, AbstractMatrix} where {T}
    X = fill!(similar(t, T, q.n, size(t, 2)), 0)
    _rowView(X, side.rules) .= t
    CHt = _denseRows(_productWithoutRules!(similar(X), q, X), side.package)
    # Deflated, the package's part off q₁: P⊥(Q̃ − θ)⁻¹P⊥ (θ may be λ_Q).
    if deflation !== nothing
        q₁, _, Qy, Qsystems = deflation
        CHt = CHt .- multiply(q₁, multiply(q₁', CHt))
    end
    work = _subWorkspace(workspace, :couplingCorrection)
    factor, compressed, σᵦ = _shifted(Qsystems, θ, work)
    system = _solvingSystem(Qsystems, factor, compressed, σᵦ, θ)
    _inertiaCount(compressed, system) == 0 || return nothing
    Z = similar(CHt, _shiftedEltype(factor, compressed, CHt))
    try
        _shiftedSolve!(Z, factor, compressed, system, Qy, copy(CHt), false,
                       work)
    catch err
        err isa SingularException || rethrow()
        return nothing                     # θ on the package's spectrum
    end
    deflation === nothing ||
        (Z .-= multiply(deflation[1], multiply(deflation[1]', Z)))
    Y = fill!(similar(X), 0)
    _rowView(Y, side.package) .= Z
    return copy(_denseRows(_productWithoutRules!(similar(Y), q, Y),
                           side.rules))
end

# A restart: the restartSize lowest eigenvectors of the projected T(θ),
# H − θI − CVᴴZ, rotate the basis and its products. Deflated (`border` the
# pair (CVᴴq₁, λ_Q) for the unprojected CV, with CV and Z then P⊥CV and Z⊥),
# they are the eigenvectors of the bordered T̃(θ) of _deflatedRoot, of order
# k + 1, whose lowest is the Ritz vector's (c, α): their first k rows,
# orthonormalized, keep c in the basis, which the eigenvectors of T(θ)
# without its border need not (developer notes §11).
function _davidsonRestart(V, AV, H, CV, Z, θ, restartSize;
                          border = nothing)::Tuple
    M = H - θ * I - (size(Z, 1) == 0 ? zero(H) : Array(multiply(CV', Z)))
    k = size(M, 1)
    if border === nothing
        _, vectors = hermitianEigen((M + M') / 2)
        keep = vectors[:, 1:min(restartSize, k)]
    else
        b, λQ = border
        M = [M b; Matrix(b') λQ - θ]
        _, vectors = hermitianEigen((M + M') / 2)
        keep = _orthonormalize(vectors[1:k, 1:min(restartSize, k)])
    end
    keep = _onDeviceOf(V, keep)
    return multiply(V, keep), multiply(AV, keep)
end

# The largest backward error of the factorizations the method used: the
# package's (its pointwise part's, in the solves at the Newton shifts).
_davidsonError(systems, Qsystems, deflation,
               packageError::Base.RefValue{Float64})::Float64 =
    max(systems.factorizationError[],
        Qsystems === nothing ? 0.0 : Qsystems.factorizationError[],
        deflation === nothing ? 0.0 : deflation[4].factorizationError[],
        packageError[])
