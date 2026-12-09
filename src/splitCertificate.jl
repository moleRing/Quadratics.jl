# The split certificate (developer notes §7): a lower bound on λ_min(A) from
# products with A alone that is tight relative to λ_min, for definite checks
# near the wall, where a Lanczos run's bracket is resolved only relative to
# ‖A‖. The type is in src/types.jl.

"""
    SplitLanczos(T = Float64; lanczos, clusterRatio, augmentations, tightness,
                 roundingUnits)

The definite check by the split certificate (developer notes §7), from
products with A alone. A cluster Q of k orthonormal directions at the bottom
of the spectrum (Lanczos's eigenvector, from the warm start, with the warm
start's own directions, such as the fields of the wall sources, and the
directions that augment it, below) splits A in the basis [Q, Q⊥] as

    A = [E Bᴴ; B C],   E = QᴴAQ = diag(θ),   B = (I − QQᴴ)AQ,

from k products. The lifted operator A + τQQᴴ (τ = ‖A‖) has no eigenvalue
above λ_min(C) at its bottom (Cauchy's interlacing: on Q⊥ it is C), so the
lower end γ of a [`PreconditionedLanczos`](@ref) run's bracket on it bounds
λ_min(C) below; with the cluster lifted out of the way, γ is of the order of
the spectrum's next gap, and Lanczos's resolution, relative to ‖A‖, costs it
little. Then A ⪰ [E Bᴴ; B γI], and

    λ_min(A) ≥ ℓ, the largest ℓ < γ with E − ℓI − BᴴB/(γ − ℓ) ⪰ 0,

found by bisection on k × k matrices: about θ₁ − ‖b₁‖²/(γ − θ₁), with b₁ the
residual of the bottom Ritz pair (Kato and Temple's bound, with the gap
certified), tight relative to θ₁ where the cluster holds the bottom of the
spectrum and b₁² ≪ θ₁γ: Lanczos's residual, at its tolerance, is far below
what its own bracket needs (developer notes §7). E and BᴴB carry allowances
for the products' rounding, `roundingUnits`·ε·‖A‖·√k each, so that ℓ is a
lower bound to rounding, as Lanczos's own bracket is. A Ritz value within
that allowance of zero or below it gives no positive bound, and the lifted
run is not made (below it, A is indefinite).

With a warm start the cluster is first formed from Lanczos's eigenvector and
the warm start's directions together: at a wall's face the bottom of the
spectrum holds as many eigenvalues below Lanczos's resolution as the face's
dimension, which a dual loop's fields span and augmentations would add one
at a time. Where that bound is not tight the cluster of Lanczos's vector
alone is tried as well; every bound is valid, and the best is kept. The
lower end reported is the better of ℓ and the first Lanczos run's own (its
confirming shift, or its structured counts where `signCounts` let them
decide), with that run's `negativeCount` and `coreRank`.

Options (ε = `eps(real(T))`):

- `lanczos = PreconditionedLanczos(T; signCounts = false)`: the runs, on A
  from the warm start for the cluster, and on the lifted operator for γ.
- `clusterRatio = 1e4`: the cluster keeps the Ritz vectors with
  θᵢ ≤ clusterRatio·max(θ₁, roundingUnits·ε·‖A‖); the others stay in C,
  where the lifted run sees them, since the bound would couple them to C's
  bottom.
- `augmentations = 8`: where ℓ < (1 − tightness)·θ₁, the lifted run's
  eigenvector, a direction near the bottom that the cluster does not cover,
  joins the cluster and the bound is formed again, at most this many times
  (a wall's face of eight eigenvalues, of which the fields held seven,
  needed one more round than two allowed: developer notes §7).
- `tightness = 0.01`: the share of θ₁ the bound may lose before a direction
  is added.
- `roundingUnits = 100`: the allowance, in units of ε‖A‖ per direction, as
  for Lanczos's resolution.

The result: λ = θ₁ and w = q₁, the bottom Ritz pair from the cluster's
products (or the lifted run's vector and its Rayleigh quotient where that is
lower), the bracket (ℓ, λ) with ℓ never below the Lanczos run's own lower
end, the lifted run's status, and in `details` the split, `details.split`:
Q and AQ on the device, θ, BᴴB and QᴴQ (k × k, with the allowance in BᴴB),
γ, the allowance on E, the augmentations made and the cluster's `start`
(`:seeded` or `:lanczos`), from which
[`certificates`](@ref) bounds the dual's correction by the split rather than
by ℓ alone. Where the Lanczos run's lower end lies above θ₁ (its structured
counts certified a sign below the products' resolution, of which θ₁ is
rounding), its estimate, vector and upper end are the result's. Without a
positive ‖A‖ it is the Lanczos check.
"""
SplitLanczos(T::Type{<:Number} = Float64;
             lanczos = PreconditionedLanczos(T; signCounts = false),
             clusterRatio = 1e4, augmentations = 8, tightness = 0.01,
             roundingUnits = 100)::SplitLanczos =
    SplitLanczos(lanczos, clusterRatio, augmentations, tightness,
                 roundingUnits)

function _definiteCheck(method::SplitLanczos, q::Quadratic{T}, warmStart,
                        rng, workspace::Workspace)::EigenResult where {T}
    RealT = real(T)
    normA = normBound(q)
    normA > 0 ||
        return _definiteCheck(method.lanczos, q, warmStart, rng, workspace)
    unit = RealT(method.roundingUnits) * eps(RealT) * normA
    # The cluster's first direction: Lanczos's eigenvector, from the warm
    # start. The bound is θ₁ − ‖b₁‖²/(γ − θ₁) to first order, so the residual
    # b₁ must be small against √(θ₁γ): a start's own vectors (perturbed
    # eigenvectors, fields at a nearby point) need not be, Lanczos's are.
    first = _definiteCheck(method.lanczos, q, warmStart, rng, workspace)
    products, iterations = first.products, first.iterations
    first.w === nothing && return first
    single = _orthonormalColumns(_copyAs(T, reshape(first.w, :, 1)))
    single === nothing && return first
    # The cluster seeded with the warm start's directions as well: on a dual
    # loop's slot they are its fields, one step of inverse iteration on the
    # bottom of the spectrum, whose face at the wall holds as many
    # eigenvalues below Lanczos's resolution as the moment's rank, more than
    # augmentations add one at a time. A direction that is not soft leaves
    # by its Ritz value; one whose residual is not small weakens the bound,
    # and the cluster of Lanczos's vector alone is tried then. Every round's
    # bound is valid, and the best is kept.
    seeded = warmStart === nothing ? nothing :
             _orthonormalColumns(hcat(single, _copyAs(T, warmStart)))
    starts = seeded === nothing || size(seeded, 2) == 1 ?
             ((:lanczos, single),) : ((:seeded, seeded), (:lanczos, single))
    split = nothing
    for (start, Q) in starts
        found = _splitRounds(method, q, Q, unit, normA, rng, workspace)
        products += found.products
        iterations += found.iterations
        (split === nothing || found.ℓ > split.ℓ) &&
            (split = merge(found, (; start)))
        found.tight && break
    end
    (; Q, AQ, θ, BB, G, γ, δE, B, ℓ, lifted, rounds) = split
    λ, w = θ[1], Q[:, 1]
    residual = Float64(norm(B[:, 1]) / normA)
    if lifted !== nothing && lifted.w !== nothing && lifted.λ < λ
        # The lifted run's vector lies below the cluster's: its Rayleigh
        # quotient for A, from a product, is the better upper end.
        Aw = applyA(q, lifted.w)
        products += 1
        quotient = real(dot(lifted.w, Aw))
        if quotient < λ
            λ, w = quotient, lifted.w
            residual = Float64(norm(Aw .- quotient .* w) / normA)
        end
    end
    # The lower end is the better of the split's and the first run's own (its
    # confirming shift, or its structured counts, where they decided).
    status = lifted === nothing ? first.status : lifted.status
    lower = max(min(ℓ, λ), RealT(first.bracket[1]))
    upper = λ
    # Below the products' resolution (a subset-sum corner, whose sign only
    # the first run's counts decide) the cluster's Ritz values are rounding,
    # and the smallest can fall below a lower end that the counts certified:
    # the first run's ends and estimate then stand, as Lanczos's own do
    # against its counts (`_lanczosSign`).
    if λ < lower
        upper = max(lower, RealT(first.bracket[2]))
        λ, w = clamp(RealT(first.λ), lower, upper), first.w
        residual = first.residual
    end
    factorizationError = max(first.factorizationError,
                             lifted === nothing ? 0.0 :
                                                  lifted.factorizationError)
    details = (; Q, AQ, θ, BB, G, γ, δE, augmentations = rounds,
               split.start)
    return EigenResult(λ, vec(copy(w)), residual, status, iterations,
                       products, first.negativeCount, factorizationError,
                       first.coreRank, (lower, upper), (; split = details))
end

# The split's rounds from a cluster Q (`_definiteCheck` of `SplitLanczos`):
# the Ritz pairs of A on Q, the cluster kept to the Ritz values within
# `clusterRatio` of the bottom one, the allowances, the lifted run's γ and
# the bound ℓ; while ℓ loses more than `tightness` of θ₁, the lifted run's
# eigenvector joins the cluster, `augmentations` times at most. Returns the
# last round's split, its lifted run, the rounds, whether the bound is
# tight (or no positive bound exists: θ₁ within the allowance), and the
# products and iterations spent.
function _splitRounds(method::SplitLanczos, q::Quadratic{T}, Q::AbstractMatrix,
                      unit::Real, normA::Real, rng,
                      workspace::Workspace)::NamedTuple where {T}
    RealT = real(T)
    products, iterations, rounds = 0, 0, 0
    local AQ, θ, BB, G, δE, γ, ℓ, lifted, B, tight
    while true
        AQ = applyA(q, Q)
        products += size(Q, 2)
        θ, Q, AQ = _ritzPairs(Q, AQ)
        # The cluster: the bottom Ritz values, the rest left to C.
        cluster = findall(<=(RealT(method.clusterRatio) * max(θ[1], unit)), θ)
        θ = θ[cluster]
        Q = Q[:, _indexSet(Q, cluster)]
        AQ = AQ[:, _indexSet(AQ, cluster)]
        k = length(θ)
        δE = unit * sqrt(RealT(k))
        B = AQ .- Q .* _deviceRow(Q, θ)
        G = Array(multiply(Q', Q))
        BB = Array(multiply(B', B))
        BB = (BB + BB') / 2
        δB = 2 * δE
        BB += (2 * sqrt(max(_largestEigenvalue(BB), zero(RealT))) * δB +
               δB^2) * I
        if θ[1] <= δE
            # A Ritz value within the allowance: no positive bound, and the
            # lifted run is not made; below it, A is indefinite.
            lifted, γ, ℓ, tight = nothing, RealT(-Inf), RealT(-Inf), true
            break
        end
        # The lift τQQᴴ, τ = ‖A‖, as √(τ/c)Q with the core cI, c the largest
        # core norm of q's factored part: the lift joins a factor group of
        # the same support, and normBound, ‖C‖ times the stacked ‖U‖², then
        # grows by τ (a core τI made it τ times ‖U‖², 10¹¹ on a subset-sum
        # Lagrangian, and the lifted run's resolution with it).
        τ = RealT(normA)
        c = q.lowRank === nothing ? zero(RealT) : _coreNorm(q.lowRank, RealT)
        c > 0 || (c = one(RealT))
        core = _onDeviceOf(Q, Matrix{T}(c * I, k, k))
        lift = Quadratic{T}(q.n; lowRank = LowRank(sqrt(τ / c) .* Q, core),
                            blockSizes = q.layout.sizes)
        liftedQ = weightedSum([one(RealT), one(RealT)], [q, lift])
        lifted = _definiteCheck(method.lanczos, liftedQ, nothing, rng,
                                workspace)
        products += lifted.products
        iterations += lifted.iterations
        γ = RealT(lifted.bracket[1])
        ℓ = _splitBound(θ .- δE, G, BB, γ)
        tight = ℓ >= (1 - RealT(method.tightness)) * θ[1]
        (tight || rounds >= method.augmentations || lifted.w === nothing) &&
            break
        # A direction near the bottom that the cluster does not cover.
        rounds += 1
        widened = _orthonormalColumns(hcat(Q, reshape(lifted.w, :, 1)))
        widened === nothing && break
        Q = widened
    end
    return (; Q, AQ, θ, BB, G, γ, δE, B, ℓ, lifted, rounds, tight, products,
            iterations)
end

# The largest ℓ < γ with E − ℓG − BB/(γ − ℓ) ⪰ 0 for E = diag(θ) (developer
# notes §7): the bottom of M = [E Bᴴ; B γI], with ‖x‖² = aᴴGa + ‖c‖² for
# x = Qa + c, c ⟂ Q, a lower bound on λ_min(A) when A ⪰ M. The function
# λ_min(E − ℓG − BB/(γ − ℓ)) decreases in ℓ below γ, from nonnegative at the
# 2 × 2 bound of norms, ((θ₁ + γ) − √((γ − θ₁)² + 4‖BB‖))/2, which is lowered
# until it is (G is the identity only to rounding), to negative at min(θ₁, γ)
# when BB ≠ 0; bisection between them. −Inf for a γ that is not finite.
function _splitBound(θ::AbstractVector{RealT}, G::AbstractMatrix,
                     BB::AbstractMatrix, γ::Real)::RealT where {RealT}
    isfinite(γ) || return RealT(-Inf)
    γ = RealT(γ)
    E = Matrix(Diagonal(θ))
    bottom(ℓ) = ℓ >= γ ? RealT(-Inf) :
                _smallestEigenvalue((E - ℓ * G) - BB / (γ - ℓ))
    θ₁ = minimum(θ)
    b² = max(_largestEigenvalue(BB), zero(RealT))
    lo = ((θ₁ + γ) - sqrt((γ - θ₁)^2 + 4 * b²)) / 2
    step = max(abs(lo), eps(RealT) * (abs(θ₁) + abs(γ)), floatmin(RealT))
    for attempt in 1:200
        bottom(lo) >= 0 && break
        lo -= step
        step *= 2
    end
    bottom(lo) >= 0 || return RealT(-Inf)
    hi = min(θ₁, γ)
    hi > lo || return lo
    bottom(hi) >= 0 && return hi
    for iteration in 1:200
        mid = (lo + hi) / 2
        (mid <= lo || mid >= hi) && break
        bottom(mid) >= 0 ? (lo = mid) : (hi = mid)
    end
    return lo
end

# The Ritz pairs of A on the span of the orthonormal columns Q, from AQ:
# their values θ (ascending) and the rotated Q and AQ.
function _ritzPairs(Q::AbstractMatrix, AQ::AbstractMatrix)::Tuple
    EQ = Array(multiply(Q', AQ))
    θ, V = hermitianEigen((EQ + EQ') / 2)
    Vd = _onDeviceOf(Q, V)
    return θ, multiply(Q, Vd), multiply(AQ, Vd)
end

# A dual's correction rᴴA⁻¹r by the split of a `SplitLanczos` check
# (developer notes §7): with a = Qᴴr, ρ = r − Qa and A ⪰ M = [E_ Bᴴ; B γI],
# E_ = diag(θ) − δE·I,
#
#     rᴴA⁻¹r ≤ rᴴM⁻¹r ≤ aᴴE_⁻¹a + (‖ρ‖ + ‖B‖‖E_⁻¹a‖)²/(γ − ‖B‖²/θ₁_),
#
# from M's block factorization on E_, with the Schur complement
# γ − BE_⁻¹Bᴴ ⪰ γ − ‖B‖²/θ₁_; a and ρ carry the rounding of their own
# formation, (k + 1)ε‖r‖. One value per column of R. Inf where the split does
# not bound (θ₁_ or the complement not positive).
function _splitCorrection(split::NamedTuple, R::AbstractMatrix)::Vector
    (; Q, θ, BB, γ, δE) = split
    RealT = real(eltype(θ))
    θlow = θ .- δE
    b² = max(_largestEigenvalue(BB), zero(RealT))
    schur = γ - b² / minimum(θlow)
    (minimum(θlow) > 0 && schur > 0 && isfinite(schur)) ||
        return fill(RealT(Inf), size(R, 2))
    a = Array(multiply(Q', R))
    ρ = _columnNorms(R .- multiply(Q, _onDeviceOf(Q, a)))
    slack = (size(Q, 2) + 1) * eps(RealT) .* _columnNorms(R)
    c = a ./ θlow
    # (√(aᴴE_⁻¹a) + slack/√θ₁_)² bounds the term for a moved by the slack.
    along = (sqrt.(max.(real.(vec(sum(conj.(a) .* c; dims = 1))), 0)) .+
             slack ./ sqrt(minimum(θlow))) .^ 2
    across = (ρ .+ slack .+ sqrt(b²) .* (_columnNorms(c) .+
                                         slack ./ minimum(θlow))) .^ 2
    return along .+ across ./ schur
end

# The extreme eigenvalues of a small Hermitian matrix on the host.
_smallestEigenvalue(M::AbstractMatrix)::Real =
    first(hermitianEigen((M + M') / 2)[1])
_largestEigenvalue(M::AbstractMatrix)::Real =
    last(hermitianEigen((M + M') / 2)[1])
