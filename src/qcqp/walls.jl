# The wall sources of a Lagrangian beyond adding, removing and scaling them:
# recombining them without a solve, the Gram matrices and Ritz pairs of their
# fields, the cross Gram of two evaluation slots' fields, and the cross
# pairings of the fields with the underlying constraints (developer notes
# §10, "The barrier model"). They are the primitives the barrier model is
# built on (src/qcqp/barrierModel.jl).
#
# The sources enter the dual only through S = WWᴴ, W = Ŵ diag(μ) (developer
# notes §1), and A_λ(ŶT) = ŴT for any T: every recombination of the sources
# comes with its fields, without a solve. The Grams are K × K reductions to
# the host; the vectors never leave the device. Operations on shared state
# run serially, as those of lagrangian.jl.

"""
    recombineWallSources!(L, T; workspace = 1,
                          dependenceTolerance = 100ε, refineFactor = 16)

Recombine the K wall sources W = Ŵ diag(μ) into the K′ sources WT, for a
K × K′ matrix `T` (K′ at most `wallCapacity`): each new column is split into
its unit direction and its magnitude, and every solved evaluation slot takes
the fields of the new unit sources, Ŷ ← Ŷ diag(μ) T diag(μ′)⁻¹, without a
solve, since A_λ(ŶT) = ŴT. A_λ does not change, so the slots keep their
stages, labels and kept setups. The penalized dual sees the sources only
through S = WWᴴ, so a unitary `T` changes no certificate beyond rounding; a
general one gives what a fresh solve with the sources WT gives, to the
solve's accuracy (developer notes §10).

A column of WT whose norm is at most `dependenceTolerance` times
Σⱼ μⱼ|Tⱼₖ|, the scale at which it rounds, is rounding: it throws, and the
caller drops it from `T`. Short of that, a column that cancels carries the
fields' errors multiplied by the cancellation, Σⱼ μⱼ|Tⱼₖ| over its norm: a
new field whose normwise residual exceeds `refineFactor` times the fields'
before the recombination is refined by one solve of its residual with the
Lagrangian's method, kept where it lowers that residual (developer notes
§10). The fields' `SolveResult` becomes a record with status `:recombined`
(unless the solve's status was not `:converged`, which it keeps), the
normwise residual of the new fields, computed afresh (one product with A_λ
per source and solved slot, and as many again after a refinement), and the
refinement's iterations and products; the certificates recompute the
fields' residuals in any case. Serial.
"""
function recombineWallSources!(L::Lagrangian{<:Number, RealT},
                               T::AbstractMatrix; workspace::Integer = 1,
                               dependenceTolerance::Real = 100 * eps(RealT),
                               refineFactor::Real = 16
                               )::Lagrangian where {RealT}
    size(T, 1) == length(L.μ) || throw(DimensionMismatch(
        "T has $(size(T, 1)) rows for $(length(L.μ)) wall sources"))
    # On the unit sources: W T = Ŵ (diag(μ) T).
    _recombineSources!(L, L.μ .* T, nothing, _workspace(L, workspace),
                       dependenceTolerance, refineFactor)
    return L
end

"""
    wallGrams(L, evalSlot)

The Gram matrices of the wall sources and their fields at a solved
evaluation slot, on the host (K × K, the element type of L): `G = ŴᴴŶ`, its
Hermitian part, whose diagonal is the first-order form of the unit energies
ŵₖᴴA_λ⁻¹ŵₖ and which is the matrix of A_λ on the span of the fields,
`M = ŶᴴŶ` and `N = ŴᴴŴ`, all of the unit sources Ŵ and their fields
Ŷ = A_λ⁻¹Ŵ. Reductions on the device; the vectors stay there. Returns
`(G, M, N)`.
"""
function wallGrams(L::Lagrangian{T}, evalSlot::Integer
                   )::NTuple{3, Matrix{T}} where {T}
    s = _evalSlot(L, evalSlot)
    _needStage(L, evalSlot, :solved, "wallGrams")
    return _wallGrams(L, s)
end

"""
    wallRitz(L, evalSlot; sources = 1:K, workspace = 1,
             dependenceTolerance = 100ε)

The Ritz pairs of A_λ on the span of the fields of the wall sources
`sources` at a solved evaluation slot, from inner products alone: since
A_λŶ = Ŵ, they solve the Hermitian-definite pencil

    G c = θ M c,   CᴴMC = I,

with G and M of [`wallGrams`](@ref) restricted to `sources`, so that the
Ritz vectors qᵢ = Ŷcᵢ are orthonormal and A_λqᵢ = Ŵcᵢ. Returns a named
tuple:

- `θ`: the Ritz values, ascending;
- `C`: the coefficients, `length(sources)` × r, one column per Ritz vector;
- `residuals`: ‖Ŵcᵢ − θᵢŶcᵢ‖, the Ritz residuals, formed on the device (the
  Gram form of them cancels below √ε);
- `dependent`: the number of directions dropped as dependent (r =
  `length(sources)` − `dependent`).

M is scaled to unit diagonal first, so that fields of graded norms are not
taken for dependent ones, and the pencil is solved on its numerical range:
the eigenvalues of the scaled M at most `dependenceTolerance` times its
largest are dropped, and their number is reported as redundancy. A second
pass solves the pencil again from the vectors Q = ŶC and A_λQ = ŴC, with
QᴴQ and QᴴŴC formed on the device: the Grams square the fields' condition
number κ, which near the wall, where the bottom eigenvector dominates every
field, costs the upper Ritz pairs about ε·κ² of their accuracy, and the
second pass brings it to about ε·κ, as Cholesky QR's second step does
(developer notes §10). The values are accurate to the first-order form of
the energy, the fields' residuals entering through ŴᴴŶ (`energyError` bounds
them); with exact fields they are Rayleigh–Ritz's on span(Ŷ).
"""
function wallRitz(L::Lagrangian{T, RealT}, evalSlot::Integer;
                  sources::AbstractVector{<:Integer} = 1:length(L.μ),
                  workspace::Integer = 1,
                  dependenceTolerance::Real = 100 * eps(RealT)
                  )::NamedTuple where {T, RealT}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _checkSources(L, sources)
    _needStage(L, evalSlot, :solved, "wallRitz")
    θ, C, residuals, dependent = _wallRitz(L, s, sources, dependenceTolerance,
                                           ws)
    return (; θ, C, residuals, dependent)
end

"""
    wallRitzVectors(L, evalSlot; sources = 1:K, workspace = 1,
                    dependenceTolerance = 100ε)

The Ritz vectors of [`wallRitz`](@ref), Ŷ C, n × r on the Lagrangian's
device: an orthonormal basis of the fields' span ordered from the bottom of
A_λ's spectrum, the warm start of the next definite check (with K > 1, give
the Davidson methods `blockSize ≥ 2`). A new array.
"""
function wallRitzVectors(L::Lagrangian{T, RealT}, evalSlot::Integer;
                         sources::AbstractVector{<:Integer} = 1:length(L.μ),
                         workspace::Integer = 1,
                         dependenceTolerance::Real = 100 * eps(RealT)
                         )::AbstractMatrix where {T, RealT}
    s = _evalSlot(L, evalSlot)
    (; C) = wallRitz(L, evalSlot; sources, workspace, dependenceTolerance)
    K = length(L.μ)
    Q = _zerosLike(L.Ŵ, T, L.objective.n, size(C, 2))
    K == 0 || size(C, 2) == 0 ||
        multiply!(Q, view(s.Ŷ, :, 1:K),
                  _onDeviceOf(L.Ŵ, _padRows(C, sources, K)))
    return Q
end

"""
    slotCrossGram(L, evalSlot₁, evalSlot₂)

ŶᴴŶ′ between the fields Ŷ of `evalSlot₁` and Ŷ′ of `evalSlot₂`, K × K on
the host: the overlaps from which the barrier model follows the bottom Ritz
subspaces from one accepted point to the next. Both slots must hold fields
of the current sources: solved, which makes their fields those of the same
sources (every change of the sources either leaves a slot unsolved or
transforms its fields), or found solved by a representative update or a
fold and not assembled since, its fields those of the quadratic before
([`updateRepresentative!`](@ref)).
"""
function slotCrossGram(L::Lagrangian{T}, evalSlot₁::Integer,
                       evalSlot₂::Integer)::Matrix{T} where {T}
    s₁, s₂ = _evalSlot(L, evalSlot₁), _evalSlot(L, evalSlot₂)
    _needFields(L, evalSlot₁, "slotCrossGram")
    _needFields(L, evalSlot₂, "slotCrossGram")
    K = length(L.μ)
    K == 0 && return zeros(T, 0, 0)
    return Array(multiply(view(s₁.Ŷ, :, 1:K)', view(s₂.Ŷ, :, 1:K)))
end

"""
    crossPairings!(P, L, evalSlot, f; workspace = 1, fields = nothing)

The cross pairings of the fields with family f's underlying constraints at a
solved evaluation slot, into the K × K real matrix `P`:

    P[k, l] = maxᵢ |Re(yₖᴴA_{f,i}yₗ)|,

over the family's underlying constraints i, with A_{f,i} the quadratic part
of constraint i and yₖ = μₖŷₖ the scaled fields (or the columns of `fields`,
n × K′, which take their place, P then K′ × K′). Superposing the sources k
and l moves every point error of the family by −2Re(yₖᴴA_{f,i}yₗ), so
2P[k, l] is what packing them moves the family's point errors by (developer
notes §10); the diagonal is the largest point error of each field alone,
maxᵢ |yₖᴴA_{f,i}yₖ|. From the family's own `crossPairings!` when it has one;
in closed form for the built-in structures (a `DiagonalFamily` from
d₀ᵢRe(ȳₖᵢyₗᵢ), a `ProductFamily` from the inner products aᴴyₖ, a
`DifferenceFamily` from the differences of the fields at each pair, a
`PointwiseFamily` from the coordinates of its two blocks, a
`ScalarConstraint` from one pairing); otherwise by the polarization of the
family's point errors, (eₖ + eₗ − e_{k+l})/2, K(K − 1)/2 more columns of
`errors!`, which rounds at ε times the fields' own pairings.
"""
function crossPairings!(P::AbstractMatrix, L::Lagrangian{T, RealT},
                        evalSlot::Integer, f::Integer;
                        workspace::Integer = 1,
                        fields::Union{Nothing, AbstractMatrix} = nothing
                        )::AbstractMatrix where {T, RealT}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    family = _family(L, f)
    columns = fields === nothing ? length(L.μ) : size(fields, 2)
    fields === nothing || size(fields, 1) == L.objective.n ||
        throw(DimensionMismatch(
            "fields has $(size(fields, 1)) rows; expected n = " *
            "$(L.objective.n)"))
    size(P) == (columns, columns) || throw(DimensionMismatch(
        "P has size $(size(P)); the cross pairings are $columns × $columns"))
    _needStage(L, evalSlot, :solved, "crossPairings!")
    Y = fields === nothing ? _scaledFields(L, s, ws) :
                             _matchDevice(s.x, fields, "crossPairings!",
                                          "fields")
    host = zeros(RealT, columns, columns)
    if columns > 0
        x, Yf = _familyRows(L, f, s.x, Y, ws)
        family.crossPairings! === nothing ?
            _crossPairings!(host, family.errors!, family, x, Yf, ws) :
            family.crossPairings!(host, x, Yf)
    end
    copyto!(P, host)
    return P
end

# =============================================================================
# Helpers
# =============================================================================

# Recombine the unit sources: Ŵ′ = ŴC diag(ν)⁻¹ with ν the norms of ŴC, and
# every solved slot's fields Ŷ′ = ŶC diag(ν)⁻¹, so A_λŶ′ = Ŵ′ holds as
# A_λŶ = Ŵ did; the magnitudes become ν (`factors = nothing`, for W ← WT
# with C = diag(μ)T) or factors ∘ ν (a unit column eₖ with the factor μₖ
# keeps source k's magnitude exactly). A column with ν ≤ tolerance·Σᵢ|Cᵢⱼ|
# is rounding and throws. Then the fields' records, with their residuals
# computed afresh. Returns ν.
function _recombineSources!(L::Lagrangian{T, RealT}, C::AbstractMatrix,
                            factors, workspace::Workspace, tolerance::Real,
                            refineFactor::Real)::Vector{RealT} where {T, RealT}
    K, K′ = size(C)
    n = L.objective.n
    K == length(L.μ) || throw(DimensionMismatch(
        "the recombination has $K rows for $(length(L.μ)) wall sources"))
    K′ <= size(L.Ŵ, 2) || throw(ArgumentError(
        "the recombination gives $K′ sources; the Lagrangian holds at most " *
        "$(size(L.Ŵ, 2)) (wallCapacity)"))
    all(isfinite, C) || throw(ArgumentError(
        "the recombination must be finite"))
    T <: Real && eltype(C) <: Complex && throw(ArgumentError(
        "a complex recombination of the sources of a real Lagrangian"))
    tolerance >= 0 || throw(ArgumentError(
        "dependenceTolerance must be nonnegative"))
    refineFactor >= 1 || throw(ArgumentError(
        "refineFactor is at least 1; got $refineFactor"))
    host = Matrix{T}(C)
    factors === nothing || length(factors) == K′ || throw(DimensionMismatch(
        "$(length(factors)) magnitude factors for $K′ sources"))
    factors === nothing || all(m -> isfinite(m) && m >= 0, factors) ||
        throw(ArgumentError("magnitude factors are finite and nonnegative"))

    # The new directions, and the scale at which each rounds.
    W = workspaceArray(workspace, (:walls, :sources), L.Ŵ, T, n, K′)
    device = K′ == 0 ? nothing : _onDeviceOf(L.Ŵ, host)
    K′ == 0 || _combineColumns!(W, view(L.Ŵ, :, 1:K), device)
    ν = K′ == 0 ? RealT[] : RealT.(_columnNorms(W))
    for j in 1:K′
        scale = sum(abs, view(host, :, j))
        (isfinite(ν[j]) && ν[j] > tolerance * scale) || throw(ArgumentError(
            "column $j of the recombination is rounding: its norm " *
            "$(ν[j]) is at most dependenceTolerance = $tolerance times " *
            "Σᵢ|Cᵢⱼ| = $scale, the scale at which it rounds; drop it"))
    end
    inverse = K′ == 0 ? nothing : _deviceRow(L.Ŵ, inv.(ν))
    for s in L.evalSlots
        s.stage === :solved || continue
        Y = workspaceArray(workspace, (:walls, :fields), L.Ŵ, T, n, K′)
        K′ == 0 || _combineColumns!(Y, view(s.Ŷ, :, 1:K), device)
        K′ == 0 || (view(s.Ŷ, :, 1:K′) .= Y .* inverse)
        K′ < K && fill!(view(s.Ŷ, :, K′+1:K), 0)
    end
    K′ == 0 || (view(L.Ŵ, :, 1:K′) .= W .* inverse)
    K′ < K && fill!(view(L.Ŵ, :, K′+1:K), 0)
    resize!(L.μ, K′)
    copyto!(L.μ, factors === nothing ? ν : RealT.(factors) .* ν)
    L.wallChanges += 1
    for s in L.evalSlots
        s.stage === :solved || continue
        s.fields = K′ == 0 ? nothing :
                   _recombinedFields(L, s, workspace; refineFactor)
    end
    return ν
end

# Y = X C for a device X (n × K) and C (K × K′), with K = 0 giving zeros.
function _combineColumns!(Y::AbstractMatrix, X::AbstractMatrix,
                          C::AbstractMatrix)::AbstractMatrix
    size(X, 2) == 0 && return fill!(Y, 0)
    return multiply!(Y, X, C)
end

# The record of fields that a recombination formed: the normwise residual
# ‖ŵₖ − A_λŷₖ‖/(‖A_λ‖‖ŷₖ‖ + 1), its largest over the sources, computed afresh;
# the status `:recombined`, unless the solve's was not `:converged` (with
# `inherit = false` whatever the solve's was: fields that products formed,
# refreshWalls!, owe it nothing); the solve's counts and factorization
# error, which belong to A_λ. With `refineFactor`, the fields whose residual
# exceeds that factor times the record's before (`s.fields`, the solve's or
# the last recombination's) are refined first (`_refineFields!`), and the
# refinement's iterations and products are the record's.
function _recombinedFields(L::Lagrangian{T}, s::_EvalSlot,
                           workspace::Workspace; inherit::Bool = true,
                           refineFactor::Union{Nothing, Real} = nothing
                           )::SolveResult where {T}
    K = length(L.μ)
    Ŷ, Ŵ = view(s.Ŷ, :, 1:K), view(L.Ŵ, :, 1:K)
    errors = workspaceArray(workspace, (:walls, :errors), L.Ŵ, T,
                            L.objective.n, K)
    _solveErrors!(errors, s.quadratic, Ŷ, Ŵ)
    residuals = _residuals(errors, Ŷ, _slotNormBound(L, s),
                           ones(real(T), K))
    old = s.fields
    iterations, products = 0, K
    if refineFactor !== nothing && old !== nothing
        level = refineFactor * max(old.residual, eps(real(T)))
        stale = findall(>(level), residuals)
        if !isempty(stale)
            residuals, refinement = _refineFields!(L, s, errors, residuals,
                                                   stale, workspace)
            iterations, products = refinement.iterations,
                                   products + refinement.products
        end
    end
    status = !inherit || old === nothing || old.status === :converged ?
             :recombined : old.status
    return SolveResult(Ŷ, status, Float64(maximum(residuals)), iterations,
                       products, nothing,
                       old === nothing ? nothing : old.negativeCount,
                       old === nothing ? 0.0 : old.factorizationError,
                       old === nothing ? nothing : old.coreRank)
end

# One step of iterative refinement of the fields `stale` of the slot s, whose
# errors E = Ŵ − A_λŶ and normwise residuals are given: A_λΔ = E[:, stale]
# solved with the Lagrangian's method (the direct solve with the slot's kept
# setup), and each field moved by its Δ where that lowers its residual,
# computed afresh. The columns are gathered and scattered by products with a
# selection matrix, the choice by a row of flags: no scalar indexing on a
# device. Returns the residuals after it and the solve's result, its
# products counting the second evaluation of the errors.
function _refineFields!(L::Lagrangian{T}, s::_EvalSlot, errors::AbstractMatrix,
                        residuals::AbstractVector, stale::AbstractVector,
                        workspace::Workspace)::Tuple where {T}
    K = length(L.μ)
    Ŷ, Ŵ = view(s.Ŷ, :, 1:K), view(L.Ŵ, :, 1:K)
    # The stale columns gathered, solved and added back where they were.
    columns = _indexSet(L.Ŵ, stale)
    G = errors[:, columns]
    Δ = similar(G)
    result = _slotSolve!(Δ, s, G, L.solveMethod, workspace, nothing)
    candidate = copyto!(similar(Ŷ), Ŷ)
    view(candidate, :, columns) .+= Δ
    _solveErrors!(errors, s.quadratic, candidate, Ŵ)
    after = _residuals(errors, candidate, _slotNormBound(L, s),
                       ones(real(T), K))
    # (A residual that is not finite is never lower.)
    better = after .< residuals
    Ŷ .= ifelse.(_deviceRow(L.Ŵ, better), candidate, Ŷ)
    refined = _withCounts(_withSolution(result, Δ), 0, K)
    return ifelse.(better, after, residuals), refined
end

# The three Grams of a solved slot, Hermitian (G symmetrized).
function _wallGrams(L::Lagrangian{T},
                    s::_EvalSlot)::NTuple{3, Matrix{T}} where {T}
    K = length(L.μ)
    K == 0 && return zeros(T, 0, 0), zeros(T, 0, 0), zeros(T, 0, 0)
    Ŵ, Ŷ = view(L.Ŵ, :, 1:K), view(s.Ŷ, :, 1:K)
    hermitian(X) = (X .+ X') ./ 2
    return hermitian(Array(multiply(Ŵ', Ŷ))),
           hermitian(Array(multiply(Ŷ', Ŷ))),
           hermitian(Array(multiply(Ŵ', Ŵ)))
end

# The pencil G c = θ M c on M's numerical range (`_gramRange`), reduced
# there: C = D⁻¹ V Λ^{-1/2} Z with CᴴMC = I. Returns (θ ascending, C, the
# number dropped). On the host.
function _ritzPencil(G::AbstractMatrix{T}, M::AbstractMatrix{T},
                     tolerance::Real)::Tuple where {T}
    RealT = real(T)
    K = size(M, 1)
    K == 0 && return RealT[], zeros(T, 0, 0), 0
    (all(isfinite, G) && all(isfinite, M)) || throw(ArgumentError(
        "the fields are not finite; solve the slot at multipliers where " *
        "A_λ is nonsingular"))
    scale, B = _gramRange(M, tolerance)
    Gs = scale .* G .* transpose(scale)
    H = multiply(B', multiply(Gs, B))
    θ, Z = hermitianEigen((H .+ H') ./ 2)
    return collect(RealT, θ), scale .* multiply(B, Z), K - size(B, 2)
end

# The numerical range of a Gram M = XᴴX (K ≥ 1 columns): M scaled to unit
# diagonal, D⁻¹MD⁻¹ = VΛVᴴ, and its eigenvalues at most `tolerance` times the
# largest dropped. Returns (the scale D⁻¹'s diagonal, B = VΛ^{-1/2} on the
# rest): the columns of X D⁻¹B are orthonormal and span X's numerical range.
function _gramRange(M::AbstractMatrix{T}, tolerance::Real)::Tuple where {T}
    RealT = real(T)
    norms = sqrt.(max.(real.([M[i, i] for i in axes(M, 1)]), zero(RealT)))
    scale = [d > 0 ? inv(d) : zero(RealT) for d in norms]
    Ms = scale .* M .* transpose(scale)
    λ, V = hermitianEigen(Ms)
    largest = maximum(λ)
    keep = largest > 0 ? findall(>(tolerance * largest), λ) : Int[]
    return scale, V[:, keep] ./ transpose(sqrt.(λ[keep]))
end

# The Ritz pairs of A_λ on the span of the fields of `sources`, in two
# passes: the pencil from the Grams, then the pencil again from the vectors,
# Q = ŶC and P = ŴC = A_λQ formed on the device with QᴴQ ≈ I and QᴴP, whose
# conditioning is the Ritz values' rather than the square of the fields'
# (Cholesky QR's second step); and the residuals ‖Pzᵢ − θᵢQzᵢ‖ from the
# vectors. Returns (θ, C, residuals, dependent), C with a row per source in
# `sources`. `grams`, the slot's (G, M, N) when the caller has them;
# `residuals = false` skips the residuals (empty), for callers that need only
# the pairs.
function _wallRitz(L::Lagrangian{T, RealT}, s::_EvalSlot,
                   sources::AbstractVector{<:Integer}, tolerance::Real,
                   workspace::Workspace; grams = nothing,
                   residuals::Bool = true)::Tuple where {T, RealT}
    K, n = length(L.μ), L.objective.n
    G, M, _ = grams === nothing ? _wallGrams(L, s) : grams
    θ₁, C₁, dependent = _ritzPencil(G[sources, sources], M[sources, sources],
                                    tolerance)
    r = length(θ₁)
    r == 0 && return θ₁, C₁, RealT[], dependent
    first = _onDeviceOf(L.Ŵ, _padRows(C₁, sources, K))
    Q = workspaceArray(workspace, (:walls, :ritzVectors), L.Ŵ, T, n, r)
    P = workspaceArray(workspace, (:walls, :ritzImages), L.Ŵ, T, n, r)
    multiply!(Q, view(s.Ŷ, :, 1:K), first)
    multiply!(P, view(L.Ŵ, :, 1:K), first)
    hermitian(X) = (X .+ X') ./ 2
    θ, Z, again = _ritzPencil(hermitian(Array(multiply(Q', P))),
                              hermitian(Array(multiply(Q', Q))), tolerance)
    r₂ = length(θ)
    r₂ == 0 && return θ, zeros(T, length(sources), 0), RealT[], r
    residuals || return θ, multiply(C₁, Z), RealT[], dependent + again
    second = _onDeviceOf(L.Ŵ, Z)
    Q₂ = workspaceArray(workspace, (:walls, :ritzVectors2), L.Ŵ, T, n, r₂)
    R = workspaceArray(workspace, (:walls, :ritzResidual), L.Ŵ, T, n, r₂)
    multiply!(Q₂, Q, second)
    multiply!(R, P, second)
    R .-= Q₂ .* _deviceRow(L.Ŵ, collect(RealT, θ))
    return θ, multiply(C₁, Z), RealT.(_columnNorms(R)),
           dependent + again
end

# Coefficients on the sources `sources` as rows of a K-row matrix, zero
# elsewhere: products with all K columns stay contiguous on a device.
function _padRows(C::AbstractMatrix{T}, sources::AbstractVector{<:Integer},
                  K::Integer)::Matrix{T} where {T}
    sources == 1:K && return Matrix{T}(C)
    padded = zeros(T, K, size(C, 2))
    padded[sources, :] .= C
    return padded
end

# That slot `evalSlot` holds fields of the current sources (`_holdsFields`:
# solved, or held across a reset of the quadratic), or the error that says it
# must be solved.
function _needFields(L::Lagrangian, evalSlot::Integer,
                     operation::String)::Nothing
    s = L.evalSlots[evalSlot]
    _holdsFields(L, s) ||
        throw(StaleEvalSlotError(evalSlot, s.stage, :solved, operation))
    return nothing
end

function _checkSources(L::Lagrangian,
                       sources::AbstractVector{<:Integer})::Nothing
    K = length(L.μ)
    (allunique(sources) && all(k -> 1 <= k <= K, sources)) ||
        throw(ArgumentError(
            "sources = $sources must be distinct indices of the $K wall " *
            "sources"))
    return nothing
end

# The weighted cross Grams of fields Y (n × K′) at a solved slot:
# Hλ = Σⱼ mⱼ YᴴA_jY over the active terms and the objective's H₀ = YᴴA₀Y,
# Hermitian, on the host. Σⱼ mⱼA_j = A_λ − A₀, so real(vᴴHλv) is what
# dropping the field Yv moves the gap term λᵀe by, and −2Re(Hλ[k, l]) what
# packing fields k and l moves it by. Hλ is YᴴA_{Q(m)}Y for the terms' sum
# Q(m) = Σⱼ mⱼqⱼ at the slot's multipliers, assembled without the objective
# as hessianTimes! assembles it (`_termSum!`, in that operation's storage),
# so that a stiff objective does not cancel against the constraints
# (developer notes §10): one product per field, and unless
# `objective = false` (H₀ is then empty) one with the objective.
function _termCrossGrams(L::Lagrangian{T}, s::_EvalSlot, Y::AbstractMatrix,
                         workspace::Workspace;
                         objective::Bool = true)::Tuple where {T}
    K′ = size(Y, 2)
    K′ == 0 && return zeros(T, 0, 0), zeros(T, 0, 0)
    Q = _termSum!(_termStructure!(L.scratch, L, _workspaceIndex(L, workspace)),
                  L, s.multipliers)
    AY = workspaceArray(workspace, (:walls, :termProduct), Y, T, size(Y)...)
    applyA!(AY, Q, Y)
    Hλ = Array(multiply(Y', AY))
    objective || return (Hλ .+ Hλ') ./ 2, zeros(T, 0, 0)
    AY = workspaceArray(workspace, (:walls, :objectiveProduct), Y, T,
                        size(Y)...)
    applyA!(AY, L.objective, Y)
    H₀ = Array(multiply(Y', AY))
    return (Hλ .+ Hλ') ./ 2, (H₀ .+ H₀') ./ 2
end

# The cross pairings of a family without its own function: closed forms for
# the built-in structures, by their errors function's type, and otherwise
# the polarization of the point errors.

# DiagonalFamily: A_{f,i} = d₀ᵢeᵢeᵢᴴ, so the pairing is d₀ᵢRe(ȳₖᵢyₗᵢ).
function _crossPairings!(P::AbstractMatrix, errors::_DiagonalErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    for k in 1:K
        maxima = vec(Array(_columnMaxima(_diagonalCross, errors.d₀,
                                         view(Y, :, k), view(Y, :, k:K))))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# ProductFamily: −yᴴA_{f,i}y = Re[conj(sᵢyᵢ)(aᴴy)], yᵢ on the written rows,
# so the cross pairing is
# −Re[conj(sᵢyₖᵢ)(aᴴyₗ) + conj(sᵢyₗᵢ)(aᴴyₖ)]/2, from the K inner products
# aᴴyₖ and entrywise products.
function _crossPairings!(P::AbstractMatrix, errors::_ProductErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K, rows = size(Y, 2), errors.rows
    h = vec(Array(_columnSums(_innerTerm, errors.a, Y)))     # aᴴyₖ
    for k in 1:K
        maxima = vec(Array(_columnMaxima(_productCross, errors.s,
                                         view(Y, rows, k), h[k],
                                         view(Y, rows, k:K),
                                         _deviceRow(Y, h[k:K]))))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# DifferenceFamily: A_{f,m} = (e_a − e_b)(e_a − e_b)ᴴ, so the pairing is
# Re(conj(Δₖ)Δₗ) with Δₖ = yₖ[a_m] − yₖ[b_m], the M × K differences formed
# once.
function _crossPairings!(P::AbstractMatrix, errors::_DifferenceErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    Δ = workspaceArray(workspace, (:walls, :differences), Y, eltype(Y),
                       family.count, K)
    Δ .= view(Y, errors.aEnds, :) .- view(Y, errors.bEnds, :)
    for k in 1:K
        maxima = vec(Array(_columnMaxima(_diagonalCross, true, view(Δ, :, k),
                                         view(Δ, :, k:K))))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# PointwiseFamily: with constraint i, the fields y = yₖ and y′ = yₗ pair to
# −Re(Σ_b d_{b,i} conj(y_{b,i})y′_{b,i}
#     + Σ_{(a,b)} [conj(y_{a,i})ξ_{ab,i}y′_{b,i}
#                  + conj(y_{b,i})conj(ξ_{ab,i})y′_{a,i}])
# over the blocks b and the coupled pairs (a, b), summed from the blocks'
# coordinates (gathered from the rows for a mixed family) into the columns
# l ≥ k of a workspace.
function _crossPairings!(P::AbstractMatrix, errors::_PointwiseErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    (; D, pairs, Ξ) = errors
    Z = _pointwiseCoordinates(errors, Y)
    block(j::Integer)::AbstractMatrix = _pointwiseBlock(Z, errors, j)
    sums = workspaceArray(workspace, (:walls, :pointwiseCross), Y,
                          promote_type(eltype(Z), eltype(Ξ)), family.count, K)
    for k in 1:K
        W = fill!(view(sums, :, k:K), 0)
        for b in axes(D, 2)
            W .+= view(D, :, b) .* conj.(view(block(b), :, k)) .*
                  view(block(b), :, k:K)
        end
        for (p, (a, b)) in enumerate(pairs)
            ξ = view(Ξ, :, p)
            W .+= conj.(view(block(a), :, k)) .* ξ .* view(block(b), :, k:K) .+
                  conj.(view(block(b), :, k)) .* conj.(ξ) .*
                  view(block(a), :, k:K)
        end
        maxima = vec(Array(_columnMaxima(_absReal, W)))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# ScalarConstraint: one constraint, |Re(YᴴAY)|.
function _crossPairings!(P::AbstractMatrix, errors::_ScalarErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    AY = workspaceArray(workspace, (:walls, :scalarProduct), Y,
                        promote_type(eltype(errors.q), eltype(Y)), size(Y)...)
    applyA!(AY, errors.q, Y)
    H = Array(multiply(Y', AY))
    P .= abs.(real.(H .+ H')) ./ 2
    return P
end

# Any other family: Re(yₖᴴA_{f,i}yₗ) = (eₖ + eₗ − e_{k+l})/2 from the point
# errors e of the fields alone and of their sums, one call of errors! per k
# with the K − k sums.
function _crossPairings!(P::AbstractMatrix, errors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    RealT = real(eltype(Y))
    single = workspaceArray(workspace, (:walls, :crossErrors), Y, RealT,
                            family.count, 1 + K)
    errors(single, x, Y)
    alone = view(single, :, 2:1+K)
    diagonal = vec(Array(_columnMaxima(abs, alone)))
    foreach(k -> P[k, k] = diagonal[k], 1:K)
    for k in 1:K-1
        m = K - k
        sums = workspaceArray(workspace, (:walls, :pairFields), Y,
                              eltype(Y), size(Y, 1), m)
        sums .= view(Y, :, k:k) .+ view(Y, :, k+1:K)
        pairs = workspaceArray(workspace, (:walls, :pairErrors), Y, RealT,
                               family.count, 1 + m)
        errors(pairs, x, sums)
        maxima = vec(Array(_columnMaxima(_polarized, view(alone, :, k:k),
                                         view(alone, :, k+1:K),
                                         view(pairs, :, 2:1+m))))
        P[k, k+1:K] .= maxima
        P[k+1:K, k] .= maxima
    end
    return P
end

_diagonalCross(d::Real, a::Number, b::Number)::Real = abs(d * real(conj(a) * b))
_productCross(s::Number, yₖ::Number, hₖ::Number, yₗ::Number,
              hₗ::Number)::Real =
    abs(real(conj(s * yₖ) * hₗ + conj(s * yₗ) * hₖ)) / 2
_polarized(eₖ::Real, eₗ::Real, eₖₗ::Real)::Real = abs(eₖ + eₗ - eₖₗ) / 2
_absReal(z::Number)::Real = abs(real(z))
