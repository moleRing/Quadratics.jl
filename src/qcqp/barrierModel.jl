# The barrier model of a Lagrangian's wall sources (developer notes §10, "The
# barrier model"): a fixed-capacity memory of wall directions on the host,
# the sources held as combinations of it, and the operations that keep the
# semidefinite barrier accurate and of low rank. It is optional: a Lagrangian
# works without one, and a dual program that builds one calls its operations
# in the order of the default loop (manual §6.6) or its own. Mechanism here,
# policy in the program: nothing runs by itself.
#
# Every decision is a change of S = WWᴴ (the penalized dual sees nothing
# else, developer notes §1), every rank decision acts on the fields, and no
# operation solves beyond the columns of the sources it keeps: the
# recombinations transform the slots' fields (src/qcqp/walls.jl). The memory
# lives on the host and is touched only at events, a crash or a
# consolidation; per-step diagnostics are K × K Grams of the fields on the
# device. The types are in src/types.jl.

"""
    BarrierModel(L; budget, memoryCapacity = 16, reserve = 2,
                 warnFraction = 0.75, feasTolerance = √ε, gapTolerance = √ε,
                 packTolerance = feasTolerance, rigidAngle = 15,
                 tapiaThreshold = 0.5, memoryType = T, panelColumns = 4,
                 onFull = :replaceWeakest, slack = false, proactive = false,
                 memoryTolerance = √ε(memoryType), dependenceTolerance = 100ε,
                 blindSpotFraction = 0.5)

The barrier model of the wall sources of the [`Lagrangian`](@ref) `L`, for a
dual program (developer notes §10, "The barrier model"): a memory E of wall
directions on the host, n × `memoryCapacity` in `memoryType`, whose first n_E
columns are orthonormal; the Lagrangian's unit sources as combinations of
it, Ŵ = EC (the Lagrangian's sources stay authoritative, the coordinates C
holding them to the memory's precision); the packs; and the barrier's energy
budget R⋆, split in equal shares r = R⋆/Σₖpₖ over the sources, a pack of p
constituents taking p of them. Construction adopts the current sources into
the memory (K columns copied to the host); it sets no magnitude, which
[`recentreWalls!`](@ref) does.

The model decides nothing by itself: a program calls its operations, in the
order of the default loop of the manual (§6.6) or its own. Its options:

- `budget`: the initial R⋆ (required, positive). The energy R is the gap
  term and the stopping test, so budget, schedule (R⋆ ← ωR⋆,
  [`shrinkWalls!`](@ref)) and stop (R⋆ ≤ ε_gap|D|) are one number.
- `memoryCapacity`, `reserve`: the memory's columns, at least
  `wallCapacity + reserve`, and those kept free for crash directions (the
  memory is consolidated when only the reserve is left).
- `warnFraction`: warn when K reaches this fraction of `memoryCapacity`.
- `feasTolerance`, `gapTolerance` (ε_feas, ε_gap; a program passes its own):
  a source or direction is droppable when removing it moves no point error
  by more than ε_feas, and neither the gap term nor R by more than
  ε_gap|D| ([`deflationReport`](@ref)); `packTolerance` bounds what packing
  moves the point errors by ([`packingReport`](@ref)).
- `rigidAngle` (degrees) and `tapiaThreshold`: the cluster test's α⋆
  ([`observeStep!`](@ref)) and the indicators' threshold.
- `memoryType`: the memory's element type, which may be coarser than the
  Lagrangian's (ComplexF32 for ComplexF64): nothing certified depends on it.
  `memoryTolerance`: a direction whose part outside the memory is at most
  this fraction of its norm lies in it.
- `panelColumns`: memory columns per transfer to the device in
  [`consolidateMemory!`](@ref).
- `onFull`: at a crash with K still at `wallCapacity` after consolidation,
  `:replaceWeakest` (the source whose removal moves the least, with the
  warning) or `:error`.
- `slack`: compute the majorizer's slack at each re-centring (K products);
  `proactive`: rank up when the cluster dimension exceeds K, without waiting
  for a crash (the memory's Rayleigh–Ritz).
- `dependenceTolerance`: fields whose scaled Gram has eigenvalues below this
  fraction of its largest are dependent ([`wallRitz`](@ref)).
- `blindSpotFraction`: a pack is dissolved when a crash direction has at
  least this much of its weight in the span of the pack's constituents but
  orthogonal to the pack itself.

The model sees changes the program makes to the sources without it
(`addWallSource!`, `removeWallSource!`, `recombineWallSources!`): at its next
operation it takes the current sources into its memory again, as single
sources. All of its operations run serially, as the Lagrangian's operations
on shared state do (manual §6.5).
"""
function BarrierModel(L::Lagrangian{T, RealT}; budget::Real,
                      memoryCapacity::Integer = 16, reserve::Integer = 2,
                      warnFraction::Real = 0.75,
                      feasTolerance::Real = sqrt(eps(RealT)),
                      gapTolerance::Real = sqrt(eps(RealT)),
                      packTolerance::Real = feasTolerance,
                      rigidAngle::Real = 15, tapiaThreshold::Real = 0.5,
                      memoryType::Type{<:Number} = T,
                      panelColumns::Integer = 4,
                      onFull::Symbol = :replaceWeakest, slack::Bool = false,
                      proactive::Bool = false,
                      memoryTolerance::Real = sqrt(eps(real(memoryType))),
                      dependenceTolerance::Real = 100 * eps(RealT),
                      blindSpotFraction::Real = 0.5
                      )::BarrierModel where {T, RealT}
    n, capacity = L.objective.n, size(L.Ŵ, 2)
    (isfinite(budget) && budget > 0) || throw(ArgumentError(
        "the budget R⋆ is finite and positive; got $budget"))
    reserve >= 0 || throw(ArgumentError("reserve must be nonnegative"))
    memoryCapacity >= capacity + reserve || throw(ArgumentError(
        "memoryCapacity = $memoryCapacity has no room for wallCapacity = " *
        "$capacity sources and a reserve of $reserve"))
    memoryCapacity <= n || throw(ArgumentError(
        "memoryCapacity = $memoryCapacity exceeds n = $n"))
    0 < warnFraction <= 1 || throw(ArgumentError(
        "warnFraction lies in (0, 1]; got $warnFraction"))
    all(t -> isfinite(t) && t >= 0,
        (feasTolerance, gapTolerance, packTolerance, memoryTolerance,
         dependenceTolerance)) || throw(ArgumentError(
        "the tolerances are finite and nonnegative"))
    0 < rigidAngle < 90 || throw(ArgumentError(
        "rigidAngle is in degrees, in (0, 90); got $rigidAngle"))
    0 < tapiaThreshold < 1 || throw(ArgumentError(
        "tapiaThreshold lies in (0, 1); got $tapiaThreshold"))
    panelColumns >= 1 || throw(ArgumentError("panelColumns must be positive"))
    onFull in (:replaceWeakest, :error) || throw(ArgumentError(
        "onFull is :replaceWeakest or :error; got :$onFull"))
    0 < blindSpotFraction <= 1 || throw(ArgumentError(
        "blindSpotFraction lies in (0, 1]; got $blindSpotFraction"))
    (memoryType <: AbstractFloat || memoryType <: Complex) ||
        throw(ArgumentError("memoryType is a floating-point type"))
    (memoryType <: Complex) == (T <: Complex) || throw(ArgumentError(
        "memoryType must be complex exactly when the Lagrangian is; got " *
        "$memoryType for $T"))
    options = _BarrierOptions{RealT}(
        memoryCapacity, reserve, warnFraction, feasTolerance, gapTolerance,
        packTolerance, rigidAngle, tapiaThreshold, panelColumns, onFull,
        slack, proactive, memoryTolerance, dependenceTolerance,
        blindSpotFraction)
    MT = memoryType
    bm = BarrierModel{typeof(L), MT, RealT}(
        L, zeros(MT, n, memoryCapacity), 0, fill(:none, memoryCapacity),
        zeros(Int, memoryCapacity), fill(NaN, memoryCapacity),
        zeros(MT, memoryCapacity, 0), _WallState{Matrix{MT}}[],
        RealT(budget), 0, 0, Float64[], Float64[], Float64[], 1.0, false,
        Float64[], Float64[], -1, NaN, 0, 0, 0, Float64[], L.wallChanges,
        false, nothing, options)
    _adoptSources!(bm, L)
    return bm
end

function Base.show(io::IO, bm::BarrierModel{LT, MT})::Nothing where {LT, MT}
    L = bm.lagrangian
    print(io, "BarrierModel{", MT, "}(", length(L.μ), " of ", size(L.Ŵ, 2),
          " wall sources, memory ", bm.columns, " of ",
          bm.options.memoryCapacity, ", R⋆ = ", bm.budget, ", ",
          count(s -> s.packSize > 1, bm.states), " packs)")
end

function Base.show(io::IO, r::BarrierReport)::Nothing
    print(io, "BarrierReport(:", r.diagnosis, ", K = ", r.sources, " of ",
          r.wallCapacity, ", memory ", r.memoryColumns, " of ",
          r.memoryCapacity, ", R⋆ = ", r.budget, ", d = ", r.dimension,
          ", face count ", r.faceCount, ", Pataki's p = ", r.pataki, ")")
end

"""
    barrierBudget(bm)

R⋆, the barrier model's energy budget: its shares are R⋆/Σₖpₖ.
"""
barrierBudget(bm::BarrierModel)::Real = bm.budget

"""
    recentreWalls!(bm, L, evalSlot; only = :all, workspace = 1)

Re-anchor the wall sources and give each its share of the budget, between
inner solves, at a solved evaluation slot that is not `:violated` and whose
Ritz values are all positive (developer notes §10):

1. the Ritz pairs of A_λ on the span of the unpacked sources' fields
   ([`wallRitz`](@ref));
2. the unpacked sources recombined into A_λqᵢ, so that their fields become
   the Ritz vectors qᵢ (packs are atomic and keep theirs), without a solve;
3. every magnitude set to its share, μₖ² = pₖr/εₖ with r = R⋆/Σₖpₖ and εₖ
   the unit energy ŵₖᴴŷₖ, which is the log barrier's weighting rθₖ for
   eigenvector sources;
4. the Ritz values and the fields' singular values recorded, and the Tapia
   indicators formed against the last re-centring when K and the packs are
   unchanged, no crash came between and the budget shrank; with the model's
   `slack = true` the majorizer's slack r Σₖ(θₖεₖ − 1) on the sources' span
   (K products).

S changes, so the dual and its certificates change, but the slot stays
solved and keeps its label. With `only = :new` it sets the shares of the
sources added since the last re-centring and rotates nothing: the step
after a crash's restart. Weights are frozen within an inner solve: re-centre
between them only. Returns `bm`.
"""
function recentreWalls!(bm::BarrierModel, L::Lagrangian{T, RealT},
                        evalSlot::Integer; only::Symbol = :all,
                        workspace::Integer = 1
                        )::BarrierModel where {T, RealT}
    _checkModel(bm, L)
    only in (:all, :new) || throw(ArgumentError(
        "only is :all or :new; got :$only"))
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :solved, "recentreWalls!")
    s.definiteness === :violated && throw(ArgumentError(
        "evaluation slot $evalSlot is :violated: A_λ has a negative " *
        "direction there, where no share is defined; re-centre at a point " *
        "inside the wall"))
    _sync!(bm, L)
    K = length(L.μ)
    K == 0 && (only === :all && _recordRecentring!(bm, Float64[],
                                                   Float64[]); return bm)
    grams = _wallGrams(L, s)
    G, M, _ = grams
    if only === :new
        μ = copy(L.μ)
        r = _share(bm)
        for (k, state) in enumerate(bm.states)
            state.fresh || continue
            μ[k] = sqrt(state.packSize * r / _unitEnergy(G, k))
        end
        setWallMagnitudes!(L, μ)
        bm.states = [_WallState(st.packSize, st.constituents, false)
                     for st in bm.states]
        return bm
    end
    unpacked = findall(st -> st.packSize == 1, bm.states)
    packed = findall(st -> st.packSize > 1, bm.states)
    θ, Cu, _, _ = _wallRitz(L, s, unpacked, bm.options.dependenceTolerance,
                            ws; grams, residuals = false)
    isempty(θ) || minimum(θ) > 0 || throw(ArgumentError(
        "a Ritz value of the fields' span is $(minimum(θ)) ≤ 0: A_λ is not " *
        "positive definite there; re-centre at a verified point"))
    ru = length(θ)
    C = zeros(T, K, ru + length(packed))
    C[unpacked, 1:ru] .= Cu
    foreach(((j, k),) -> C[k, ru + j] = 1, enumerate(packed))
    factors = vcat(ones(RealT, ru), L.μ[packed])
    states = vcat([_WallState(1, _noConstituents(bm), false) for _ in 1:ru],
                  [_WallState(bm.states[k].packSize,
                              bm.states[k].constituents, false)
                   for k in packed])
    ν = _recombineModel!(bm, L, C, factors, states, ws)
    # The unit energies of the new sources: θᵢ/νᵢ² for ŵᵢ = Ŵcᵢ/νᵢ with
    # field Ŷcᵢ/νᵢ (cᵢᴴGcᵢ = θᵢ), and the packs' own.
    ε = vcat(θ ./ ν[1:ru] .^ 2, [_unitEnergy(G, k) for k in packed])
    r = _share(bm)
    μ = sqrt.([st.packSize for st in bm.states] .* r ./ ε)
    setWallMagnitudes!(L, μ)
    # The new fields' Gram, from the old one: Mᵢⱼ′ = cᵢᴴMcⱼ/(νᵢνⱼ).
    Mnew = multiply(C', multiply(M, C)) ./ (ν .* transpose(ν))
    σ = _singularValues(μ .* Mnew .* transpose(μ))
    bm.options.slack && (bm.slack = _majorizerSlack(bm, L, s, ws))
    _recordRecentring!(bm, Float64.(θ), σ)
    return bm
end

"""
    shrinkWalls!(bm, L, ω)

Shrink the barrier between inner solves: R⋆ ← ωR⋆, so every share r ← ωr,
and μ ← √ω μ through [`setWallMagnitudes!`](@ref), for 0 < ω ≤ 1. No solve,
and no stage or label changes. The indicators are read at the next
re-centring. Returns `bm`.
"""
function shrinkWalls!(bm::BarrierModel, L::Lagrangian{T, RealT},
                      ω::Real)::BarrierModel where {T, RealT}
    _checkModel(bm, L)
    (isfinite(ω) && 0 < ω <= 1) || throw(ArgumentError(
        "the shrink factor ω lies in (0, 1]; got $ω"))
    _sync!(bm, L)
    ω = RealT(ω)
    bm.budget *= ω
    setWallMagnitudes!(L, sqrt(ω) .* L.μ)
    bm.shrinkSince *= ω
    return bm
end

"""
    deflationReport(bm, L, evalSlot; rotate = true, workspace = 1)

What removing fields would do, at a solved evaluation slot (developer notes
§10, "Deflation by fields" and "Two merges"). The candidates are the
unpacked sources' fields rotated to their singular vectors (or, with
`rotate = false`, each source on its own) and each pack whole; the sources
added since the last re-centring are protected. They are scanned from the
smallest singular value σ, and a prefix of them is droppable when removing
it together moves no point error of any family by more than
`feasTolerance`, and neither the gap term λᵀe nor the energy R by more than
`gapTolerance`·|D| (D the raw dual): Z = YYᴴ is the sum of its columns'
outer products in any orthonormal recombination, so these moves add. The
energy alone decides nothing: a small energy with a large error column
marks a converged rank direction. Returns a named tuple:

- `σ`, `energy`, `errors`, `gap`: per candidate in scan order, its field's
  norm, its energy, the largest point error it moves (over every family) and
  what it moves the gap term by;
- `cumulativeErrors`, `cumulativeGap`, `cumulativeEnergy`: the same for each
  prefix;
- `tail`: the longest droppable prefix;
- `coefficients`: the candidates as combinations of the scaled sources
  (K × candidates), `sources`: the source each candidate is (0 for a rotated
  direction), and `dual`: |D|.

It costs one `errors!` call per family with the candidates' fields, and one
product per field with each active term (the gap term's weights).
"""
function deflationReport(bm::BarrierModel, L::Lagrangian{T, RealT},
                         evalSlot::Integer; rotate::Bool = true,
                         workspace::Integer = 1
                         )::NamedTuple where {T, RealT}
    _checkModel(bm, L)
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :solved, "deflationReport")
    _sync!(bm, L)
    return _deflationReport(bm, L, s, evalSlot, rotate, ws)
end

"""
    truncateWalls!(bm, L, evalSlot; rotate = true, workspace = 1)

Apply [`deflationReport`](@ref): drop its droppable tail, keeping the other
candidates, W ← WT with T = V₁ on the unpacked sources (the singular vectors
kept) and the identity on the packs and protected sources that survive, by
[`recombineWallSources!`](@ref)'s machinery, the memory's coordinates
transformed with them. Z loses exactly the dropped outer products, the least
any truncation to that rank can lose (Eckart–Young). Nothing changes when the
tail is empty. Returns the report.
"""
function truncateWalls!(bm::BarrierModel, L::Lagrangian{T, RealT},
                        evalSlot::Integer; rotate::Bool = true,
                        workspace::Integer = 1
                        )::NamedTuple where {T, RealT}
    report = deflationReport(bm, L, evalSlot; rotate, workspace)
    bm.lastTail = report.tail
    report.tail == 0 && return report
    K = length(L.μ)
    candidates = size(report.coefficients, 2)
    kept = report.tail+1:candidates
    protected = findall(st -> st.fresh, bm.states)
    C = zeros(T, K, length(kept) + length(protected))
    factors = ones(RealT, size(C, 2))
    states = _WallState{Matrix{eltype(bm.memory)}}[]
    for (j, c) in enumerate(kept)
        source = report.sources[c]
        if source == 0                       # a rotated direction, scaled
            C[:, j] .= L.μ .* view(report.coefficients, :, c)
            push!(states, _WallState(1, _noConstituents(bm), false))
        else                                 # a source kept as it is
            C[source, j] = 1
            factors[j] = L.μ[source]
            push!(states, bm.states[source])
        end
    end
    for (j, k) in enumerate(protected)
        C[k, length(kept) + j] = 1
        factors[length(kept) + j] = L.μ[k]
        push!(states, bm.states[k])
    end
    _recombineModel!(bm, L, C, factors, states, _workspace(L, workspace))
    return report
end

"""
    packingReport(bm, L, evalSlot; workspace = 1)

What superposing sources would do, at a solved evaluation slot (developer
notes §10, "Two merges"): packing sources k and l, wₖ + wₗ with the field
yₖ + yₗ (no solve), moves every point error by −2Re(yₖᴴA_{f,i}yₗ), the gap
term by −2Σⱼmⱼ Re(yₖᴴA_jyₗ), the penalized dual by 2Re(μₖμₗGₖₗ) and, when
the first two vanish, by the objective's cross pairing 2Re(yₖᴴA₀yₗ), a
constant to first order. Returns a named tuple: `pairings` (2maxᵢ|Re
yₖᴴA_{f,i}yₗ| over every family, [`crossPairings!`](@ref)), `gap`,
`energyOffsets` and `valueOffsets` (K × K), the interaction `graph` (an edge
where `pairings` exceeds `packTolerance` or `gap` exceeds
`gapTolerance`·|D|), the `colours` of its greedy colouring (DSATUR, with each
colour class's accumulated pairings and gap moves kept within the same
bounds, so that a pack of more than two moves no more than one pair may),
the number of `packable` pairs, and `dual`, |D|. Sources added since the
last re-centring are never packed.
"""
function packingReport(bm::BarrierModel, L::Lagrangian{T, RealT},
                       evalSlot::Integer; workspace::Integer = 1
                       )::NamedTuple where {T, RealT}
    _checkModel(bm, L)
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :solved, "packingReport")
    _sync!(bm, L)
    return _packingReport(bm, L, s, evalSlot, ws)
end

"""
    packWalls!(bm, L, evalSlot; workspace = 1)

Apply [`packingReport`](@ref): each colour class of two or more sources
becomes one source, their sum W·1 (no solve), and a pack of the sizes of its
members; its constituents' unit directions are kept in the memory, and its
internal weights are frozen (each constituent held one share at packing).
Each pack removes a column from every slot's solve. Returns the report.
"""
function packWalls!(bm::BarrierModel, L::Lagrangian{T, RealT},
                    evalSlot::Integer; workspace::Integer = 1
                    )::NamedTuple where {T, RealT}
    report = packingReport(bm, L, evalSlot; workspace)
    bm.lastPackable = report.packable
    K = length(L.μ)
    classes = [findall(==(c), report.colours) for c in unique(report.colours)]
    sort!(classes; by = first)
    any(c -> length(c) >= 2, classes) || return report
    C = zeros(T, K, length(classes))
    factors = ones(RealT, length(classes))
    states = _WallState{Matrix{eltype(bm.memory)}}[]
    for (j, members) in enumerate(classes)
        if length(members) == 1
            k = only(members)
            C[k, j] = 1
            factors[j] = L.μ[k]
            push!(states, bm.states[k])
        else
            C[members, j] .= L.μ[members]
            constituents = reduce(hcat, [_constituentsOf(bm, k)
                                         for k in members])
            push!(states, _WallState(
                sum(k -> bm.states[k].packSize, members), constituents,
                false))
        end
    end
    _recombineModel!(bm, L, C, factors, states, _workspace(L, workspace))
    return report
end

"""
    observeWall!(bm, L, evalSlot; direction = wallDirection(L, evalSlot),
                 workspace = 1)

Take the wall direction of a failed definite check (a crash) into the model
and rank up (developer notes §10):

1. when K is at `wallCapacity`, consolidate first ([`consolidateWalls!`](@ref),
   on a solved slot) and, if K is still there, apply `onFull`: remove the
   source whose removal moves the least, with the warning, or throw;
2. the direction is copied to the host and orthogonalized against the memory
   by classical Gram–Schmidt twice, and appended unless it lies in its span
   (the memory consolidated first when it must be appended and only the
   reserve is left);
3. every pack whose blind spot it is, a direction with at least
   `blindSpotFraction` of its weight in the span of the pack's constituents
   but orthogonal to the pack itself, is dissolved: its constituents return
   as sources, whose fields the next solve takes;
4. every share shrinks by P/(P + 1), P = Σₖpₖ, the magnitudes by its square
   root, and the direction becomes a source with magnitude zero, whose share
   `recentreWalls!(…; only = :new)` sets once the restart has solved for its
   field; the energy then sums to R⋆ again. The solved slots return to
   `:assembled`, as with [`addWallSource!`](@ref).

Needs the slot assembled. Returns a named tuple: whether the
direction was `appended` to the memory, the source `replaced` (0 for none),
the number of packs `dissolved`, and the consolidation's report
(`consolidated`, `nothing` without one).
"""
function observeWall!(bm::BarrierModel, L::Lagrangian{T, RealT},
                      evalSlot::Integer;
                      direction = wallDirection(L, evalSlot),
                      workspace::Integer = 1)::NamedTuple where {T, RealT}
    _checkModel(bm, L)
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :assembled, "observeWall!")
    direction === nothing && throw(ArgumentError(
        "evaluation slot $evalSlot has no wall direction; run definiteCheck! " *
        "with an eigenpair method, or give the direction"))
    length(direction) == L.objective.n || throw(DimensionMismatch(
        "the direction has length $(length(direction)); expected n = " *
        "$(L.objective.n)"))
    _sync!(bm, L)
    options = bm.options
    capacity = size(L.Ŵ, 2)
    capacity >= 1 || throw(ArgumentError(
        "the Lagrangian holds no wall sources (wallCapacity = 0)"))
    v = _hostUnit(bm, direction)
    deviceDirection = copy(_movedTo(L.Ŵ, direction))
    bm.comparable = false
    consolidated, replaced = nothing, 0
    if length(L.μ) >= capacity
        _warnOnce!(bm, L, "a crash found the $capacity wall sources at " *
                          "capacity")
        s.stage === :solved &&
            (consolidated = consolidateWalls!(bm, L, evalSlot; workspace))
        if length(L.μ) >= capacity
            options.onFull === :error && throw(ArgumentError(
                "a crash found the $capacity wall sources at capacity, and " *
                "consolidation recovered no room (onFull = :error)"))
            s.stage === :solved || throw(ArgumentError(
                "at capacity the weakest source is chosen at a solved slot; " *
                "evaluation slot $evalSlot is at stage :$(s.stage)"))
            replaced = _weakestSource(bm, L, s, evalSlot, ws)
            _removeSource!(bm, L, replaced)
        end
    end
    # The memory consolidated first when only the reserve is left and the
    # direction must be appended (a direction in its span costs no product).
    outside = norm(last(_gramSchmidt(view(bm.memory, :, 1:bm.columns), v))) >
              options.memoryTolerance
    outside && bm.columns >= options.memoryCapacity - options.reserve &&
        consolidateMemory!(bm, L, evalSlot; workspace)
    coordinates, appended = _absorb!(bm, v, :crash)
    dissolved = _dissolveBlindSpots!(bm, L, coordinates)
    # The rank-up: every share shrinks by P/(P + 1), the new source's set at
    # the next re-centring once its field is solved.
    P = sum(st -> st.packSize, bm.states; init = 0)
    P > 0 && setWallMagnitudes!(L, sqrt(RealT(P) / (P + 1)) .* L.μ)
    _addSource!(bm, L, deviceDirection, coordinates)
    bm.addedSinceConsolidation += 1
    _checkWarning!(bm, L)
    return (; appended, replaced, dissolved, consolidated)
end

"""
    observeStep!(bm, L, previous, current; workspace = 1)

The cluster test between two accepted points, held by two solved evaluation
slots (developer notes §10, "Rank: the cluster dimension"): with
𝒬ⱼ the span of the bottom j Ritz vectors of the fields' span at each point
([`wallRitz`](@ref)) and O = C_prevᴴ(Ŷ_prevᴴŶ)C ([`slotCrossGram`](@ref)),
the cosine of the largest principal angle between the two 𝒬ⱼ is
σ_min(O[1:j, 1:j]), and the cluster dimension is the smallest j whose angle
is at most `rigidAngle`, or r + 1 > K when none is (r Ritz vectors): the
levels whose coupling by the step is comparable to their splitting. The test
depends on the steps by design: near an inner optimum every span is rigid
and it reads 1, so rank decisions belong at barrier reductions,
representative updates and crashes. A slot that is not solved resets the
test (0). With the model's `proactive = true`, a dimension above K adds the
memory's bottom Ritz direction outside the sources as a source, with
magnitude zero until `recentreWalls!(…; only = :new)`; the solved slots then
return to `:assembled`, as at a crash. Returns the dimension.
"""
function observeStep!(bm::BarrierModel, L::Lagrangian{T, RealT},
                      previous::Integer, current::Integer;
                      workspace::Integer = 1)::Int where {T, RealT}
    _checkModel(bm, L)
    sp, sc = _evalSlot(L, previous), _evalSlot(L, current)
    ws = _workspace(L, workspace)
    _sync!(bm, L)
    K = length(L.μ)
    if K == 0 || sp.stage !== :solved || sc.stage !== :solved
        bm.dimension, bm.angles = 0, Float64[]
        return 0
    end
    tolerance = bm.options.dependenceTolerance
    # The previous slot's coefficients from the last call when it computed
    # them for the fields that slot still holds (not solved since, sources
    # unchanged), else afresh.
    last = bm.lastStep
    Cp = last !== nothing && last.slot == previous &&
         last.solves == sp.solves && last.changes == L.wallChanges ?
         last.coefficients :
         _wallRitz(L, sp, 1:K, tolerance, ws; residuals = false)[2]
    Cc = _wallRitz(L, sc, 1:K, tolerance, ws; residuals = false)[2]
    bm.lastStep = (slot = Int(current), solves = sc.solves,
                   changes = L.wallChanges, coefficients = Cc)
    O = multiply(Cp', multiply(slotCrossGram(L, previous, current), Cc))
    r = min(size(O)...)
    angles = [_largestAngle(O[1:j, 1:j]) for j in 1:r]
    d = something(findfirst(≤(bm.options.rigidAngle), angles), r + 1)
    bm.dimension, bm.angles = d, angles
    bm.options.proactive && d > K && K < size(L.Ŵ, 2) &&
        _proactiveRankUp!(bm, L, current, ws)
    return d
end

"""
    consolidateWalls!(bm, L, evalSlot; workspace = 1)

The merges, at a solved evaluation slot: [`truncateWalls!`](@ref), then
[`packWalls!`](@ref), then [`consolidateMemory!`](@ref) when the memory has
used its reserve; then the warning's check. The program calls it between
inner solves, before [`recentreWalls!`](@ref). Returns a named tuple of the
reports: `truncation`, `packing`, `memory` (`nothing` when the memory was
not consolidated).
"""
function consolidateWalls!(bm::BarrierModel, L::Lagrangian,
                           evalSlot::Integer;
                           workspace::Integer = 1)::NamedTuple
    truncation = truncateWalls!(bm, L, evalSlot; workspace)
    packing = packWalls!(bm, L, evalSlot; workspace)
    options = bm.options
    memory = bm.columns > options.memoryCapacity - options.reserve ?
             consolidateMemory!(bm, L, evalSlot; workspace) : nothing
    bm.addedSinceConsolidation = 0
    _checkWarning!(bm, L)
    return (; truncation, packing, memory)
end

"""
    consolidateMemory!(bm, L, evalSlot; workspace = 1)

Compress the memory, keeping every source exactly (developer notes §10):

1. the span of the current unit sources and of the packs' constituents, in
   the memory's coordinates, is kept exactly (the aggregate);
2. the memory's part orthogonal to it, E⊥, goes through Rayleigh–Ritz with
   the evaluation slot's A_λ: panels of `panelColumns` columns are streamed
   to the device, multiplied there, and E⊥ᴴA_λE⊥ accumulated on the host;
3. the memory keeps the aggregate and the bottom Ritz directions of E⊥, up
   to `memoryCapacity − reserve` columns.

Directions are ranked by Ritz values (products) rather than energies
(solves), and Rayleigh–Ritz ranks the span's best directions rather than
stale vectors. It costs n_E − K products, only when the memory fills, and
needs the slot assembled. Returns a named tuple: the columns `kept` for the
aggregate, the Ritz values `ritz` of the directions kept outside it (a small
gap between them and the sources' largest Ritz value says the cluster
extends beyond K), and the `products`.
"""
function consolidateMemory!(bm::BarrierModel{LT, MT}, L::Lagrangian{T},
                            evalSlot::Integer; workspace::Integer = 1
                            )::NamedTuple where {LT, MT, T}
    _checkModel(bm, L)
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :assembled, "consolidateMemory!")
    _sync!(bm, L)
    options = bm.options
    nE = bm.columns
    keep, complement = _aggregateSplit(bm)
    rk, m = size(keep, 2), size(complement, 2)
    room = max(options.memoryCapacity - options.reserve - rk, 0)
    θ, U = m == 0 || room == 0 ? (Float64[], zeros(MT, m, 0)) :
                                 _complementRitz(bm, L, s, complement, ws)
    mkeep = min(length(θ), room)
    X = mkeep == 0 ? keep : hcat(keep, multiply(complement, U[:, 1:mkeep]))
    _transformMemory!(bm, X)
    bm.origins[1:rk] .= :source
    bm.origins[rk+1:rk+mkeep] .= :ritz
    bm.entered[1:rk+mkeep] .= bm.iteration
    bm.ritzValues[1:rk] .= NaN
    bm.ritzValues[rk+1:rk+mkeep] .= θ[1:mkeep]
    bm.outsideRitz = Float64.(θ[1:mkeep])
    return (; kept = rk, ritz = Float64.(θ[1:mkeep]),
            products = room == 0 ? 0 : m)
end

"""
    barrierReport(bm, L)

The [`BarrierReport`](@ref) of the model: the counts and capacities, the
budget and share, the energies and the fields' singular values at the
current evaluation slot when it is solved, the last cluster dimension and its
angles, the indicators and the face count, Pataki's p for the current number
of active multipliers, the packs, the slack, the sources added since the last
consolidation, the memory's last bottom Ritz values outside the sources, and
the diagnosis.
"""
function barrierReport(bm::BarrierModel, L::Lagrangian{T, RealT}
                       )::BarrierReport where {T, RealT}
    _checkModel(bm, L)
    _sync!(bm, L)
    K = length(L.μ)
    s = L.evalSlots[L.current]
    energies, σ = Float64[], Float64[]
    if K > 0 && s.stage === :solved
        G, M, _ = _wallGrams(L, s)
        energies = Float64.(L.μ .^ 2 .* [_unitEnergy(G, k; check = false)
                                         for k in 1:K])
        σ = _singularValues(L.μ .* M .* transpose(L.μ))
    end
    conditioning = isempty(σ) || iszero(σ[end]) ? NaN : σ[1] / σ[end]
    m = count(activeMultipliers(L))
    return BarrierReport(
        K, size(L.Ŵ, 2), bm.columns, bm.options.memoryCapacity,
        Float64(bm.budget), Float64(_share(bm)), energies, σ, conditioning,
        bm.dimension, copy(bm.angles), copy(bm.ritzIndicators),
        copy(bm.singularIndicators), bm.faceCount,
        _patakiRank(m, T <: Complex), [st.packSize for st in bm.states],
        bm.slack, bm.addedSinceConsolidation, copy(bm.outsideRitz),
        _diagnosis(bm, L))
end

# =============================================================================
# Helpers
# =============================================================================

function _checkModel(bm::BarrierModel, L::Lagrangian)::Nothing
    bm.lagrangian === L || throw(ArgumentError(
        "the barrier model belongs to another Lagrangian"))
    return nothing
end

# r = R⋆/Σₖpₖ, the share of one constituent (R⋆ without sources).
function _share(bm::BarrierModel{LT, MT, RealT})::RealT where {LT, MT, RealT}
    P = sum(st -> st.packSize, bm.states; init = 0)
    return P == 0 ? bm.budget : bm.budget / P
end

# Source k's unit energy ŵₖᴴŷₖ from the Gram G, checked positive.
function _unitEnergy(G::AbstractMatrix, k::Integer; check::Bool = true)::Real
    ε = real(G[k, k])
    check && !(ε > 0) && throw(ArgumentError(
        "wall source $k has unit energy ŵᴴA_λ⁻¹ŵ = $ε ≤ 0: A_λ is not " *
        "positive definite on its field"))
    return ε
end

(_noConstituents(bm::BarrierModel{LT, MT})::Matrix{MT}) where {LT, MT} =
    zeros(MT, bm.options.memoryCapacity, 0)

# The coordinates of the unit directions source k stands for: its own, or a
# pack's constituents.
function _constituentsOf(bm::BarrierModel, k::Integer)::AbstractMatrix
    state = bm.states[k]
    return state.packSize > 1 ? state.constituents :
                                bm.coordinates[:, k:k]
end

# The ascending singular values of fields with the Gram YᴴY.
function _singularValues(gram::AbstractMatrix)::Vector{Float64}
    isempty(gram) && return Float64[]
    λ, _ = hermitianEigen((gram .+ gram') ./ 2)
    return Float64.(sqrt.(max.(real.(λ), 0)))
end

# The largest principal angle, in degrees, between two spans whose
# orthonormal bases have the overlaps O: its cosine is σ_min(O).
function _largestAngle(O::AbstractMatrix)::Float64
    λ, _ = hermitianEigen(multiply(O', O))
    return Float64(acosd(clamp(sqrt(max(real(first(λ)), 0)), 0, 1)))
end

# Barvinok and Pataki: the largest p with p(p + 1)/2 ≤ m + 1, or p² ≤ m + 1
# for complex data, m the active multipliers (the homogenizing constraint
# adds one).
function _patakiRank(m::Integer, complex::Bool)::Int
    p = 0
    while (complex ? (p + 1)^2 : (p + 1) * (p + 2) ÷ 2) <= m + 1
        p += 1
    end
    return p
end

function _diagnosis(bm::BarrierModel, L::Lagrangian)::Symbol
    K, d = length(L.μ), bm.dimension
    options = bm.options
    redundant = 0 < d < K && (bm.lastTail > 0 || bm.lastPackable > 0)
    genuine = K > 0 && d >= K && bm.faceCount >= K
    full = bm.columns >= options.memoryCapacity - options.reserve ||
           K >= size(L.Ŵ, 2)
    redundant && return :redundant
    genuine && return :genuineRank
    full && return :memoryFull
    return :ok
end

# The warning, once until K falls back below both of its triggers: the
# fraction warnFraction of the memory's capacity, and the Lagrangian's
# capacity (a crash that finds K there warns too).
function _checkWarning!(bm::BarrierModel, L::Lagrangian)::Nothing
    K = length(L.μ)
    threshold = bm.options.warnFraction * bm.options.memoryCapacity
    if K >= threshold
        _warnOnce!(bm, L, "$K wall sources reach $(bm.options.warnFraction) " *
                          "of the memory's capacity " *
                          "($(bm.options.memoryCapacity))")
    elseif K < min(threshold, size(L.Ŵ, 2))
        bm.warned = false
    end
    return nothing
end

function _warnOnce!(bm::BarrierModel, L::Lagrangian, reason::String)::Nothing
    bm.warned && return nothing
    bm.warned = true
    diagnosis = _diagnosis(bm, L)
    advice = diagnosis === :redundant ?
             "consolidation should recover room" :
             diagnosis === :genuineRank ? "the capacities should grow" :
             "see barrierReport"
    m = count(activeMultipliers(L))
    T = eltype(L.Ŵ)
    @warn "BarrierModel: $reason; diagnosis :$diagnosis ($advice). " *
          "Barvinok–Pataki's p = $(_patakiRank(m, T <: Complex)) for " *
          "$m active multipliers (a diagnostic, never a cap)."
    return nothing
end

# A device or host vector as a unit vector on the host, in the memory's
# type.
function _hostUnit(bm::BarrierModel{LT, MT},
                   v::AbstractVector)::Vector{MT} where {LT, MT}
    host = MT.(_onHost(v))
    ρ = norm(host)
    (isfinite(ρ) && ρ > 0) || throw(ArgumentError(
        "a wall direction is nonzero and finite"))
    return host ./ ρ
end

# Classical Gram–Schmidt twice of v against the orthonormal columns of Q:
# returns (h, r) with v = Qh + r and r ⊥ Q to working precision.
function _gramSchmidt(Q::AbstractMatrix, v::AbstractVector)::Tuple
    size(Q, 2) == 0 && return zeros(eltype(v), 0), copy(v)
    h = multiply(Q', v)
    r = v .- multiply(Q, h)
    h₂ = multiply(Q', r)
    r .-= multiply(Q, h₂)
    return h .+ h₂, r
end

# Take a unit vector v into the memory: its coordinates (capacity rows), and
# whether its part outside the memory was appended as a new column (it is
# when that part exceeds memoryTolerance). Throws when it must be appended
# and the memory is full.
function _absorb!(bm::BarrierModel{LT, MT}, v::AbstractVector,
                  origin::Symbol)::Tuple where {LT, MT}
    options = bm.options
    nE = bm.columns
    h, r = _gramSchmidt(view(bm.memory, :, 1:nE), v)
    ρ = norm(r)
    coordinates = zeros(MT, options.memoryCapacity)
    coordinates[1:nE] .= h
    ρ <= options.memoryTolerance && return coordinates, false
    nE < options.memoryCapacity || throw(ArgumentError(
        "the barrier model's memory is full ($nE columns) and the direction " *
        "lies outside it; consolidate it (consolidateMemory!) or raise " *
        "memoryCapacity"))
    view(bm.memory, :, nE + 1) .= r ./ ρ
    coordinates[nE + 1] = ρ
    bm.columns = nE + 1
    bm.origins[nE + 1] = origin
    bm.entered[nE + 1] = bm.iteration
    bm.ritzValues[nE + 1] = NaN
    return coordinates, true
end

# The Lagrangian's current sources into a memory: each absorbed, as single
# sources with their shares set. The memory is reset to them first when
# `reset` (or when they do not fit beside its columns).
function _adoptSources!(bm::BarrierModel{LT, MT}, L::Lagrangian;
                        reset::Bool = false)::Nothing where {LT, MT}
    K = length(L.μ)
    host = K == 0 ? zeros(MT, L.objective.n, 0) :
                    MT.(_onHost(view(L.Ŵ, :, 1:K)))
    reset && (bm.columns = 0)
    coordinates = zeros(MT, bm.options.memoryCapacity, K)
    try
        for k in 1:K
            coordinates[:, k] .= first(_absorb!(bm, view(host, :, k) ./
                                                    norm(view(host, :, k)),
                                                :source))
        end
    catch err
        (err isa ArgumentError && !reset) || rethrow()
        return _adoptSources!(bm, L; reset = true)
    end
    bm.coordinates = coordinates
    bm.states = [_WallState(1, _noConstituents(bm), false) for _ in 1:K]
    bm.changes = L.wallChanges
    return nothing
end

# Changes made to the sources without the model: adopt them again, as single
# sources, and drop what compared them with earlier ones.
function _sync!(bm::BarrierModel, L::Lagrangian)::Nothing
    bm.changes == L.wallChanges && return nothing
    _adoptSources!(bm, L)
    bm.comparable = false
    bm.dimension, bm.angles = 0, Float64[]
    return nothing
end

# A recombination of the unit sources (walls.jl) with the model's
# coordinates transformed alike, C ← C Ĉ diag(ν)⁻¹, and the new sources'
# states. Returns ν.
function _recombineModel!(bm::BarrierModel{LT, MT}, L::Lagrangian,
                          C::AbstractMatrix, factors::AbstractVector,
                          states::AbstractVector,
                          workspace::Workspace)::Vector where {LT, MT}
    ν = _recombineSources!(L, C, factors, workspace,
                           bm.options.dependenceTolerance)
    bm.coordinates = multiply(bm.coordinates,
                              MT.(C) ./ transpose(MT.(ν)))
    bm.states = collect(states)
    bm.changes = L.wallChanges
    return ν
end

function _removeSource!(bm::BarrierModel, L::Lagrangian, k::Integer)::Nothing
    removeWallSource!(L, k)
    bm.coordinates = bm.coordinates[:, setdiff(axes(bm.coordinates, 2), k)]
    deleteat!(bm.states, k)
    bm.changes = L.wallChanges
    return nothing
end

# A new source along a device direction, with magnitude zero (its share is
# set once its field is solved), and its coordinates in the memory.
function _addSource!(bm::BarrierModel, L::Lagrangian, direction::AbstractVector,
                     coordinates::AbstractVector)::Nothing
    addWallSource!(L, direction; μ = 0)
    bm.coordinates = hcat(bm.coordinates, coordinates)
    push!(bm.states, _WallState(1, _noConstituents(bm), true))
    bm.changes = L.wallChanges
    return nothing
end

# Dissolve the packs whose blind spot a crash direction is (its coordinates
# x, a unit vector): a share of at least blindSpotFraction of its weight in
# the span of the constituents but orthogonal to the pack. The constituents
# return as fresh sources, room permitting (one column is kept for the
# direction itself). Returns the number dissolved.
function _dissolveBlindSpots!(bm::BarrierModel{LT, MT}, L::Lagrangian,
                              x::AbstractVector)::Int where {LT, MT}
    dissolved = 0
    for k in reverse(eachindex(bm.states))
        state = bm.states[k]
        state.packSize > 1 || continue
        basis = _orthonormalBasis(state.constituents,
                                  bm.options.memoryTolerance)
        inSpan = sum(abs2, multiply(basis', x))
        pack = view(bm.coordinates, :, k)
        alongPack = abs2(dot(pack, x)) / sum(abs2, pack)
        inSpan - alongPack >= bm.options.blindSpotFraction || continue
        length(L.μ) - 1 + size(state.constituents, 2) + 1 <=
            size(L.Ŵ, 2) || continue
        constituents = state.constituents
        _removeSource!(bm, L, k)
        for j in axes(constituents, 2)
            c = constituents[:, j] ./ norm(view(constituents, :, j))
            direction = multiply(view(bm.memory, :, 1:bm.columns),
                                 c[1:bm.columns])
            _addSource!(bm, L, _onDeviceOf(L.Ŵ, eltype(L.Ŵ).(direction)), c)
        end
        dissolved += 1
    end
    return dissolved
end

# An orthonormal basis of the span of the columns of X (coordinates), by
# classical Gram–Schmidt twice, dropping columns whose part outside the
# span so far is at most tolerance times their norm.
function _orthonormalBasis(X::AbstractMatrix{TX},
                           tolerance::Real)::Matrix{TX} where {TX}
    Q = zeros(TX, size(X, 1), 0)
    for j in axes(X, 2)
        x = X[:, j]
        length_ = norm(x)
        length_ > 0 || continue
        _, r = _gramSchmidt(Q, x)
        ρ = norm(r)
        ρ > tolerance * length_ && (Q = hcat(Q, r ./ ρ))
    end
    return Q
end

# The memory's coordinates split into the aggregate, an orthonormal basis
# (n_E × rk) of the span of the sources and of the packs' constituents, and
# an orthonormal basis of its complement (n_E × (n_E − rk)), the
# eigenvectors of I − QQᴴ with eigenvalue 1.
function _aggregateSplit(bm::BarrierModel{LT, MT})::Tuple where {LT, MT}
    nE = bm.columns
    columns = hcat(bm.coordinates[1:nE, :],
                   [st.constituents[1:nE, :] for st in bm.states
                    if st.packSize > 1]...)
    keep = _orthonormalBasis(columns, bm.options.memoryTolerance)
    nE == 0 && return keep, zeros(MT, 0, 0)
    size(keep, 2) == 0 && return keep, Matrix{MT}(I, nE, nE)
    projector = Matrix{MT}(I, nE, nE) .- multiply(keep, keep')
    λ, V = hermitianEigen((projector .+ projector') ./ 2)
    complement = V[:, findall(>(1 // 2), real.(λ))]
    return keep, complement
end

# Rayleigh–Ritz of A_λ (the slot's quadratic) on E⊥ = E·complement, in
# panels: each panel formed on the host, moved to the device in the
# Lagrangian's element type, multiplied there and brought back, and
# E⊥ᴴA_λE⊥ accumulated on the host. Returns the Ritz values (ascending) and
# the eigenvectors in the complement's coordinates.
function _complementRitz(bm::BarrierModel{LT, MT}, L::Lagrangian{T},
                         s::_EvalSlot, complement::AbstractMatrix,
                         workspace::Workspace)::Tuple where {LT, MT, T}
    nE, m = bm.columns, size(complement, 2)
    E = view(bm.memory, :, 1:nE)
    H = zeros(MT, m, m)
    for first in 1:bm.options.panelColumns:m
        columns = first:min(first + bm.options.panelColumns - 1, m)
        panel = multiply(E, complement[:, columns])         # host, n × p
        device = _onDeviceOf(L.Ŵ, T.(panel))
        product = workspaceArray(workspace, (:barrier, :panel), L.Ŵ, T,
                                 size(device)...)
        applyA!(product, s.quadratic, device)
        H[:, columns] .= multiply(complement',
                                  multiply(E', MT.(_onHost(product))))
    end
    θ, U = hermitianEigen((H .+ H') ./ 2)
    return Float64.(real.(θ)), U
end

# The memory transformed in place, E[:, 1:n_E′] ← E[:, 1:n_E] X (X with
# orthonormal columns), row block by row block, and every coordinate with
# it, C ← XᴴC.
function _transformMemory!(bm::BarrierModel{LT, MT},
                           X::AbstractMatrix)::Nothing where {LT, MT}
    nE, nE′ = bm.columns, size(X, 2)
    capacity, n = bm.options.memoryCapacity, size(bm.memory, 1)
    block = 4096
    for first in 1:block:n
        rows = first:min(first + block - 1, n)
        nE′ > 0 && (bm.memory[rows, 1:nE′] .= multiply(bm.memory[rows, 1:nE],
                                                       X))
        bm.memory[rows, nE′+1:end] .= 0
    end
    transform(C) = vcat(nE′ == 0 || size(C, 2) == 0 ?
                        zeros(MT, nE′, size(C, 2)) :
                        multiply(X', C[1:nE, :]),
                        zeros(MT, capacity - nE′, size(C, 2)))
    bm.coordinates = transform(bm.coordinates)
    bm.states = [st.packSize > 1 ?
                 _WallState(st.packSize, transform(st.constituents),
                            st.fresh) : st
                 for st in bm.states]
    bm.columns = nE′
    bm.origins[nE′+1:end] .= :none
    bm.ritzValues[nE′+1:end] .= NaN
    return nothing
end

# The bottom Ritz direction of the memory outside the sources, as a new
# source (the proactive rank-up), when the memory has such directions.
function _proactiveRankUp!(bm::BarrierModel, L::Lagrangian{T},
                           evalSlot::Integer,
                           workspace::Workspace)::Nothing where {T}
    s = L.evalSlots[evalSlot]
    _, complement = _aggregateSplit(bm)
    size(complement, 2) == 0 && return nothing
    θ, U = _complementRitz(bm, L, s, complement, workspace)
    coordinates = zeros(eltype(bm.memory), bm.options.memoryCapacity)
    coordinates[1:bm.columns] .= multiply(complement, U[:, 1])
    direction = multiply(view(bm.memory, :, 1:bm.columns),
                         coordinates[1:bm.columns])
    _addSource!(bm, L, _onDeviceOf(L.Ŵ, T.(direction)), coordinates)
    bm.addedSinceConsolidation += 1
    _checkWarning!(bm, L)
    return nothing
end

# The source whose removal moves the least, relative to the tolerances: the
# smallest max(errors/ε_feas, |gap|/(ε_gap|D|), energy/(ε_gap|D|)) of the
# deflation report without rotation.
function _weakestSource(bm::BarrierModel, L::Lagrangian, s::_EvalSlot,
                        evalSlot::Integer, workspace::Workspace)::Int
    report = _deflationReport(bm, L, s, evalSlot, false, workspace)
    isempty(report.sources) && throw(ArgumentError(
        "every wall source was added since the last re-centring: none can " *
        "be replaced"))
    options = bm.options
    bound = options.gapTolerance * report.dual
    over(value, tolerance) = iszero(value) ? 0.0 :
                             tolerance > 0 ? Float64(value / tolerance) : Inf
    score = [max(over(report.errors[j], options.feasTolerance),
                 over(abs(report.gap[j]), bound),
                 over(report.energy[j], bound))
             for j in eachindex(report.sources)]
    return report.sources[argmin(score)]
end

# The majorizer's slack r Σₖ(θₖεₖ − 1) on the span of the sources: θₖ and
# εₖ the Rayleigh quotients of A_λ and A_λ⁻¹ at the Ritz vectors of A_λ on
# span(Ŵ) (K products), εₖ from ŴᴴŶ since A_λ⁻¹Ŵ = Ŷ.
function _majorizerSlack(bm::BarrierModel, L::Lagrangian{T}, s::_EvalSlot,
                         workspace::Workspace)::Float64 where {T}
    K = length(L.μ)
    K == 0 && return 0.0
    Ŵ = view(L.Ŵ, :, 1:K)
    AŴ = workspaceArray(workspace, (:barrier, :slack), L.Ŵ, T,
                        L.objective.n, K)
    applyA!(AŴ, s.quadratic, Ŵ)
    H = Array(multiply(Ŵ', AŴ))
    G, _, N = _wallGrams(L, s)
    θ, D, _ = _ritzPencil((H .+ H') ./ 2, N, bm.options.dependenceTolerance)
    ε = [real(dot(view(D, :, k), multiply(G, view(D, :, k))))
         for k in eachindex(θ)]
    return Float64(_share(bm) * sum(θ .* ε .- 1; init = 0.0))
end

# Record a full re-centring: the indicators against the last one when it
# compares (the same numbers of Ritz values and fields, no crash between,
# the budget shrunk), and the values for the next.
function _recordRecentring!(bm::BarrierModel, θ::Vector{Float64},
                            σ::Vector{Float64})::Nothing
    ω = bm.shrinkSince
    if bm.comparable && 0 < ω < 1 && !isempty(θ) &&
       length(θ) == length(bm.lastRitz) && length(σ) == length(bm.lastSingular)
        bm.ritzIndicators = log.(sort(θ) ./ sort(bm.lastRitz)) ./ log(ω)
        bm.singularIndicators = log.(sort(σ) ./ sort(bm.lastSingular)) ./
                                log(sqrt(ω))
        bm.faceCount = count(≥(bm.options.tapiaThreshold), bm.ritzIndicators)
    end
    bm.lastRitz, bm.lastSingular = θ, σ
    bm.shrinkSince = 1.0
    bm.comparable = true
    bm.iteration += 1
    return nothing
end

function _deflationReport(bm::BarrierModel, L::Lagrangian{T, RealT},
                          s::_EvalSlot, evalSlot::Integer, rotate::Bool,
                          workspace::Workspace)::NamedTuple where {T, RealT}
    K = length(L.μ)
    options = bm.options
    D = abs(RealT(evaluate(s.quadratic, s.x)))
    G, M, _ = _wallGrams(L, s)
    μ = L.μ
    candidates = findall(st -> !st.fresh, bm.states)
    unpacked = filter(k -> bm.states[k].packSize == 1, candidates)
    packed = filter(k -> bm.states[k].packSize > 1, candidates)
    columns, σ, sources = Vector{Vector{T}}(), RealT[], Int[]
    unit(k) = (e = zeros(T, K); e[k] = 1; e)
    if rotate && !isempty(unpacked)
        # The singular vectors of Y_u: YᴴY = diag(μ)M diag(μ) on the unpacked.
        gram = μ[unpacked] .* M[unpacked, unpacked] .*
               transpose(μ[unpacked])
        λ, V = hermitianEigen((gram .+ gram') ./ 2)
        for j in axes(V, 2)
            t = zeros(T, K)
            t[unpacked] .= view(V, :, j)
            push!(columns, t)
            push!(σ, sqrt(max(real(λ[j]), zero(RealT))))
            push!(sources, 0)
        end
    else
        for k in unpacked
            push!(columns, unit(k))
            push!(σ, μ[k] * sqrt(max(real(M[k, k]), zero(RealT))))
            push!(sources, k)
        end
    end
    for k in packed
        push!(columns, unit(k))
        push!(σ, μ[k] * sqrt(max(real(M[k, k]), zero(RealT))))
        push!(sources, k)
    end
    order = sortperm(σ)
    count_ = length(order)
    coefficients = count_ == 0 ? zeros(T, K, 0) :
                   reduce(hcat, columns[order])
    σ, sources = σ[order], sources[order]
    errors, cumulative = zeros(RealT, count_), zeros(RealT, count_)
    gap, energy = zeros(RealT, count_), zeros(RealT, count_)
    if count_ > 0
        Y = _scaledFields(L, s, workspace)
        fields = workspaceArray(workspace, (:barrier, :candidates), L.Ŵ, T,
                                L.objective.n, count_)
        multiply!(fields, Y, _onDeviceOf(L.Ŵ, coefficients))
        prefix = _onDeviceOf(s.x, [RealT(i <= j) for i in 1:count_,
                                                      j in 1:count_])
        for f in eachindex(L.families)
            E = workspaceArray(workspace, (:barrier, :errors, f), s.x, RealT,
                               L.families[f].count, 1 + count_)
            errors!(E, L, evalSlot, f;
                    workspace = _workspaceIndex(L, workspace), fields)
            alone = view(E, :, 2:1+count_)
            errors .= max.(errors, RealT.(vec(Array(_columnMaxima(abs,
                                                                   alone)))))
            sums = workspaceArray(workspace, (:barrier, :cumulative, f), s.x,
                                  RealT, L.families[f].count, count_)
            multiply!(sums, alone, prefix)
            cumulative .= max.(cumulative,
                               RealT.(vec(Array(_columnMaxima(abs, sums)))))
        end
        Hλ, _ = _termCrossGrams(L, s, Y, workspace; objective = false)
        weighted = μ .* G .* transpose(μ)
        for j in 1:count_
            t = view(coefficients, :, j)
            gap[j] = real(dot(t, multiply(Hλ, t)))
            energy[j] = real(dot(t, multiply(weighted, t)))
        end
    end
    cumulativeGap, cumulativeEnergy = cumsum(gap), cumsum(energy)
    droppable(i) = cumulative[i] <= options.feasTolerance &&
                   abs(cumulativeGap[i]) <= options.gapTolerance * D &&
                   cumulativeEnergy[i] <= options.gapTolerance * D
    tail = 0
    while tail < count_ && droppable(tail + 1)
        tail += 1
    end
    return (; σ, energy, errors, gap, cumulativeErrors = cumulative,
            cumulativeGap, cumulativeEnergy, tail, coefficients, sources,
            dual = D)
end

function _packingReport(bm::BarrierModel, L::Lagrangian{T, RealT},
                        s::_EvalSlot, evalSlot::Integer,
                        workspace::Workspace)::NamedTuple where {T, RealT}
    K = length(L.μ)
    options = bm.options
    D = abs(RealT(evaluate(s.quadratic, s.x)))
    P = zeros(RealT, K, K)
    for f in eachindex(L.families)
        Pf = crossPairings!(zeros(RealT, K, K), L, evalSlot, f;
                            workspace = _workspaceIndex(L, workspace))
        P .= max.(P, Pf)
    end
    pairings = 2 .* P
    Hλ, H₀ = _termCrossGrams(L, s, _scaledFields(L, s, workspace), workspace)
    G, _, _ = _wallGrams(L, s)
    gap = -2 .* real.(Hλ)
    energyOffsets = 2 .* real.(L.μ .* G .* transpose(L.μ))
    valueOffsets = 2 .* real.(H₀)
    candidates = findall(st -> !st.fresh, bm.states)
    graph = [k != l && (pairings[k, l] > options.packTolerance ||
                        abs(gap[k, l]) > options.gapTolerance * D)
             for k in 1:K, l in 1:K]
    colours = _budgetedColouring(graph, pairings, gap, candidates,
                                 options.packTolerance,
                                 options.gapTolerance * D)
    packable = count(k < l && !graph[k, l]
                     for k in candidates, l in candidates)
    return (; pairings, gap, energyOffsets, valueOffsets, graph, colours,
            packable, dual = D)
end

# A colouring of the interaction graph by DSATUR (Brélaz): vertices taken by
# the number of distinct colours among their neighbours, then by degree,
# each given the first colour with no neighbour whose class's accumulated
# pairings and gap moves stay within the budgets. Vertices outside
# `candidates` get colours of their own.
function _budgetedColouring(graph::AbstractMatrix{Bool},
                            pairings::AbstractMatrix, gap::AbstractMatrix,
                            candidates::AbstractVector{<:Integer},
                            pairingBudget::Real, gapBudget::Real)::Vector{Int}
    K = size(graph, 1)
    colour = zeros(Int, K)
    classes = Vector{Vector{Int}}()
    sums = Tuple{Float64, Float64}[]
    remaining = collect(candidates)
    degree(v) = count(u -> graph[u, v], candidates)
    saturation(v) = length(unique(colour[u] for u in candidates
                                  if graph[u, v] && colour[u] > 0))
    while !isempty(remaining)
        _, i = findmax(v -> (saturation(v), degree(v), -v), remaining)
        v = popat!(remaining, i)
        placed = false
        for (c, members) in enumerate(classes)
            any(u -> graph[u, v], members) && continue
            pairing = sums[c][1] + sum(u -> Float64(pairings[u, v]), members)
            moved = sums[c][2] + sum(u -> Float64(gap[u, v]), members)
            (pairing <= pairingBudget && abs(moved) <= gapBudget) || continue
            push!(members, v)
            sums[c] = (pairing, moved)
            colour[v], placed = c, true
            break
        end
        placed && continue
        push!(classes, [v])
        push!(sums, (0.0, 0.0))
        colour[v] = length(classes)
    end
    for v in 1:K
        colour[v] == 0 || continue
        push!(classes, [v])
        colour[v] = length(classes)
    end
    return colour
end

# The index of a workspace of the Lagrangian, for the operations that take
# one by index.
_workspaceIndex(L::Lagrangian, workspace::Workspace)::Int =
    something(findfirst(w -> w === workspace, L.workspaces), 1)
