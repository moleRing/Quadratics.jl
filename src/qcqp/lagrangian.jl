# The Lagrangian of a quadratically constrained program, assembled in
# evaluation slots at several multiplier points at once: construction,
# accessors and the operations on shared state (developer notes §10;
# src/qcqp/evalSlots.jl has the operations on an evaluation slot).
#
# With the objective q₀ and F constraint families, each with a representative
# R_f and a compressed constraint Q_f,
#
#     L(λ, ν) = q₀ + Σ_f (λ_f R_f + ν_f Q_f),
#
# in the maximization convention: constraints are q(x) ≥ 0 or q(x) = 0, the
# primal is maximized and the dual minimized. q₀ has weight one and is never
# folded or rescaled, so its offset form stays exact (developer notes §2).
#
# The type holds the storage and the operations; the policy (which multipliers
# to try, when to check definiteness, when to fold, which representatives to
# choose) belongs to the dual programs. The types are in src/types.jl.

"""
    Lagrangian(objective, families; multipliers, evalSlots = 2,
               workspaces = 1, wallCapacity = 0,
               solveMethod = DirectSolve(T; statusCounts = false),
               eigenMethod = DirectEigen(T), barrier = nothing)

The Lagrangian L(λ, ν) = q₀ + Σ_f (λ_f R_f + ν_f Q_f) of the objective q₀ and
the [`ConstraintFamily`](@ref)s `families` (a vector or a tuple of them, or a
single family), with storage for assembling, solving and checking it at
several multiplier points at once (developer notes §10).

- **Layout, precision, device.** The layout is the objective's and T its
  element type; every array lives on the objective's device (the families are
  moved there with `adapt`), and the multipliers, gradients and Hessians are
  small and live on the host. Each family is converted to T, its
  representative and the data of the built-in structures' functions (real
  data to real(T); a caller's own functions keep theirs), and placed by its
  `into`; the family terms stay on their own blocks. The multipliers are
  converted to real(T).
- **Multipliers.** The layout is fixed: 2F entries, λ₁, …, λ_F then
  ν₁, …, ν_F (see [`multipliers`](@ref)). `multipliers` holds the F initial
  λ_f, a dual-feasible start that the caller provides; ν starts at zero. A
  compressed multiplier ν_f is inactive until its family's first fold
  (always, for a scalar constraint): zero in gradients and Hessians, and left
  out by [`activeMultipliers`](@ref).
- **Evaluation slots.** `evalSlots` identical evaluation slots hold the
  multipliers, their copies of the families' structures, the assembled
  quadratic with the plan of its sum (built once: updates and folds change
  only values), the moment factor [x Ŷ], the certificates of the last solve
  and definite check, the definiteness label and the stage. The current
  evaluation slot is an index, so accepting a trial point copies nothing
  ([`accept!`](@ref)).
- **Workspaces.** `workspaces` workspaces hold the scratch storage of the
  operations on evaluation slots, which take the index of one
  (`workspace = 1` by default). Operations on distinct evaluation slots may
  run concurrently when each uses its own workspace; how tasks map to
  workspaces is the caller's choice (one per task, or one per evaluation slot
  to keep each slot's storage sized for it).
- **Walls.** At most `wallCapacity` wall sources, kept as unit directions Ŵ
  with magnitudes μ and shared by the evaluation slots; an evaluation slot
  holds the fields of the unit sources, Ŷ = A_λ⁻¹Ŵ, and pairings use
  Y = Ŷ diag(μ), so shrinking μ solves nothing again
  ([`addWallSource!`](@ref)).
- **Methods.** `solveMethod` and `eigenMethod` are the defaults of
  [`solve!`](@ref) and [`definiteCheck!`](@ref) on an evaluation slot: by
  default a direct solve that checks nothing about definiteness beyond its own
  count at zero, and the direct eigenvalue method.
- **Barrier.** `barrier = BarrierOptions(…)` gives the Lagrangian a barrier
  model that manages its wall sources ([`BarrierOptions`](@ref), manual §6.6).
  A solve or a definite check that finds its slot past the wall says so by
  the slot's label, and nothing more; on that alert the program may call the
  update, [`updateBarrier!`](@ref), which runs the minimal eigenpair routine
  and from it updates the model, then the wall sources and the fields.
  Without it (`nothing`, the default) the Lagrangian manages no sources;
  [`setBarrier!`](@ref) gives or removes one later.

Each evaluation slot starts at its multipliers (stage `:multipliers`) with the
label `:unverified`; the compressed constraints start as copies of the
representatives, inactive, and there are no wall sources.
"""
function Lagrangian(objective::Quadratic{T}, families::AbstractVector;
                    multipliers::AbstractVector{<:Real},
                    evalSlots::Integer = 2, workspaces::Integer = 1,
                    wallCapacity::Integer = 0,
                    solveMethod::SolveMethod =
                        DirectSolve(T; statusCounts = false),
                    eigenMethod::EigenMethod = DirectEigen(T),
                    barrier::Union{Nothing, BarrierOptions} = nothing
                    )::Lagrangian where {T}
    RealT = real(T)
    all(family -> family isa ConstraintFamily, families) || throw(ArgumentError(
        "every family must be a ConstraintFamily (see DiagonalFamily, " *
        "ProductFamily, ScalarConstraint)"))
    F = length(families)
    length(multipliers) == F || throw(DimensionMismatch(
        "multipliers holds $(length(multipliers)) values for $F families " *
        "(one λ_f each)"))
    all(isfinite, multipliers) || throw(ArgumentError(
        "the multipliers must be finite"))
    evalSlots >= 1 || throw(ArgumentError(
        "a Lagrangian needs at least one evaluation slot"))
    workspaces >= 1 || throw(ArgumentError(
        "a Lagrangian needs at least one workspace"))
    wallCapacity >= 0 || throw(ArgumentError(
        "wallCapacity must be nonnegative"))
    layout = objective.layout
    like = _deviceArray(objective)
    like === nothing && throw(ArgumentError(
        "the objective holds no arrays, so it fixes no device"))

    # The families on the objective's device, their representatives in T, the
    # placements checked, and the compressed constraints as copies.
    families = ConstraintFamily[_familyOnDeviceOf(like, family)
                                for family in families]
    into = Vector{Int}[]
    representatives = Quadratic[]
    for (f, family) in enumerate(families)
        R = family.representative
        placement = something(family.into, collect(1:blockCount(R)))
        all(k -> 1 <= placement[k] <= blockCount(layout) &&
                 R.layout.sizes[k] == layout.sizes[placement[k]],
            eachindex(placement)) || throw(DimensionMismatch(
            "family $f has blocks of sizes $(R.layout.sizes), placed into " *
            "blocks $placement of the objective's layout $(layout.sizes)"))
        T <: Real && eltype(R) <: Complex && throw(ArgumentError(
            "family $f is complex, but the objective is real; use a complex " *
            "objective"))
        families[f] = _familyInEltype(T, family)
        push!(into, placement)
        push!(representatives, families[f].representative)
    end
    compressed = _structureCopies(families, representatives)
    q₀ = copy(objective)                           # owned, and never rescaled

    λ₀ = RealT.(collect(multipliers))
    evalSlotList = [_newEvalSlot(q₀, families, representatives, into, layout,
                                 vcat(λ₀, zeros(RealT, F)), wallCapacity, like)
                    for _ in 1:evalSlots]
    Ŵ = fill!(similar(like, T, objective.n, wallCapacity), 0)
    L = Lagrangian{T, RealT, typeof(q₀), eltype(evalSlotList), typeof(Ŵ),
                   typeof(solveMethod), typeof(eigenMethod)}(
        q₀, families, representatives, compressed, falses(F), into,
        evalSlotList, 1, [Workspace() for _ in 1:workspaces],
        Union{Nothing, _WorkspaceScratch}[nothing for _ in 1:workspaces],
        Union{Nothing, _WorkspaceScratch}[nothing for _ in 1:workspaces], Ŵ,
        RealT[], solveMethod, eigenMethod, 0, nothing)
    barrier === nothing || setBarrier!(L, barrier)
    return L
end

Lagrangian(objective::Quadratic, family::ConstraintFamily;
           options...)::Lagrangian =
    Lagrangian(objective, [family]; options...)
Lagrangian(objective::Quadratic, families::Tuple; options...)::Lagrangian =
    Lagrangian(objective, collect(families); options...)

function Base.show(io::IO, L::Lagrangian{T})::Nothing where {T}
    F, slots, workspaces =
        length(L.families), length(L.evalSlots), length(L.workspaces)
    print(io, "Lagrangian{", T, "}(n = ", L.objective.n, ", ", F, " famil",
          F == 1 ? "y" : "ies", ", ", slots, " evaluation slot",
          slots == 1 ? "" : "s", ", ", workspaces, " workspace",
          workspaces == 1 ? "" : "s", ", ", length(L.μ), " of ",
          size(L.Ŵ, 2), " wall sources",
          L.barrier === nothing ? "" : " with a barrier model",
          "; current evaluation slot ", L.current, ")")
end

function Base.show(io::IO, c::DualCertificates)::Nothing
    print(io, "DualCertificates(D ≤ ", c.dual, " (raw ", c.rawDual,
          " + correction ", c.dualCorrection, " + rounding ", c.dualRounding,
          "), R = ", c.energy, ", D̆ = ",
          c.penalizedDual, ", P̆ = ", c.shor, ", λᵀe = ", c.gap, ", ‖e‖∞ = ",
          c.pointErrors, ", defect = ", c.defect, ", :", c.definiteness,
          c.inCone ? ", in the cone" : ", outside the cone",
          c.certified ? ", certified" : "", ", solve :", c.status,
          " residual ", c.residual, ")")
end

function Base.show(io::IO, report::HessianReport)::Nothing
    print(io, "HessianReport(form = :", report.form, ", status = :",
          report.status)
    report.form === :energy ?
        print(io, ", cancellation = ", report.cancellation) :
        print(io, ", errorBound = ", report.errorBound, ", cancellation = ",
              report.cancellation, ", iterations = ", report.iterations,
              ", eigenvalueBound = ", report.eigenvalueBound, ", residual = ",
              report.residual)
    print(io, ")")
end

function Base.showerror(io::IO, err::StaleEvalSlotError)::Nothing
    assembled = err.needed === :assembled
    print(io, "StaleEvalSlotError: ", err.operation, " needs evaluation slot ",
          err.evalSlot, " to be ", assembled ? "assembled" : "solved",
          " at its multipliers, but it is at stage :", err.stage,
          assembled ? "; call assemble!" :
          err.stage === :multipliers ? "; call assemble! and solve!" :
                                       "; call solve!")
    return nothing
end

# =============================================================================
# Accessors
# =============================================================================

"""
    currentEvalSlot(L)

The index of the current evaluation slot, whose multipliers the operations on
shared state use and copy into the other evaluation slots (see
[`accept!`](@ref)).
"""
currentEvalSlot(L::Lagrangian)::Int = L.current

"""
    quadratic(L, evalSlot)

The evaluation slot's assembled quadratic, L at the evaluation slot's
multipliers once it is assembled ([`assemble!`](@ref)):
`evaluate(quadratic(L, evalSlot), x)` is its value at any point.
"""
quadratic(L::Lagrangian, evalSlot::Integer)::Quadratic =
    _evalSlot(L, evalSlot).quadratic

"""
    moments(L, evalSlot)

The evaluation slot's moment factor: x and the fields Ŷ = A_λ⁻¹Ŵ of the K
active unit sources (a view), as its last [`solve!`](@ref) left them.
"""
function moments(L::Lagrangian, evalSlot::Integer
                 )::Tuple{AbstractVector, AbstractMatrix}
    s = _evalSlot(L, evalSlot)
    return s.x, view(s.Ŷ, :, 1:length(L.μ))
end

"""
    multipliers(L, evalSlot)

A copy of the evaluation slot's multipliers, 2F entries: λ₁, …, λ_F then
ν₁, …, ν_F.
"""
multipliers(L::Lagrangian, evalSlot::Integer)::Vector =
    copy(_evalSlot(L, evalSlot).multipliers)

"""
    activeMultipliers(L)

The mask of the active multipliers, 2F entries: every λ_f, and ν_f once family
f has been folded ([`compress!`](@ref)); a scalar constraint's ν_f never is.
"""
activeMultipliers(L::Lagrangian)::Vector{Bool} =
    vcat(trues(length(L.families)), L.folded)

"""
    labels(L)

The label of every multiplier, 2F entries: each family's `:equality` or
`:inequality`, shared by λ_f and ν_f. An inequality multiplier must be
nonnegative for D(λ) to be a bound.
"""
function labels(L::Lagrangian)::Vector{Symbol}
    familyLabels = [family.label for family in L.families]
    return vcat(familyLabels, familyLabels)
end

"""
    definiteness(L, evalSlot)

The evaluation slot's definiteness label: `:unverified` (nothing is known at
its multipliers), `:violated` (A_λ has a negative direction: seen by a solve,
or certified by a definite check), `:verified` (A_λ ≻ 0, certified by a
definite check) or `:singular` (the definite check could not resolve the sign
at its tolerance: the wall).
"""
definiteness(L::Lagrangian, evalSlot::Integer)::Symbol =
    _evalSlot(L, evalSlot).definiteness

"""
    wallDirection(L, evalSlot)

The evaluation slot's wall direction, a unit vector and candidate wall source:
the eigenvector of its last definite check by an eigenpair method, or the
direction of negative curvature that conjugate gradients found; `nothing`
when there is none (an `InertiaCount` check, or no check since the evaluation
slot's multipliers last changed).
"""
function wallDirection(L::Lagrangian, evalSlot::Integer
                       )::Union{Nothing, AbstractVector}
    s = _evalSlot(L, evalSlot)
    return s.hasWall ? s.wall : nothing
end

"""
    wallSources(L)

The wall sources: the unit directions Ŵ of the K active sources (a view) and
a copy of their magnitudes μ.
"""
wallSources(L::Lagrangian)::Tuple{AbstractMatrix, Vector} =
    (view(L.Ŵ, :, 1:length(L.μ)), copy(L.μ))

"""
    barrierModel(L)

The Lagrangian's [`BarrierModel`](@ref), or `nothing` without one (the
option `barrier`, [`setBarrier!`](@ref)).
"""
barrierModel(L::Lagrangian)::Union{Nothing, BarrierModel} = L.barrier

"""
    hessianReport(L, evalSlot)

The [`HessianReport`](@ref) of the evaluation slot's last [`hessian!`](@ref):
the form it used and its status, with the energy split's cancellation factor
or the quadrature's bounds; `nothing` before the first.
"""
hessianReport(L::Lagrangian,
              evalSlot::Integer)::Union{Nothing, HessianReport} =
    _evalSlot(L, evalSlot).hessian

# =============================================================================
# Operations on shared state (serial)
# =============================================================================

"""
    updateRepresentative!(L, f, r)

Write the vector `r` into family f's representative with the family's update
function (copied to the Lagrangian's device first). The current evaluation
slot's multipliers are copied into the other evaluation slots, and every
evaluation slot goes back to stage `:multipliers` with the label
`:unverified`. λ_f is left to the caller. Serial: no operation on an
evaluation slot may run meanwhile.
"""
function updateRepresentative!(L::Lagrangian, f::Integer,
                               r::AbstractVector)::Lagrangian
    family = _family(L, f)
    family.update!(L.representatives[f],
                   _movedTo(_deviceArray(L.objective), r))
    _resetEvalSlots!(L)
    return L
end

"""
    compress!(L; families = 1:F)

Fold the selected families into their compressed constraints at the current
evaluation slot's multipliers: for each, Q_f ← ν_f Q_f + λ_f R_f by the
family's combine rule, then ν_f ← 1 and λ_f ← 0, so the dual value is
unchanged (to rounding) and Q_f is active from its first fold. Scalar
constraints are skipped, and so are families with λ_f = 0 whose Q_f is
inactive. Then, as for [`updateRepresentative!`](@ref), the current
multipliers are copied into the other evaluation slots and every evaluation
slot goes back to `:multipliers` and `:unverified`; the plans and the
evaluation slots' quadratics keep their structure. Serial.
"""
function compress!(L::Lagrangian;
                   families = eachindex(L.families))::Lagrangian
    F = length(L.families)
    m = _evalSlot(L, L.current).multipliers
    for f in families
        family = _family(L, f)
        _isScalar(family) && continue
        λ, ν = m[f], m[F+f]
        (iszero(λ) && !L.folded[f]) && continue
        Q = L.compressed[f]
        family.combine!(Q, λ, L.representatives[f], ν, Q)
        m[f], m[F+f] = 0, 1
        L.folded[f] = true
    end
    _resetEvalSlots!(L)
    return L
end

"""
    addWallSource!(L, w; μ = norm(w))

Add a wall source: the unit direction w/‖w‖ (copied to the Lagrangian's
device) with the magnitude μ ≥ 0. Every solved evaluation slot goes back to
`:assembled`, since its fields are missing a column; A_λ does not depend on
the sources, so no definiteness label changes. Throws when the capacity
(`wallCapacity`) is reached. Serial.
"""
function addWallSource!(L::Lagrangian, w::AbstractVector;
                        μ::Real = norm(w))::Lagrangian
    K = length(L.μ)
    K < size(L.Ŵ, 2) || throw(ArgumentError(
        "the Lagrangian holds at most $(size(L.Ŵ, 2)) wall sources " *
        "(wallCapacity); remove one first"))
    length(w) == size(L.Ŵ, 1) || throw(DimensionMismatch(
        "w has length $(length(w)); expected n = $(size(L.Ŵ, 1))"))
    (isfinite(μ) && μ >= 0) || throw(ArgumentError(
        "a magnitude is finite and nonnegative; got $μ"))
    w = _movedTo(L.Ŵ, w)
    wNorm = norm(w)
    (isfinite(wNorm) && wNorm > 0) || throw(ArgumentError(
        "a wall source needs a nonzero, finite direction"))
    view(L.Ŵ, :, K+1) .= w ./ wNorm
    push!(L.μ, μ)
    L.wallChanges += 1
    for s in L.evalSlots
        s.stage === :solved || continue
        s.stage = :assembled
        s.setup = nothing            # kept only while the slot is solved
    end
    return L
end

"""
    removeWallSource!(L, k)

Remove wall source k: its column of Ŵ and of every evaluation slot's fields,
keeping the others in order, and its magnitude. Neither a solve nor a stage
or label changes: the remaining fields stay those of the remaining sources.
Serial.
"""
function removeWallSource!(L::Lagrangian, k::Integer)::Lagrangian
    K = length(L.μ)
    1 <= k <= K || throw(BoundsError(L.μ, k))
    for M in Iterators.flatten(((L.Ŵ,), (s.Ŷ for s in L.evalSlots)))
        # The columns after k move left, read from a copy: the ranges overlap.
        k < K && (view(M, :, k:K-1) .= M[:, k+1:K])
        fill!(view(M, :, K), 0)
    end
    deleteat!(L.μ, k)
    L.wallChanges += 1
    # Without wall sources a slot has no fields' solve to report.
    K == 1 && foreach(s -> s.fields = nothing, L.evalSlots)
    return L
end

"""
    setWallMagnitudes!(L, μ)

Set the magnitudes of the K wall sources, each finite and nonnegative. Only μ
changes: the directions and the fields stay, so the pairings with
Y = Ŷ diag(μ) follow without a solve (the division of roles of developer
notes §1), and no stage or label changes. Serial.
"""
function setWallMagnitudes!(L::Lagrangian,
                            μ::AbstractVector{<:Real})::Lagrangian
    length(μ) == length(L.μ) || throw(DimensionMismatch(
        "$(length(μ)) magnitudes for $(length(L.μ)) wall sources"))
    all(m -> isfinite(m) && m >= 0, μ) || throw(ArgumentError(
        "magnitudes are finite and nonnegative"))
    copyto!(L.μ, μ)
    return L
end

"""
    accept!(L, evalSlot)

Make `evalSlot` the current evaluation slot. Only the index changes; nothing
is copied.
"""
function accept!(L::Lagrangian, evalSlot::Integer)::Lagrangian
    _evalSlot(L, evalSlot)
    L.current = evalSlot
    return L
end

"""
    embed(L, blockSizes, into; objective, families = [], multipliers = [],
          evalSlots = all, wallSources = all, wallCapacity, workspaces,
          solveMethod, eigenMethod, barrier)

The Lagrangian `L` in a larger layout, as when new moments enter as auxiliary
variables: block k of L becomes block `into[k]` of the layout `blockSizes`, as
for a quadratic ([`embed`](@ref)`(q, blockSizes, into)`). Carried over:

- the objective, placed; or `objective`, a quadratic on the new layout, in
  its stead;
- every family, its placement mapped through `into`, with its current
  representative, compressed constraint and fold;
- the multipliers of the evaluation slots `evalSlots`, indices of L's in the
  order of the new evaluation slots (repeats allowed, so one slot can seed
  several); L's current evaluation slot stays current when it is among them;
- the wall sources `wallSources`, indices of L's, each direction padded with
  zeros on the new blocks and kept to the last bit, with its magnitude, and
  room for `wallCapacity` sources (L's capacity by default, and at least the
  sources carried);
- the solve and eigenvalue methods and the number of workspaces, unless
  given;
- the barrier model's options, at the budget it has reached (a new model,
  which adopts the carried sources), unless `barrier` is given.

`families` are added after L's, placed by their own `into` on the new layout,
with `multipliers` their λ_f in every evaluation slot (their ν_f inactive).
The new evaluation slots start at their multipliers (stage `:multipliers`,
label `:unverified`): the quadratic is new, so nothing is assembled, solved
or checked, and the fields of the wall sources come with the first solve.
The element type and device are L's.
"""
function embed(L::Lagrangian{T, RealT}, blockSizes::AbstractVector{<:Integer},
               into::AbstractVector{<:Integer};
               objective::Quadratic = embed(L.objective, blockSizes, into),
               families::AbstractVector = ConstraintFamily[],
               multipliers::AbstractVector{<:Real} = RealT[],
               evalSlots::AbstractVector{<:Integer} = eachindex(L.evalSlots),
               wallSources::AbstractVector{<:Integer} = eachindex(L.μ),
               wallCapacity::Integer = max(size(L.Ŵ, 2), length(wallSources)),
               workspaces::Integer = length(L.workspaces),
               solveMethod::SolveMethod = L.solveMethod,
               eigenMethod::EigenMethod = L.eigenMethod,
               barrier::Union{Nothing, BarrierOptions} =
                   _carriedBarrier(L)
               )::Lagrangian where {T, RealT}
    old, layout = L.objective.layout, BlockLayout(blockSizes)
    F, Fnew = length(L.families), length(families)
    placed = length(into) == blockCount(old) && allunique(into) &&
             all(k -> 1 <= into[k] <= blockCount(layout) &&
                      layout.sizes[into[k]] == old.sizes[k], eachindex(into))
    placed || throw(DimensionMismatch(
        "into = $into does not place the blocks of sizes $(old.sizes) into " *
        "distinct blocks of sizes $(layout.sizes)"))
    objective.layout == layout || throw(DimensionMismatch(
        "the objective has block sizes $(objective.layout.sizes); the new " *
        "layout has $(layout.sizes)"))
    length(multipliers) == Fnew || throw(DimensionMismatch(
        "multipliers holds $(length(multipliers)) values for $Fnew new " *
        "families (one λ_f each)"))
    isempty(evalSlots) && throw(ArgumentError(
        "embed carries at least one evaluation slot"))
    foreach(k -> _evalSlot(L, k), evalSlots)
    all(k -> 1 <= k <= length(L.μ), wallSources) ||
        throw(BoundsError(L.μ, wallSources))
    wallCapacity >= length(wallSources) || throw(ArgumentError(
        "wallCapacity = $wallCapacity has no room for the " *
        "$(length(wallSources)) wall sources carried"))

    # L's families placed through `into`, each with its current
    # representative.
    carried = [ConstraintFamily(L.representatives[f], family.update!,
                                family.combine!, family.errors!, family.count,
                                collect(Int, into[L.into[f]]), family.label,
                                family.fixedColumns, family.crossPairings!)
               for (f, family) in enumerate(L.families)]
    λ = RealT.(multipliers)
    seed = L.evalSlots[first(evalSlots)].multipliers
    E = Lagrangian(objective, vcat(carried, collect(families));
                   multipliers = vcat(seed[1:F], λ),
                   evalSlots = length(evalSlots), workspaces, wallCapacity,
                   solveMethod, eigenMethod)
    # The folds, before the multipliers that use them.
    for f in 1:F
        L.compressed[f] === nothing || (E.compressed[f] = copy(L.compressed[f]))
        E.folded[f] = L.folded[f]
    end
    for (j, k) in enumerate(evalSlots)
        m = L.evalSlots[k].multipliers
        setMultipliers!(E, j, vcat(m[1:F], λ, m[F+1:2F], zeros(RealT, Fnew)))
    end
    E.current = something(findfirst(==(L.current), evalSlots), 1)
    # The unit directions, padded, not renormalized.
    for (j, k) in enumerate(wallSources)
        for b in eachindex(into)
            copyto!(view(E.Ŵ, blockRange(layout, into[b]), j),
                    view(L.Ŵ, blockRange(old, b), k))
        end
        push!(E.μ, L.μ[k])
    end
    E.wallChanges += 1
    barrier === nothing || setBarrier!(E, barrier)
    return E
end

# =============================================================================
# Helpers
# =============================================================================

function _evalSlot(L::Lagrangian, evalSlot::Integer)::_EvalSlot
    1 <= evalSlot <= length(L.evalSlots) ||
        throw(BoundsError(L.evalSlots, evalSlot))
    return L.evalSlots[evalSlot]
end

function _family(L::Lagrangian, f::Integer)::ConstraintFamily
    1 <= f <= length(L.families) || throw(BoundsError(L.families, f))
    return L.families[f]
end

# Every evaluation slot to the current evaluation slot's multipliers, back to
# :multipliers and :unverified, with no wall direction (it was found at other
# multipliers).
function _resetEvalSlots!(L::Lagrangian)::Nothing
    m = L.evalSlots[L.current].multipliers
    for s in L.evalSlots
        s.multipliers === m || copyto!(s.multipliers, m)
        _invalidate!(s)
    end
    return nothing
end

function _invalidate!(s::_EvalSlot)::_EvalSlot
    s.stage = :multipliers
    s.definiteness = :unverified
    # The wall direction, the last check, the Hessian's report and the setup
    # belong to the quadratic that is about to change.
    s.hasWall = false
    s.check = nothing
    s.hessian = nothing
    s.setup = nothing
    return s
end

# A new evaluation slot at the given multipliers: the structure of its sum
# (`_evalSlotStructure`) and its moment factor, with room for the wall
# sources, and storage of its own for the setup of its solves.
function _newEvalSlot(q₀::Quadratic{T}, families, representatives, into,
                      layout::BlockLayout, multipliers, wallCapacity::Integer,
                      like)::_EvalSlot where {T}
    copies, plan, quadratic =
        _evalSlotStructure(q₀, families, representatives, into, layout)
    zerosLike(dims...) = fill!(similar(like, T, dims...), 0)
    return _EvalSlot(multipliers, copies, quadratic, plan, zerosLike(q₀.n),
                     zerosLike(q₀.n, wallCapacity), zerosLike(q₀.n), false,
                     false, nothing, nothing, nothing, :unverified,
                     :multipliers,
                     Workspace(), nothing, nothing, 0)
end

# The structure of an evaluation slot's sum: copies of the families'
# structures (scalar constraints enter by their shared representative), the
# plan of the sum q₀ + Σ_f T_f (+ λ_f R_f for scalar constraints) with the
# fixed columns declared (all of q₀'s and of the scalar constraints', and the
# families' own), and a quadratic of that structure.
function _evalSlotStructure(q₀::Quadratic, families, representatives, into,
                            layout::BlockLayout
                            )::Tuple{Vector{Union{Nothing, Quadratic}},
                                     SumPlan, Quadratic}
    copies = _structureCopies(families, representatives)
    terms = Any[q₀]
    fixedColumns = Any[:all]
    for (f, family) in enumerate(families)
        push!(terms, place(something(copies[f], representatives[f]), into[f]))
        push!(fixedColumns, _isScalar(family) ? :all : family.fixedColumns)
    end
    plan = sumPlan(terms; blockSizes = layout.sizes, fixedColumns)
    return copies, plan, weightedSum(ones(length(terms)), plan)
end

# Copies of the families' representatives, as their compressed constraints or
# an evaluation slot's copies of their structures: nothing for a scalar
# constraint, which has neither.
function _structureCopies(families, representatives
                          )::Vector{Union{Nothing, Quadratic}}
    return Union{Nothing, Quadratic}[
        _isScalar(family) ? nothing : copy(R)
        for (family, R) in zip(families, representatives)]
end

# A family in the element type T: its representative converted (a copy, which
# the Lagrangian owns) and the data of the built-in structures' functions in
# T's precision, so that no update or point error mixes precisions (a Float64
# vector in a Float32 Lagrangian would run its broadcasts in Float64, slowly
# on a GPU). A caller's own functions are kept. A scalar constraint pairs its
# converted representative.
function _familyInEltype(::Type{T},
                         family::ConstraintFamily)::ConstraintFamily where {T}
    R = _asEltype(T, family.representative)
    errors! = _isScalar(family) ? _ScalarErrors(R) :
                                  _inPrecision(T, family.errors!)
    return ConstraintFamily(R, _inPrecision(T, family.update!),
                            family.combine!, errors!, family.count,
                            family.into, family.label, family.fixedColumns,
                            family.crossPairings!)
end

# A quadratic converted to the element type T (a copy; itself when it has
# it), its rule terms' parameters converted with it (the rules shared).
(_asEltype(::Type{T}, q::Quadratic{T})::Quadratic{T}) where {T} = copy(q)
function _asEltype(::Type{T}, q::Quadratic)::Quadratic{T} where {T}
    return Quadratic{T}(q.n; c = q.c, b = q.b,
                        D = q.offsets === nothing ? q.D : q.offsets,
                        lowRank = q.lowRank, blockSizes = q.layout.sizes,
                        couplings = q.couplings, labels = q.labels,
                        rules = q.rules, completeSquares = false)
end

# A family on the device of `like`, moved with adapt when it is elsewhere.
function _familyOnDeviceOf(like::AbstractArray,
                           family::ConstraintFamily)::ConstraintFamily
    array = _deviceArray(family.representative)
    (array === nothing || _sameDevice(array, like)) && return family
    return adapt(_adaptorOf(like), family)
end
