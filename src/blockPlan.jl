# Block plans: how the direct methods split a quadratic's structure into
# chunks (developer notes §6, "Block plans"; the design is in
# docs/plans/blockDecomposition.md). The types are in src/types.jl.
#
# A plan is made once from the structure alone, like a SumPlan or a
# PointwiseStructure one level up: its nodes are the blocks and the factor
# groups. Two groups meet in the direct methods' bordered system only
# through the rows they share in the factor basis, the blocks of their
# closures; the plan lists those pairs once, so that the loops over pairs of
# groups run over them instead of over every pair. Blocks joined by a
# group's closure or by a coupling form the chunks, the connected components
# of the sharing graph. On the block path each chunk is a quadratic of its
# own, solved and checked by today's code with the whole quadratic's scales,
# in concurrent tasks, and the results compose: the solutions side by side
# (refined against the whole quadratic), the counts summed, λ_min the
# smallest of the chunks'.

"""
    blockPlan(q; path = :auto)

The [`BlockPlan`](@ref) of the quadratic `q`: from its structure alone (the
blocks, the factor groups' supports, the couplings' patterns), the pairs of
factor groups that share rows in the factor basis of the pointwise part,
and the chunks, the connected components of the blocks that the groups and
the couplings join (the blocks that neither joins form one chunk), each with
the path that the direct methods take on it. It stays valid for every
quadratic of the same structure (the same layout, supports and coupling
patterns, whatever the values): every multiplier point of a Lagrangian can
share one.

`path` is

- `:whole`: the whole quadratic as one chunk, the direct methods as they
  were before plans;
- `:blocks`: each chunk a quadratic of its own, made at each call from q's
  parts (sharing their arrays) and solved and checked with q's scales, the
  chunks in concurrent tasks; the solutions are refined and every
  certificate is computed against q (developer notes §6, "Block plans"). A
  quadratic of one chunk has nothing to split and takes `:whole`, and one
  with rule parts cannot take `:blocks` (refused);
- `:auto`: `:blocks` where there are several chunks and no rule parts,
  `:whole` otherwise.

Pass the plan to [`solve`](@ref), [`solve!`](@ref) and
[`definiteCheck`](@ref) as `plan`; a call without one makes one with
`:auto`. A plan is never replaced by the methods, and the methods are what
they are on any plan: the plan says how the structure splits, the method
what is computed and to which tolerances. The iterative methods ignore it.
"""
function blockPlan(q::Quadratic; path::Symbol = :auto)::BlockPlan
    path in (:auto, :whole, :blocks) || throw(ArgumentError(
        "path must be :auto, :whole or :blocks; got :$path"))
    path === :blocks && q.rules !== nothing && throw(ArgumentError(
        "a quadratic with rule parts cannot take the block path: its " *
        "chunks would need the rule's couplings across them; use :whole"))
    layout = q.layout
    supports = q.lowRank === nothing ? Vector{Int}[] :
               [_supportBlocks(layout, group.support) for group in q.lowRank]
    closures = q.pointwise === nothing ? supports :
               [closure.support for closure in q.pointwise.closures]
    pairs = _groupPairs(layout, closures)
    components = q.rules === nothing ? _blockComponents(q, closures) :
                 [collect(_allBlocks(layout))]
    chosen = path === :whole || length(components) == 1 ? :whole : :blocks
    chunks = chosen === :whole ?
             [_wholeChunk(q, supports)] :
             [_blockChunk(q, blocks, supports) for blocks in components]
    return BlockPlan(layout, supports, closures, pairs, chunks,
                     _chunkRuns(chunks))
end

Base.show(io::IO, plan::BlockPlan)::Nothing =
    print(io, "BlockPlan(", blockCount(plan.layout), " blocks, ",
          length(plan.supports), " groups, ", length(plan.pairs),
          " pairs, ", length(plan.chunks), " chunk",
          length(plan.chunks) == 1 ? "" : "s", " in ", length(plan.runs),
          " run", length(plan.runs) == 1 ? "" : "s", ": ",
          _isChunked(plan) ? "blocks" : "whole", ")")

# =============================================================================
# The block path: a direct solve's setup
# =============================================================================

# The setup of a direct solve by the chunks of `plan`: each chunk's quadratic
# and its setup at σ = 0 with the whole quadratic's scales, in a workspace of
# its own, the chunks in concurrent tasks. The count of negative eigenvalues
# is the sum of the chunks'. The status composes from theirs, since counts
# grow with the shift: with negative eigenvalues, a chunk that has some
# counts below −window, and the others count none there; without, every
# chunk counts below +window.
function _chunkedSetup(method::DirectSolve, q::Quadratic{T},
                       workspace::Workspace,
                       plan::BlockPlan)::_ChunkedSetup where {T}
    RealT = real(T)
    quadratics = _chunkQuadratics(q, plan)
    scales = _chunkScales(q, quadratics)
    workspaces = [_subWorkspace(workspace, (:chunk, c))
                  for c in eachindex(plan.chunks)]
    setups = _inRuns(plan) do c
        _directSetup(method, quadratics[c], workspaces[c],
                     blockPlan(quadratics[c]; path = :whole); scales)
    end
    negativeCount = sum(setup.negativeCount for setup in setups)
    statuses = [setup.status for setup in setups]
    status = !method.statusCounts ? :converged :
             negativeCount > 0 ?
             (any(==(:notConcave), statuses) ? :notConcave : :singular) :
             (any(==(:singular), statuses) ? :singular : :converged)
    return _ChunkedSetup{RealT}(plan, quadratics, setups, workspaces,
                                scales.normA, negativeCount, status)
end

# What _directSolve! reads of a chunked setup (src/solve.jl, `_setupNormA`
# and the others): the whole quadratic's ‖A‖, and from the chunks the
# largest backward error, the summed rank and the promoted element type; and
# the solve, chunk by chunk on the chunk's rows, in tasks.
_setupNormA(setup::_ChunkedSetup)::Real = setup.normA
_setupFactorizationError(setup::_ChunkedSetup)::Float64 =
    maximum(_setupFactorizationError, setup.setups; init = 0.0)
_setupCoreRank(setup::_ChunkedSetup)::Int =
    sum(_setupCoreRank, setup.setups; init = 0)
_setupInexact(setup::_ChunkedSetup)::Bool = false
_setupEltype(setup::_ChunkedSetup, E::AbstractArray)::Type =
    mapreduce(chunk -> _setupEltype(chunk, E), promote_type, setup.setups;
              init = eltype(E))

function _setupSolve!(X::AbstractMatrix, setup::_ChunkedSetup, q::Quadratic,
                      rhs::AbstractMatrix, offsets::Bool,
                      workspace::Workspace)::AbstractMatrix
    (; plan, quadratics, setups, workspaces) = setup
    _inRuns(plan) do c
        rows, chunkSetup, chunkWorkspace = plan.chunks[c].rows, setups[c],
                                           workspaces[c]
        chunkRhs = _scratch(chunkWorkspace, :chunkRhs, rhs, eltype(rhs),
                            length(rows), size(rhs, 2))
        chunkRhs .= view(rhs, rows, :)
        chunkX = _scratch(chunkWorkspace, :chunkSolution, chunkRhs,
                          _setupEltype(chunkSetup, chunkRhs), size(chunkRhs)...)
        _setupSolve!(chunkX, chunkSetup, quadratics[c], chunkRhs, offsets,
                     chunkWorkspace)
        view(X, rows, :) .= chunkX
        nothing
    end
    return X
end

# =============================================================================
# The block path: the definite checks
# =============================================================================

# InertiaCount by chunks: each count is the sum of the chunks' counts at the
# same shift, with the whole quadratic's window.
function _chunkedCheck(method::InertiaCount, q::Quadratic{T}, plan::BlockPlan,
                       rng::AbstractRNG,
                       workspace::Workspace)::EigenResult where {T}
    RealT = real(T)
    quadratics = _chunkQuadratics(q, plan)
    scales = _chunkScales(q, quadratics)
    # A workspace per chunk: the systems keep storage there.
    workspaces = [_subWorkspace(workspace, (:chunk, c))
                  for c in eachindex(quadratics)]
    systems = _inRuns(plan) do c
        _ShiftedSystems(quadratics[c], method, workspaces[c],
                        blockPlan(quadratics[c]; path = :whole); scales)
    end
    countBelow(σ)::Int = sum(_inRuns(c -> _countBelow(systems[c], σ), plan))
    factorizationError() = maximum(s -> s.factorizationError[], systems)
    coreRank() = sum(s -> max(s.coreRank[], 0), systems)
    if iszero(scales.dMax)               # A = 0: every eigenvalue is zero
        return EigenResult(nothing, nothing, NaN, :singular, 0, 0, 0,
                           factorizationError(), coreRank(),
                           (zero(RealT), zero(RealT)))
    end
    window = RealT(method.singularTolerance) * scales.dMax
    if countBelow(window) == 0
        counts, negativeCount = 1, 0
        status, bracket = :definite, (window, RealT(Inf))
    else
        negativeCount = countBelow(-window)
        counts = 2
        status, bracket = negativeCount > 0 ?
                          (:notConcave, (RealT(-Inf), -window)) :
                          (:singular, (-window, window))
    end
    return EigenResult(nothing, nothing, NaN, status, counts, 0,
                       negativeCount, factorizationError(), coreRank(),
                       bracket)
end

# DirectEigen by chunks: λ_min is the smallest of the chunks' λ_min, and the
# eigenvector that chunk's, zero elsewhere. Every chunk's initial bracket is
# found first; a chunk whose lower end lies above the smallest upper end
# cannot hold λ_min and is not bisected, only counted at 0 when its lower end
# does not already say its count there is zero. The others are checked as
# whole quadratics with the whole quadratic's scales, each from a random
# start of its own (drawn from `rng` in chunk order, so that the results do
# not depend on the tasks). The bracket is the smallest of the lower ends and
# of the upper ends, the residual is the whole quadratic's, and the counts
# and products add.
function _chunkedCheck(method::DirectEigen, q::Quadratic{T}, plan::BlockPlan,
                       rng::AbstractRNG,
                       workspace::Workspace)::EigenResult where {T}
    RealT = real(T)
    quadratics = _chunkQuadratics(q, plan)
    scales = _chunkScales(q, quadratics)
    seeds = rand(rng, UInt64, length(quadratics))
    workspaces = [_subWorkspace(workspace, (:chunk, c))
                  for c in eachindex(quadratics)]
    systems = _inRuns(plan) do c
        _ShiftedSystems(quadratics[c], method, workspaces[c],
                        blockPlan(quadratics[c]; path = :whole); scales)
    end
    brackets = _inRuns(c -> _initialBracket(systems[c]), plan)
    tolerance = RealT(method.tolerance)
    highest = minimum(last, brackets)
    margin = 2 * tolerance * max(abs(highest), scales.dMax)
    candidate = [first(bracket) <= highest + margin for bracket in brackets]
    step = tolerance * scales.dMax
    results = _inRuns(plan) do c
        candidate[c] &&
            return _definiteCheck(method, quadratics[c], nothing,
                                  Xoshiro(seeds[c]), workspaces[c],
                                  systems[c])
        # Not bisected: only its count at 0.
        first(brackets[c]) - step > 0 ? 0 : _countBelow(systems[c], zero(RealT))
    end
    checked = findall(candidate)
    best = checked[argmin([results[c].λ for c in checked])]
    chosen = results[best]
    w = fill!(similar(_prototype(q), eltype(chosen.w), q.n), 0)
    view(w, plan.chunks[best].rows) .= chosen.w
    lo = min(minimum(c -> results[c].bracket[1], checked),
             minimum(c -> first(brackets[c]), findall(!, candidate);
                     init = RealT(Inf)))
    hi = minimum(c -> results[c].bracket[2], checked)
    negativeCount = sum(c -> candidate[c] ? results[c].negativeCount :
                                            results[c], eachindex(results))
    status = all(c -> results[c].status === :converged, checked) ?
             :converged : :maxIterations
    residual = _eigenResidual(q, w, chosen.λ, scales.normA)
    return EigenResult(chosen.λ, w, residual, status,
                       sum(c -> results[c].iterations, checked),
                       sum(c -> results[c].products, checked), negativeCount,
                       maximum(s -> s.factorizationError[], systems),
                       sum(s -> max(s.coreRank[], 0), systems),
                       (RealT(lo), RealT(hi)))
end

# The initial bracket of a chunk's λ_min (`_bracket`), or for the trivial
# structures that DirectEigen takes apart (no factored part, no diagonal)
# the whole real line, so that such a chunk is always checked.
function _initialBracket(systems::_ShiftedSystems)::Tuple{Real, Real}
    RealT = real(eltype(systems.q))
    q = systems.q
    trivial = systems.fixed !== nothing &&
              (isempty(last(systems.fixed).Λhost) ||
               (q.couplings === nothing &&
                (q.D === nothing || !any(!iszero, q.D.diag))))
    trivial && return (RealT(-Inf), RealT(Inf))
    return _bracket(systems)
end

# =============================================================================
# Helpers
# =============================================================================

# Whether a plan splits its quadratic into chunks.
_isChunked(plan::BlockPlan)::Bool =
    length(plan.chunks) > 1 || first(plan.chunks).path === :blocks

# A support as a sorted list of blocks (`nothing`: every block).
_supportBlocks(layout::BlockLayout, support)::Vector{Int} =
    support === nothing ? collect(_allBlocks(layout)) : collect(support)

# The pairs (g, h), g ≤ h, of supports that share a block, sorted: through
# the lists of the supports on each block, so that the cost is the number of
# pairs that share a block (and the supports' sizes), not that of every pair.
function _groupPairs(layout::BlockLayout,
                     supports)::Vector{Tuple{Int, Int}}
    onBlock = [Int[] for _ in _allBlocks(layout)]
    for (g, support) in enumerate(supports), k in support
        push!(onBlock[k], g)                 # in increasing g on every block
    end
    pairs = Tuple{Int, Int}[]
    for groups in onBlock, (a, g) in enumerate(groups)
        for h in view(groups, a:length(groups))
            push!(pairs, (g, h))
        end
    end
    return unique!(sort!(pairs))
end

# The pairs of groups (anything with a field support) that share a block,
# for a call without a plan; none without groups.
_defaultPairs(layout::BlockLayout, ::Nothing)::Vector{Tuple{Int, Int}} =
    Tuple{Int, Int}[]
_defaultPairs(layout::BlockLayout, groups)::Vector{Tuple{Int, Int}} =
    _groupPairs(layout, [_supportBlocks(layout, group.support)
                         for group in groups])

# The connected components of the blocks that the groups' closures and the
# couplings join, each a sorted list of blocks, in the order of their first
# blocks; the blocks that neither joins form one component of their own
# (the first where they come first), since apart they would be chunks of
# a diagonal each.
function _blockComponents(q::Quadratic,
                          closures::Vector{Vector{Int}})::Vector{Vector{Int}}
    K = blockCount(q.layout)
    root = collect(1:K)
    function find(k::Int)::Int             # halving paths
        while root[k] != k
            root[k] = root[root[k]]
            k = root[k]
        end
        return k
    end
    function join(k::Int, l::Int)::Nothing # the smaller root survives
        a, b = find(k), find(l)
        root[max(a, b)] = min(a, b)
        return nothing
    end
    joined = falses(K)
    for closure in closures, k in closure
        joined[k] = true
        join(first(closure), k)
    end
    for x in something(q.couplings, ())
        joined[x.k] = joined[x.l] = true
        join(x.k, x.l)
    end
    loose = findall(!, joined)
    for k in loose
        join(first(loose), k)
    end
    roots = [find(k) for k in 1:K]
    return [findall(==(r), roots) for r in unique(roots)]
end

# The chunk of every block, for the path :whole.
_wholeChunk(q::Quadratic, supports)::_PlanChunk =
    _PlanChunk(collect(_allBlocks(q.layout)), collect(eachindex(supports)),
               q.couplings === nothing ? Int[] :
               collect(eachindex(q.couplings)),
               q.n, _chunkWork(q.n, q.lowRank === nothing ? 0 :
                                    sum(g -> size(g.U, 2), q.lowRank)),
               :whole, nothing, nothing)

# The chunk of the blocks `blocks` for the block path: its groups and
# couplings, and the template of its quadratic, made from q's parts on those
# blocks (the values are q's at the plan's making, and only the structure is
# used: its layout, labels and pointwise structure). The template's groups
# and couplings are q's in q's order, which the constructor keeps (checked).
function _blockChunk(q::Quadratic{T}, blocks::Vector{Int},
                     supports::Vector{Vector{Int}})::_PlanChunk where {T}
    layout = q.layout
    local₀ = zeros(Int, blockCount(layout))
    local₀[blocks] .= eachindex(blocks)
    groups = [g for (g, support) in enumerate(supports)
              if !isempty(support) && local₀[first(support)] > 0]
    couplings = q.couplings === nothing ? Int[] :
                [i for (i, x) in enumerate(q.couplings) if local₀[x.k] > 0]
    rows = _globalRows(layout, blocks)
    lowRank = isempty(groups) ? nothing :
              [LowRank{T}(_GivenParts(), q.lowRank[g].U, q.lowRank[g].β,
                          q.lowRank[g].C, local₀[supports[g]])
               for g in groups]
    pointwise = isempty(couplings) ? nothing :
                [PointwiseCoupling(local₀[x.k], local₀[x.l], x.rows, x.cols,
                                   x.ξ; ports = x.ports)
                 for x in q.couplings[couplings]]
    D = q.D === nothing ? nothing : Diagonal(q.D.diag[_indexSet(_prototype(q),
                                                                 rows)])
    template = Quadratic{T}(length(rows); D, lowRank,
                            blockSizes = layout.sizes[blocks],
                            couplings = pointwise, completeSquares = false)
    lowRank === nothing ||
        [group.support for group in template.lowRank] ==
        [group.support for group in lowRank] ||
        error("internal: a chunk's template reordered its groups")
    pointwise === nothing ||
        [(x.k, x.l, x.rows, x.cols) for x in template.couplings] ==
        [(x.k, x.l, x.rows, x.cols) for x in pointwise] ||
        error("internal: a chunk's template reordered its couplings")
    rank = isempty(groups) ? 0 : sum(g -> size(q.lowRank[g].U, 2), groups)
    return _PlanChunk(blocks, groups, couplings, length(rows),
                      _chunkWork(length(rows), rank), :blocks, template,
                      _indexSet(_prototype(q), rows))
end

# An estimate of a chunk's work in a direct call, in units of about a
# nanosecond: a pass over its coordinates for each column, the core's dense
# algebra, and the call's fixed cost (25 to 40 µs measured, developer notes
# §6, "Block plans").
_chunkWork(n::Integer, p::Integer)::Float64 =
    Float64(n) * (1 + p) + Float64(p + 1)^3 + 2.5e4

# The chunks in runs of consecutive chunks of about equal work, one run per
# concurrent task: as many as the threads allow, four per thread, while a
# run keeps at least `_RUN_WORK` of work (below about 0.15 ms a task does not
# pay for itself, measured by hand on 2026-12-11).
const _RUN_WORK = 1.5e5

function _chunkRuns(chunks::Vector{_PlanChunk})::Vector{UnitRange{Int}}
    total = sum(chunk -> chunk.work, chunks)
    count = clamp(floor(Int, total / _RUN_WORK), 1,
                  min(4 * Threads.nthreads(), length(chunks)))
    count == 1 && return [1:length(chunks)]
    ends = cumsum([chunk.work for chunk in chunks])
    bounds = [0; [searchsortedfirst(ends, total * r / count)
                  for r in 1:count-1]; length(chunks)]
    unique!(bounds)
    return [bounds[r]+1:bounds[r+1] for r in 1:length(bounds)-1]
end

# `work(c)` for every chunk c, the runs of the plan in concurrent tasks (or
# here, for one run), each run's chunks one after another; the results in
# chunk order. An exception in a task is rethrown as itself, so that a
# caller's catch (a singular system) sees it as it would without tasks.
function _inRuns(work, plan::BlockPlan)::Vector
    length(plan.runs) == 1 && return [work(c) for c in only(plan.runs)]
    tasks = [Threads.@spawn([work(c) for c in run]) for run in plan.runs]
    results = Vector{Any}(undef, length(plan.chunks))
    failure = nothing
    for (run, task) in zip(plan.runs, tasks)
        try
            results[run] .= fetch(task)
        catch err
            failure === nothing &&
                (failure = err isa TaskFailedException ?
                           err.task.exception : err)
        end
    end
    failure === nothing || throw(failure)
    return [result for result in results]
end

# The quadratic of each chunk of the plan at this call: the template's
# structure with q's values on the chunk, sharing q's arrays (the groups' U,
# β and C, the couplings' ξ) and gathering its diagonal. Without linear part,
# offsets or constant: the solves take their right-hand sides from q.
function _chunkQuadratics(q::Quadratic{T},
                          plan::BlockPlan)::Vector{Quadratic} where {T}
    RealT = real(T)
    quadratics = Vector{Quadratic}(undef, length(plan.chunks))
    for (c, chunk) in enumerate(plan.chunks)
        template = chunk.template
        D = q.D === nothing ? nothing : Diagonal(q.D.diag[chunk.rows])
        lowRank = template.lowRank === nothing ? nothing :
                  [LowRank{T}(_GivenParts(), q.lowRank[g].U, q.lowRank[g].β,
                              q.lowRank[g].C, planned.support)
                   for (g, planned) in zip(chunk.groups, template.lowRank)]
        couplings = template.couplings === nothing ? nothing :
                    [_coupling(planned.k, planned.l, planned.rows,
                               planned.cols, q.couplings[i].ξ,
                               planned.globalRows, planned.globalCols,
                               planned.ports)
                     for (i, planned) in zip(chunk.couplings,
                                             template.couplings)]
        quadratics[c] = Quadratic{T}(template, zero(RealT), nothing, D,
                                     lowRank, couplings, nothing, nothing)
    end
    return quadratics
end

# The whole quadratic's scales from its chunks', for every chunk's methods:
# normBound(q) = ‖P‖ + ‖C‖‖U‖² with ‖U‖² the largest of the chunks' (the
# Gram matrix of the stacked U is block diagonal over the chunks), the scale
# of D + Ξ, and d_max, as `_ShiftedSystems` and the compression take them.
function _chunkScales(q::Quadratic{T}, quadratics)::NamedTuple where {T}
    RealT = real(T)
    pointwiseNorm = _pointwiseNorm(q)
    normU² = zero(RealT)
    for chunk in quadratics
        chunk.lowRank === nothing && continue
        gram = _stackedGram(chunk.layout, chunk.lowRank)
        normU² = max(normU², RealT(last(hermitianEigen(gram)[1])))
    end
    normC = q.lowRank === nothing ? zero(RealT) : _coreNorm(q.lowRank, RealT)
    normA = _checkFinite(pointwiseNorm + normC * normU²)
    scale = q.pointwise === nothing ? zero(RealT) : pointwiseNorm
    dMax = pointwiseNorm > 0 ? pointwiseNorm : normA
    return (; normA, scale, dMax)
end

# The plan of q: the one given, checked against q's structure, or a new one.
function _planOf(q::Quadratic, plan::Union{Nothing, BlockPlan})::BlockPlan
    plan === nothing && return blockPlan(q)
    _checkPlan(plan, q)
    return plan
end

# A plan must have been made from a quadratic of q's structure: its layout,
# its groups' supports and closures, and its couplings' blocks.
function _checkPlan(plan::BlockPlan, q::Quadratic)::Nothing
    layout = q.layout
    groups = q.lowRank === nothing ? () : q.lowRank
    couplings = something(q.couplings, ())
    agrees = plan.layout.sizes == layout.sizes &&
             length(plan.supports) == length(groups) &&
             all(_supportBlocks(layout, group.support) == support
                 for (group, support) in zip(groups, plan.supports)) &&
             (q.pointwise === nothing ? plan.closures == plan.supports :
              all(closure.support == planned
                  for (closure, planned) in zip(q.pointwise.closures,
                                                plan.closures))) &&
             sum(chunk -> length(chunk.couplings), plan.chunks) ==
             length(couplings)
    agrees || throw(ArgumentError(
        "the block plan was made for a quadratic of another structure " *
        "(its layout, its factor groups' supports or its couplings); make " *
        "one for this quadratic with blockPlan(q)"))
    plan.chunks[1].path === :blocks && q.rules !== nothing &&
        throw(ArgumentError("a block plan's chunks cannot hold rule parts"))
    return nothing
end
