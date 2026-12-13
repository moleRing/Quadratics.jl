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
    # The components decide only between the paths, so :whole skips them.
    components = path === :whole ? nothing :
                 q.rules === nothing ? _blockComponents(q, closures) :
                 [collect(_allBlocks(layout))]
    chunks = components === nothing || length(components) == 1 ?
             [_wholeChunk(q, supports)] :
             _blockChunks(q, components, supports)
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
    quadratics, scales = _chunkQuadratics(q, plan)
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
    return _ChunkedSetup{RealT}(plan, quadratics, setups, workspaces, scales,
                                negativeCount, status)
end

# What _directSolve! reads of a chunked setup (src/solve/direct.jl,
# `_setupNormA` and the others): the whole quadratic's ‖A‖, and from the
# chunks the largest backward error, the summed rank and the promoted element
# type; and the solve, chunk by chunk on the chunk's rows, in tasks.
_setupNormA(setup::_ChunkedSetup)::Real = setup.scales.normA
_setupFactorizationError(setup::_ChunkedSetup)::Float64 =
    maximum(_setupFactorizationError, setup.setups; init = 0.0)
_setupCoreRank(setup::_ChunkedSetup)::Int =
    sum(_setupCoreRank, setup.setups; init = 0)
_setupInexact(setup::_ChunkedSetup)::Bool = false
_setupEltype(setup::_ChunkedSetup, E::AbstractArray)::Type =
    mapreduce(chunk -> _setupEltype(chunk, E), promote_type, setup.setups;
              init = eltype(E))

# What a Lagrangian's evaluation slot reads of a chunked setup (as of a
# setup, src/solve/direct.jl): the chunks' method, the largest of their
# backward errors at σ = 0, and for a direct check the setup itself, from
# whose chunks' systems the chunks' checks start (`_chunkedCheck`), where
# every chunk's compression is shared; its Hessian goes through
# `_energySums` and `_splitSolve!` (below).
_setupMethod(setup::_ChunkedSetup)::DirectSolve =
    _setupMethod(first(setup.setups))
_setupZeroShiftError(setup::_ChunkedSetup)::Float64 =
    maximum(_setupZeroShiftError, setup.setups; init = 0.0)
_setupCheckStart(setup::_ChunkedSetup, method,
                 workspace::Workspace)::Union{Nothing, _ChunkedSetup} =
    all(chunk -> _sharesCompression(chunk.systems, method), setup.setups) ?
    setup : nothing

function _setupSolve!(X::AbstractMatrix, setup::_ChunkedSetup, q::Quadratic,
                      rhs::AbstractMatrix, offsets::Bool,
                      workspace::Workspace)::AbstractMatrix
    (; plan, quadratics, setups, workspaces) = setup
    _inRuns(plan) do c
        rows, chunkSetup, chunkWorkspace = plan.chunks[c].rows, setups[c],
                                           workspaces[c]
        chunkRhs = _chunkRows(chunkWorkspace, :chunkRhs, rhs, rows)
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
# same shift, with the whole quadratic's window. A chunk with no eigenvalue
# below +window has none below −window either (counts grow with the shift),
# so each chunk counts below −window only where it counts some below
# +window, in one pass: a chunk's systems are built and used in its run,
# whose workspace the run's chunks share. `kept`, a chunked setup of q's
# (a Lagrangian's evaluation slot's, `_keptSystems`), gives the chunks'
# quadratics, the scales and the systems to start from (`_chunkSystems`).
function _chunkedCheck(method::InertiaCount, q::Quadratic{T}, plan::BlockPlan,
                       rng::AbstractRNG, workspace::Workspace,
                       kept::Union{Nothing, _ChunkedSetup} = nothing
                       )::EigenResult where {T}
    RealT = real(T)
    quadratics, scales = _chunkParts(q, plan, kept)
    window = RealT(method.singularTolerance) * scales.dMax
    runWorkspace = _runWorkspaces(plan, workspace)
    chunks = _inRuns(plan) do c
        systems = _chunkSystems(method, quadratics, scales, runWorkspace[c], c,
                                kept)
        # A = 0 counts nothing (below); a window of zero, asked with
        # singularTolerance = 0, still counts.
        above = iszero(scales.dMax) ? 0 : _countBelow(systems, window)
        below = above > 0 ? _countBelow(systems, -window) : 0
        (; above, below, error = systems.factorizationError[],
         rank = max(systems.coreRank[], 0))
    end
    factorizationError = maximum(chunk -> chunk.error, chunks)
    coreRank = sum(chunk -> chunk.rank, chunks)
    if iszero(scales.dMax)               # A = 0: every eigenvalue is zero
        return EigenResult(nothing, nothing, NaN, :singular, 0, 0, 0,
                           factorizationError, coreRank,
                           (zero(RealT), zero(RealT)))
    end
    if sum(chunk -> chunk.above, chunks) == 0
        counts, negativeCount = 1, 0
        status, bracket = :definite, (window, RealT(Inf))
    else
        negativeCount = sum(chunk -> chunk.below, chunks)
        counts = 2
        status, bracket = negativeCount > 0 ?
                          (:notConcave, (RealT(-Inf), -window)) :
                          (:singular, (-window, window))
    end
    return EigenResult(nothing, nothing, NaN, status, counts, 0,
                       negativeCount, factorizationError, coreRank, bracket)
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
# and products add. A chunk's systems are built in its run for each pass
# (the brackets, then the checks), so that the run's chunks share its
# workspace; from a kept setup's as for InertiaCount.
function _chunkedCheck(method::DirectEigen, q::Quadratic{T}, plan::BlockPlan,
                       rng::AbstractRNG, workspace::Workspace,
                       kept::Union{Nothing, _ChunkedSetup} = nothing
                       )::EigenResult where {T}
    RealT = real(T)
    quadratics, scales = _chunkParts(q, plan, kept)
    seeds = rand(rng, UInt64, length(quadratics))
    runWorkspace = _runWorkspaces(plan, workspace)
    systemsOf(c) = _chunkSystems(method, quadratics, scales, runWorkspace[c],
                                 c, kept)
    first₀ = _inRuns(plan) do c
        systems = systemsOf(c)
        (; bracket = _initialBracket(systems),
         error = systems.factorizationError[],
         rank = max(systems.coreRank[], 0))
    end
    brackets = [chunk.bracket for chunk in first₀]
    tolerance = RealT(method.tolerance)
    highest = minimum(last, brackets)
    margin = 2 * tolerance * max(abs(highest), scales.dMax)
    candidate = [first(bracket) <= highest + margin for bracket in brackets]
    step = tolerance * scales.dMax
    results = _inRuns(plan) do c
        !candidate[c] && first(brackets[c]) - step > 0 && return 0
        systems = systemsOf(c)
        candidate[c] ||                 # not bisected: only its count at 0
            return _countBelow(systems, zero(RealT))
        return _definiteCheck(method, quadratics[c], nothing,
                              Xoshiro(seeds[c]), runWorkspace[c], systems)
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
    factorizationError = max(maximum(chunk -> chunk.error, first₀),
                             maximum(c -> results[c].factorizationError,
                                     checked))
    coreRank = sum(c -> candidate[c] ? results[c].coreRank : first₀[c].rank,
                   eachindex(results))
    residual = _eigenResidual(q, w, chosen.λ, scales.normA)
    return EigenResult(chosen.λ, w, residual, status,
                       sum(c -> results[c].iterations, checked),
                       sum(c -> results[c].products, checked), negativeCount,
                       factorizationError, coreRank, (RealT(lo), RealT(hi)))
end

# =============================================================================
# The block path: a Lagrangian's evaluation slots
# =============================================================================

# What a Lagrangian's evaluation slot solves with its chunked setup
# (src/qcqp/evalSlots.jl), chunk by chunk on the chunk's rows, in tasks: A⁻¹C
# by the energy split's bordered system (`_splitSolve!`), and the sums of the
# Hessian's energies (`_energySums`). A is block diagonal over the chunks,
# so the solve of a column is its chunks' side by side, and GᴴA⁻¹G the sum of
# the chunks' G_cᴴA_c⁻¹G_c, added in chunk order so that the results do not
# depend on the tasks. Each chunk's rows of C or G are copied into its run's
# workspace (`_runWorkspaces`), and C and G are not changed. A chunk's sums
# cover only the indices whose columns are not zero on its rows (a family's
# terms lie on the family's blocks), since the others add exactly nothing:
# a family per chunk makes each chunk's part of the Hessian one entry, where
# the whole m × m on every chunk would cost the number of chunks times m².
function _splitSolve!(Z::AbstractMatrix, setup::_ChunkedSetup, q::Quadratic,
                      C::AbstractMatrix, workspace::Workspace;
                      overwrite::Bool = false)::AbstractMatrix
    (; plan, quadratics, setups) = setup
    runWorkspace = _runWorkspaces(plan, workspace)
    _inRuns(plan) do c
        rows, chunkWorkspace = plan.chunks[c].rows, runWorkspace[c]
        chunkC = _chunkRows(chunkWorkspace, :splitRows, C, rows)
        chunkZ = _scratch(chunkWorkspace, :splitSolution, chunkC, eltype(Z),
                          size(chunkC)...)
        _splitSolve!(chunkZ, setups[c], quadratics[c], chunkC, chunkWorkspace;
                     overwrite = true)
        view(Z, rows, :) .= chunkZ
        nothing
    end
    return Z
end

function _energySums(setup::_ChunkedSetup, q::Quadratic{T}, G::AbstractMatrix,
                     m::Integer, K::Integer,
                     workspace::Workspace)::NamedTuple where {T}
    RealT = real(T)
    (; plan, quadratics, setups) = setup
    runWorkspace = _runWorkspaces(plan, workspace)
    parts = _inRuns(plan) do c
        chunkWorkspace = runWorkspace[c]
        chunkG = _chunkRows(chunkWorkspace, :hessianRows, G,
                            plan.chunks[c].rows)
        nonzero = vec(Array(any(!iszero, chunkG; dims = 1)))
        active = [i for i in 1:m if any(nonzero[k*m+i] for k in 0:K)]
        isempty(active) && return (; active, sums = nothing)
        columns = [k*m + i for k in 0:K for i in active]
        selected = _scratch(chunkWorkspace, :hessianColumns, chunkG,
                            eltype(chunkG), size(chunkG, 1), length(columns))
        selected .= view(chunkG, :, _indexSet(chunkG, columns))
        return (; active, sums = _energySums(setups[c], quadratics[c],
                                             selected, length(active), K,
                                             chunkWorkspace))
    end
    Hm = zeros(RealT, m, m)
    signed, magnitude = zeros(RealT, m), zeros(RealT, m)
    for part in parts                       # in chunk order
        part.sums === nothing && continue
        (; active, sums) = part
        view(Hm, active, active) .+= sums.Hm
        view(signed, active) .+= sums.signed
        view(magnitude, active) .+= sums.magnitude
    end
    return (; Hm, signed, magnitude)
end

# The chunks' quadratics and the whole quadratic's scales: made at this call
# (`_chunkQuadratics`), or those of a chunked setup of q's kept since (by a
# Lagrangian's evaluation slot, while q stays as it was).
_chunkParts(q::Quadratic, plan::BlockPlan, ::Nothing)::Tuple =
    _chunkQuadratics(q, plan)
_chunkParts(q::Quadratic, plan::BlockPlan, kept::_ChunkedSetup)::Tuple =
    (kept.quadratics, kept.scales)

# Chunk c's shifted systems for `method` in `workspace`: new, with the whole
# quadratic's scales, or from the kept setup's chunk, sharing what the
# systems of a later call share with an earlier one's
# (`_ShiftedSystems(systems, method, workspace)`), with the same results bit
# for bit.
_chunkSystems(method, quadratics, scales, workspace::Workspace, c::Integer,
              ::Nothing)::_ShiftedSystems =
    _ShiftedSystems(quadratics[c], method, workspace,
                    blockPlan(quadratics[c]; path = :whole); scales)
_chunkSystems(method, quadratics, scales, workspace::Workspace, c::Integer,
              kept::_ChunkedSetup)::_ShiftedSystems =
    _ShiftedSystems(kept.setups[c].systems, method, workspace)

# The workspace of each chunk's run, made here (a workspace's table is not
# for concurrent tasks to add to): each run's chunks share one, one after
# another, where what a chunk keeps there is not needed after it.
function _runWorkspaces(plan::BlockPlan,
                        workspace::Workspace)::Vector{Workspace}
    byRun = [_subWorkspace(workspace, (:chunkRun, r))
             for r in eachindex(plan.runs)]
    return [byRun[r] for (r, run) in enumerate(plan.runs) for _ in run]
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

# The rows `rows` of A (a chunk's, as a device index set) in workspace
# storage under `role`.
function _chunkRows(workspace::Workspace, role, A::AbstractMatrix,
                    rows)::AbstractMatrix
    out = _scratch(workspace, role, A, eltype(A), length(rows), size(A, 2))
    out .= view(A, rows, :)
    return out
end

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
    # Each component's blocks, in one pass over them.
    position = zeros(Int, K)                 # each root's component
    components = Vector{Int}[]
    for k in 1:K
        r = find(k)
        position[r] == 0 && (push!(components, Int[]);
                             position[r] = length(components))
        push!(components[position[r]], k)
    end
    return components
end

# The chunk of every block, for the path :whole.
_wholeChunk(q::Quadratic, supports)::_PlanChunk =
    _PlanChunk(collect(_allBlocks(q.layout)), collect(eachindex(supports)),
               q.couplings === nothing ? Int[] :
               collect(eachindex(q.couplings)),
               _chunkWork(q.n, q.lowRank === nothing ? 0 :
                                    sum(g -> size(g.U, 2), q.lowRank)),
               :whole, nothing, nothing)

# The chunks of the components for the block path: each block's place in
# its component, and the groups and couplings of each component, in one pass
# over each, so that a chunk costs its own size and not the whole's.
function _blockChunks(q::Quadratic, components::Vector{Vector{Int}},
                      supports::Vector{Vector{Int}})::Vector{_PlanChunk}
    K = blockCount(q.layout)
    component = zeros(Int, K)                # each block's component
    local₀ = zeros(Int, K)                   # and its place in it
    for (c, blocks) in enumerate(components)
        component[blocks] .= c
        local₀[blocks] .= eachindex(blocks)
    end
    groups = [Int[] for _ in components]     # in increasing g, as couplings
    for (g, support) in enumerate(supports)
        isempty(support) || push!(groups[component[first(support)]], g)
    end
    couplings = [Int[] for _ in components]
    for (i, x) in enumerate(something(q.couplings, ()))
        push!(couplings[component[x.k]], i)
    end
    return [_blockChunk(q, blocks, groups[c], couplings[c], local₀, supports)
            for (c, blocks) in enumerate(components)]
end

# The chunk of the blocks `blocks` for the block path, with its groups and
# couplings and each block's place in its component (`local₀`): the
# template of its quadratic, made from q's parts on those blocks (the values
# are q's at the plan's making, and only the structure is used: its layout,
# labels and pointwise structure). The template's groups and couplings are
# q's in q's order, which the constructor keeps (checked).
function _blockChunk(q::Quadratic{T}, blocks::Vector{Int},
                     groups::Vector{Int}, couplings::Vector{Int},
                     local₀::Vector{Int},
                     supports::Vector{Vector{Int}})::_PlanChunk where {T}
    layout = q.layout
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
    return _PlanChunk(blocks, groups, couplings,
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

# The quadratic of each chunk of the plan at this call, in the plan's runs,
# and the whole quadratic's scales from them (`_chunkScales`).
function _chunkQuadratics(q::Quadratic, plan::BlockPlan)::Tuple
    pointwiseNorm = _pointwiseNorm(q)
    made = _inRuns(plan) do c
        chunk = _chunkQuadratic(q, plan.chunks[c])
        (chunk, _factoredNorm(chunk))
    end
    quadratics = Quadratic[first(made_c) for made_c in made]
    return quadratics, _chunkScales(q, pointwiseNorm,
                                    [last(made_c) for made_c in made])
end

# The quadratic of a chunk at this call: the template's structure with q's
# values on the chunk, sharing q's arrays (the groups' U, β and C, the
# couplings' ξ) and gathering its diagonal. Without linear part, offsets or
# constant: the solves take their right-hand sides from q.
function _chunkQuadratic(q::Quadratic{T},
                         chunk::_PlanChunk)::Quadratic where {T}
    template = chunk.template
    D = q.D === nothing ? nothing : Diagonal(q.D.diag[chunk.rows])
    lowRank = template.lowRank === nothing ? nothing :
              [LowRank{T}(_GivenParts(), q.lowRank[g].U, q.lowRank[g].β,
                          q.lowRank[g].C, planned.support)
               for (g, planned) in zip(chunk.groups, template.lowRank)]
    couplings = template.couplings === nothing ? nothing :
                [_coupling(planned.k, planned.l, planned.rows, planned.cols,
                           q.couplings[i].ξ, planned.globalRows,
                           planned.globalCols, planned.ports)
                 for (i, planned) in zip(chunk.couplings, template.couplings)]
    return Quadratic{T}(template, zero(real(T)), nothing, D, lowRank,
                        couplings, nothing, nothing)
end

# The whole quadratic's scales from its chunks' factored norms, for every
# chunk's methods: normBound(q) = ‖P‖ + ‖U|C|Uᴴ‖ with ‖U|C|Uᴴ‖ the largest of
# the chunks' (the Gram matrix of the stacked U and the cores' S are block
# diagonal over the chunks), the scale of D + Ξ, and d_max, as
# `_ShiftedSystems` and the compression take them.
function _chunkScales(q::Quadratic{T}, pointwiseNorm::Real,
                      factoredNorms)::NamedTuple where {T}
    RealT = real(T)
    factored = maximum(factoredNorms; init = zero(RealT))
    normA = _checkFinite(pointwiseNorm + factored)
    scale = q.pointwise === nothing ? zero(RealT) : RealT(pointwiseNorm)
    dMax = pointwiseNorm > 0 ? RealT(pointwiseNorm) : factored
    return (; normA, scale, dMax)
end

# The plan of q: the one given, checked against q's structure, or a new one.
function _planOf(q::Quadratic, plan::Union{Nothing, BlockPlan})::BlockPlan
    plan === nothing && return blockPlan(q)
    _checkPlan(plan, q)
    return plan
end

# A plan must have been made from a quadratic of q's structure: its layout,
# its groups' supports and closures, and its couplings' patterns (their
# blocks, coordinates and ports).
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
             length(couplings) &&
             all(chunk -> _couplingsAgree(chunk, couplings), plan.chunks)
    agrees || throw(ArgumentError(
        "the block plan was made for a quadratic of another structure " *
        "(its layout, its factor groups' supports or its couplings); make " *
        "one for this quadratic with blockPlan(q)"))
    plan.chunks[1].path === :blocks && q.rules !== nothing &&
        throw(ArgumentError("a block plan's chunks cannot hold rule parts"))
    return nothing
end

# Whether q's couplings are those a chunk's template was made from, on the
# same blocks, coordinates and ports: a chunk applies its template's pattern
# to q's values (`_chunkQuadratic`), so a coupling moved since the plan was
# made would be applied where the plan put it, a wrong A and a false
# certificate.
function _couplingsAgree(chunk::_PlanChunk, couplings)::Bool
    template = chunk.template
    (template === nothing || template.couplings === nothing) && return true
    return all((chunk.blocks[planned.k], chunk.blocks[planned.l],
                planned.rows, planned.cols, planned.ports) ==
               (couplings[i].k, couplings[i].l, couplings[i].rows,
                couplings[i].cols, couplings[i].ports)
               for (i, planned) in zip(chunk.couplings, template.couplings))
end
