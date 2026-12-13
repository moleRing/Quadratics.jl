# Blocks of the variable, rule labels and pointwise couplings (developer
# notes §3). The types (BlockLayout, RuleUndefinedError, PointwiseCoupling)
# are in src/types.jl.
#
# The variable x splits into K blocks, one per optimization variable: the
# design variable and its auxiliaries. x, b and D stay flat arrays and the
# blocks are index ranges into them, xₖ = x[oₖ+1 : oₖ+nₖ], so everything that
# acts on the flat x (Lanczos, conjugate gradients, the GPU rules) needs no
# change. All of the block structure lives on the host.

# A label says whether block (k, l) of A has a rule part *in addition to* its
# stored parts (photonics needs D_p and a Green-function rule).
const _labelKinds = (:matrix, :rule)

# -----------------------------------------------------------------------------
# The layout
# -----------------------------------------------------------------------------

Base.:(==)(a::BlockLayout, b::BlockLayout)::Bool = a.sizes == b.sizes
Base.hash(layout::BlockLayout, h::UInt)::UInt =
    hash(layout.sizes, hash(:BlockLayout, h))
Base.show(io::IO, layout::BlockLayout)::Nothing =
    print(io, "BlockLayout(", layout.sizes, ")")

"""
    blockCount(q)
    blockCount(layout)

The number of blocks K.
"""
blockCount(layout::BlockLayout)::Int = length(layout.sizes)
blockCount(q::Quadratic)::Int = blockCount(q.layout)

"""
    blockRange(q, k)
    blockRange(layout, k)

The indices of block k in the flat x, `oₖ+1 : oₖ+nₖ`.
"""
function blockRange(layout::BlockLayout, k::Integer)::UnitRange{Int}
    1 <= k <= blockCount(layout) || throw(BoundsError(layout.sizes, k))
    return layout.offsets[k]+1:layout.offsets[k]+layout.sizes[k]
end
blockRange(q::Quadratic, k::Integer)::UnitRange{Int} = blockRange(q.layout, k)

"""
    blockView(X, q, k)
    blockView(X, layout, k)

A view of block k of a vector `X`, or of the rows of block k of a matrix `X`.
"""
blockView(X::AbstractVector, layout::BlockLayout, k::Integer)::AbstractVector =
    view(X, blockRange(layout, k))
blockView(X::AbstractMatrix, layout::BlockLayout, k::Integer)::AbstractMatrix =
    view(X, blockRange(layout, k), :)
blockView(X::AbstractVecOrMat, q::Quadratic, k::Integer)::AbstractVecOrMat =
    blockView(X, q.layout, k)

# -----------------------------------------------------------------------------
# Rule labels
# -----------------------------------------------------------------------------

function Base.showerror(io::IO, err::RuleUndefinedError)::Nothing
    print(io, "RuleUndefinedError: block (", err.k, ", ", err.l,
          ") is labelled :rule but has no rule term")
    isempty(err.operation) || print(io, " (in ", err.operation, ")")
    print(io, err.k == err.l ?
              ". Give the block's rule as `rules = RuleTerm(block, rule, ϑ)`" :
              ". A rule lives on one block; couple other blocks to its " *
              "ports instead (PointwiseCoupling with `ports`)")
    return nothing
end

# -----------------------------------------------------------------------------
# Pointwise couplings
# -----------------------------------------------------------------------------

"""
    PointwiseCoupling(k, l, rows, cols, ξ; ports = (1, 1))
    PointwiseCoupling(k, l, ξ; ports = (1, 1))   # the identity map, 1:n

Pointwise entries of A between two blocks k ≠ l, given by a one-to-one
(partial) index map: for each i,

    A[blockRange(k)[rows[i]], blockRange(l)[cols[i]]] = ξ[i],

and the mirrored entry is `conj(ξ[i])`, since A is Hermitian. `rows` and
`cols` are local indices into blocks k and l, each without repeats; `ξ` is a
vector on any device. Examples are an x ↔ y auxiliary pairing (the identity
map), the symmetric duplicates of lifting (entry j of block i with entry i of
block j) and idempotence (one entry of a block with one entry of x).

A coupling has rank up to its length, so it cannot go into the factored part;
many-to-one couplings are rules ([`RulePart`](@ref)). There are no couplings
inside a block: the pointwise part of block (k, k) is its diagonal. With
couplings, A's pointwise part is P = D + Ξ, which the solvers factor
(developer notes §5).

`ports` = (pₖ, pₗ) couples the ports of the two sides: port 1 is a block's
own coordinates, and port j ≥ 2 of a block with a [`PortRule`](@ref) is that
rule's output Lⱼx (its pixels), so that the entries above read
x_k[rows[i]]ᴴ ξ[i] (Lⱼx_l)[cols[i]] for pₗ = j: the coupling of a density to
the field G₀p of a polarization, for instance (developer notes §11). Only a
side with a port rule has ports beyond 1.

The pair of blocks is stored with k < l: a coupling given with k > l swaps
`rows` and `cols` (and the ports) and conjugates ξ. Couplings with equal
*patterns* `(k, l, rows, cols, ports)` merge, their values adding, in a
quadratic and in a [`weightedSum`](@ref). The constructor copies ξ, keeping
its device; placed in a quadratic, ξ takes the quadratic's element type and
the coupling gains the global indices of its gathers: ranges when both maps
are contiguous (as for the identity map), so that the gathers are strided
views, and device vectors otherwise.
"""
function PointwiseCoupling(k::Integer, l::Integer,
                           rows::AbstractVector{<:Integer},
                           cols::AbstractVector{<:Integer},
                           ξ::AbstractVector;
                           ports::Tuple{Integer, Integer} = (1, 1)
                           )::PointwiseCoupling
    k == l && throw(ArgumentError(
        "a coupling joins two different blocks; got k = l = $k " *
        "(the pointwise part of a block is its diagonal)"))
    (k >= 1 && l >= 1) || throw(ArgumentError(
        "blocks are numbered from 1; got ($k, $l)"))
    all(>=(1), ports) || throw(ArgumentError(
        "ports are numbered from 1; got $ports"))
    _checkCouplingMaps(rows, cols, length(ξ))
    T = float(eltype(ξ))
    values = _copyAs(T, ξ)
    k < l && return PointwiseCoupling{T, typeof(values), Nothing}(
        k, l, collect(Int, rows), collect(Int, cols), values, nothing,
        nothing, (Int(ports[1]), Int(ports[2])))
    values .= conj.(values)
    return PointwiseCoupling{T, typeof(values), Nothing}(
        l, k, collect(Int, cols), collect(Int, rows), values, nothing,
        nothing, (Int(ports[2]), Int(ports[1])))
end

PointwiseCoupling(k::Integer, l::Integer, ξ::AbstractVector;
                  ports::Tuple{Integer, Integer} = (1, 1)
                  )::PointwiseCoupling =
    PointwiseCoupling(k, l, 1:length(ξ), 1:length(ξ), ξ; ports)

(Base.eltype(::PointwiseCoupling{T})::Type{T}) where {T} = T
Base.length(x::PointwiseCoupling)::Int = length(x.rows)

Adapt.adapt_structure(to, x::PointwiseCoupling)::PointwiseCoupling =
    _coupling(x.k, x.l, x.rows, x.cols, adapt(to, x.ξ), adapt(to, x.globalRows),
              adapt(to, x.globalCols), x.ports)

# =============================================================================
# Helpers
# =============================================================================

# -----------------------------------------------------------------------------
# Layouts and labels
# -----------------------------------------------------------------------------

# The dimension n of a layout.
_dimension(layout::BlockLayout)::Int = sum(layout.sizes; init = 0)

# The default layout: one block, or none for n = 0.
_defaultSizes(n::Integer)::Vector{Int} = n == 0 ? Int[] : [Int(n)]

# The K × K label matrix: all :matrix by default; otherwise checked to be
# symmetric with entries :matrix or :rule, and copied.
function _checkLabels(labels, K::Integer)::Matrix{Symbol}
    labels === nothing && return fill(:matrix, K, K)
    labels isa AbstractMatrix || throw(ArgumentError(
        "labels must be a K × K matrix of Symbols"))
    size(labels) == (K, K) || throw(DimensionMismatch(
        "labels is $(size(labels, 1))×$(size(labels, 2)); " *
        "expected $K×$K, one entry per block pair"))
    for label in labels
        label in _labelKinds || throw(ArgumentError(
            "labels must be :matrix or :rule; got $(repr(label))"))
    end
    for k in 1:K, l in k+1:K
        labels[k, l] == labels[l, k] || throw(ArgumentError(
            "labels must be symmetric; block ($k, $l) is " *
            ":$(labels[k, l]) but ($l, $k) is :$(labels[l, k])"))
    end
    return Matrix{Symbol}(labels)
end

# -----------------------------------------------------------------------------
# Rows of supports
# -----------------------------------------------------------------------------
#
# A support is a sorted list of blocks. *Stacking* it lists the rows of its
# blocks in block order, which is how a factor group stores U_g. The helpers
# below relate the stackings of two supports; every block (1:K) stacks to the
# flat x. They run on the host and return index ranges, so that the device
# work is products and broadcasts on views.

_allBlocks(layout::BlockLayout)::UnitRange{Int} = 1:blockCount(layout)

# The number of rows of a support's stacking, Σₖ nₖ over its blocks.
_supportSize(layout::BlockLayout, support)::Int =
    sum(k -> layout.sizes[k], support; init = 0)

# Where each block of a support starts in its stacking (the number of rows
# before it, by block), and the stacking's number of rows; `sizes` gives the
# size of each block (a layout's sizes, or a dictionary).
function _stackingStarts(sizes, support)::Tuple{Dict{Int, Int}, Int}
    start = Dict{Int, Int}()
    rows = 0
    for k in support
        start[k] = rows
        rows += sizes[k]
    end
    return start, rows
end

# The rows that two supports `a` and `b` share, as pairs (rows in the stacking
# of a, rows in the stacking of b), one pair per maximal run of consecutive
# blocks present in both: blocks k and k + 1 in both supports are adjacent in
# both stackings. Two supports of every block share the single pair
# (1:n, 1:n).
function _sharedRuns(layout::BlockLayout, a, b)::_RangePairs
    runs = Tuple{UnitRange{Int}, UnitRange{Int}}[]
    i, j = 1, 1
    rowA, rowB = 0, 0        # the rows of a and b before blocks a[i] and b[j]
    previous = 0             # the last shared block
    while i <= length(a) && j <= length(b)
        k, l = a[i], b[j]
        if k < l
            rowA += layout.sizes[k]
            i += 1
        elseif l < k
            rowB += layout.sizes[l]
            j += 1
        else
            size = layout.sizes[k]
            if !isempty(runs) && k == previous + 1
                rowsA, rowsB = runs[end]
                runs[end] = (first(rowsA):last(rowsA)+size,
                             first(rowsB):last(rowsB)+size)
            else
                push!(runs, (rowA+1:rowA+size, rowB+1:rowB+size))
            end
            previous = k
            rowA += size
            rowB += size
            i += 1
            j += 1
        end
    end
    return runs
end

# The same against a range of blocks (every block, for the flat x, at every
# product of a group): the blocks of `a` in the range, which is not walked,
# so that the runs of a group on a few of K blocks cost as few steps.
function _sharedRuns(layout::BlockLayout, a,
                     b::AbstractUnitRange{<:Integer})::_RangePairs
    runs = Tuple{UnitRange{Int}, UnitRange{Int}}[]
    isempty(b) && return runs
    base = layout.offsets[first(b)]        # the rows before b's first block
    rowA = 0                               # the rows of a before block k
    previous = 0                           # the last shared block
    for k in a
        size = layout.sizes[k]
        if k in b
            rowB = layout.offsets[k] - base
            if !isempty(runs) && k == previous + 1
                rowsA, rowsB = runs[end]
                runs[end] = (first(rowsA):last(rowsA)+size,
                             first(rowsB):last(rowsB)+size)
            else
                push!(runs, (rowA+1:rowA+size, rowB+1:rowB+size))
            end
            previous = k
        end
        rowA += size
    end
    return runs
end

# Whether `runs` is the single pair covering all rows of both stackings, in
# which case an operation is the plain one on the whole arrays (the code path,
# and the rounding, of a quadratic with one block).
_coversAll(runs, rowsA, rowsB)::Bool =
    length(runs) == 1 && runs[1][1] == rowsA && runs[1][2] == rowsB

# The rows of a vector or a matrix: a view, or a copy (a gather).
_rowView(X::AbstractVector, rows)::AbstractVector = view(X, rows)
_rowView(X::AbstractMatrix, rows)::AbstractMatrix = view(X, rows, :)
_gather(X::AbstractVector, rows)::AbstractVector = X[rows]
_gather(X::AbstractMatrix, rows)::AbstractMatrix = X[rows, :]

# Rows to be read more than once, in contiguous storage: a view of a range, a
# gather of scattered rows, since every read through an index view is a
# scattered load (the pairs' eigendecompositions read D's rows twice: on the
# 43116 scattered pairs of random maps, 3.3 ms through views, 1.9 ms
# gathered).
_denseRows(X::AbstractVecOrMat, rows::AbstractUnitRange)::AbstractVecOrMat =
    _rowView(X, rows)
_denseRows(X::AbstractVecOrMat, rows)::AbstractVecOrMat = _gather(X, rows)

# The global indices of a support's stacking, on the host, in one pass.
function _globalRows(layout::BlockLayout, support)::Vector{Int}
    rows = Vector{Int}(undef, _supportSize(layout, support))
    start = 0
    for k in support
        size = layout.sizes[k]
        view(rows, start+1:start+size) .= blockRange(layout, k)
        start += size
    end
    return rows
end

# The rows of X (over the flat x) that a support stacks: X itself for every
# block, a view for one run, and a gather otherwise.
function _supportRows(X::AbstractVecOrMat, layout::BlockLayout,
                      support)::AbstractVecOrMat
    runs = _sharedRuns(layout, support, _allBlocks(layout))
    rows = _supportSize(layout, support)
    _coversAll(runs, 1:rows, axes(X, 1)) && return X
    length(runs) == 1 && return _rowView(X, runs[1][2])
    indices = _globalRows(layout, support)
    return _gather(X, indices)
end

# -----------------------------------------------------------------------------
# Couplings: checks and placement
# -----------------------------------------------------------------------------

function _checkCouplingMaps(rows, cols, values::Integer)::Nothing
    length(rows) == length(cols) == values || throw(DimensionMismatch(
        "a coupling has $(length(rows)) rows, $(length(cols)) columns " *
        "and $values values; they must match"))
    all(>=(1), rows) && all(>=(1), cols) || throw(ArgumentError(
        "coupling indices are numbered from 1"))
    _noRepeats(rows) || throw(ArgumentError(
        "the rows of a coupling must not repeat (the map is one-to-one)"))
    _noRepeats(cols) || throw(ArgumentError(
        "the columns of a coupling must not repeat (the map is one-to-one)"))
    return nothing
end

# Whether positive indices are distinct: one pass with a mask, where
# `allunique` hashes, which dominated building couplings of a million
# entries; indices spread far beyond their number (unchecked against a layout
# yet) are hashed after all.
function _noRepeats(indices)::Bool
    largest = maximum(indices; init = 0)
    largest > 4 * length(indices) + 64 && return allunique(indices)
    seen = falses(largest)
    for i in indices
        seen[i] && return false
        seen[i] = true
    end
    return true
end

# The pattern, on which couplings merge.
_pattern(x::PointwiseCoupling)::_CouplingPattern =
    (x.k, x.l, x.rows, x.cols, x.ports)

# Whether a coupling joins the blocks' own coordinates (ports 1 on both
# sides): a plain pointwise entry of A, applied by gathers and scatters. The
# others involve a rule's outputs and are applied with the rule (src/rules/).
_isPlain(x::PointwiseCoupling)::Bool = x.ports == (1, 1)

_coupling(k, l, rows, cols, ξ, globalRows, globalCols,
          ports)::PointwiseCoupling =
    PointwiseCoupling{eltype(ξ), typeof(ξ), typeof(globalRows)}(
        k, l, rows, cols, ξ, globalRows, globalCols, ports)

# A coupling placed in a quadratic on `layout`: checked against the layout,
# ξ copied as T, and the global indices on the device of ξ. Host patterns are
# copied too, so the quadratic owns them.
function _placeCoupling(::Type{T}, layout::BlockLayout,
                        x::PointwiseCoupling)::PointwiseCoupling{T} where {T}
    (x.k < x.l) || throw(ArgumentError(
        "a stored coupling has k < l; got ($(x.k), $(x.l))"))
    _checkCouplingMaps(x.rows, x.cols, length(x.ξ))
    K = blockCount(layout)
    x.l <= K || throw(ArgumentError(
        "a coupling joins blocks $(x.k) and $(x.l), but there are only " *
        "$K blocks"))
    for (indices, block, side) in ((x.rows, x.k, "rows"),
                                   (x.cols, x.l, "columns"))
        all(<=(layout.sizes[block]), indices) || throw(ArgumentError(
            "the $side of a coupling go up to $(maximum(indices)), beyond " *
            "block $block of size $(layout.sizes[block])"))
    end
    T <: Real && !all(isreal, x.ξ) && throw(ArgumentError(
        "a real quadratic needs real coupling values; use a complex " *
        "quadratic"))
    ξ = _copyAs(T, T <: Real ? real.(x.ξ) : x.ξ)
    return _coupling(x.k, x.l, copy(x.rows), copy(x.cols), ξ,
                     _globalIndices(layout, x.k, x.l, x.rows, x.cols, ξ)...,
                     x.ports)
end

# The global indices of a coupling's gathers on `layout`, on the device of ξ:
# ranges where they are contiguous, and device vectors otherwise (both when
# only one side is contiguous, so that the two have one type).
function _globalIndices(layout::BlockLayout, k::Integer, l::Integer,
                        rows::AbstractVector{Int}, cols::AbstractVector{Int},
                        ξ::AbstractVector)::Tuple
    rows, cols = layout.offsets[k] .+ rows, layout.offsets[l] .+ cols
    globalRows, globalCols = _indexSet(ξ, rows), _indexSet(ξ, cols)
    typeof(globalRows) == typeof(globalCols) && return globalRows, globalCols
    return _onDeviceOf(ξ, rows), _onDeviceOf(ξ, cols)
end
