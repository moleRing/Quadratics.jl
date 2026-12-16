# Rule terms in a quadratic, and how they meet its other parts (developer
# notes §11): built with the quadratic, from the patterns alone. The types
# (RuleTerm, _RuleStructure) are in src/types.jl.
#
# The blocks with rules are the rule side, the others the package side. A
# coupling between two package blocks belongs to the package's pointwise part
# P (src/pointwise.jl), a coupling between a package block and a rule block
# (on any port of the rule) is eliminated into the rule's parameter, and a
# coupling between two rule blocks does not compose. Eliminating a package
# component updates the rule at the pixels it touches: per pixel when the
# component touches one pixel of one rule, through the ports it touches
# there, which is what a parameter absorbs (`absorbsPorts`).

# =============================================================================
# Rule terms
# =============================================================================

# The rule terms of a new quadratic, checked against the layout and
# converted: at most one per block, each parameter of its block's size and of
# the kind its rule takes, copied in the quadratic's element type on the
# device of `like`. Returns nothing or the terms sorted by block. In a mixed
# quadratic a block's size is its coordinates, a complex block's parameter
# is stored in Complex{T} (a port parameter: the eliminations write complex
# blocks into it), a real block takes a real rule, and an improper
# parameter belongs to a complex block (developer notes §3 and §11).
function _resolveRules(::Type{T}, layout::BlockLayout, rules,
                       like)::Union{Nothing, Vector{<:RuleTerm}} where {T}
    rules === nothing && return nothing
    terms = rules isa RuleTerm ? [rules] : rules
    (terms isa AbstractVector && all(term -> term isa RuleTerm, terms)) ||
        throw(ArgumentError(
            "rules must be a RuleTerm, a vector of them, or nothing"))
    isempty(terms) && return nothing
    K = blockCount(layout)
    blocks = [term.block for term in terms]
    outside = findfirst(b -> !(1 <= b <= K), blocks)
    outside === nothing || throw(ArgumentError(
        "a rule term is on block $(blocks[outside]), but there are $K blocks"))
    allunique(blocks) || throw(ArgumentError(
        "at most one rule term per block; combine the rules of one block " *
        "into one rule"))
    resolved = map(terms) do term
        mixed = isMixed(layout)
        m = mixed ? blockSize(layout, term.block) : layout.sizes[term.block]
        parameterSize(term.ϑ) == m || throw(DimensionMismatch(
            "the rule term on block $(term.block) has a parameter of size " *
            "$(parameterSize(term.ϑ)); the block has size $m"))
        complexBlock = _isComplexBlock(layout, term.block)
        if mixed
            complexBlock || _ruleEltype(term.rule) <: Real ||
                throw(ArgumentError(
                    "block $(term.block) is real and needs a real rule"))
        else
            T <: Real && _ruleEltype(term.rule) <: Complex &&
                throw(ArgumentError(
                    "a real quadratic needs a real rule; use a complex " *
                    "quadratic"))
        end
        term.ϑ isa ImproperParameter && !complexBlock && throw(ArgumentError(
            "an ImproperParameter belongs to a complex block of a mixed " *
            "quadratic, whose operator is real-linear; block " *
            "$(term.block) is not one"))
        _checkParameterKind(term.rule, _properPart(term.ϑ))
        _checkImproperPorts(term.rule, term.ϑ)
        RuleTerm(term.block, term.rule,
                 _parameterAs(complexBlock ? complex(T) : T, term.ϑ, like))
    end
    return sort(resolved; by = term -> term.block)
end

# An improper part over the rule's ports (empty for none).
_checkImproperPorts(rule::RulePart, ϑ)::Nothing = nothing
function _checkImproperPorts(rule::RulePart, ϑ::ImproperParameter)::Nothing
    isempty(ϑ.K) || size(ϑ.K, 2) == portCount(rule) ||
        throw(DimensionMismatch(
            "the rule has $(portCount(rule)) ports, but the improper part is " *
            "over $(size(ϑ.K, 2))"))
    return nothing
end

# The parameter kind a built-in rule takes: an operator rule a
# DiagonalParameter, a port rule a PortParameter with one block entry per
# pair of its ports. Any other rule takes what it defines applyRule! for.
_checkParameterKind(rule::RulePart, ϑ)::Nothing = nothing
function _checkParameterKind(rule::OperatorRule, ϑ)::Nothing
    ϑ isa DiagonalParameter || throw(ArgumentError(
        "an OperatorRule takes a DiagonalParameter; got a " *
        "$(nameof(typeof(ϑ)))"))
    return nothing
end
function _checkParameterKind(rule::PortRule, ϑ)::Nothing
    ϑ isa PortParameter || throw(ArgumentError(
        "a PortRule takes a PortParameter; got a $(nameof(typeof(ϑ)))"))
    size(ϑ.blocks, 2) == portCount(rule) || throw(DimensionMismatch(
        "the rule has $(portCount(rule)) ports, but its PortParameter's " *
        "blocks are $(size(ϑ.blocks, 2)) × $(size(ϑ.blocks, 2))"))
    return nothing
end

# Ports beyond 1 only where a rule has them: on a block with a rule of at
# least that many ports.
function _checkPorts(layout::BlockLayout, couplings, rules)::Nothing
    couplings === nothing && return nothing
    portsOf = zeros(Int, blockCount(layout))
    portsOf .= 1
    foreach(term -> (portsOf[term.block] = portCount(term.rule)),
            something(rules, ()))
    for x in couplings, (block, port) in ((x.k, x.ports[1]),
                                          (x.l, x.ports[2]))
        port <= portsOf[block] || throw(ArgumentError(
            "a coupling uses port $port of block $block, which has " *
            (portsOf[block] == 1 ? "no rule with ports" :
                                   "a rule with $(portsOf[block]) ports") *
            " (port 1 is the block itself; see PortRule)"))
    end
    return nothing
end

# =============================================================================
# How the rules meet the other parts
# =============================================================================

# The structure of a quadratic's rule terms among its couplings (see
# _RuleStructure, src/types.jl). `like` is a device array for the index
# arrays. A realified rule's pixel is a coordinate on two rows, its
# realification's (`_ruleRealFic`), and a component that touches both touches
# one pixel;
# `pairedRows` (a realification's: developer notes §11, "Properness is
# structural") marks the rows whose component is proper with its pivots
# paired, nothing for none.
function _ruleStructure(layout::BlockLayout, couplings, rules, like;
                        pairedRows = nothing)::_RuleStructure
    n = _dimension(layout)
    ruleOf = zeros(Int, blockCount(layout))
    foreach(((r, term),) -> (ruleOf[term.block] = r), enumerate(rules))
    packageCouplings = Int[]
    ruleCouplings = NTuple{4, Int}[]
    problems = String[]
    for (c, x) in enumerate(something(couplings, ()))
        rk, rl = ruleOf[x.k], ruleOf[x.l]
        if rk == 0 && rl == 0
            push!(packageCouplings, c)
        elseif rk > 0 && rl > 0
            push!(problems, "a coupling joins the rule blocks $(x.k) and " *
                            "$(x.l) (rule–rule couplings do not compose)")
        else                    # (coupling, rule, its port, the package side)
            push!(ruleCouplings, rk > 0 ? (c, rk, x.ports[1], x.l) :
                                          (c, rl, x.ports[2], x.k))
        end
    end

    # The package's components, named by their smallest coordinate (an
    # uncoupled coordinate by itself).
    entryRows = [layout.offsets[couplings[c].k] .+ couplings[c].rows
                 for c in packageCouplings]
    entryCols = [layout.offsets[couplings[c].l] .+ couplings[c].cols
                 for c in packageCouplings]
    root = _componentRoots(n, entryRows, entryCols)
    componentOf(i)::Int = root[i] > 0 ? root[i] : i

    # What each component touches: one (rule, pixel), and the rule's ports
    # there (port rows for a realified rule), and the realification's row
    # of each rule coupling's rows (one per coupling, as the realification
    # splits them).
    touch = Dict{Int, Tuple{Int, Int}}()
    portsOf = Dict{Int, Vector{Int}}()
    realFicOf = Int[]
    for (c, r, port, block) in ruleCouplings
        x = couplings[c]
        local₀, ruleRows = x.k == block ? (x.rows, x.cols) : (x.cols, x.rows)
        realFic = _ruleRealFic(rules[r].rule)
        realFicRow = isempty(ruleRows) ? 1 :
                     (first(ruleRows) - 1) % realFic + 1
        all(row -> (row - 1) % realFic + 1 == realFicRow, ruleRows) ||
            push!(problems, "a coupling reaches both rows of a pixel of " *
                            "the realified rule on block " *
                            "$(rules[r].block)")
        push!(realFicOf, realFicRow)
        for (i, row) in zip(local₀, ruleRows)
            pixel = (row - 1) ÷ realFic + 1
            component = componentOf(layout.offsets[block] + i)
            existing = get!(touch, component, (r, pixel))
            existing == (r, pixel) || push!(problems,
                "a component of the pointwise part touches " *
                (existing[1] == r ? "pixels $(existing[2]) and $pixel of " *
                                    "the rule on block $(rules[r].block)" :
                                    "the rules on blocks " *
                                    "$(rules[existing[1]].block) and " *
                                    "$(rules[r].block)") *
                " (only per-pixel eliminations compose)")
            push!(get!(portsOf, component, Int[]),
                  realFic * (port - 1) + realFicRow)
        end
    end

    # Per rule: the coordinates of the components at each pixel, the pixel
    # of each coordinate, the pairs of ports (port rows) that receive
    # updates, and a realified rule's proper pixels.
    TI = typeof(_onDeviceOf(like, Int[]))
    TM = typeof(_onDeviceOf(like, zeros(Int, 0, 0)))
    TB = typeof(_onDeviceOf(like, Bool[]))
    pixelOf, touching = TI[], TM[]
    portPairs = Vector{Tuple{Int, Int}}[]
    properPixels = Union{Nothing, TB}[]
    for (r, term) in enumerate(rules)
        realFic = _ruleRealFic(term.rule)
        m = layout.sizes[term.block] ÷ realFic
        lists = [Int[] for _ in 1:m]
        pixels = fill(m + 1, n)
        proper = trues(m)
        for i in 1:n
            ruleOf[_blockOf(layout, i)] == 0 || continue
            spot = get(touch, componentOf(i), nothing)
            (spot === nothing || spot[1] != r) && continue
            push!(lists[spot[2]], i)
            pixels[i] = spot[2]
            (pairedRows === nothing || !pairedRows[i]) &&
                (proper[spot[2]] = false)
        end
        width = maximum(length, lists; init = 0)
        matrix = fill(n + 1, m, width)
        for (pixel, list) in enumerate(lists), (w, i) in enumerate(list)
            matrix[pixel, w] = i
        end
        pairs = Tuple{Int, Int}[]
        for (component, ports) in portsOf
            touch[component][1] == r || continue
            set = Tuple(sort!(unique(ports)))
            portSet = Tuple(sort!(unique([_portOf(J, realFic)
                                          for J in set])))
            absorbsPorts(term.ϑ, portSet) || push!(problems,
                "the parameter of the rule on block $(term.block) " *
                "($(nameof(typeof(term.ϑ)))) cannot absorb couplings on " *
                "the ports $portSet at one pixel")
            for (a, j) in enumerate(set), l in set[a:end]
                push!(pairs, (j, l))
            end
        end
        push!(pixelOf, _onDeviceOf(like, pixels))
        push!(touching, _onDeviceOf(like, matrix))
        push!(portPairs, sort!(unique(pairs)))
        push!(properPixels, realFic == 1 ? nothing :
                            _onDeviceOf(like, collect(proper)))
    end
    indices = Tuple{_Indices{TI}, _Indices{TI}}[
        (x = couplings[c];
         (packageSide, pixels) = x.k == block ?
             (layout.offsets[x.k] .+ x.rows, x.cols) :
             (layout.offsets[x.l] .+ x.cols, x.rows);
         (_indexSet(like, packageSide), _indexSet(like, pixels)))
        for (c, _, _, block) in ruleCouplings]
    # The couplings on ports j ≥ 2 by (rule, port), in order.
    grouped = Dict{Tuple{Int, Int}, Vector{Int}}()
    for (position, (_, r, port, _)) in enumerate(ruleCouplings)
        port >= 2 && push!(get!(grouped, (r, port), Int[]), position)
    end
    portGroups = [(r, port, positions) for ((r, port), positions) in
                  sort!(collect(grouped); by = first)]
    problem = isempty(problems) ? "" :
              join(unique(problems)[1:min(end, 3)], "; ") *
              (length(unique(problems)) > 3 ? "; …" : "")
    paired = pairedRows === nothing ? nothing :
             _onDeviceOf(like, collect(pairedRows))
    return _RuleStructure{TI, TM, TB}(ruleOf, packageCouplings,
                                      ruleCouplings, indices, realFicOf,
                                      pixelOf, touching, portPairs,
                                      properPixels, paired, portGroups,
                                      problem)
end

# The pointwise structure of the package side: the couplings between package
# blocks, the others standing in with empty maps so that every index still
# names a coupling of q (nothing when the package side has none).
function _packagePointwise(layout::BlockLayout, couplings, groups,
                           structure::_RuleStructure
                           )::Union{Nothing, PointwiseStructure}
    (couplings === nothing || isempty(structure.packageCouplings)) &&
        return nothing
    package = falses(length(couplings))
    package[structure.packageCouplings] .= true
    standIns = [package[c] ? x : (k = x.k, l = x.l, rows = Int[],
                                  cols = Int[])
                for (c, x) in enumerate(couplings)]
    return _pointwiseStructure(layout, standIns, groups,
                               couplings[first(structure.packageCouplings)].ξ)
end

# The structure on the device of the array type `to`, for a quadratic moved
# there (its `adapt`, src/quadratic.jl): the index sets and per-rule maps
# move, ranges staying ranges, and what lives on the host is shared. The same
# structure as one built there from the patterns.
function Adapt.adapt_structure(to, structure::_RuleStructure
                               )::_RuleStructure
    TI = typeof(adapt(to, Int[]))
    TM = typeof(adapt(to, zeros(Int, 0, 0)))
    TB = typeof(adapt(to, Bool[]))
    indices = Tuple{_Indices{TI}, _Indices{TI}}[
        (adapt(to, packageSide), adapt(to, pixels))
        for (packageSide, pixels) in structure.indices]
    return _RuleStructure{TI, TM, TB}(
        structure.ruleOf, structure.packageCouplings, structure.ruleCouplings,
        indices, structure.realFicOf,
        TI[adapt(to, pixels) for pixels in structure.pixelOf],
        TM[adapt(to, touching) for touching in structure.touching],
        structure.portPairs,
        Union{Nothing, TB}[proper === nothing ? nothing : adapt(to, proper)
                           for proper in structure.properPixels],
        structure.pairedRows === nothing ? nothing :
                                           adapt(to, structure.pairedRows),
        structure.portGroups, structure.problem)
end

# The structure with no proper pixels and no paired rows: a realification's
# at a call whose diagonal is improper on some complex coordinate (developer
# notes §11).
function _withoutProperPixels(structure::_RuleStructure{TI, TM, TB}
                              )::_RuleStructure where {TI, TM, TB}
    return _RuleStructure{TI, TM, TB}(
        structure.ruleOf, structure.packageCouplings, structure.ruleCouplings,
        structure.indices, structure.realFicOf, structure.pixelOf,
        structure.touching, structure.portPairs,
        Union{Nothing, TB}[nothing for _ in structure.properPixels], nothing,
        structure.portGroups, structure.problem)
end

# The rows of a rule's pixels, its realification's: 2 for a realified rule
# (a complex coordinate's real and imaginary rows), 1 otherwise; and the port
# and the row of a port row J = c(j − 1) + i, port j on row i.
_ruleRealFic(::RulePart)::Int = 1
_ruleRealFic(::_RealifiedRule)::Int = 2
_portOf(J::Integer, realFic::Integer)::Int = (J - 1) ÷ realFic + 1
_realFicOf(J::Integer, realFic::Integer)::Int = (J - 1) % realFic + 1

# The block of a coordinate of the flat x.
_blockOf(layout::BlockLayout, i::Integer)::Int =
    searchsortedlast(layout.offsets, i - 1)

# Whether a quadratic's rule parts compose for the direct methods; throws the
# structured error otherwise.
function _checkComposable(q::Quadratic, operation::String)::Nothing
    q.ruleStructure === nothing && return nothing
    isempty(q.ruleStructure.problem) && return nothing
    throw(RuleCouplingError("$operation: $(q.ruleStructure.problem)"))
end
