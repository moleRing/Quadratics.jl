# Constraint families: collections of underlying constraints that share one
# structure, each with a representative quadratic and the functions that
# write into it, combine it with its compressed constraint and give the point
# errors of the underlying constraints (developer notes §10). The types
# (ConstraintFamily and the built-in structures' callable structs) are in
# src/types.jl.
#
# A family f holds n_f underlying constraints q_{f,i}(x) ≥ 0 (or = 0). Its
# representative R_f is one quadratic of the family's structure on the
# family's own blocks; in the Lagrangian it carries one global multiplier
# λ_f, and its compressed constraint Q_f, of the same structure, another,
# ν_f (a family may hold several of each, its instances and stores: the
# Lagrangian's option, src/qcqp/lagrangian.jl). The functions follow any rule
# within the structure, unchecked, and
# never change the structure (supports, ranks, coupling patterns), so the
# Lagrangian's structure is fixed once it is built.

"""
    ConstraintFamily(representative, update!, combine!, errors!; count, label,
                     into = nothing, fixedColumns = nothing,
                     crossPairings = nothing, pairings = nothing,
                     errorsAlong = nothing, gradientNorms = nothing)

A family of `count` underlying constraints q_{f,i}(x) ≥ 0 (`label =
:inequality`) or q_{f,i}(x) = 0 (`label = :equality`) that share one
structure, for a [`Lagrangian`](@ref):

- `representative`: R, one quadratic of the structure on the family's own
  blocks, standing in for the collection with one global multiplier. Its
  compressed constraint Q, of the same structure, starts as a copy.
- `update!(R, r)` writes the vector `r` into the parts of R (the policies
  choose new representatives this way).
- `combine!(T, λ, R, ν, Q)` writes λR + νQ into T, within the structure: into
  Q it is the fold, and into an evaluation slot's copy of the structure it is
  the family's one term in the slot's quadratic. With `T === Q` the rule must
  read Q before writing it.
- `errors!(E, x, Y)` writes the point errors of the underlying constraints,
  `count` × (1 + K), given the rows of x and of the fields Y on the family's
  blocks, in the family's block order: E[i, 1] = q_{f,i}(x) and
  E[i, 1 + k] = −yₖᴴA_{f,i}yₖ, the quadratic part at the field yₖ = μₖŷₖ. Then
  e_f = E·1 is the gradient of the penalized dual with respect to the
  underlying multipliers; for an inequality, eᵢ < 0 means violated.
- `into`: where the family's blocks go in the Lagrangian (as in `place`), by
  default its first blocks.
- `fixedColumns`: the columns of R's factor groups, and so of Q's and of
  every copy's, that neither function writes (as for `sumPlan`): `nothing`,
  `:all`, the columns of R's only group, or one list per group. When an
  evaluation slot is assembled they merge with equal fixed columns of other
  terms.
- `crossPairings`: optionally, `crossPairings!(P, x, Y)`, which writes into
  the K × K real matrix `P` (on the host) the largest cross pairing of the
  fields with the underlying constraints, P[k, l] = maxᵢ |Re(yₖᴴA_{f,i}yₗ)|,
  given the rows of x and of the fields on the family's blocks as for
  `errors!`. Without it the cross pairings come from the family's
  `pairings!` where it has one, and otherwise from the polarization of
  `errors!` (K(K − 1)/2 more columns); the built-in structures have closed
  forms. The barrier model packs wall sources by them
  ([`crossPairings!`](@ref), developer notes §10).
- `pairings`: optionally, `pairings!(P, x, Y)`, which writes into the real
  array `P`, `count` × (1 + K) × (1 + K) on the Lagrangian's device, the
  pairings of the moment's columns ẑ₀ = (1, x) and ẑₖ = (0, yₖ) with each
  underlying constraint, P[i, 1 + k, 1 + l] = Re(ẑₖᴴQ̂_{f,i}ẑₗ) for k, l
  from 0 to K, given the rows of x and of the fields on the family's blocks
  as for `errors!`. For q_{f,i}(x) = c + 2Re(bᴴx) − xᴴA_{f,i}x that is
  P[i, 1, 1 + l] = Re((b − A_{f,i}x)ᴴyₗ) and P[i, 1 + k, 1 + l] =
  −Re(yₖᴴA_{f,i}yₗ) for k, l ≥ 1: symmetric in its last two indices, with
  the point errors on its diagonal, P[i, k, k] = E[i, k]. Without it the
  pairings come from the polarization of `errors!`, which rounds at ε times
  the constraints' terms at shifted points; the built-in structures have
  closed forms ([`pairings!`](@ref), developer notes §10).
- `errorsAlong`: optionally, `errorsAlong!(dE, x, Y, Z)`, which writes into
  the real matrix `dE`, `count` × (1 + K) on the Lagrangian's device, the
  derivative of the point errors along a motion `Z` of the moment's factor,
  the rows of [z₀ z₁ … z_K] on the family's blocks as x's and Y's are:
  dE[i, 1 + k] = 2 Re(ĝ_{f,i,k}ᴴzₖ), with ĝ_{f,i,k} the body of Q̂_{f,i}ẑₖ, so
  dE[i, 1] = 2 Re((b − A_{f,i}x)ᴴz₀) and dE[i, 1 + k] = −2 Re(yₖᴴA_{f,i}zₖ).
  Without it the derivative comes from the polarization of `errors!`, at
  the factors [x Y] ± Z diag(t), which rounds at ε times the constraints'
  terms there; the built-in structures have closed forms
  ([`errorsAlong!`](@ref), developer notes §10).
- `gradientNorms`: optionally, `gradientNorms!(N, x, Y)`, which writes into
  the real matrix `N`, `count` × (1 + K) on the Lagrangian's device,
  N[i, 1 + k] = ‖ĝ_{f,i,k}‖², a quarter of the squared norm of the gradient
  of E[i, 1 + k] in the factor's column k. Without it the norms are
  estimated from the derivatives along random motions, to about a half of
  each; the built-in structures have closed forms
  ([`gradientNorms!`](@ref), developer notes §10).

The functions may follow any rule within the structure, unchecked; they must
not change it. Keeping an inequality representative, and every fold of one, a
valid constraint is the caller's responsibility. Arrays the functions hold
should be on the Lagrangian's device; the built-in structures
([`DiagonalFamily`](@ref), [`ProductFamily`](@ref),
[`ScalarConstraint`](@ref)) hold theirs in callable structs that move with
the Lagrangian.
"""
function ConstraintFamily(representative::Quadratic, update!, combine!,
                          errors!; count::Integer, label::Symbol,
                          into = nothing, fixedColumns = nothing,
                          crossPairings = nothing, pairings = nothing,
                          errorsAlong = nothing,
                          gradientNorms = nothing)::ConstraintFamily
    combine! === nothing && throw(ArgumentError(
        "a family needs a combine function; a single constraint without one " *
        "is a ScalarConstraint"))
    return _newFamily(representative, update!, combine!, errors!, count, label,
                      into, fixedColumns, crossPairings, pairings,
                      errorsAlong, gradientNorms)
end

"""
    DiagonalFamily(c₀, b₀, d₀; label, into = nothing, weights = nothing)
    DiagonalFamily{T}(c₀, b₀, d₀; label, into = nothing, weights = nothing)

The family of n pointwise constraints on one block of n coordinates,

    qᵢ(x) = c₀ᵢ + 2 Re(conj(b₀ᵢ)xᵢ) − d₀ᵢ|xᵢ|²,   i = 1, …, n,

with c₀ and d₀ real. The representative for a real vector r is Σᵢ rᵢqᵢ: the
constant Σᵢ rᵢc₀ᵢ, the linear part r ∘ b₀ and the diagonal r ∘ d₀; `weights`
sets the first r (all ones by default). The combine rule forms the constant,
the linear part and the diagonal of λR + νQ, so its vector is λr + νr_Q; the
family has no factored part. Its point errors are E[i, 1] = qᵢ(x) and
E[i, 1 + k] = −d₀ᵢ|yₖᵢ|².

With `{T}` the representative has the element type T and the data are kept
in T's precision (real data in real(T), complex data in T); without it, T is
the floating-point promotion of the data's (and the weights') element types.
`family isa DiagonalFamily` tests for the structure. The binary constraints
xᵢ(1 − xᵢ) = 0 and the box (xᵢ − l)(u − xᵢ) ≥ 0, for example, are

    DiagonalFamily(zeros(n), fill(0.5, n), ones(n); label = :equality)
    DiagonalFamily(fill(-l * u, n), fill((l + u) / 2, n), ones(n);
                   label = :inequality)
"""
DiagonalFamily

function (::Type{DiagonalFamily{T}})(c₀::AbstractVector, b₀::AbstractVector,
                                     d₀::AbstractVector; label::Symbol,
                                     into = nothing, weights = nothing
                                     )::ConstraintFamily where {T}
    n = length(c₀)
    length(b₀) == n == length(d₀) || throw(DimensionMismatch(
        "c₀, b₀ and d₀ have lengths $(length(c₀)), $(length(b₀)) and " *
        "$(length(d₀)); they must match"))
    (all(isreal, c₀) && all(isreal, d₀)) || throw(ArgumentError(
        "c₀ and d₀ must be real (the form is Hermitian)"))
    c₀, b₀, d₀ = _inPrecision(T, real.(c₀)), _inPrecision(T, b₀),
                 _inPrecision(T, real.(d₀))                     # copies
    r = _familyWeights(weights, n, b₀, real(T))
    representative = Quadratic{T}(n; c = sum(r .* c₀), b = r .* b₀,
                                  D = r .* d₀)
    return _newFamily(representative, _DiagonalUpdate(c₀, b₀, d₀),
                      _DiagonalCombine(), _DiagonalErrors(c₀, b₀, d₀), n,
                      label, into, nothing)
end

function (::Type{DiagonalFamily})(c₀::AbstractVector, b₀::AbstractVector,
                                  d₀::AbstractVector; weights = nothing,
                                  options...)::ConstraintFamily
    T = float(promote_type(eltype(c₀), eltype(b₀), eltype(d₀),
                           weights === nothing ? Bool : eltype(weights)))
    return DiagonalFamily{T}(c₀, b₀, d₀; weights, options...)
end

"""
    ProductFamily(s, t, a, α; label, into = nothing, weights = nothing,
                  blockSizes = nothing, written = nothing)
    ProductFamily{T}(s, t, a, α; label, into = nothing, weights = nothing,
                     blockSizes = nothing, written = nothing)

The family of constraints each a coordinate's affine form times one fixed
affine form of the family's variable x,

    qᵢ(x) = Re[conj(sᵢwᵢ + tᵢ)(aᴴx + α)],   i = 1, …, n,

where w = x by default: one block of n coordinates. With `blockSizes` the
variable has blocks of those sizes, and the coordinates w are those of the
`written` blocks (consecutive ones, all by default) while the fixed side
spans every block: `a` has the length of x, and `s` and `t` that of the
written blocks. Level two of subset sum's pivots yⁱⱼ(yⁱₖ − xₖ) = 0, for
example, are written on yⁱ with the fixed side on x and yⁱ: `blockSizes =
[n, n]` and `written = [2]`.

The representative for a real vector r is Σᵢ rᵢqᵢ = Re[conj(uᴴx + β)(aᴴx + α)]
with the written side u = r ∘ conj(s) on the written rows (zero elsewhere)
and β = rᵀt, built as `LowRank([((u, β), (a, α))]; weights = [-1])`: rank 2
on every block, the update writing one column of U (the first) and one
offset, `weights` setting the first r (all ones by default). The combine
rule forms that column and its offset from λ times the representative's and
ν times the compressed constraint's, and copies the fixed side (a, α), the
family's fixed column, and the core. Its point errors are E[i, 1] = qᵢ(x)
and E[i, 1 + k] = Re[conj(sᵢyₖᵢ)(aᴴyₖ)], yₖᵢ the field's entry at wᵢ.
Families with equal fixed sides share one column in an evaluation slot.

The interval families of subset sum (`subsetSum.tex`, level one), for
example, are (s, t, a, α) = (1, 0, 1, −l), (1, 0, −1, u), (−1, 1, 1, −l) and
(−1, 1, −1, u): xᵢ(1ᵀx − l) ≥ 0, xᵢ(u − 1ᵀx) ≥ 0, (1 − xᵢ)(1ᵀx − l) ≥ 0 and
(1 − xᵢ)(u − 1ᵀx) ≥ 0. The element type T and `{T}` work as for
[`DiagonalFamily`](@ref).
"""
ProductFamily

function (::Type{ProductFamily{T}})(s::AbstractVector, t::AbstractVector,
                                    a::AbstractVector, α::Number;
                                    label::Symbol, into = nothing,
                                    weights = nothing, blockSizes = nothing,
                                    written = nothing
                                    )::ConstraintFamily where {T}
    n = length(s)
    length(t) == n || throw(DimensionMismatch(
        "s and t have lengths $(length(s)) and $(length(t)); they must " *
        "match"))
    sizes = blockSizes === nothing ? [length(a)] : collect(Int, blockSizes)
    rows = _writtenRows(sizes, written)
    length(a) == sum(sizes) || throw(DimensionMismatch(
        "a has length $(length(a)); the blocks hold $(sum(sizes))"))
    length(rows) == n || throw(DimensionMismatch(
        "s, t and a have lengths $(length(s)), $(length(t)) and " *
        "$(length(a)); s and t must have the length of the written " *
        "blocks, $(length(rows))"))
    s, t, a, α = _inPrecision(T, s), _inPrecision(T, t), _inPrecision(T, a),
                 _inPrecision(T, α)                             # copies
    r = _familyWeights(weights, n, s, real(T))
    u = fill!(similar(a, T, length(a)), 0)
    view(u, rows) .= r .* conj.(s)
    representative = Quadratic{T}(length(a); blockSizes, lowRank = LowRank{T}(
        [((u, sum(r .* t)), (a, α))]; weights = [-1]))
    return _newFamily(representative, _ProductUpdate(s, t, rows),
                      _ProductCombine(), _ProductErrors(s, t, a, α, rows), n,
                      label, into, [2])
end

function (::Type{ProductFamily})(s::AbstractVector, t::AbstractVector,
                                 a::AbstractVector, α::Number;
                                 weights = nothing,
                                 options...)::ConstraintFamily
    T = float(promote_type(eltype(s), eltype(t), eltype(a), typeof(α),
                           weights === nothing ? Bool : eltype(weights)))
    return ProductFamily{T}(s, t, a, α; weights, options...)
end

"""
    DifferenceFamily(blockSizes, pairs; label = :equality, into = nothing,
                     weights = nothing)
    DifferenceFamily{T}(blockSizes, pairs; label = :equality, into = nothing,
                        weights = nothing)

The family of squared differences between coordinates of different blocks,

    q_m(x) = −|xₖ[i] − xₗ[j]|²,   m = 1, …, M,

one for each pair `((k, i), (l, j))` of `pairs`, k ≠ l, on a variable with
blocks of sizes `blockSizes`: q_m = 0 holds where the two coordinates agree,
the moment consistency of a lifting (two entries of the lifted variable that
are the same monomial). As an inequality q_m ≥ 0 says the same. A
coordinate may appear in several pairs, but two pairs between the same
blocks may not share one (a pointwise coupling is one-to-one, §4.2 of the
manual).

The representative for a real vector r is Σ_m r_m q_m: the diagonal Σ r_m
at the two ends of each pair and a pointwise coupling −r_m between them,
one coupling per pair of blocks; `weights` sets the first r (all ones by
default). The combine rule forms the diagonal and the couplings' values of
λR + νQ, so its vector is λr + νr_Q; the family has no factored part, no
linear part and no constant. Its point errors are E[m, 1] = q_m(x) and
E[m, 1 + k] = −|yₖ[a_m] − yₖ[b_m]|².

Level two of subset sum's duplicates (yⁱⱼ − yʲᵢ)² = 0 and (yⁱᵢ − xᵢ)² = 0,
for example, are on the blocks x, y¹, …, yⁿ of n coordinates each the pairs
((1 + i, j), (1 + j, i)) for i < j and ((1, i), (1 + i, i)). The element
type is T with `{T}`, and otherwise that of the weights in floating point
(Float64 without them).
"""
DifferenceFamily

function (::Type{DifferenceFamily{T}})(blockSizes, pairs::AbstractVector;
                                       label::Symbol = :equality,
                                       into = nothing, weights = nothing
                                       )::ConstraintFamily where {T}
    sizes = collect(Int, blockSizes)
    M = length(pairs)
    M >= 1 || throw(ArgumentError("a family of differences needs a pair"))
    offsets = cumsum([0; sizes[1:end-1]])
    ends = map(pairs) do ((k, i), (l, j))
        for (block, index) in ((k, i), (l, j))
            1 <= block <= length(sizes) || throw(ArgumentError(
                "a pair names block $block; there are $(length(sizes))"))
            1 <= index <= sizes[block] || throw(ArgumentError(
                "a pair names coordinate $index of block $block, of size " *
                "$(sizes[block])"))
        end
        k == l && throw(ArgumentError(
            "the ends of a pair are on different blocks; got two on " *
            "block $k (put such coordinates in blocks of their own)"))
        # Stored with the lower block first, as couplings are.
        k < l ? (k, i, l, j) : (l, j, k, i)
    end
    RealT = real(T)
    like = Vector{RealT}(undef, 0)
    r = _familyWeights(weights, M, like, RealT)
    aEnds = [offsets[k] + i for (k, i, _, _) in ends]
    bEnds = [offsets[l] + j for (_, _, l, j) in ends]
    # The couplings, one per pair of blocks in order of first appearance.
    patterns = unique((k, l) for (k, _, l, _) in ends)
    members = [findall(e -> (e[1], e[3]) == p, ends) for p in patterns]
    couplings = [PointwiseCoupling(k, l, [ends[m][2] for m in group],
                                   [ends[m][4] for m in group],
                                   -T.(r[group]))
                 for ((k, l), group) in zip(patterns, members)]
    rounds = _differenceRounds(aEnds, bEnds)
    D = zeros(RealT, sum(sizes))
    for (coordinates, which) in rounds
        view(D, coordinates) .+= view(r, which)
    end
    representative = Quadratic{T}(sum(sizes); D, blockSizes = sizes,
                                  couplings)
    [(x.k, x.l) for x in representative.couplings] == patterns ||
        error("internal: the representative's couplings are reordered")
    device(v) = _onDeviceOf(representative.D.diag, v)
    update = _DifferenceUpdate(
        [(device(c), device(w)) for (c, w) in rounds], device.(members))
    errors = _DifferenceErrors(device(aEnds), device(bEnds))
    return _newFamily(representative, update, _DifferenceCombine(), errors, M,
                      label, into, nothing)
end

((::Type{DifferenceFamily})(blockSizes, pairs::AbstractVector;
                            weights = nothing,
                            options...)::ConstraintFamily) =
    DifferenceFamily{weights === nothing ? Float64 :
                     float(eltype(weights))}(blockSizes, pairs; weights,
                                             options...)

"""
    PointwiseFamily(n; fields, c = 0, b = 0, d = 0, couplings = (), label,
                    into = nothing, weights = nothing)
    PointwiseFamily{T}(n; fields, …)

The family of n pointwise constraints on m blocks of n coordinates each,
block k of field `fields[k]` (`:real` or `:complex`), constraint i joining
the i-th coordinates of every block,

    qᵢ(x) = cᵢ + 2 Σₖ Re(conj(bₖᵢ)xₖᵢ) − Σₖ dₖᵢ|xₖᵢ|²
            − 2 Σ₍ₖ,ₗ₎ Re(conj(xₖᵢ)ξₖₗᵢ xₗᵢ),   i = 1, …, n,

with c and d real. `c` is a vector of length n or a number for all; `b`
and `d` hold one entry per block, each a vector of length n or a number for
all (or are one number for every block); `couplings` holds pairs
`(k, l) => ξₖₗ` of different blocks, each ξₖₗ a vector of length n or a
number, a pair (l, k) read as (k, l) with conj(ξₖₗ). Blocks of different
fields make the family's variable mixed (manual §4.6): the perspective
envelope M²ρᵢ − |pᵢ|² ≥ 0 of a real density beside a complex field is
`PointwiseFamily(n; fields = [:real, :complex], b = [M² / 2, 0],
d = [0, 1], label = :inequality)`, and a field of several components takes
a block for each. A datum whose imaginary part real blocks would not see
(b on a real block, ξ between two real blocks) must be real.

The representative for a real vector r is Σᵢ rᵢqᵢ: the constant Σᵢ rᵢcᵢ,
on each block k the linear part r ∘ bₖ and the diagonal r ∘ dₖ, and for
each pair a pointwise coupling with values r ∘ ξₖₗ; `weights` sets the
first r (ones by default). The combine rule forms λR + νQ part by part.
Its point errors are E[i, 1] = qᵢ(x) and, for the field yⱼ, E[i, 1 + j]
= −Σₖ dₖᵢ|yⱼₖᵢ|² − 2Σ₍ₖ,ₗ₎ Re(conj(yⱼₖᵢ)ξₖₗᵢ yⱼₗᵢ); its cross pairings have
closed forms, as have its pairings (`pairings!`).

The representative's element type is T, made real for a mixed family and
complex for one on complex blocks (one on real blocks refuses a complex T);
without `{T}`, the floating-point promotion of the data's (and the
weights') element types, real on real blocks. `family isa PointwiseFamily`
tests for the structure.
"""
PointwiseFamily

function (::Type{PointwiseFamily{T}})(n::Integer; fields, c = 0, b = 0, d = 0,
                                      couplings = (), label::Symbol,
                                      into = nothing, weights = nothing
                                      )::ConstraintFamily where {T}
    n >= 1 || throw(ArgumentError("a pointwise family needs n ≥ 1"))
    fields = _pointwiseFields(fields)
    m = length(fields)
    onComplex = map(==(:complex), fields)
    mixed = any(onComplex) && !all(onComplex)
    S = mixed ? real(T) : all(onComplex) ? complex(T) : T
    S <: Complex && !any(onComplex) && throw(ArgumentError(
        "a family on real blocks has a real element type; got $T"))
    RealT = real(S)
    like = _pointwiseLike(c, b, d, couplings, m)
    # The data as columns, in their fields; then the checks of what real
    # blocks would not see.
    c = _pointwiseColumns(like, c, n, 1, "c")
    B = _pointwiseColumns(like, b, n, m, "b")
    D = _pointwiseColumns(like, d, n, m, "d")
    pairs, Ξ = _pointwiseCouplings(like, couplings, n, m)
    all(isreal, c) && all(isreal, D) || throw(ArgumentError(
        "c and d must be real (the form is Hermitian)"))
    for k in 1:m
        onComplex[k] || all(isreal, view(B, :, k)) || throw(ArgumentError(
            "b has imaginary parts on block $k, which is real"))
    end
    for (p, (k, l)) in enumerate(pairs)
        onComplex[k] || onComplex[l] || all(isreal, view(Ξ, :, p)) ||
            throw(ArgumentError(
                "the coupling between the real blocks $k and $l must be real"))
    end
    c, D = _inPrecision(RealT, real.(vec(c))), _inPrecision(RealT, real.(D))
    B = any(onComplex) ? Complex{RealT}.(B) : _inPrecision(RealT, real.(B))
    Ξ = any(p -> onComplex[p[1]] || onComplex[p[2]], pairs) ?
        Complex{RealT}.(Ξ) : _inPrecision(RealT, real.(Ξ))
    r = _familyWeights(weights, n, c, RealT)
    terms = isempty(pairs) ? nothing :
            [PointwiseCoupling(k, l, r .* view(Ξ, :, p))
             for (p, (k, l)) in enumerate(pairs)]
    rows = mixed ? n * (m + count(onComplex)) : n * m
    representative = Quadratic{S}(
        rows; c = sum(r .* c), b = vec(r .* B), D = vec(r .* D),
        couplings = terms, blockSizes = fill(n, m),
        fields = mixed ? fields : nothing)
    layout = representative.layout
    return _newFamily(representative,
                      _PointwiseUpdate(c, B, D, pairs, Ξ, layout),
                      _PointwiseCombine(),
                      _PointwiseErrors(c, B, D, pairs, Ξ, layout), n, label,
                      into, nothing)
end

function (::Type{PointwiseFamily})(n::Integer; fields, c = 0, b = 0, d = 0,
                                   couplings = (), weights = nothing,
                                   options...)::ConstraintFamily
    T = float(promote_type(_pointwiseEltype((c, b, d, couplings)),
                           weights === nothing ? Bool : eltype(weights)))
    # On real blocks alone the data are real, whatever their type: checked
    # by value, as on a mixed family's real blocks.
    any(==(:complex), _pointwiseFields(fields)) || (T = real(T))
    return PointwiseFamily{T}(n; fields, c, b, d, couplings, weights,
                              options...)
end

"""
    ScalarConstraint(q; label, into = nothing)
    ScalarConstraint{T}(q; label, into = nothing)

One constraint q(x) ≥ 0 (or = 0) as a family of one: n_f = 1. Its update
changes nothing and it has no compressed constraint, so its compressed
multiplier stays inactive; it enters an evaluation slot's quadratic as λ_f q,
the multiplier weighting the core of its factored part, all of whose columns
are fixed (and merge with equal fixed columns of other terms). Its point
errors pair q with each column: E[1, 1] = q(x) and E[1, 1 + k] = −yₖᴴAyₖ.
The family holds a copy of q, in T with `{T}`; a scalar constraint is the
family without a combine function. The interval constraint
(1ᵀx − l)(u − 1ᵀx) ≥ 0, for example, is

    ScalarConstraint(Quadratic(n; lowRank = LowRank(
        [((ones(n), -l), (-ones(n), u))]; weights = [-1])); label = :inequality)
"""
ScalarConstraint

function (::Type{ScalarConstraint{T}})(q::Quadratic; label::Symbol,
                                       into = nothing
                                       )::ConstraintFamily where {T}
    R = _asEltype(T, q)                                  # a copy
    return _newFamily(R, _ScalarUpdate(), nothing, _ScalarErrors(R), 1, label,
                      into, :all)
end

((::Type{ScalarConstraint})(q::Quadratic{T};
                            options...)::ConstraintFamily) where {T} =
    ScalarConstraint{T}(q; options...)

function Base.show(io::IO, family::ConstraintFamily)::Nothing
    kind = family isa DiagonalFamily ? "DiagonalFamily" :
           family isa ProductFamily ? "ProductFamily" :
           family isa DifferenceFamily ? "DifferenceFamily" :
           family isa ScalarConstraint ? "ScalarConstraint" :
           family isa PointwiseFamily ? "PointwiseFamily" :
                                         "ConstraintFamily"
    print(io, kind, "{", eltype(family.representative), "}(", family.count,
          " ", family.label, " constraint", family.count == 1 ? "" : "s",
          " on blocks of sizes ", family.representative.layout.sizes)
    family.into === nothing || print(io, " placed into ", family.into)
    print(io, ")")
end

Adapt.adapt_structure(to, family::ConstraintFamily)::ConstraintFamily =
    ConstraintFamily(adapt(to, family.representative),
                     adapt(to, family.update!), adapt(to, family.combine!),
                     adapt(to, family.errors!), family.count, family.into,
                     family.label, family.fixedColumns,
                     adapt(to, family.crossPairings!),
                     adapt(to, family.pairings!),
                     adapt(to, family.errorsAlong!),
                     adapt(to, family.gradientNorms!))

# =============================================================================
# The built-in structures' functions
# =============================================================================

# DiagonalFamily: the representative for r is Σᵢ rᵢqᵢ.
function (update::_DiagonalUpdate)(R::Quadratic, r::AbstractVector)::Quadratic
    R.c = sum(r .* update.c₀)
    R.b .= r .* update.b₀
    R.D.diag .= r .* update.d₀
    return R
end

function (::_DiagonalCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                              Q::Quadratic)::Quadratic
    T.c = λ * R.c + ν * Q.c      # reads Q.c before writing T.c, which may be it
    T.b .= λ .* R.b .+ ν .* Q.b
    T.D.diag .= λ .* R.D.diag .+ ν .* Q.D.diag
    return T
end

function (errors::_DiagonalErrors)(E::AbstractMatrix, x::AbstractVector,
                                   Y::AbstractMatrix)::AbstractMatrix
    (; c₀, b₀, d₀) = errors
    view(E, :, 1) .= c₀ .+ 2 .* real.(conj.(b₀) .* x) .- d₀ .* abs2.(x)
    size(Y, 2) > 0 && (view(E, :, 2:size(E, 2)) .= .-d₀ .* abs2.(Y))
    return E
end

# ProductFamily: column 1 of the representative's group and its offset are
# written; column 2, the fixed side (a, α), and the core never are.
function (update::_ProductUpdate)(R::Quadratic, r::AbstractVector)::Quadratic
    group = only(R.lowRank)
    # The other rows of the column stay zero.
    view(group.U, update.rows, 1) .= r .* conj.(update.s)
    fill!(view(group.β, 1:1), sum(r .* update.t))
    return R
end

function (::_ProductCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                             Q::Quadratic)::Quadratic
    target, representative, compressed =
        only(T.lowRank), only(R.lowRank), only(Q.lowRank)
    view(target.U, :, 1) .= λ .* view(representative.U, :, 1) .+
                            ν .* view(compressed.U, :, 1)
    view(target.β, 1:1) .= λ .* view(representative.β, 1:1) .+
                           ν .* view(compressed.β, 1:1)
    # The fixed side and the core, copied, never rounded.
    view(target.U, :, 2) .= view(representative.U, :, 2)
    view(target.β, 2:2) .= view(representative.β, 2:2)
    target.C .= representative.C
    T.c = λ * R.c + ν * Q.c
    return T
end

function (errors::_ProductErrors)(E::AbstractMatrix, x::AbstractVector,
                                  Y::AbstractMatrix)::AbstractMatrix
    (; s, t, a, α, rows) = errors
    # The fixed side's values as sums of broadcasts (developer notes §9):
    # nothing of size n (or n × K) is formed for them on a device.
    fixedSide = _sumOf(_innerTerm, a, x) + α             # aᴴx + α
    view(E, :, 1) .= real.(conj.(s .* view(x, rows) .+ t) .* fixedSide)
    if size(Y, 2) > 0
        fixedSides = _columnSums(_innerTerm, a, Y)       # aᴴyₖ, 1 × K
        view(E, :, 2:size(E, 2)) .= real.(conj.(s .* view(Y, rows, :)) .*
                                          fixedSides)
    end
    return E
end

# DifferenceFamily: the diagonal r at both ends of each pair, round by round,
# and −r in the couplings.
function (update::_DifferenceUpdate)(R::Quadratic,
                                     r::AbstractVector)::Quadratic
    fill!(R.D.diag, 0)
    for (coordinates, which) in update.rounds
        view(R.D.diag, coordinates) .+= view(r, which)
    end
    for (x, which) in zip(R.couplings, update.members)
        x.ξ .= .-view(r, which)
    end
    return R
end

function (::_DifferenceCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                                Q::Quadratic)::Quadratic
    T.c = λ * R.c + ν * Q.c      # reads Q.c before writing T.c, which may be it
    T.D.diag .= λ .* R.D.diag .+ ν .* Q.D.diag
    for (target, x, y) in zip(T.couplings, R.couplings, Q.couplings)
        target.ξ .= λ .* x.ξ .+ ν .* y.ξ
    end
    return T
end

function (errors::_DifferenceErrors)(E::AbstractMatrix, x::AbstractVector,
                                     Y::AbstractMatrix)::AbstractMatrix
    (; aEnds, bEnds) = errors
    view(E, :, 1) .= .-abs2.(view(x, aEnds) .- view(x, bEnds))
    size(Y, 2) > 0 && (view(E, :, 2:size(E, 2)) .=
        .-abs2.(view(Y, aEnds, :) .- view(Y, bEnds, :)))
    return E
end

# ScalarConstraint: nothing to write, and the pairing of q with each column.
(::_ScalarUpdate)(R::Quadratic, r)::Quadratic = R

function (errors::_ScalarErrors)(E::AbstractMatrix, x::AbstractVector,
                                 Y::AbstractMatrix)::AbstractMatrix
    q = errors.q
    values = [evaluate(q, x)]
    if size(Y, 2) > 0
        # ŷₖ = (0, yₖ): the quadratic part alone.
        top = fill!(similar(Y, eltype(Y), 1), 0)
        append!(values, [hPair(q, Lifted(top, view(Y, :, k:k)))
                         for k in axes(Y, 2)])
    end
    copyto!(E, reshape(values, 1, :))
    return E
end

# PointwiseFamily: the representative for r is Σᵢ rᵢqᵢ, each block's
# entries written through the representative's rows (`_writeBlock!`), each
# coupling's values in its field.
function (update::_PointwiseUpdate)(R::Quadratic, r::AbstractVector)::Quadratic
    (; c, B, D, Ξ, layout) = update
    R.c = sum(r .* c)
    for k in axes(B, 2)
        _writeBlock!(R.b, layout, k, r, view(B, :, k))
        _writeBlock!(R.D.diag, layout, k, r, view(D, :, k))
    end
    for (p, coupling) in enumerate(something(R.couplings, ()))
        ξ = view(Ξ, :, p)
        coupling.ξ .= r .* (eltype(coupling.ξ) <: Real ? real.(ξ) : ξ)
    end
    return R
end

function (::_PointwiseCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                               Q::Quadratic)::Quadratic
    T.c = λ * R.c + ν * Q.c      # reads Q.c before writing T.c, which may be it
    T.b .= λ .* R.b .+ ν .* Q.b
    T.D.diag .= λ .* R.D.diag .+ ν .* Q.D.diag
    for (target, x, y) in zip(something(T.couplings, ()),
                              something(R.couplings, ()),
                              something(Q.couplings, ()))
        target.ξ .= λ .* x.ξ .+ ν .* y.ξ
    end
    return T
end

function (errors::_PointwiseErrors)(E::AbstractMatrix, x::AbstractVector,
                                    Y::AbstractMatrix)::AbstractMatrix
    (; c, B, D, pairs, Ξ) = errors
    z = _pointwiseCoordinates(errors, x)
    e = view(E, :, 1)
    e .= c
    for k in axes(B, 2)
        zₖ = _pointwiseBlock(z, errors, k)
        e .+= 2 .* real.(conj.(view(B, :, k)) .* zₖ) .-
              view(D, :, k) .* abs2.(zₖ)
    end
    for (p, (k, l)) in enumerate(pairs)
        e .-= 2 .* real.(conj.(_pointwiseBlock(z, errors, k)) .*
                         view(Ξ, :, p) .* _pointwiseBlock(z, errors, l))
    end
    size(Y, 2) == 0 && return E
    Z = _pointwiseCoordinates(errors, Y)
    F = fill!(view(E, :, 2:size(E, 2)), 0)
    for k in axes(D, 2)
        F .-= view(D, :, k) .* abs2.(_pointwiseBlock(Z, errors, k))
    end
    for (p, (k, l)) in enumerate(pairs)
        F .-= 2 .* real.(conj.(_pointwiseBlock(Z, errors, k)) .*
                         view(Ξ, :, p) .* _pointwiseBlock(Z, errors, l))
    end
    return E
end

Adapt.adapt_structure(to, update::_DiagonalUpdate)::_DiagonalUpdate =
    _DiagonalUpdate(adapt(to, update.c₀), adapt(to, update.b₀),
                    adapt(to, update.d₀))
Adapt.adapt_structure(to, errors::_DiagonalErrors)::_DiagonalErrors =
    _DiagonalErrors(adapt(to, errors.c₀), adapt(to, errors.b₀),
                    adapt(to, errors.d₀))
Adapt.adapt_structure(to, update::_ProductUpdate)::_ProductUpdate =
    _ProductUpdate(adapt(to, update.s), adapt(to, update.t), update.rows)
Adapt.adapt_structure(to, errors::_ProductErrors)::_ProductErrors =
    _ProductErrors(adapt(to, errors.s), adapt(to, errors.t),
                   adapt(to, errors.a), errors.α, errors.rows)
Adapt.adapt_structure(to, update::_DifferenceUpdate)::_DifferenceUpdate =
    _DifferenceUpdate([(adapt(to, c), adapt(to, w))
                       for (c, w) in update.rounds],
                      [adapt(to, w) for w in update.members])
Adapt.adapt_structure(to, errors::_DifferenceErrors)::_DifferenceErrors =
    _DifferenceErrors(adapt(to, errors.aEnds), adapt(to, errors.bEnds))
Adapt.adapt_structure(to, errors::_ScalarErrors)::_ScalarErrors =
    _ScalarErrors(adapt(to, errors.q))
Adapt.adapt_structure(to, update::_PointwiseUpdate)::_PointwiseUpdate =
    _PointwiseUpdate(adapt(to, update.c), adapt(to, update.B),
                     adapt(to, update.D), update.pairs, adapt(to, update.Ξ),
                     update.layout)
Adapt.adapt_structure(to, errors::_PointwiseErrors)::_PointwiseErrors =
    _PointwiseErrors(adapt(to, errors.c), adapt(to, errors.B),
                     adapt(to, errors.D), errors.pairs, adapt(to, errors.Ξ),
                     errors.layout)

# =============================================================================
# Helpers
# =============================================================================

# A family, checked: its label, its count, and its placement (the blocks it
# goes to, if given: one per block of the representative, distinct).
function _newFamily(representative::Quadratic, update!, combine!, errors!,
                    count::Integer, label::Symbol, into, fixedColumns,
                    crossPairings = nothing, pairings = nothing,
                    errorsAlong = nothing,
                    gradientNorms = nothing)::ConstraintFamily
    label in (:equality, :inequality) || throw(ArgumentError(
        "a family's label is :equality or :inequality; got :$label"))
    count >= 1 || throw(ArgumentError(
        "a family holds at least one constraint; got count = $count"))
    _hasEqualities(representative) && throw(ArgumentError(
        "a family's representative holds no equalities (Equalities): a " *
        "program's equalities are its objective's"))
    if into !== nothing
        into = collect(Int, into)
        # Checks the length and that it is injective.
        place(representative, into)
    end
    return ConstraintFamily(representative, update!, combine!, errors!,
                            Int(count), into, label, fixedColumns,
                            crossPairings, pairings, errorsAlong,
                            gradientNorms)
end

# A family with the named fields replaced and the others kept: how a family
# is carried to another placement, element type or Lagrangian with whatever
# functions it holds.
function _familyWith(family::ConstraintFamily; changes...)::ConstraintFamily
    return ConstraintFamily((get(changes, name, getfield(family, name))
                             for name in fieldnames(ConstraintFamily))...)
end

# The first vector r of a built-in family: the weights (real) in RealT, all
# ones by default, on the device of the family's data.
function _familyWeights(weights, n::Integer, like::AbstractVector,
                        ::Type{RealT})::AbstractVector where {RealT}
    weights === nothing && return fill!(similar(like, RealT, n), 1)
    length(weights) == n || throw(DimensionMismatch(
        "weights has length $(length(weights)); the family has $n"))
    all(isreal, weights) || throw(ArgumentError(
        "a family's vector r is real"))
    return _movedTo(like, RealT.(real.(weights)))
end

# A family is a scalar constraint when it has no combine function.
_isScalar(family::ConstraintFamily)::Bool = family.combine! === nothing

# Arrays and numbers in the precision of T, keeping whether they are real:
# real ones in real(T), complex ones in T (new arrays, on the arrays'
# devices).
function _inPrecision(::Type{T},
                      A::AbstractArray{<:Real})::AbstractArray where {T}
    return real(T).(A)
end
(_inPrecision(::Type{T}, A::AbstractArray)::AbstractArray) where {T} = T.(A)
(_inPrecision(::Type{T}, a::Real)::Real) where {T} = real(T)(a)
(_inPrecision(::Type{T}, a::Number)::Number) where {T} = T(a)

# The built-in structures' functions with their data in the precision of T,
# so that a family adopted by a Lagrangian of another element type mixes no
# precisions in its updates and point errors; functions that hold no data,
# and a caller's own, are kept as they are.
_inPrecision(::Type, f)::Any = f
(_inPrecision(::Type{T}, u::_DiagonalUpdate)::_DiagonalUpdate) where {T} =
    _DiagonalUpdate(_inPrecision(T, u.c₀), _inPrecision(T, u.b₀),
                    _inPrecision(T, u.d₀))
(_inPrecision(::Type{T}, e::_DiagonalErrors)::_DiagonalErrors) where {T} =
    _DiagonalErrors(_inPrecision(T, e.c₀), _inPrecision(T, e.b₀),
                    _inPrecision(T, e.d₀))
(_inPrecision(::Type{T}, u::_ProductUpdate)::_ProductUpdate) where {T} =
    _ProductUpdate(_inPrecision(T, u.s), _inPrecision(T, u.t), u.rows)
(_inPrecision(::Type{T}, e::_ProductErrors)::_ProductErrors) where {T} =
    _ProductErrors(_inPrecision(T, e.s), _inPrecision(T, e.t),
                   _inPrecision(T, e.a), _inPrecision(T, e.α), e.rows)
# A pointwise family's data each in its field: a mixed family's T is real,
# and its complex data take complex(T).
(_inPrecision(::Type{T}, u::_PointwiseUpdate)::_PointwiseUpdate) where {T} =
    _PointwiseUpdate(_inFieldPrecision(T, u.c), _inFieldPrecision(T, u.B),
                     _inFieldPrecision(T, u.D), u.pairs,
                     _inFieldPrecision(T, u.Ξ), u.layout)
(_inPrecision(::Type{T}, e::_PointwiseErrors)::_PointwiseErrors) where {T} =
    _PointwiseErrors(_inFieldPrecision(T, e.c), _inFieldPrecision(T, e.B),
                     _inFieldPrecision(T, e.D), e.pairs,
                     _inFieldPrecision(T, e.Ξ), e.layout)
(_inFieldPrecision(::Type{T}, A::AbstractArray)::AbstractArray) where {T} =
    _inPrecision(eltype(A) <: Complex ? complex(T) : real(T), A)

# A pointwise family's fields, checked: at least one, each :real or
# :complex.
function _pointwiseFields(fields)::Vector{Symbol}
    (!isempty(fields) && all(in((:real, :complex)), fields)) ||
        throw(ArgumentError(
            "a pointwise family's fields are one per block, each :real or " *
            ":complex; got $fields"))
    return collect(Symbol, fields)
end

# The element type of a pointwise family's data: numbers, arrays of them,
# pairs (their values) and collections of these.
_pointwiseEltype(v::Number)::Type = typeof(v)
_pointwiseEltype(v::AbstractArray{<:Number})::Type = eltype(v)
_pointwiseEltype(v::Pair)::Type = _pointwiseEltype(v.second)
_pointwiseEltype(v)::Type = mapreduce(_pointwiseEltype, promote_type, v;
                                      init = Bool)

# The array a pointwise family's data are made like, for their device: the
# first vector of n entries among them (c, an entry of b or d, a coupling's
# values; on one block, b or d itself, as `_pointwiseColumns` reads it), or
# a Vector.
function _pointwiseLike(c, b, d, couplings, m::Integer)::AbstractArray
    c isa AbstractArray && return c
    for entries in (b, d, (x isa Pair ? x.second : 0 for x in couplings))
        entries isa Number && continue
        if entries isa AbstractArray{<:Number}
            m == 1 && entries isa AbstractVector && length(entries) != 1 &&
                return entries
            continue
        end
        for x in entries
            x isa AbstractArray && return x
        end
    end
    return Float64[]
end

# A pointwise family's datum as an n × m matrix like `like`, one column per
# block: a number for every block, or m entries (an array of m numbers, or a
# collection of numbers and vectors of length n).
function _pointwiseColumns(like::AbstractArray, v, n::Integer, m::Integer,
                           name::String)::AbstractMatrix
    m == 1 && v isa AbstractVector{<:Number} && length(v) != 1 &&
        (v = (v,))                     # c, and a datum of one block
    entries = v isa Number ? fill(v, m) :
              v isa AbstractArray{<:Number} ? Array(v) : collect(v)
    length(entries) == m || throw(DimensionMismatch(
        "$name has $(length(entries)) entries, one per block; the family " *
        "has $m blocks"))
    S = float(_pointwiseEltype(v))
    columns = similar(like, S, n, m)
    for (k, x) in enumerate(entries)
        if x isa Number
            fill!(view(columns, :, k), x)
        else
            length(x) == n || throw(DimensionMismatch(
                "$name has $(length(x)) entries on a block; the family has " *
                "$n constraints"))
            copyto!(view(columns, :, k), x)
        end
    end
    return columns
end

# A pointwise family's couplings: the pairs of blocks (k < l, distinct, each
# of different blocks) and their values as the columns of an n × (number of
# pairs) matrix like `like`, a pair given as (l, k) conjugated.
function _pointwiseCouplings(like::AbstractArray, couplings, n::Integer,
                             m::Integer)::Tuple{Vector{Tuple{Int, Int}},
                                                AbstractMatrix}
    pairs, values = Tuple{Int, Int}[], Any[]
    for term in couplings
        term isa Pair && term.first isa Tuple{Integer, Integer} ||
            throw(ArgumentError(
                "a pointwise family's couplings are pairs (k, l) => ξ; got " *
                "$term"))
        (k, l), ξ = term
        (1 <= min(k, l) && max(k, l) <= m && k != l) || throw(ArgumentError(
            "a coupling joins two different blocks of the family's $m; got " *
            "($k, $l)"))
        k > l && ((k, l) = (l, k); ξ = conj.(ξ))
        (k, l) in pairs && throw(ArgumentError(
            "the pair ($k, $l) is coupled twice; give its values once"))
        push!(pairs, (k, l))
        push!(values, ξ)
    end
    P = length(pairs)
    P == 0 && return pairs, similar(like, Float64, n, 0)
    return pairs, _pointwiseColumns(like, values, n, P, "a coupling")
end

# r ∘ values into block k's part of `part` (b or D's entries) of a quadratic
# on `layout`: the coordinates' rows, each complex value of a complex block
# of a mixed layout as its real and imaginary parts, each real weight on
# both of its rows; on a real part, the real parts of values held complex
# (a mixed family's data on its real blocks, whose imaginary parts are
# zero).
function _writeBlock!(part::AbstractVector, layout::BlockLayout, k::Integer,
                      r::AbstractVector, values::AbstractVector)::Nothing
    rows = blockRange(layout, k)
    if !(isMixed(layout) && _isComplexBlock(layout, k))
        view(part, rows) .= r .* (eltype(part) <: Real ? real.(values) :
                                                         values)
    elseif eltype(part) <: Real && eltype(values) <: Complex
        view(part, rows[1:2:end]) .= r .* real.(values)
        view(part, rows[2:2:end]) .= r .* imag.(values)
    else
        view(part, rows[1:2:end]) .= r .* values
        view(part, rows[2:2:end]) .= r .* values
    end
    return nothing
end

# The coordinates of a pointwise family's blocks in its vectors (or the
# columns of a matrix): gathered from the rows for a mixed family.
_pointwiseCoordinates(errors::_PointwiseErrors,
                      X::AbstractVecOrMat)::AbstractVecOrMat =
    isMixed(errors.layout) ? _gatherCoordinates(X, errors.layout, nothing) : X

# Block k of the coordinates Z of a pointwise family's vectors.
_pointwiseBlock(Z::AbstractVecOrMat, errors::_PointwiseErrors,
                k::Integer)::AbstractVecOrMat =
    _rowView(Z, (k - 1) * length(errors.c) + 1 : k * length(errors.c))

# The rows of a product family's written blocks, consecutive ones (all by
# default), in its variable with blocks of `sizes`.
function _writtenRows(sizes::Vector{Int}, written)::UnitRange{Int}
    written === nothing && return 1:sum(sizes)
    blocks = collect(Int, written)
    (!isempty(blocks) && blocks == first(blocks):last(blocks)) ||
        throw(ArgumentError(
            "the written blocks are consecutive and in order; got " *
            "$blocks (place the family's blocks so that they are)"))
    1 <= first(blocks) && last(blocks) <= length(sizes) ||
        throw(ArgumentError(
            "the written blocks $blocks are not among the " *
            "$(length(sizes)) blocks"))
    offset = sum(sizes[1:first(blocks)-1])
    return offset+1 : offset+sum(sizes[blocks])
end

# The pairs of a family of differences in rounds, in each of which no
# coordinate appears twice, so that scattering a round into the diagonal
# never adds to one entry twice: greedily, each pair in the first round free
# at both its ends. A round is (its coordinates, the pair of each), the a
# ends then the b ends.
function _differenceRounds(aEnds::Vector{Int}, bEnds::Vector{Int}
                           )::Vector{Tuple{Vector{Int}, Vector{Int}}}
    used = Set{Int}[]
    members = Vector{Int}[]
    for m in eachindex(aEnds)
        ρ = findfirst(u -> !(aEnds[m] in u) && !(bEnds[m] in u), used)
        if ρ === nothing
            push!(used, Set{Int}())
            push!(members, Int[])
            ρ = length(used)
        end
        push!(used[ρ], aEnds[m], bEnds[m])
        push!(members[ρ], m)
    end
    return [([aEnds[ms]; bEnds[ms]], [ms; ms]) for ms in members]
end
