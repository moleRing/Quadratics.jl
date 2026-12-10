# The rule parts in the operations of a quadratic (developer notes §11): the
# products, energies, norm bound and dense form of its rule operator, the sum
# of its rule terms and of its couplings on rule ports. Plain couplings (port
# 1 on both sides) are pointwise entries of A and stay with the couplings
# (src/quadratic.jl).

# out += α·R_q·V for a vector or a matrix V over the flat x, R_q the rule
# operator of q: each term's R(ϑ) on its block, and every coupling on a rule's
# port j ≥ 2, A[package, (j, pixel)] = a, which needs the port's values LⱼV
# and its adjoint.
function _applyRules!(out::AbstractVecOrMat, q::Quadratic,
                      V::AbstractVecOrMat, α::Real = true)::AbstractVecOrMat
    q.rules === nothing && return out
    T = promote_type(eltype(out), eltype(V))
    for term in q.rules
        rows = blockRange(q.layout, term.block)
        Vb = _ruleRows(V, rows)
        Y = _applied(applyRule!, similar(Vb, T), term.rule, term.ϑ, Vb)
        _rowView(out, rows) .+= α .* Y
    end
    _applyPortCouplings!(out, q, V, α)
    return out
end

# Σⱼ fⱼᴴR_qfⱼ over the columns of F (or a vector), real.
function _ruleEnergy(q::Quadratic, F::AbstractVecOrMat)::Real
    energy = zero(real(promote_type(eltype(q), eltype(F))))
    q.rules === nothing && return energy
    for term in q.rules
        Fb = _ruleRows(F, blockRange(q.layout, term.block))
        Y = _applied(applyRule!,
                     similar(Fb, promote_type(eltype(q), eltype(F))),
                     term.rule, term.ϑ, Fb)
        energy += real(_sumOf(_innerTerm, Fb, Y))
    end
    for (port, (r, j, couplings)) in _portCouplingGroups(q)
        Z = _portValues(q, r, j, F)
        for c in couplings
            (packageSide, pixels), a = _portEntries(q, c)
            energy += 2 * real(_sumOf(_couplingTerm, _rowView(F, packageSide),
                                      a, _rowView(Z, pixels)))
        end
    end
    return energy
end

# A bound on ‖R_q‖₂: each term's (`ruleNorms`, by default `_ruleNorms(q)`)
# and each port coupling's, max|a|·‖Lⱼ‖ (its block [0 B; Bᴴ 0] has the norm
# of B, a selection of rows of Lⱼ scaled by a). With a rule that gives no
# bounds, an estimate (on the quadratic's device and in its element type for
# a parameter of one's own).
function _rulesNormBound(q::Quadratic{T},
                         ruleNorms = _ruleNorms(q))::real(T) where {T}
    RealT = real(T)
    q.rules === nothing && return zero(RealT)
    like = _typedPrototype(q)
    bound = sum(ruleNorms; init = zero(RealT))
    for (_, (r, j, couplings)) in _portCouplingGroups(q)
        term = q.rules[r]
        normL = RealT(_portNorm(term.rule, term.ϑ, j, like))
        for c in couplings
            coupling = q.couplings[q.ruleStructure.ruleCouplings[c][1]]
            bound += _maxAbs(coupling.ξ) * normL
        end
    end
    return bound
end

# Each rule term's bound on ‖R(ϑ)‖₂ (ruleNormBound), in term order: an
# estimate from products for a rule that gives no bounds, so a caller that
# needs them more than once forms them once and passes them on
# (`_normBound`, `_rulesNormBound`, `_scaleRuleRows!`).
function _ruleNorms(q::Quadratic{T})::Vector{real(T)} where {T}
    RealT = real(T)
    q.rules === nothing && return RealT[]
    like = _typedPrototype(q)
    return RealT[RealT(_ruleNormBound(term.rule, term.ϑ, like))
                 for term in q.rules]
end

# Whether `_rulesNormBound(q)` is a bound (`hasNormBound`): every rule
# term's norm is its rule's bound (`_ruleBounded`), and so is the norm of
# every port that carries a coupling.
function _rulesBounded(q::Quadratic)::Bool
    all(term -> _ruleBounded(term.rule, term.ϑ), q.rules) || return false
    return all(group -> portNormBound(q.rules[group[2][1]].rule,
                                      group[2][2]) !== nothing,
               _portCouplingGroups(q))
end

# Whether `ruleNormBound(rule, ϑ)` is a bound, by the method that applies:
# the generic one estimates; the built-in kinds' bound where the rule gives
# ‖R₀‖ (or its weight is zero) or every port's norm, at a parameter of their
# kind; a rule's own is a bound by the interface's contract.
function _ruleBounded(rule::RulePart, ϑ)::Bool
    method = which(ruleNormBound, Tuple{typeof(rule), typeof(ϑ)})
    method === which(ruleNormBound, Tuple{RulePart, Any}) && return false
    method === which(ruleNormBound, Tuple{OperatorRule, Any}) &&
        return ϑ isa DiagonalParameter &&
               (iszero(ϑ.weight) || operatorNormBound(rule) !== nothing)
    method === which(ruleNormBound, Tuple{PortRule, Any}) &&
        return ϑ isa PortParameter &&
               all(j -> portNormBound(rule, j) !== nothing,
                   2:portCount(rule))
    return true
end

# Q[2:end, 2:end] −= R_q, densely (homogeneousMatrix: tests and small
# examples): each term by products with the identity of its block, each port
# coupling by the rows of the dense port it selects.
function _subtractDenseRules!(Q::AbstractMatrix, q::Quadratic{T}
                              )::AbstractMatrix where {T}
    q.rules === nothing && return Q
    for term in q.rules
        rows = blockRange(q.layout, term.block)
        identity = _identityOn(Q, T, length(rows))
        R = _applied(applyRule!, similar(identity), term.rule, term.ϑ,
                     identity)
        view(Q, 1 .+ rows, 1 .+ rows) .-= R
    end
    for (_, (r, j, couplings)) in _portCouplingGroups(q)
        term = q.rules[r]
        rows = blockRange(q.layout, term.block)
        identity = _identityOn(Q, T, length(rows))
        L = _applied(applyPort!, similar(identity), term.rule, j, identity)
        for c in couplings
            (packageSide, pixels), a = _portEntries(q, c)
            B = a .* view(L, pixels, :)              # A[package, rule block]
            view(Q, 1 .+ packageSide, 1 .+ rows) .-= B
            view(Q, 1 .+ rows, 1 .+ packageSide) .-= B'
        end
    end
    return Q
end

# =============================================================================
# Helpers
# =============================================================================

# out += α·(the port couplings)·V: for each rule port j ≥ 2 with couplings,
# Z = LⱼV_b once, then per coupling out[package] += α a Z[pixels] and the
# adjoint's input Y[pixels] += conj(a) V[package] (collision-free within a
# coupling, one coupling after another), and out_b += α LⱼᴴY.
function _applyPortCouplings!(out::AbstractVecOrMat, q::Quadratic,
                              V::AbstractVecOrMat, α::Real)::AbstractVecOrMat
    for (_, (r, j, couplings)) in _portCouplingGroups(q)
        term = q.rules[r]
        rows = blockRange(q.layout, term.block)
        Z = _portValues(q, r, j, V)
        Y = fill!(similar(Z), 0)
        for c in couplings
            (packageSide, pixels), a = _portEntries(q, c)
            _rowView(out, packageSide) .+= α .* a .* _rowView(Z, pixels)
            _rowView(Y, pixels) .+= conj.(a) .* _rowView(V, packageSide)
        end
        product = _applied(applyPortAdjoint!, similar(Y), term.rule, j, Y)
        _rowView(out, rows) .+= α .* product
    end
    return out
end

# The couplings on rule ports j ≥ 2, grouped by (rule, port): an iterator of
# (key, (rule, port, positions in ruleCouplings)); empty for a quadratic
# without them.
function _portCouplingGroups(q::Quadratic)::Vector
    q.ruleStructure === nothing && return []
    groups = Dict{Tuple{Int, Int}, Vector{Int}}()
    for (position, (_, r, port, _)) in enumerate(q.ruleStructure.ruleCouplings)
        port >= 2 && push!(get!(groups, (r, port), Int[]), position)
    end
    return [key => (key[1], key[2], positions)
            for (key, positions) in sort!(collect(groups); by = first)]
end

# The values LⱼF_b of port j of rule r for the columns of F (over the flat
# x), m × k (or m).
function _portValues(q::Quadratic, r::Integer, j::Integer,
                     F::AbstractVecOrMat)::AbstractVecOrMat
    term = q.rules[r]
    Fb = _ruleRows(F, blockRange(q.layout, term.block))
    T = promote_type(eltype(q), eltype(F))
    return _applied(applyPort!, similar(Fb, T), term.rule, j, Fb)
end

# The index sets of the rule coupling at `position` (its package side in the
# flat x, its pixels) and its entries a = A[package, (port, pixel)]: ξ when
# the package side is the coupling's first block, conj(ξ) otherwise.
function _portEntries(q::Quadratic, position::Integer)::Tuple
    c, _, _, block = q.ruleStructure.ruleCouplings[position]
    x = q.couplings[c]
    a = x.k == block ? x.ξ : conj.(x.ξ)
    return q.ruleStructure.indices[position], a
end

# The rows of a vector or matrix over one block, contiguous (a view when they
# are all of it, a copy otherwise), for the rule's products: an FFT or a
# factorization may need contiguous columns.
function _ruleRows(X::AbstractVecOrMat,
                   rows::UnitRange{Int})::AbstractVecOrMat
    rows == axes(X, 1) && return X
    return copy(_rowView(X, rows))
end

# The m × m identity on the device of `like`.
function _identityOn(like::AbstractArray, ::Type{T},
                     m::Integer)::AbstractMatrix where {T}
    identity = fill!(similar(like, T, m, m), 0)
    m > 0 && (view(identity, 1:(m + 1):m^2) .= 1)
    return identity
end
