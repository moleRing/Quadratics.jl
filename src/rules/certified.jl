# The definite check certified both ways from products (developer notes §11,
# "Defaults by structure"): a search for λ_min from above, whose negative
# Rayleigh quotient stands, then a certificate of the lower bound from its
# own start; and the default definite check, chosen by the structure. The
# type (CertifiedDavidson) is in src/types.jl.

"""
    CertifiedDavidson(T = Float64; search = TwoPathDavidson(T),
                      certificate = SplitLanczos(T))
    CertifiedDavidson(search, certificate)

The definite check certified both ways from products, in two stages: the
default of [`definiteCheck`](@ref) and of a [`Lagrangian`](@ref)'s
`eigenMethod` where a rule is known only by its products (no
factorization, [`hasRuleFactorization`](@ref)), since `DirectEigen`'s counts
need a factorization of every rule (developer notes §11, "Defaults by
structure"). `search` ([`TwoPathDavidson`](@ref)) runs first. Its λ is a
Rayleigh quotient, so a λ ≤ 0 stands as it is: a negative one certifies a
negative eigenvalue (on a Lagrangian's slot the label `:violated`), and
nothing is left to certify, as where the search bounded λ_min below itself.
Otherwise `certificate` ([`SplitLanczos`](@ref)), from its own start, bounds
λ_min below: the split certificate seeds its cluster with a warm start's
directions, which the search's vector would only duplicate (on the photonic
toy's graded instances up to 11 times the products; developer notes §11,
"Defaults by structure"). The result takes the lower of the two stages'
λ, with its vector, residual and status, as the bracket's upper end, and
the better of their lower ends: a definite A is certified (`:verified`), a
negative eigenvalue the search missed is the certificate's, and a lower end
at or below zero under a positive λ certifies neither sign (`:unverified`,
as the search alone). `iterations` and `products` are both stages', and
`details` holds the search's own (a `TwoPathDavidson`'s `verificationSteps`,
`ruleMargin` and `ruleVector`, which a Lagrangian's evaluation slot keeps as
a start), `searchProducts`, the certificate's result as `certificate`
(`nothing` where the search's λ stood) and its `split`, by which
[`certificates`](@ref) bounds the dual's correction. Either stage may be
another eigenvalue method: the search takes the caller's `warmStart`, the
certificate its own start.
"""
CertifiedDavidson(T::Type{<:Number} = Float64;
                  search = TwoPathDavidson(T),
                  certificate = SplitLanczos(T))::CertifiedDavidson =
    CertifiedDavidson(search, certificate)

function _definiteCheck(method::CertifiedDavidson, q::Quadratic, warmStart,
                        rng, workspace::Workspace)::EigenResult
    search = _checkedDefiniteCheck(q, method.search, warmStart, rng,
                                   _subWorkspace(workspace, :certifiedSearch),
                                   nothing)
    # A Rayleigh quotient at or below zero, or a lower end the search
    # certified itself (a handover to Lanczos): nothing more to certify.
    (search.w === nothing || !(search.λ > 0) || search.bracket[1] > 0) &&
        return _withStages(search, search, nothing)
    return _certified(method.certificate, method, q, search, rng,
                      _subWorkspace(workspace, :certifiedCertificate))
end

# An eigenvalue method as the certificate, from its own start (the cold
# start of developer notes §11, "Defaults by structure").
function _certified(stage::EigenMethod, ::CertifiedDavidson, q::Quadratic,
                    search::EigenResult, rng,
                    workspace::Workspace)::EigenResult
    certificate = _checkedDefiniteCheck(q, stage, nothing, rng, workspace,
                                        nothing)
    lower = certificate.λ !== nothing && certificate.λ < search.λ
    return _withStages(lower ? certificate : search, search, certificate)
end

# The composite's result: λ, the vector, its residual and status from
# `best`, the bracket's lower end the better of the stages' (the search's
# alone without a certificate), both stages' counts, and the search's
# details with the certificate's.
function _withStages(best::EigenResult, search::EigenResult,
                     certificate::Union{Nothing, EigenResult})::EigenResult
    lower = certificate === nothing ? search.bracket[1] :
            max(search.bracket[1], certificate.bracket[1])
    details = (; search.details..., searchProducts = search.products,
               certificate)
    if certificate !== nothing && haskey(certificate.details, :split)
        details = (; details..., split = certificate.details.split)
    end
    stages(f) = certificate === nothing ? f(search) :
                                          f(search) + f(certificate)
    return EigenResult(best.λ, best.w, best.residual, best.status,
                       stages(r -> r.iterations), stages(r -> r.products),
                       best.negativeCount,
                       certificate === nothing ? search.factorizationError :
                       max(search.factorizationError,
                           certificate.factorizationError),
                       best.coreRank, (lower, best.λ), details)
end

# The default definite check by the structure (developer notes §11,
# "Defaults by structure"): DirectEigen, unless one of the quadratics has a
# rule term known only by its products, where its counts fail: then
# CertifiedDavidson. definiteCheck(q) asks of q, a Lagrangian of its
# objective and its families' representatives.
function _defaultEigenMethod(T::Type{<:Number}, quadratics)::EigenMethod
    productsOnly(q) = q isa Quadratic && q.rules !== nothing &&
                      any(term -> !hasRuleFactorization(term.rule), q.rules)
    return any(productsOnly, quadratics) ? CertifiedDavidson(T) :
                                           DirectEigen(T)
end
_defaultEigenMethod(q::Quadratic)::EigenMethod =
    _defaultEigenMethod(eltype(q), (q,))
