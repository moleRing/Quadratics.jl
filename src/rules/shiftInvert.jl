# The minimal eigenpair by shift-and-invert Davidson (developer notes §11):
# Davidson on full vectors, Rayleigh–Ritz with A, its directions from solves
# with A − σ through the coupled system of the direct methods, the package
# side eliminated exactly into the rule's reduced parameter ϑ_eff(σ) and the
# rule block solved by a few iterations of MINRES preconditioned with
# rulePreconditioner(rule, ϑ_eff, σ), the preconditioner of TwoPathDavidson's
# path 1. With a factorization of every rule (or without rule parts) the
# solves are exact and each shift's factorization counts: a count at a
# Rayleigh quotient less a resolved margin then closes a certified bracket.
# The type (ShiftInvertDavidson) is in src/types.jl.
#
# The costs, for a rule block with r ports coupled on port 2 (developer notes
# §11, "Measurements"): one outer iteration is one product with A for the
# new direction and one coupled solve, whose rule block takes m MINRES
# iterations (one product with the rule block each) and whose elimination
# two port products (the reduced right-hand side and the back-substitution);
# one shift is the border's solves, |S| + p columns of MINRES to its
# tolerance, their port products, and one product for the error of the
# rule's solves.

"""
    ShiftInvertDavidson(T = Float64; tolerance, maxIterations, blockSize,
                        basisSize, restartSize, innerIterations,
                        innerTolerance, borderIterations, borderTolerance,
                        gapFraction, resolution, reshift, minimumMargin,
                        smallDiagonal, coreTolerance, pointwise, startMethod)

The minimum eigenvalue of A and its eigenvector by shift-and-invert
Davidson (developer notes §11): Davidson on full vectors, with Rayleigh–Ritz
on A, whose new direction at each step solves (A − σ)t = r for the residual
r = Au − θu of the lowest Ritz pair (θ, u) at a shift σ below θ. The solve
is the elimination of the direct methods: the other blocks are eliminated
exactly into each rule's reduced parameter ϑ_eff(σ), once per shift with the
border of the coupled system, and the rule block is solved with the rule's
factorization when it has one, and otherwise by `innerIterations` of MINRES
preconditioned with [`rulePreconditioner`](@ref) at (ϑ_eff, σ), the
preconditioner of [`TwoPathDavidson`](@ref)'s path `:reduced`. A quadratic
without rule parts is solved exactly at each shift, by the bordered systems
of [`DirectEigen`](@ref).

The shift is σ = θ₁ − margin, θ₁ ≤ θ₂ the lowest Ritz values. Once the
lowest Ritz pair is resolved, ‖r‖ ≤ resolution·(θ₂ − θ₁), the margin is
gapFraction·(θ₂ − θ₁), a fraction of the gap below the estimate; before, it
is ‖r‖ (some eigenvalue lies within ‖r‖ of θ₁), since a shift a fraction of
the local gap below an unresolved θ₁ in the interior of the spectrum finds
the eigenvalues next to it, one after another, as Rayleigh quotient
iteration does. Either is floored at minimumMargin·max(|θ₁|, d_max). A shift
is kept while the contraction it promises, |θ₁ − σ|/(θ₂ − σ), is at most
`reshift`, since each new one costs the border's solves (or a
factorization).

λ is the Rayleigh quotient of the returned vector, from a product with A,
and the residual is measured against it. Without a factorization of every
rule, products certify nothing below: `bracket` is (−Inf, λ), as for
`TwoPathDavidson`. With one (or without rule parts) every shift's
factorization counts the eigenvalues below it, and once the residual meets
the tolerance a closing count at λ − δ, δ from Kato and Temple's bound
‖r‖²/(θ₂ − λ) (or ‖r‖ if that count finds an eigenvalue), certifies the
bracket (λ − δ, λ); a count that still finds one below λ − ‖r‖ means the
iteration missed the minimum, and it carries on below it.

Defaults, with ε = `eps(real(T))`: `tolerance = ε^(2/3)` (on ‖Aw − λw‖/‖A‖),
`maxIterations = 200` (outer iterations), `blockSize = 2` (the start: the
warm start, the rules' witnesses and random vectors), `basisSize = 30` and
`restartSize = 4` (restarts keep the lowest Ritz vectors),
`innerIterations = 2` and `innerTolerance = √ε` (MINRES on a rule block per
expansion: `innerIterations` iterations, or fewer once its residual falls by
`innerTolerance`, as with a spectral preconditioner, which converges in
two), `borderIterations = innerIterations` and
`borderTolerance = innerTolerance` (the border's MINRES at each shift: the
expansions' solves are inexact anyway, and a border converged to √ε cost
more than a whole run of `TwoPathDavidson` with Jacobi's preconditioner on
the photonic toy), `gapFraction = 0.1`, `resolution = 0.5`, `reshift = 0.5`,
`minimumMargin = 1e-6`, and the options of the package's direct solves,
`smallDiagonal = √ε`, `coreTolerance = 100ε` and
`pointwise = PointwiseFactorization()`.

`startMethod`, another eigenvalue method, finds the neighbourhood of λ_min
first: its vector alone starts the basis, the first margin is its residual,
and the shifts and solves then lock in (developer notes §11,
"Shift-and-invert Davidson"). By default it is
`TwoPathDavidson(T; tolerance = max(1e-6, tolerance), paths = :reduced)`
with the package options above, which a quadratic without rule parts skips;
`nothing` starts from the warm start, the rules' witnesses and random
vectors. From a cold start the iteration has to find the bottom of the
spectrum itself, and on the photonic toy it took 2 to 12 shifts there (a
factorization each with one) where the started one took one or two, and
once converged to the second eigenvalue. The start's products are in
`products` and in `details` (`startIterations`, `startProducts`).

`products` counts the products with A and the products with a rule block
inside MINRES and the error checks of the rule's solves (one per column);
`details` has the shifts, the factorizations (a rule's, one per shift and
per closing count), the counts, the MINRES iterations of the expansions
(`innerIterations`) and of the borders (`borderIterations`), the rule
products among `products` and the elimination's port products.
`factorizationError` is that of the factorizations (the package's pointwise
part, the rules'); a rule block's MINRES solves are inexact by design and
are not in it.
"""
ShiftInvertDavidson(T::Type{<:Number} = Float64;
                    tolerance = eps(real(T))^(2 / 3), maxIterations = 200,
                    blockSize = 2, basisSize = 30, restartSize = 4,
                    innerIterations = 2,
                    innerTolerance = sqrt(eps(real(T))),
                    borderIterations = innerIterations,
                    borderTolerance = innerTolerance, gapFraction = 0.1,
                    resolution = 0.5, reshift = 0.5, minimumMargin = 1e-6,
                    smallDiagonal = sqrt(eps(real(T))),
                    coreTolerance = 100 * eps(real(T)),
                    pointwise = PointwiseFactorization(),
                    startMethod = TwoPathDavidson(
                        T; tolerance = max(1e-6, tolerance), paths = :reduced,
                        smallDiagonal, coreTolerance, pointwise)
                    )::ShiftInvertDavidson =
    ShiftInvertDavidson(tolerance, maxIterations, blockSize, basisSize,
                        restartSize, innerIterations, innerTolerance,
                        borderIterations, borderTolerance, gapFraction,
                        resolution, reshift, minimumMargin, smallDiagonal,
                        coreTolerance, pointwise, startMethod)

function _definiteCheck(method::ShiftInvertDavidson, q::Quadratic{T},
                        warmStart, rng,
                        workspace::Workspace)::EigenResult where {T}
    RealT = real(T)
    systems = _ShiftedSystems(q, method, workspace)
    normA = systems.normA
    target = RealT(method.tolerance) * normA       # in the problem's precision
    scale = systems.dMax
    # The rounding of a Rayleigh quotient and of a count near λ.
    rounding(λ) = 10 * eps(RealT) * max(abs(λ), scale)
    cost = _ShiftInvertCost()

    # Started by another method: its vector alone starts the basis, so that
    # the first margin is its residual rather than a gap to a random vector.
    blockSize = method.blockSize
    if method.startMethod !== nothing &&
       !(method.startMethod isa TwoPathDavidson && q.rules === nothing)
        start = _definiteCheck(method.startMethod, q, warmStart, rng,
                               _subWorkspace(workspace, :shiftInvertStart))
        cost.startIterations, cost.startProducts = start.iterations,
                                                   start.products
        cost.products += start.products
        systems.factorizationError[] = max(systems.factorizationError[],
                                           start.factorizationError)
        warmStart, blockSize = start.w, 1
    end
    V = _shiftInvertStart(q, blockSize, warmStart, rng)
    AV = applyA(q, V)
    cost.products += size(V, 2)
    shift = nothing                     # the current shift and its systems
    lower, upper = RealT(-Inf), RealT(Inf)   # certified by counts
    marginFactor = one(RealT)           # doubled where a shift failed
    # After a closing count found an eigenvalue below the iteration's, the
    # next direction solves from a random right-hand side below it.
    explore = false
    u = Au = nothing
    λ = RealT(NaN)
    fresh = false                       # Au from a product with u itself
    status = :maxIterations
    iterations = 0
    while iterations < method.maxIterations
        iterations += 1
        θ, C = _rayleighRitz(V, AV)
        θ = RealT.(θ)
        coefficients = _onDeviceOf(V, C[:, 1:1])
        u, Au = multiply(V, coefficients), multiply(AV, coefficients)
        fresh = false
        λ = _rayleighQuotient(u, Au)
        r = Au .- λ .* u
        rnorm = RealT(norm(r))
        # Converged only below what a count has bracketed: θ₁ ≥ upper means
        # an eigenvalue lies below the iteration's.
        if rnorm <= target && θ[1] < upper
            # Confirmed with a fresh product, which the reported λ uses.
            Au = applyA(q, u)
            cost.products += 1
            fresh = true
            λ = _rayleighQuotient(u, Au)
            r = Au .- λ .* u
            rnorm = RealT(norm(r))
            if rnorm <= target
                counted = shift === nothing ? _countable(systems) :
                          shift.counted
                if !counted
                    status = :converged
                    break
                end
                # The closing count: Kato–Temple's margin, then Weyl's.
                θ₂ = length(θ) >= 2 ? θ[2] : RealT(Inf)
                closed = false
                for δ in (min(4 * rnorm^2 / max(θ₂ - λ, floatmin(RealT)),
                              rnorm) + rounding(λ),
                          rnorm + rounding(λ))
                    λ - δ <= lower && (closed = true; break)
                    cost.counts += 1
                    cost.factorizations += _factorsPerShift(systems)
                    if _countBelow(systems, λ - δ) == 0
                        lower = λ - δ
                        closed = true
                        break
                    end
                    upper = min(upper, λ - δ)
                end
                if closed
                    status = :converged
                    break
                end
                # A missed eigenvalue below λ − ‖r‖ (upper is now below
                # θ₁): carry on below it, the next direction from a random
                # right-hand side, in case the basis lacks its eigenvector.
                shift, explore = nothing, true
            end
        end

        # The shift: kept while it promises enough contraction, else placed
        # below θ₁, within what the counts have bracketed. A count above zero
        # at a shift below θ₁ is the descent of a cold start, and the shift
        # stays: its solves find the eigenvalues next to it. While a count
        # shows an eigenvalue below θ₁ (θ₁ ≥ upper, after a closing count
        # failed), the shifts bisect the counted bracket, each solve from a
        # random right-hand side, until Rayleigh–Ritz finds it.
        missed = θ[1] >= upper
        if shift === nothing || missed || !_keepShift(method, shift.σ, θ)
            if missed
                σ = (max(lower, -normA) + upper) / 2
                explore = true
            else
                σ = _shiftTarget(method, θ, rnorm, scale, marginFactor)
                isfinite(lower) && σ < lower && (σ = lower)
                σ < upper || (σ = upper - _margin(method, θ, rnorm, scale))
            end
            shift = _shiftSystems(systems, method, σ, cost)
            if shift.below !== nothing
                shift.below == 0 ? (lower = max(lower, σ)) :
                                   (upper = min(upper, σ))
                marginFactor = one(RealT)
            end
        end

        rhs = explore ? _randomBlock(rng, _prototype(q), T, q.n, 1) : r
        explore = false
        t = _shiftInvertSolve(shift, q, rhs, systems.workspace, cost)
        if t === nothing                     # singular at σ: a new shift
            marginFactor *= 2
            shift = nothing
            continue
        end
        if size(V, 2) + 1 > method.basisSize
            keep = _onDeviceOf(V, C[:, 1:min(method.restartSize, size(C, 2))])
            V, AV = multiply(V, keep), multiply(AV, keep)
        end
        added = size(V, 2)
        V, AV = _appendDirections(q, V, AV, t, cost)
        if size(V, 2) == added
            status = :stagnated
            break
        end
    end
    if !fresh
        Au = applyA(q, u)
        cost.products += 1
        λ = _rayleighQuotient(u, Au)
    end
    residual = normA > 0 ? Float64(norm(Au .- λ .* u) / normA) : 0.0
    status === :stagnated && residual <= method.tolerance &&
        (status = :converged)
    status === :converged || (lower = RealT(-Inf))
    negativeCount = lower >= 0 ? 0 : nothing
    coreRank = systems.coreRank[] >= 0 ? systems.coreRank[] : nothing
    return EigenResult(λ, vec(u), residual, status, iterations,
                       cost.products, negativeCount,
                       systems.factorizationError[], coreRank,
                       (lower, RealT(λ)), _details(cost))
end

# =============================================================================
# Helpers
# =============================================================================

_details(cost::_ShiftInvertCost)::NamedTuple =
    (shifts = cost.shifts, factorizations = cost.factorizations,
     counts = cost.counts, innerIterations = cost.innerIterations,
     borderIterations = cost.borderIterations,
     ruleProducts = cost.ruleProducts, portProducts = cost.portProducts,
     startIterations = cost.startIterations,
     startProducts = cost.startProducts)

# The start: the warm start, each rule's witnesses on its block's rows, and
# random vectors, to the block size, orthonormal (a larger warm start is
# kept whole, up to n).
function _shiftInvertStart(q::Quadratic{T}, blockSize, warmStart,
                           rng)::AbstractMatrix where {T}
    proto = _prototype(q)
    target = min(blockSize, q.n)
    X = warmStart === nothing ? _zerosLike(proto, T, q.n, 0) :
        _orthonormalize(_copyAs(T, _asMatrix(warmStart)))
    for term in something(q.rules, ())
        size(X, 2) >= target && break
        W = ruleWitnesses(term.rule, term.ϑ, target - size(X, 2))
        (W === nothing || size(W, 2) == 0) && continue
        embedded = _zerosLike(proto, T, q.n, size(W, 2))
        _rowView(embedded, blockRange(q.layout, term.block)) .= W
        X = hcat(X, _orthonormalize(_projectOut(embedded, X)))
    end
    for attempt in 1:5
        size(X, 2) >= target && break
        X = hcat(X, _orthonormalize(_projectOut(
            _randomBlock(rng, proto, T, q.n, target - size(X, 2)), X)))
    end
    return X
end

# Whether the solves at a shift count: no rule parts, or every rule factored
# (whether its factorization perturbed pivots is known only once built).
_countable(systems::_ShiftedSystems)::Bool =
    systems.rules === nothing ||
    all(term -> hasRuleFactorization(term.rule), systems.q.rules)

# The rules' factorizations one count takes: one per rule with rule parts,
# none without (a count is then a bordered system, or a factorization of the
# pointwise part, which `factorizationError` covers).
_factorsPerShift(systems::_ShiftedSystems)::Int =
    systems.rules === nothing ? 0 : length(systems.q.rules)

# The margin below θ₁ (see ShiftInvertDavidson) and the shift it gives, the
# margin multiplied by `factor` where counts found eigenvalues below the last
# shift. With one Ritz value the residual's norm stands in for the gap.
function _margin(method::ShiftInvertDavidson, θ::Vector{RealT}, rnorm::Real,
                 scale::Real)::RealT where {RealT}
    floor = RealT(method.minimumMargin) * max(abs(θ[1]), RealT(scale))
    _resolved(method, θ, rnorm) ||
        return max(RealT(rnorm), floor)
    return max(RealT(method.gapFraction) * (θ[2] - θ[1]), floor)
end

# Whether the lowest Ritz pair is resolved: its residual at most
# `resolution` times the gap to the next Ritz value (with one Ritz value,
# never).
_resolved(method::ShiftInvertDavidson, θ::Vector, rnorm::Real)::Bool =
    length(θ) >= 2 && rnorm <= method.resolution * (θ[2] - θ[1])

(_shiftTarget(method::ShiftInvertDavidson, θ::Vector{RealT}, rnorm::Real,
              scale::Real, factor::Real)::RealT) where {RealT} =
    θ[1] - RealT(factor) * _margin(method, θ, rnorm, scale)

# Whether the shift σ still promises the contraction `reshift` towards the
# lowest Ritz value: |θ₁ − σ|/(θ₂ − σ), the ratio of exact shift-and-invert
# for the two lowest eigenvalues were they θ₁ and θ₂.
function _keepShift(method::ShiftInvertDavidson, σ::Real,
                    θ::Vector)::Bool
    length(θ) >= 2 || return σ < θ[1]
    θ[2] > σ || return false
    return abs(θ[1] - σ) / (θ[2] - σ) <= method.reshift
end

# The systems of the shift σ: the structure, the coupled system (or the
# bordered one without rules) with its border solved to the border's
# tolerance, the count of eigenvalues below σ when its solves count
# (`below`, else nothing), and the system the expansions solve with, whose
# rule blocks without a factorization take `innerIterations` of MINRES. As
# in DirectEigen's accelerated bisection, they live in the systems'
# workspace until the next shift, and counts at other shifts in its own.
function _shiftSystems(systems::_ShiftedSystems, method::ShiftInvertDavidson,
                       σ::Real, cost::_ShiftInvertCost)::NamedTuple
    factor, compressed, σᵦ = _shifted(systems, σ)
    # The residual of a rule block solved by MINRES is that of an inexact
    # solve by design, which moves only the speed (the eigenpair comes from
    # Rayleigh–Ritz with A): the error reported is the factorizations'.
    factorizationError = systems.factorizationError[]
    system = _solvingSystem(systems, factor, compressed, σᵦ, σ)
    system isa _CoupledSystem &&
        any(block -> block.factorization isa _KrylovRuleSolve,
            system.rules) &&
        (systems.factorizationError[] = factorizationError)
    cost.shifts += 1
    counted = _countable(systems) &&
              !(system isa _CoupledSystem && system.perturbed > 0)
    below = nothing
    if counted
        below = _inertiaCount(compressed, system)
        cost.counts += 1
    end
    inner = system
    if system isa _CoupledSystem
        cost.factorizations += count(block -> !(block.factorization isa
                                                _KrylovRuleSolve),
                                     system.rules)
        for block in system.rules
            F = block.factorization
            # The error of the rule's solves (_ruleSolveError) takes one
            # product unless the factorization reports its own.
            backwardError(F) === nothing && (cost.ruleProducts += 1;
                                             cost.products += 1)
            F isa _KrylovRuleSolve || continue
            cost.borderIterations += F.iterationSum[]
            cost.ruleProducts += F.products[]
            cost.products += F.products[]
        end
        cost.portProducts += _portColumns(system) *
                             size(first(system.rules).W, 2)
        inner = _innerSystem(system, method)
    end
    return (; σ, factor, compressed, system, inner, below, counted)
end

# The border's solves at a shift (`_coupledSystem`): MINRES preconditioned
# with the rule's preconditioner at (ϑ_eff, σ), to the border's tolerance.
_krylovRuleSolve(rule::RulePart, ϑ, σ::Real,
                 method::ShiftInvertDavidson)::_KrylovRuleSolve =
    _krylovRuleSolve(rule, ϑ, σ, rulePreconditioner(rule, ϑ, σ),
                     method.borderTolerance, method.borderIterations)

# The coupled system with each rule block that MINRES solves taking the
# expansions' iterations and tolerance instead of the border's, with the
# same preconditioner.
function _innerSystem(system::_CoupledSystem,
                      method::ShiftInvertDavidson)::_CoupledSystem
    blocks = map(system.rules) do block
        F = block.factorization
        F isa _KrylovRuleSolve || return block
        inner = _krylovRuleSolve(F.rule, F.ϑ, F.σ, F.preconditioner,
                                 method.innerTolerance,
                                 method.innerIterations)
        return _RuleBlockSystem(block.index, block.rows, block.rule, block.ϑ,
                                inner, block.W, block.Z, block.columns,
                                block.ports, block.touching, block.pixelOf)
    end
    return _CoupledSystem(system.package, system.partition, blocks,
                          system.vectors, system.B, system.equilibration,
                          system.negativeRules, system.perturbed,
                          system.counted)
end

# The port products of the elimination per column of a solve or of the
# border: one per coupling column on a port j ≥ 2.
_portColumns(system::_CoupledSystem)::Int =
    sum(block -> count(>=(2), block.ports), system.rules; init = 0)

# t ≈ (A − σ)⁻¹r through the shift's systems (exact where they are), its
# cost counted; nothing when the system is singular at σ.
function _shiftInvertSolve(shift::NamedTuple, q::Quadratic, r::AbstractMatrix,
                           workspace::Workspace,
                           cost::_ShiftInvertCost)::Union{Nothing,
                                                         AbstractMatrix}
    (; factor, compressed, inner) = shift
    t = similar(r, _shiftedEltype(factor, compressed, r))
    before = _innerCounts(inner)
    try
        _shiftedSolve!(t, factor, compressed, inner, q, r, false, workspace)
    catch err
        err isa SingularException || rethrow()
        return nothing
    end
    after = _innerCounts(inner)
    cost.innerIterations += after[1] - before[1]
    cost.ruleProducts += after[2] - before[2]
    cost.products += after[2] - before[2]
    inner isa _CoupledSystem &&
        (cost.portProducts += 2 * _portColumns(inner) * size(r, 2))
    all(isfinite, t) || return nothing
    return t
end

# The MINRES iterations and products the rule blocks of a system have taken.
_innerCounts(::_BorderedSystem)::Tuple{Int, Int} = (0, 0)
function _innerCounts(system::_CoupledSystem)::Tuple{Int, Int}
    iterations, products = 0, 0
    for block in system.rules
        F = block.factorization
        F isa _KrylovRuleSolve || continue
        iterations += F.iterationSum[]
        products += F.products[]
    end
    return iterations, products
end

# V and AV with the directions t appended, orthonormal against V (none when
# they depend on it numerically), and their products counted.
function _appendDirections(q::Quadratic, V::AbstractMatrix, AV::AbstractMatrix,
                           t::AbstractMatrix,
                           cost::_ShiftInvertCost)::Tuple
    new = _orthonormalize(_projectOut(_copyAs(eltype(V), t), V))
    size(new, 2) == 0 && return V, AV
    cost.products += size(new, 2)
    return hcat(V, new), hcat(AV, applyA(q, new))
end
