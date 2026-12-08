# The methods for rules without a factorization (developer notes §11):
# preconditioned MINRES on a rule block, which stands in for the rule's
# factorization in the elimination solve of src/rules/coupled.jl, and the
# rule rows of the preconditioners and congruences of the iterative methods.
# The types (_KrylovRuleSolve) are in src/types.jl.

# =============================================================================
# The rule block solved by preconditioned MINRES
# =============================================================================

# R(ϑ) − σ by MINRES preconditioned with the rule's preconditioner at (ϑ, σ),
# to the tolerance and iterations of a DirectSolve, or of the border of a
# ShiftInvertDavidson's coupled system (src/rules/shiftInvert.jl).
function _krylovRuleSolve(rule::RulePart, ϑ, σ::Real,
                          method::DirectSolve)::_KrylovRuleSolve
    return _krylovRuleSolve(rule, ϑ, σ, rulePreconditioner(rule, ϑ, σ),
                            method.ruleTolerance, method.ruleIterations)
end

function _krylovRuleSolve(rule::RulePart, ϑ, σ::Real, preconditioner,
                          tolerance::Real,
                          maxIterations::Integer)::_KrylovRuleSolve
    return _KrylovRuleSolve(rule, ϑ, σ, preconditioner, Float64(tolerance),
                            Int(maxIterations), Ref(0), Ref(true), Ref(0),
                            Ref(0))
end

function LinearAlgebra.ldiv!(Y::AbstractVecOrMat, F::_KrylovRuleSolve,
                             X::AbstractVecOrMat)::AbstractVecOrMat
    apply!(out, Z) = (applyRule!(out, F.rule, F.ϑ, Z); out .-= F.σ .* Z)
    iterations, converged = _minres!(_asMatrix(Y), apply!, F.preconditioner,
                                     _asMatrix(X); F.tolerance,
                                     F.maxIterations)
    F.iterations[] = max(F.iterations[], iterations)
    F.converged[] &= converged
    F.iterationSum[] += iterations
    F.products[] += iterations * size(_asMatrix(X), 2)
    return Y
end

ruleInertia(F::_KrylovRuleSolve)::NTuple{3, Int} = throw(RuleUnsupportedError(
    "counts", "a rule block solved by MINRES has no inertia"))
perturbedPivots(::_KrylovRuleSolve)::Int = 0

# Preconditioned MINRES (Paige and Saunders 1975, in the preconditioned form
# of Elman, Silvester and Wathen, Algorithm 2.4) on each column of B, for a
# Hermitian operator `apply!(Y, X)` (Y = AX, for blocks) and a Hermitian
# positive definite preconditioner M (`ldiv!(Y, M, X)`, Y = M⁻¹X), from X = 0,
# into X. Each column runs its own recurrence, one product for the whole
# block per iteration, and stops once its residual in the M⁻¹ norm, |η|, is
# at most `tolerance` times its first; a stopped column's coefficients are
# zero, so it stays as it is. A is any Hermitian matrix, definite or not.
# Returns the iterations and whether every column met the tolerance.
function _minres!(X::AbstractMatrix, apply!, M, B::AbstractMatrix;
                  tolerance::Real, maxIterations::Integer)::Tuple{Int, Bool}
    T = promote_type(eltype(X), eltype(B))
    RealT = real(T)
    k = size(B, 2)
    fill!(X, 0)
    V, Vprevious = copyto!(similar(B, T), B), fill!(similar(B, T), 0)
    Z = similar(B, T)
    ldiv!(Z, M, V)
    W, Wprevious = fill!(similar(B, T), 0), fill!(similar(B, T), 0)
    AZ, Vnext, Znext = similar(B, T), similar(B, T), similar(B, T)
    γ = sqrt.(max.(real.(_columnDots(Z, V)), zero(RealT)))
    initial, η = copy(γ), copy(γ)
    γprevious = ones(RealT, k)
    s, sprevious = zeros(RealT, k), zeros(RealT, k)
    c, cprevious = ones(RealT, k), ones(RealT, k)
    active = [isfinite(g) && g > 0 for g in γ]
    iterations = 0
    while any(active) && iterations < maxIterations
        iterations += 1
        Z .*= _deviceRow(Z, [active[j] ? inv(γ[j]) : zero(RealT)
                             for j in 1:k])
        apply!(AZ, Z)
        δ = real.(_columnDots(AZ, Z))
        Vnext .= AZ .- V .* _deviceRow(V, [active[j] ? δ[j] / γ[j] :
                                           zero(RealT) for j in 1:k]) .-
                 Vprevious .* _deviceRow(V, [active[j] ?
                                             γ[j] / γprevious[j] :
                                             zero(RealT) for j in 1:k])
        ldiv!(Znext, M, Vnext)
        γnext = sqrt.(max.(real.(_columnDots(Znext, Vnext)), zero(RealT)))
        α₀ = c .* δ .- cprevious .* s .* γ
        α₁ = sqrt.(α₀ .^ 2 .+ γnext .^ 2)
        α₂ = s .* δ .+ cprevious .* c .* γ
        α₃ = sprevious .* γ
        live = [active[j] && α₁[j] > 0 && isfinite(α₁[j]) for j in 1:k]
        cnext = [live[j] ? α₀[j] / α₁[j] : zero(RealT) for j in 1:k]
        snext = [live[j] ? γnext[j] / α₁[j] : zero(RealT) for j in 1:k]
        inverseα₁ = [live[j] ? inv(α₁[j]) : zero(RealT) for j in 1:k]
        # w⁽ʲ⁺¹⁾ = (z⁽ʲ⁾ − α₃w⁽ʲ⁻¹⁾ − α₂w⁽ʲ⁾)/α₁, into Wprevious, which is
        # then the newest.
        Wprevious .= (Z .- Wprevious .* _deviceRow(Z, α₃) .-
                      W .* _deviceRow(Z, α₂)) .* _deviceRow(Z, inverseα₁)
        W, Wprevious = Wprevious, W
        X .+= W .* _deviceRow(X, [live[j] ? cnext[j] * η[j] : zero(RealT)
                                  for j in 1:k])
        η = [live[j] ? -snext[j] * η[j] : η[j] for j in 1:k]
        V, Vprevious, Vnext = Vnext, V, Vprevious
        Z, Znext = Znext, Z
        γprevious, γ = γ, γnext
        sprevious, s = s, snext
        cprevious, c = c, cnext
        active = [live[j] && abs(η[j]) > tolerance * initial[j] &&
                  γ[j] > 0 for j in 1:k]
    end
    # Met the tolerance (a breakdown at an invariant Krylov space leaves
    # η = 0; one by rounding does not). A zero right-hand side is solved
    # exactly; a non-finite one never is.
    converged = all(j -> initial[j] == 0 ||
                         (isfinite(initial[j]) &&
                          abs(η[j]) <= tolerance * initial[j]), 1:k)
    return iterations, converged
end

# =============================================================================
# The rule rows of the iterative methods' preconditioners and congruences
# =============================================================================

# The preconditioners of the rule blocks for conjugate gradients at σ = 0:
# each rule's at its parameter with its block's rows of D, as (rows, M).
function _rulePreconditioners(q::Quadratic)::Vector
    q.rules === nothing && return []
    return map(q.rules) do term
        rows = blockRange(q.layout, term.block)
        ϑ = copy(term.ϑ)
        q.D === nothing || absorb!(ϑ, 1, 1, q.D.diag[rows])
        (rows, rulePreconditioner(term.rule, ϑ, zero(real(eltype(q)))))
    end
end

# Z[rows] = M⁻¹E[rows] for each rule block: the rule rows of a block-diagonal
# preconditioner, whose package rows the caller has formed.
function _preconditionRules!(Z::AbstractMatrix, E::AbstractMatrix,
                             preconditioners)::AbstractMatrix
    for (rows, M) in preconditioners
        block = similar(E, eltype(Z), length(rows), size(E, 2))
        ldiv!(block, M, copy(view(E, rows, :)))
        view(Z, rows, :) .= block
    end
    return Z
end

# The scaling of a Lanczos congruence on the rule rows: a constant,
# 1/√(the rules' scale), the largest of their norms (`_ruleNorms(q)`, formed
# once for every shift of a run), so that the rule block of N is
# R/‖R‖-sized; any positive scaling keeps the inertia (Sylvester), and only
# the speed depends on it (developer notes §11).
function _scaleRuleRows!(scaling::AbstractVector, q::Quadratic,
                         ruleNorms::AbstractVector)::AbstractVector
    q.rules === nothing && return scaling
    scale = maximum(real(eltype(scaling)).(ruleNorms))
    value = scale > 0 ? inv(sqrt(scale)) : one(real(eltype(scaling)))
    foreach(term -> fill!(view(scaling, blockRange(q.layout, term.block)),
                          value), q.rules)
    return scaling
end
