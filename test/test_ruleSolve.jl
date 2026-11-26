# Tests for the solvers with rule parts (src/rules/coupled.jl and the
# methods for rules without a factorization): counts at shifts across the
# spectrum against dense eigenvalues, solves against dense solves, the
# minimum eigenvalue, the definite checks, the structured errors, and the
# routes a rule's traits allow. The helpers (ruleQuadratic, denseRuleA, …)
# are in test_rules.jl.

# A user-defined rule from the minimal interface: an OperatorRule that only
# multiplies by a dense R₀ (no preconditioner, no factorization, no bounds).
struct ProductsOnlyRule{TM} <: OperatorRule
    R₀::TM
end
Quadratics.applyOperator!(Y, rule::ProductsOnlyRule, X) =
    multiply!(Y, rule.R₀, X)
Adapt.adapt_structure(to, rule::ProductsOnlyRule) =
    ProductsOnlyRule(adapt(to, rule.R₀))

# A rule whose factorization reports a perturbed pivot (as PARDISO's or
# cuDSS's would): its solves hold, its counts certify nothing.
struct PerturbingRule{TR} <: OperatorRule
    inner::TR
end
Quadratics.applyOperator!(Y, rule::PerturbingRule, X) =
    Quadratics.applyOperator!(Y, rule.inner, X)
Quadratics.hasRuleFactorization(::PerturbingRule) = true
struct PerturbedFactorization{F}
    inner::F
end
Quadratics.ruleFactorization(rule::PerturbingRule, ϑ, σ) =
    PerturbedFactorization(Quadratics.ruleFactorization(rule.inner, ϑ, σ))
LinearAlgebra.ldiv!(Y, F::PerturbedFactorization, X) = ldiv!(Y, F.inner, X)
Quadratics.ruleInertia(F::PerturbedFactorization) =
    Quadratics.ruleInertia(F.inner)
Quadratics.perturbedPivots(::PerturbedFactorization) = 1

# The shapes the coupled methods meet (see ruleQuadratic in test_rules.jl).
const RULE_SHAPES = [
    (kind = :operator, n₄ = 0, pairs = false, groups = true),
    (kind = :operator, n₄ = 0, pairs = true, groups = true),
    (kind = :operator, n₄ = 2, pairs = true, groups = true),
    (kind = :ports, n₄ = 0, pairs = true, groups = true),
    (kind = :ports, n₄ = 2, pairs = true, groups = true),
    (kind = :ports, n₄ = 0, pairs = true, groups = false),
    (kind = :operator, n₄ = 0, pairs = true, groups = true,
     ruleCouplings = false)]

# Shifts across the spectrum: between the eigenvalues, near them (10⁻⁶ of
# the spread away), at the package's diagonal entries (which puts them in the
# small set S) and outside.
function testShifts(values, packageDiagonal)
    spread = maximum(abs, values) + 1
    middles = (values[1:end-1] .+ values[2:end]) ./ 2
    near = vcat(values .- 1e-6 * spread, values .+ 1e-6 * spread)
    return vcat(values[1] - spread, middles, near, packageDiagonal,
                values[end] + spread)
end

@testset "coupled counts against dense eigenvalues: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(500)
    for shape in RULE_SHAPES
        qc = ruleQuadratic(rng, T; shape...)
        q = onBackend(B, qc)
        values = sort(Float64.(real.(eigvals(Hermitian(ComplexF64.(
            denseRuleA(qc)))))))
        ruleRows = Quadratics.blockRange(qc.layout, 1)
        package = setdiff(1:qc.n, ruleRows)
        systems = Quadratics._ShiftedSystems(q, DirectEigen(T), Workspace())
        resolution = 1e-12 * (maximum(abs, values) + 1)
        for σ in testShifts(values, Float64.(qc.D.diag[package]))
            # Counts are exact wherever no eigenvalue is within the
            # resolution of the shift.
            minimum(abs, values .- σ) > resolution || continue
            @test Quadratics._countBelow(systems, real(T)(σ)) ==
                  count(<(σ), values)
        end
    end
end

@testset "coupled solves against dense solves: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(501)
    for shape in RULE_SHAPES, shift in (0.0, 6.0)
        qc = ruleQuadratic(rng, T; shape..., shift)
        q = onBackend(B, qc)
        A = denseRuleA(qc)
        b = denseLinear(qc)
        values = eigvals(Hermitian(ComplexF64.(A)))
        r = solve(q)
        @test Array(r.x) ≈ A \ b rtol = 1e5 * eps(real(T))
        @test r.residual < 10 * eps(real(T))
        @test r.negativeCount == count(<(0), real.(values))
        @test r.status === (any(<(0), real.(values)) ? :notConcave :
                            :converged)
        W = rnd(rng, T, qc.n, 3)
        fields = solve(q, B.to(W))
        @test Array(fields.x) ≈ A \ W rtol = 1e5 * eps(real(T))
        # The combined solve, bit for bit the separate ones.
        x, Y = B.to(zeros(T, qc.n)), B.to(zeros(T, qc.n, 3))
        stationary, both = solve!(x, Y, q, B.to(W))
        @test Array(x) == Array(r.x) && Array(Y) == Array(fields.x)
        @test stationary.negativeCount == r.negativeCount
        # Without the status counts: the same x.
        quick = solve(q; method = DirectSolve(T; statusCounts = false))
        @test Array(quick.x) == Array(r.x)
        @test quick.negativeCount == r.negativeCount
    end
end

@testset "coupled minimum eigenvalue and definite checks: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(502)
    for shape in RULE_SHAPES, shift in (0.0, 8.0)
        qc = ruleQuadratic(rng, T; shape..., shift)
        q = onBackend(B, qc)
        A = denseRuleA(qc)
        # The reference eigenvalues in T (the pure-Julia Jacobi method for
        # the high-precision tiers).
        values = real(T) <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin = minimum(values)
        check = definiteCheck(q)
        scale = max(abs(λmin), 1)
        @test abs(check.λ - λmin) <= 1e3 * eps(real(T)) * scale
        @test check.bracket[1] <= λmin + 1e3 * eps(real(T)) * scale
        @test check.bracket[2] >= λmin - 1e3 * eps(real(T)) * scale
        w = Array(check.w)
        @test norm(A * w - λmin * w) <= 1e4 * eps(real(T)) * opnorm(A)
        @test check.negativeCount == count(<(0), values)
        counts = definiteCheck(q; method = InertiaCount(T))
        @test counts.status === (λmin > 0 ? :definite : :notConcave)
        λmin < 0 && @test counts.negativeCount == count(<(0), values)
    end
end

@testset "rule parts: the small set, two rules, a lone rule block" begin
    rng = Xoshiro(503)
    T = Float64
    # A package coordinate whose diagonal sits at the shift: it joins S, and
    # its coupling to the rule becomes a column of the border.
    qc = ruleQuadratic(rng, T; kind = :ports, pairs = false)
    qc.D.diag[7] = 0.0                  # block 2's first coordinate, coupled
    A = denseRuleA(qc)
    @test solve(qc).x ≈ A \ denseLinear(qc) rtol = 1e-10
    values = eigvals(Hermitian(A))
    systems = Quadratics._ShiftedSystems(qc, DirectEigen(), Workspace())
    _, compressed, σᵦ = Quadratics._shifted(systems, 0.0)
    system = Quadratics._solvingSystem(systems, nothing, compressed, σᵦ, 0.0)
    @test 7 in Array(system.package.S)
    for σ in (-1e-9, 0.0, 1e-9, 0.5)
        @test Quadratics._countBelow(systems, σ) == count(<(σ), values)
    end

    # Two rules, on blocks 1 and 3, with block 2 coupled to each at
    # different coordinates and a factor group across all three.
    m₁, n₂, m₃ = 4, 5, 3
    rules = [RuleTerm(1, DenseRule(randomHermitian(rng, T, m₁)),
                      DiagonalParameter(randn(rng, m₁))),
             RuleTerm(3, DensePortRule(randn(rng, m₃, m₃)),
                      PortParameter(randomPortBlocks(rng, T, m₃, 2)))]
    couplings = [PointwiseCoupling(1, 2, 1:2, 1:2, randn(rng, 2)),
                 PointwiseCoupling(2, 3, 3:5, 1:3, randn(rng, 3);
                                   ports = (1, 2))]
    n = m₁ + n₂ + m₃
    q2 = Quadratic(n; b = randn(rng, n), D = randn(rng, n), rules, couplings,
                   blockSizes = [m₁, n₂, m₃],
                   lowRank = LowRank(randn(rng, n, 2), randn(rng, 2),
                                     [1.0 0; 0 -1]))
    A2 = denseRuleA(q2)
    @test solve(q2).x ≈ A2 \ denseLinear(q2) rtol = 1e-10
    @test definiteCheck(q2).λ ≈ eigmin(Hermitian(A2)) rtol = 1e-12
    systems2 = Quadratics._ShiftedSystems(q2, DirectEigen(), Workspace())
    values2 = eigvals(Hermitian(A2))
    for σ in values2[1:end-1] .+ diff(values2) ./ 2
        @test Quadratics._countBelow(systems2, σ) == count(<(σ), values2)
    end

    # A quadratic that is only a rule block (with a factored part).
    m = 6
    lone = Quadratic(m; b = randn(rng, m),
                     rules = RuleTerm(1, DenseRule(randomHermitian(rng, T, m)),
                                      DiagonalParameter(0.5, randn(rng, m))),
                     lowRank = LowRank(randn(rng, m), 1.0, 2.0))
    Al = denseRuleA(lone)
    @test solve(lone).x ≈ Al \ denseLinear(lone) rtol = 1e-10
    @test definiteCheck(lone).λ ≈ eigmin(Hermitian(Al)) rtol = 1e-12
    # A rule term with weight 0: only its diagonal.
    zero₀ = Quadratic(m; b = randn(rng, m), rules = RuleTerm(1,
        DenseRule(randomHermitian(rng, T, m)), DiagonalParameter(0.0,
                                                                 1 .+ rand(rng, m))))
    @test solve(zero₀).x ≈ denseRuleA(zero₀) \ denseLinear(zero₀) rtol = 1e-12
end

@testset "rule parts: the precision of the direct methods (BigFloat)" begin
    # A stiff factored direction across the rule block and a graded package
    # side: the subset-sum shape with a rule. The coupled solve keeps the
    # factored offset, as §6's solve does, and its λ_min the relative
    # accuracy of the counts.
    rng = Xoshiro(504)
    m, n₂ = 6, 6
    n = m + n₂
    s = Float64.(rand(rng, 1:2^20, n))
    v = sum(s) / 2
    λ = 10.0 .^ range(-3, 3; length = n)
    R₀ = randomHermitian(rng, Float64, m) ./ 10
    rule = RuleTerm(1, DenseRule(R₀), DiagonalParameter(1.0, zeros(m)))
    q = Quadratic(n; b = λ ./ 2, D = λ, blockSizes = [m, n₂],
                  lowRank = LowRank(s, -v), rules = rule,
                  couplings = PointwiseCoupling(1, 2, 0.1 .* sqrt.(λ[1:m] .*
                                                                  λ[m+1:n])))
    A = denseRuleA(q; W = BigFloat)
    b = denseLinear(q; W = BigFloat)
    x = solve(q).x
    reference = A \ b
    @test Float64(norm(big.(x) - reference, Inf) / norm(reference, Inf)) <
          1e-13
    # λ_min to the relative accuracy of the counts, checked by the counts of
    # the exact matrix (the pure-Julia Bunch–Kaufman in BigFloat), since a
    # dense Float64 eigensolver resolves it only to ε‖A‖ ≈ 10⁻⁴ here.
    λmin = definiteCheck(q).λ
    δ = 1e-12 * abs(λmin)
    count(σ) = hermitianInertia(JuliaBackend(), A - big(σ) * I)[2]
    @test count(λmin - δ) == 0 && count(λmin + δ) >= 1
    systems = Quadratics._ShiftedSystems(q, DirectEigen(), Workspace())
    @test Quadratics._countBelow(systems, λmin - δ) == 0
    @test Quadratics._countBelow(systems, λmin + δ) >= 1
end

@testset "rule parts: structured errors and the routes of the traits" begin
    rng = Xoshiro(505)
    m = 4
    rule = DenseRule(randomHermitian(rng, Float64, m))
    ϑ = DiagonalParameter(randn(rng, m))
    # A coupling between two rule blocks: products work, solvers refuse.
    q = Quadratic(2m; D = ones(2m), blockSizes = [m, m],
                  rules = [RuleTerm(1, rule, ϑ), RuleTerm(2, rule, ϑ)],
                  couplings = PointwiseCoupling(1, 2, ones(m)))
    @test applyA(q, ones(2m)) ≈ denseRuleA(q) * ones(2m)
    @test_throws RuleCouplingError solve(q)
    @test_throws RuleCouplingError definiteCheck(q)
    # A package component that touches two pixels of a rule: one coupling
    # cannot (its maps are one-to-one), two can.
    @test_throws ArgumentError PointwiseCoupling(2, 1, [1, 1], [1, 2],
                                                 [1.0, 1.0])
    q = Quadratic(m + 2; D = ones(m + 2), blockSizes = [m, 2],
                  rules = RuleTerm(1, rule, ϑ),
                  couplings = [PointwiseCoupling(2, 1, [1], [1], [1.0]),
                               PointwiseCoupling(2, 1, [1], [2], [1.0])])
    err = try solve(q) catch caught; caught end
    @test err isa RuleCouplingError && occursin("pixels 1 and 2",
                                                sprint(showerror, err))
    # Port couplings that an operator rule's parameter cannot absorb are
    # refused at construction (no such port); a port rule absorbs them.

    # A rule without a factorization: the counting methods name the route.
    plain = Quadratic(m; b = ones(m),
                      rules = RuleTerm(1, ProductsOnlyRule(randomHermitian(
                          rng, Float64, m)), DiagonalParameter(4 .+ rand(rng, m))))
    err = try definiteCheck(plain) catch caught; caught end
    @test err isa RuleUnsupportedError && occursin("TwoPathDavidson",
                                                   sprint(showerror, err))
    @test_throws RuleUnsupportedError definiteCheck(plain;
                                                    method = InertiaCount())

    # A factorization with a perturbed pivot: solves, but counts nothing.
    perturbing = Quadratic(m; b = ones(m), rules = RuleTerm(1,
        PerturbingRule(rule), DiagonalParameter(4 .+ rand(rng, m))))
    r = solve(perturbing)
    @test r.x ≈ denseRuleA(Quadratic(m; b = ones(m), rules = RuleTerm(1,
        rule, only(perturbing.rules).ϑ))) \ ones(m) rtol = 1e-12
    @test r.negativeCount === nothing && r.status === :converged
    @test_throws RuleUnsupportedError definiteCheck(perturbing;
                                                    method = InertiaCount())
end
