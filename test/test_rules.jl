# Tests for rule parts (src/rules/): the reference rules, rule terms in
# quadratics, every operation of a quadratic with rule parts against an
# independent dense reference (built on the host from the raw parts, by
# loops), weighted sums and placement. On plain arrays and on JLArrays with
# scalar indexing disabled (runtests.jl). The solvers with rule parts are
# tested in test_ruleSolve.jl.

using Quadratics: RuleTerm, DiagonalParameter, PortParameter, DenseRule,
    DensePortRule, RulePart, OperatorRule, PortRule, RuleCouplingError,
    RuleUnsupportedError, applyRule!, ruleFactorization, ruleInertia,
    hasRuleFactorization, rulePreconditioner, ruleNormBound, absorb!,
    combineParameters!, parameterSize, absorbsPorts, portCount,
    TwoPathDavidson, ShiftInvertDavidson

# =============================================================================
# Helpers shared with test_ruleSolve.jl and test_conformance.jl
# =============================================================================

randomHermitian(rng, T, m) = (M = rnd(rng, T, m, m); (M + M') / 2)

# Per-pixel Hermitian blocks, m × r × r, real on the diagonal.
function randomPortBlocks(rng, T, m, r; scale = 1)
    blocks = zeros(T, m, r, r)
    for j in 1:r, l in j:r
        if j == l
            blocks[:, j, j] .= scale .* real.(rnd(rng, T, m))
        else
            v = scale .* rnd(rng, T, m)
            blocks[:, j, l] .= v
            blocks[:, l, j] .= conj.(v)
        end
    end
    return blocks
end

# The dense R(ϑ) of a reference rule, from its matrices, in the working
# precision W (the rule's own by default; BigFloat for an exact reference of
# the stored data).
denseRule(rule::DenseRule, ϑ::DiagonalParameter, W = nothing) =
    _as(W, ϑ.weight) .* _as(W, Array(rule.R₀)) + Diagonal(_as(W, Array(ϑ.d)))
function denseRule(rule::DensePortRule, ϑ::PortParameter, W = nothing)
    blocks = _as(W, Array(ϑ.blocks))
    m, r = size(blocks, 1), size(blocks, 2)
    Φ = [j == 1 ? Matrix{eltype(blocks)}(I, m, m) :
                  _as(W, Array(rule.ports[j - 1])) for j in 1:r]
    return sum(Φ[j]' * Diagonal(blocks[:, j, l]) * Φ[l] for j in 1:r, l in 1:r)
end
portMatrix(rule::DensePortRule, j, W = nothing) =
    _as(W, Array(rule.ports[j - 1]))
# x in the working precision: as it is, or converted to W (complex(W) for
# complex x).
_as(::Nothing, x) = x
_as(W::Type, x::Number) = x isa Complex ? complex(W)(x) : W(x)
_as(W::Type, x::AbstractArray) =
    eltype(x) <: Complex ? complex(W).(x) : W.(x)

# The dense A of a quadratic with rule parts, entry by entry from its parts on
# the host: the diagonal, the factor groups on their supports, every coupling
# (plain ones as entries; on a rule's port j as rows of Lⱼ: x_kᴴ ξ (Lⱼx_l) for
# pₗ = j), and each rule term's dense R(ϑ). With W (BigFloat), every part is
# converted before any arithmetic: the exact A of the stored data.
function denseRuleA(q; W = nothing)
    qc = adapt(Array, q)
    n = qc.n
    T = W === nothing ? eltype(qc) :
        eltype(qc) <: Complex ? complex(W) : W
    layout = qc.layout
    range(k) = Quadratics.blockRange(layout, k)
    A = zeros(T, n, n)
    if qc.D !== nothing
        for i in 1:n
            A[i, i] += _as(W, qc.D.diag[i])
        end
    end
    for group in something(qc.lowRank, ())
        rows = reduce(vcat, (collect(range(k)) for k in group.support))
        U = _as(W, group.U)
        A[rows, rows] .+= U * _as(W, group.C) * U'
    end
    ruleOn = Dict(term.block => term for term in something(qc.rules, ()))
    for x in something(qc.couplings, ())
        ok, ol = layout.offsets[x.k], layout.offsets[x.l]
        pk, pl = x.ports
        for (r, c, ξ) in zip(x.rows, x.cols, _as(W, x.ξ))
            if (pk, pl) == (1, 1)
                A[ok + r, ol + c] += ξ
                A[ol + c, ok + r] += conj(ξ)
            elseif pl >= 2                    # the rule on block l
                row = ξ .* portMatrix(ruleOn[x.l].rule, pl, W)[c, :]
                A[ok + r, range(x.l)] .+= row
                A[range(x.l), ok + r] .+= conj.(row)
            else                              # the rule on block k
                column = conj.(portMatrix(ruleOn[x.k].rule, pk, W)[r, :]) .* ξ
                A[range(x.k), ol + c] .+= column
                A[ol + c, range(x.k)] .+= conj.(column)
            end
        end
    end
    for term in something(qc.rules, ())
        A[range(term.block), range(term.block)] .+= denseRule(term.rule,
                                                              term.ϑ, W)
    end
    return A
end

# The linear part of q as a polynomial, b − Σ_g U_gC_gβ_g (without diagonal
# offsets), on the host; with W, from the parts converted first.
function denseLinear(q; W = nothing)
    W === nothing && return Array(Quadratics.linearTerm(adapt(Array, q)))
    qc = adapt(Array, q)
    qc.offsets === nothing || error("denseLinear: offsets not supported")
    b = qc.b === nothing ? zeros(eltype(qc) <: Complex ? complex(W) : W,
                                 qc.n) : _as(W, qc.b)
    for group in something(qc.lowRank, ())
        rows = reduce(vcat, (collect(Quadratics.blockRange(qc.layout, k))
                             for k in group.support))
        b[rows] .-= _as(W, group.U) * (_as(W, group.C) * _as(W, group.β))
    end
    return b
end

# A quadratic with a rule on block 1 (m coordinates) and package blocks
# around it, the shapes the coupled methods meet:
#
# - `kind`: :operator (a DenseRule) or :ports (a DensePortRule with r ports);
# - `pairs`: block 2 (n₂) coupled to block 3 (n₃) entrywise, the package's
#   pairs; `chains`: block 4 (n₄) coupled to block 3 as well, so that
#   y₂ᵢ–y₃ᵢ–y₄ᵢ are components of three (the sparse engine);
# - every package block coupled to the rule at its pixels i on port 1 (block
#   2) and, for :ports, on port 2 (block 3), so that each component touches
#   one pixel;
# - a diagonal, a linear part and factor groups: one on every block, one on
#   blocks 1 and 3 with an indefinite core, one on the package side.
#
# `shift` moves the package's diagonal (and the rule's) up, for definiteness.
function ruleQuadratic(rng, T; kind = :operator, m = 6, n₂ = 4, n₃ = 3,
                       n₄ = 0, r = 2, pairs = true, factorization = true,
                       preconditioner = :spectral, shift = 0.0,
                       couplingScale = 0.5, rank = 2, groups = true,
                       ruleCouplings = true)
    RealT = real(T)
    sizes = n₄ > 0 ? [m, n₂, n₃, n₄] : [m, n₂, n₃]
    n = sum(sizes)
    couplings = PointwiseCoupling[]
    pairs && push!(couplings, PointwiseCoupling(
        2, 3, 1:min(n₂, n₃), 1:min(n₂, n₃),
        couplingScale .* rnd(rng, T, min(n₂, n₃))))
    n₄ > 0 && push!(couplings, PointwiseCoupling(
        3, 4, 1:min(n₃, n₄), 1:min(n₃, n₄),
        couplingScale .* rnd(rng, T, min(n₃, n₄))))
    if ruleCouplings
        push!(couplings, PointwiseCoupling(
            2, 1, 1:min(n₂, m), 1:min(n₂, m),
            couplingScale .* rnd(rng, T, min(n₂, m))))
        kind === :ports && push!(couplings, PointwiseCoupling(
            3, 1, 1:min(n₃, m), 1:min(n₃, m),
            couplingScale .* rnd(rng, T, min(n₃, m)); ports = (1, 2)))
    end
    if kind === :operator
        rule = DenseRule(randomHermitian(rng, T, m); factorization,
                         preconditioner)
        ϑ = DiagonalParameter(RealT(1.5), RealT.(shift .+ randn(rng, m)))
    else
        rule = DensePortRule((0.5 .* rnd(rng, T, m, m) for _ in 2:r)...;
                             factorization, preconditioner)
        blocks = randomPortBlocks(rng, T, m, r)
        blocks[:, 1, 1] .+= shift
        ϑ = PortParameter(blocks)
    end
    lowRank = LowRank[]
    if groups && rank > 0
        M = rnd(rng, T, rank, rank)
        push!(lowRank, LowRank(rnd(rng, T, n, rank), rnd(rng, T, rank),
                               Hermitian(M * M')))
        push!(lowRank, LowRank(rnd(rng, T, m + n₃, 2), rnd(rng, T, 2),
                               T[1 0; 0 -1] ./ 2; support = [1, 3]))
        push!(lowRank, LowRank(rnd(rng, T, n₂ + n₃, 1), rnd(rng, T, 1),
                               ones(T, 1, 1); support = [2, 3]))
    end
    return Quadratic{T}(n; c = randn(rng), b = rnd(rng, T, n),
                        D = RealT.(shift .+ randn(rng, n)),
                        lowRank = isempty(lowRank) ? nothing : lowRank,
                        couplings = isempty(couplings) ? nothing : couplings,
                        blockSizes = sizes,
                        rules = RuleTerm(1, rule, ϑ))
end

# A quadratic on the device of backend B: adapt moves the parameters and the
# reference rule's matrices.
onBackend(B, q) = B.to(q)

# =============================================================================
# The reference rules and the parameters
# =============================================================================

@testset "rule parameters: $T" for T in (Float64, ComplexF64)
    rng = Xoshiro(400)
    m = 5
    d = randn(rng, m)
    ϑ = DiagonalParameter(2, d)
    @test ϑ.weight === 2.0 && ϑ.d == d && ϑ.d !== d          # copied
    @test DiagonalParameter(d).weight == 1
    @test parameterSize(ϑ) == m
    @test_throws ArgumentError DiagonalParameter(1.0, [1.0im, 2.0])
    blocks = randomPortBlocks(rng, T, m, 3)
    p = PortParameter(blocks)
    @test p.blocks == blocks && p.blocks !== blocks && parameterSize(p) == m
    bad = copy(blocks)
    bad[2, 1, 2] += 1
    @test_throws ArgumentError PortParameter(bad)       # not Hermitian
    T <: Complex && (bad = copy(blocks); bad[1, 2, 2] += 1im;
                     @test_throws ArgumentError PortParameter(bad))
    @test_throws DimensionMismatch PortParameter(zeros(T, m, 2, 3))

    # Absorption: R(ϑ) gains Lⱼᴴ diag(v) Lₗ (and the adjoint).
    @test absorbsPorts(ϑ, (1,)) && !absorbsPorts(ϑ, (1, 2))
    @test absorbsPorts(p, (1, 3)) && !absorbsPorts(p, (4,))
    v = randn(rng, m)
    @test absorb!(copy(ϑ), 1, 1, v).d ≈ d .+ v
    @test_throws ArgumentError absorb!(copy(ϑ), 1, 2, v)
    w = rnd(rng, T, m)
    absorbed = absorb!(copy(p), 1, 3, w)
    @test absorbed.blocks[:, 1, 3] ≈ blocks[:, 1, 3] .+ w
    @test absorbed.blocks[:, 3, 1] ≈ conj.(absorbed.blocks[:, 1, 3])
    @test_throws ArgumentError absorb!(copy(p), 3, 1, w)

    # Linear combinations, also into one of the sources.
    ϑ2 = DiagonalParameter(-1.0, randn(rng, m))
    c = combineParameters!(copy(ϑ), [0.5, 2.0], [ϑ, ϑ2])
    @test c.weight ≈ 0.5 * 2 + 2 * (-1) && c.d ≈ 0.5 .* d .+ 2 .* ϑ2.d
    into = copy(ϑ)
    combineParameters!(into, [3.0], [into])
    @test into.d ≈ 3 .* d && into.weight ≈ 6
    p2 = PortParameter(randomPortBlocks(rng, T, m, 3))
    pc = combineParameters!(copy(p), [1.0, -1.0], [p, p2])
    @test pc.blocks ≈ blocks .- p2.blocks
end

@testset "reference rules: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(401)
    m = 6
    R₀ = randomHermitian(rng, T, m)
    rule = B.to(DenseRule(R₀))
    @test rule isa OperatorRule && hasRuleFactorization(rule)
    @test !hasRuleFactorization(DenseRule(R₀; factorization = false))
    # Not Hermitian.
    @test_throws ArgumentError DenseRule(rnd(rng, T, m, m) .+ 1)
    @test_throws ArgumentError DenseRule(R₀; preconditioner = :nope)
    ϑ = B.to(DiagonalParameter(1.5, randn(rng, m)))
    X = B.to(rnd(rng, T, m, 3))
    Y = applyRule!(similar(X), rule, ϑ, X)
    reference = denseRule(DenseRule(R₀), DiagonalParameter(1.5, Array(ϑ.d)))
    @test Array(Y) ≈ reference * Array(X) rtol = tolerance(T)
    @test ruleNormBound(rule, ϑ) >= opnorm(reference) * (1 - 1e-12)

    # The factorization: solves and the exact inertia at a shift.
    σ = 0.3
    F = ruleFactorization(rule, ϑ, σ)
    shifted = reference - σ * I
    Z = similar(X)
    ldiv!(Z, F, X)
    @test Array(Z) ≈ shifted \ Array(X) rtol = 1e3 * tolerance(T)
    values = eigvals(Hermitian(ComplexF64.(shifted)))
    @test ruleInertia(F) == (count(>(0), values), count(<(0), values), 0)
    @test Quadratics.perturbedPivots(F) == 0
    @test Quadratics.backwardError(F) < 1e3 * eps(real(T))

    # The preconditioners: positive definite, and the spectral one is |R − σ|⁻¹.
    for kind in (:spectral, :diagonal, :identity)
        M = rulePreconditioner(B.to(DenseRule(R₀; preconditioner = kind)), ϑ,
                               σ)
        V = similar(X)
        ldiv!(V, M, X)
        @test all(>(0), real.(diag(Array(X)' * Array(V))))
        kind === :spectral && @test Array(V) ≈
            (sqrt(Hermitian(ComplexF64.(shifted)^2)) \ Array(X)) rtol = 1e-8
    end

    # A port rule: R(ϑ) = Σⱼₗ Lⱼᴴ diag(ϑⱼₗ) Lₗ.
    L₂, L₃ = rnd(rng, T, m, m), rnd(rng, T, m, m)
    prule = B.to(DensePortRule(L₂, L₃))
    @test portCount(prule) == 3
    blocks = randomPortBlocks(rng, T, m, 3)
    pϑ = B.to(PortParameter(blocks))
    reference = denseRule(DensePortRule(L₂, L₃), PortParameter(blocks))
    @test Array(applyRule!(similar(X), prule, pϑ, X)) ≈
          reference * Array(X) rtol = tolerance(T)
    @test ruleNormBound(prule, pϑ) >= opnorm(reference) * (1 - 1e-12)
    F = ruleFactorization(prule, pϑ, -0.2)
    values = eigvals(Hermitian(ComplexF64.(reference + 0.2I)))
    @test ruleInertia(F) == (count(>(0), values), count(<(0), values), 0)
    # A vector, and a view of a matrix, are products too.
    x = B.to(rnd(rng, T, m))
    @test Array(applyRule!(similar(x), prule, pϑ, x)) ≈
          reference * Array(x) rtol = tolerance(T)
end

# =============================================================================
# Rule terms in quadratics
# =============================================================================

@testset "rule terms: construction and labels" begin
    rng = Xoshiro(402)
    m = 4
    rule = DenseRule(randomHermitian(rng, Float64, m))
    ϑ = DiagonalParameter(randn(rng, m))
    q = Quadratic(m + 3; D = ones(m + 3), blockSizes = [m, 3],
                  rules = RuleTerm(1, rule, ϑ))
    @test q.labels == [:rule :matrix; :matrix :matrix]
    @test only(q.rules).rule === rule && only(q.rules).ϑ.d == ϑ.d &&
          only(q.rules).ϑ.d !== ϑ.d
    @test occursin("DenseRule on block 1", sprint(show, q))
    @test !occursin(":rule label without", sprint(show, q))
    @test eltype(Quadratic(m; rules = RuleTerm(1, DenseRule(
        randomHermitian(rng, ComplexF64, m)), ϑ))) == ComplexF64
    # The checks.
    @test_throws DimensionMismatch Quadratic(m + 3; blockSizes = [m, 3],
        rules = RuleTerm(2, rule, ϑ))
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        rules = [RuleTerm(1, rule, ϑ), RuleTerm(1, rule, ϑ)])
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        rules = RuleTerm(3, rule, ϑ))
    @test_throws ArgumentError Quadratic(m; rules = RuleTerm(1, rule,
        PortParameter(randomPortBlocks(rng, Float64, m, 1))))
    @test_throws ArgumentError Quadratic{Float64}(m; rules = RuleTerm(1,
        DenseRule(randomHermitian(rng, ComplexF64, m)), ϑ))
    prule = DensePortRule(randn(rng, m, m))
    @test_throws DimensionMismatch Quadratic(m; rules = RuleTerm(1, prule,
        PortParameter(randomPortBlocks(rng, Float64, m, 3))))
    @test_throws ArgumentError Quadratic(m; rules = "rule")
    # Ports beyond 1 only on a block with a port rule that has them.
    pϑ = PortParameter(randomPortBlocks(rng, Float64, m, 2))
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        couplings = PointwiseCoupling(2, 1, [1], [1], [1.0]; ports = (1, 3)),
        rules = RuleTerm(1, prule, pϑ))
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        couplings = PointwiseCoupling(2, 1, [1], [1], [1.0]; ports = (2, 1)),
        rules = RuleTerm(1, prule, pϑ))
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        couplings = PointwiseCoupling(2, 1, [1], [1], [1.0]; ports = (1, 2)),
        rules = RuleTerm(1, rule, ϑ))
    # A coupling given with k > l swaps its ports with its maps.
    x = PointwiseCoupling(2, 1, [1, 2], [3, 4], [1.0, 2.0]; ports = (1, 2))
    @test (x.k, x.l, x.rows, x.cols, x.ports) == (1, 2, [3, 4], [1, 2], (2, 1))

    # A label without a rule term is an undefined rule, as before; so is a
    # label between two blocks.
    for labels in ([:matrix :matrix; :matrix :rule],
                   [:matrix :rule; :rule :matrix])
        undefined = Quadratic(m + 3; D = ones(m + 3), blockSizes = [m, 3],
                              labels, rules = RuleTerm(1, rule, ϑ))
        @test_throws RuleUndefinedError evaluate(undefined, ones(m + 3))
        @test_throws RuleUndefinedError solve(undefined)
        @test occursin(":rule label without a rule term",
                       sprint(show, undefined))
    end
    # traceInner does not take rules.
    @test_throws RuleUnsupportedError traceInner(q, q)
    @test_throws RuleUnsupportedError traceInner(
        Quadratic(m + 3; D = ones(m + 3), blockSizes = [m, 3]), q)

    # copy shares the rule and copies the parameter; adapt moves both.
    qc = copy(q)
    @test only(qc.rules).rule === rule
    @test only(qc.rules).ϑ.d == only(q.rules).ϑ.d &&
          only(qc.rules).ϑ.d !== only(q.rules).ϑ.d
    qd = adapt(JLArray, q)
    @test only(qd.rules).ϑ.d isa JLArray && only(qd.rules).rule.R₀ isa JLArray
    @test Array(only(adapt(Array, qd).rules).ϑ.d) == only(q.rules).ϑ.d

    # A port coupling whose values meet the other parts on the device keeps
    # its ports (it was stored as a plain coupling).
    ported = PointwiseCoupling(2, 1, [1, 2], [1, 3], [0.3, -0.2];
                               ports = (1, 2))
    onHost = Quadratic(m + 3; D = ones(m + 3), blockSizes = [m, 3],
                       couplings = ported, rules = RuleTerm(1, prule, pϑ))
    mixed = @test_logs (:warn, r"different devices") match_mode = :any (
        Quadratic(m + 3; D = adapt(JLArray, ones(m + 3)), blockSizes = [m, 3],
                  couplings = ported,
                  rules = RuleTerm(1, adapt(JLArray, prule), pϑ)))
    @test only(mixed.couplings).ξ isa JLArray
    @test only(mixed.couplings).ports == only(onHost.couplings).ports == (2, 1)
    x₀ = randn(rng, m + 3)
    @test evaluate(mixed, adapt(JLArray, x₀)) ≈ evaluate(onHost, x₀)
end

@testset "operations with rule parts against dense references: \
          $(B.name), $T, $kind" for B in BACKENDS, T in B.eltypes,
                                    kind in (:operator, :ports)
    rng = Xoshiro(403)
    for (n₄, pairs, groups) in ((0, true, true), (2, true, true),
                                (0, false, false))
        qc = ruleQuadratic(rng, T; kind, n₄, pairs, groups)
        q = onBackend(B, qc)
        A = denseRuleA(qc)
        @test A ≈ A' atol = 10 * eps(real(T)) * norm(A)
        Q = Array(homogeneousMatrix(q))
        @test Q[2:end, 2:end] ≈ -A rtol = tolerance(T)
        @test Q[2:end, 1] ≈ denseLinear(qc) rtol = tolerance(T)
        n = qc.n
        x, Y = rnd(rng, T, n), rnd(rng, T, n, 3)
        value = Quadratics.constantTerm(qc) +
                2 * real(dot(denseLinear(qc), x)) - real(dot(x, A * x))
        scale = norm(A) * (1 + norm(x))^2
        @test agree(evaluate(q, B.to(x)), value, scale, T)
        @test agree(pair(q, B.to(x), B.to(Y)),
                    value - real(tr(Y' * A * Y)), scale * (1 + norm(Y))^2, T)
        F̂ = lift(B.to(x), B.to(Y))
        @test agree(hPair(q, F̂), pair(q, B.to(x), B.to(Y)),
                    scale * (1 + norm(Y))^2, T)
        @test Array(applyA(q, B.to(Y))) ≈ A * Y rtol = tolerance(T)
        @test Array(applyA(q, B.to(x))) ≈ A * x rtol = tolerance(T)
        Ĝ = hMul(q, lift(B.to(x)))
        @test vec(Array(Ĝ.body)) ≈ denseLinear(qc) - A * x rtol = tolerance(T)
        @test normBound(q) >= opnorm(A) * (1 - 1e-12)
        @test B.name == "CPU" || Ĝ.body isa B.array
    end
end

# =============================================================================
# Weighted sums and placement
# =============================================================================

@testset "weighted sums with rule parts: $(B.name), $T" for B in BACKENDS,
                                                            T in B.eltypes
    rng = Xoshiro(404)
    for kind in (:operator, :ports)
        q1c = ruleQuadratic(rng, T; kind)
        q1 = onBackend(B, q1c)
        # A second term with the same rule and another parameter, and a term
        # without rules on the same layout.
        rule = only(q1.rules).rule
        ϑ2 = kind === :operator ?
             DiagonalParameter(-0.5, randn(rng, 6)) :
             PortParameter(randomPortBlocks(rng, T, 6, 2))
        q2 = Quadratic{T}(q1.n; b = B.to(rnd(rng, T, q1.n)),
                          blockSizes = q1.layout.sizes,
                          rules = RuleTerm(1, rule, B.to(ϑ2)))
        q3 = onBackend(B, Quadratic{T}(q1.n; D = randn(rng, q1.n),
                                       blockSizes = q1.layout.sizes))
        α = [0.7, -1.3, 2.0]
        s = weightedSum(α, [q1, q2, q3])
        @test only(s.rules).rule === rule
        As = α[1] * denseRuleA(q1c) + α[2] * denseRuleA(q2) +
             α[3] * denseRuleA(q3)
        @test denseRuleA(s) ≈ As rtol = tolerance(T)
        @test Array(homogeneousMatrix(s))[2:end, 2:end] ≈ -As rtol =
            tolerance(T)
        # In place, from a plan, and into one of the terms.
        plan = sumPlan([q1, q2, q3])
        dest = weightedSum(α, plan)
        weightedSum!(dest, [1.0, 1.0, 1.0], plan)
        @test denseRuleA(dest) ≈ denseRuleA(q1c) + denseRuleA(q2) +
                                 denseRuleA(q3) rtol = tolerance(T)
        q2copy = copy(q2)
        weightedSum!(q2copy, [2.0, 1.0], [q2copy, q2])
        @test denseRuleA(q2copy) ≈ 3 * denseRuleA(q2) rtol = tolerance(T)
        @test denseRuleA(scale(-2, q1)) ≈ -2 * denseRuleA(q1c) rtol =
            tolerance(T)
        @test denseRuleA(q1 - q2) ≈ denseRuleA(q1c) - denseRuleA(q2) rtol =
            tolerance(T)
        # Different rules on one block do not combine; a destination without
        # the rule term is refused.
        other = Quadratic{T}(q1.n; blockSizes = q1.layout.sizes,
                             rules = RuleTerm(1, kind === :operator ?
                                 B.to(DenseRule(randomHermitian(rng, T, 6))) :
                                 B.to(DensePortRule(rnd(rng, T, 6, 6))),
                                 B.to(ϑ2)))
        @test_throws ArgumentError weightedSum([1, 1], [q1, other])
        @test_throws ArgumentError weightedSum!(copy(q3), [1, 1], [q1, q3])
        # A copy of the rule (equal matrices, another object, as adapting
        # terms one by one makes) combines, by ==; the sum keeps the lead's.
        copied = Quadratic{T}(q1.n; blockSizes = q1.layout.sizes,
                              rules = RuleTerm(1, B.to(deepcopy(adapt(
                                  Array, rule))), B.to(ϑ2)))
        @test only(copied.rules).rule !== rule
        @test only(copied.rules).rule == rule
        s2 = weightedSum([1.0, 1.0], [q1, copied])
        @test only(s2.rules).rule === rule
        @test denseRuleA(s2) ≈ denseRuleA(q1c) + denseRuleA(copied) rtol =
            tolerance(T)
    end
end

@testset "weighted sums in place into a narrower type: the sum, rounded \
          once: $(B.name), $T" for B in BACKENDS, T in machineTypes(B)
    # Part by part, weightedSum! into a destination of a narrower type gives
    # weightedSum's sum rounded once: b, the diagonal's parts with offsets,
    # the factor groups (merged columns accumulate their cores), the
    # couplings and the rule parameters. Until 2026-12-12 the offsets, the
    # merged cores and the parameters accumulated in the destination's type,
    # rounding at every term (docs/plans/review.md).
    rng = Xoshiro(405)
    S = T <: Complex ? ComplexF32 : Float32
    narrowed(q) = Quadratic{S}(q.n; c = q.c, b = q.b,
                               D = something(q.offsets, Some(q.D)),
                               lowRank = q.lowRank, couplings = q.couplings,
                               blockSizes = q.layout.sizes, rules = q.rules,
                               completeSquares = false)
    host(a) = Array(a)
    for kind in (:operator, :ports)
        q1 = onBackend(B, ruleQuadratic(rng, T; kind))
        rule = only(q1.rules).rule
        x = first(q1.couplings)
        sizes = q1.layout.sizes
        # The same group as q1's first (merged as fixed columns), a coupling
        # of the same pattern, offsets on block 2, and another parameter.
        q2 = Quadratic{T}(q1.n; blockSizes = sizes,
            D = OffsetDiagonal(B.to(rand(rng, q1.n)), B.to(rnd(rng, T, q1.n));
                               support = [2]),
            lowRank = first(q1.lowRank),
            couplings = PointwiseCoupling(x.k, x.l, x.rows, x.cols,
                                          B.to(rnd(rng, T, length(x.ξ)))),
            rules = RuleTerm(1, rule, B.to(kind === :operator ?
                DiagonalParameter(-0.5, randn(rng, sizes[1])) :
                PortParameter(randomPortBlocks(rng, T, sizes[1], 2)))))
        # A plain diagonal, whose part merges with q1's (both without
        # offsets), so that its entries accumulate.
        q3 = Quadratic{T}(q1.n; blockSizes = sizes,
                          D = B.to(randn(rng, q1.n)))
        terms = [q1, q2, q3]
        plan = sumPlan(terms; fixedColumns = fill(:all, 3))
        α = [0.7, -1.3, 2.1]
        fresh = weightedSum(α, plan)
        @test size(first(fresh.lowRank).U, 2) <
              size(first(q1.lowRank).U, 2) + size(first(q2.lowRank).U, 2)
        dest = narrowed(fresh)
        @test weightedSum!(dest, α, plan) === dest
        @test dest.c == S(fresh.c)
        @test host(dest.b) == S.(host(fresh.b))
        @test length(dest.offsets) == length(fresh.offsets) == 2
        for (part, f) in zip(dest.offsets, fresh.offsets)
            @test host(part.d) == real(S).(host(f.d))
            @test host(part.o) == S.(host(f.o))
        end
        @test host(dest.D.diag) ≈ host(fresh.D.diag) rtol = 4 * eps(Float32)
        for (group, f) in zip(dest.lowRank, fresh.lowRank)
            @test host(group.U) == S.(host(f.U)) &&
                  host(group.β) == S.(host(f.β)) &&
                  host(group.C) == S.(host(f.C))
        end
        for (coupling, f) in zip(dest.couplings, fresh.couplings)
            @test host(coupling.ξ) == S.(host(f.ξ))
        end
        ϑ, ϑf = only(dest.rules).ϑ, only(fresh.rules).ϑ
        if kind === :operator
            @test ϑ.weight == Float32(ϑf.weight) &&
                  host(ϑ.d) == Float32.(host(ϑf.d))
        else
            @test host(ϑ.blocks) == S.(host(ϑf.blocks))
        end
    end
end

@testset "placement of rule parts and port couplings: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(405)
    qc = ruleQuadratic(rng, T; kind = :ports, groups = false)
    q = onBackend(B, qc)
    # Reverse the blocks: the rule moves to block 3, the couplings reverse
    # (maps swapped, ξ conjugated, ports swapped).
    into = [3, 2, 1]
    e = embed(q, reverse(q.layout.sizes), into)
    @test only(e.rules).block == 3
    A, Ae = denseRuleA(qc), denseRuleA(e)
    permutation = vcat((collect(Quadratics.blockRange(qc.layout, k))
                        for k in sortperm(into))...)
    @test Ae ≈ A[permutation, permutation] rtol = tolerance(T)
    # Stored (1, 3) with the rule first, ports (2, 1); reversed, the rule is
    # the second block, ports (1, 2).
    @test all(x -> x.k < x.l, e.couplings)
    @test any(x -> x.ports == (2, 1), q.couplings)
    @test any(x -> x.ports == (1, 2), e.couplings)
    # Into a larger container with an extra block, summed with a term there.
    big = weightedSum([1.0], [place(q, [1, 3, 4])];
                      blockSizes = [q.layout.sizes[1], 2,
                                    q.layout.sizes[2:3]...])
    @test only(big.rules).block == 1
    @test denseRuleA(big)[[1:6; 9:15], [1:6; 9:15]] ≈ A rtol = tolerance(T)
end

# A port rule from products that knows its port's diagonal and column norms:
# its default preconditioner is Jacobi's, on the diagonal of R(ϑ).
struct DiagonalKnowingPortRule{TM} <: PortRule
    L::TM
end
Quadratics.portCount(::DiagonalKnowingPortRule) = 2
Quadratics.applyPort!(Y, rule::DiagonalKnowingPortRule, j, X) =
    multiply!(Y, rule.L, X)
Quadratics.applyPortAdjoint!(Y, rule::DiagonalKnowingPortRule, j, X) =
    multiply!(Y, rule.L', X)
Quadratics.portDiagonal(rule::DiagonalKnowingPortRule, j) = diag(rule.L)
Quadratics.portColumnNorms(rule::DiagonalKnowingPortRule, j) =
    vec(sum(abs2, rule.L; dims = 1))

@testset "port rules: Jacobi's preconditioner from the ports' diagonals" begin
    rng = Xoshiro(405)
    m = 7
    L = randn(rng, ComplexF64, m, m)
    blocks = randomPortBlocks(rng, ComplexF64, m, 2)
    blocks[:, 2, 2] .= 0.7          # a constant ϑ₂₂: the diagonal is exact
    ϑ = PortParameter(blocks)
    σ = 0.3
    d = real.(diag(denseRule(DensePortRule(L), ϑ))) .- σ
    expected = 1 ./ max.(abs.(d), sqrt(eps()) * maximum(abs, d))
    X = randn(rng, ComplexF64, m, 2)
    Y = similar(X)
    ldiv!(Y, rulePreconditioner(DiagonalKnowingPortRule(L), ϑ, σ), X)
    @test Y ≈ expected .* X
    # With a parameter of another kind, the identity.
    @test rulePreconditioner(DiagonalKnowingPortRule(L),
                             DiagonalParameter(ones(m)), σ) isa
          Quadratics._IdentityPreconditioner
end

# Rules whose own methods take untyped arguments, as a student writes them:
# an operator rule with a fused product of its own, and a port rule with
# every optional method. None may meet the generic defaults in an ambiguity.
struct FusedOperatorRule{TM} <: OperatorRule
    R₀::TM
end
Quadratics.applyOperator!(Y, rule::FusedOperatorRule, X) =
    multiply!(Y, rule.R₀, X)
Quadratics.applyRule!(Y, rule::FusedOperatorRule, ϑ, X) =
    (multiply!(Y, rule.R₀, X); Y .= ϑ.weight .* Y .+ ϑ.d .* X; Y)
Quadratics.rulePreconditioner(rule::FusedOperatorRule, ϑ, σ) =
    Quadratics._IdentityPreconditioner()
Quadratics.ruleWitnesses(rule::FusedOperatorRule, ϑ, count) =
    ones(size(rule.R₀, 1), 1)
struct UntypedPortRule{TM} <: PortRule
    L::TM
end
Quadratics.portCount(rule::UntypedPortRule) = 2
Quadratics.applyPort!(Y, rule::UntypedPortRule, j, X) = multiply!(Y, rule.L, X)
Quadratics.applyPortAdjoint!(Y, rule::UntypedPortRule, j, X) =
    multiply!(Y, rule.L', X)
Quadratics.portNormBound(rule::UntypedPortRule, j) = opnorm(rule.L)
Quadratics.portDiagonal(rule::UntypedPortRule, j) = diag(rule.L)
Quadratics.portColumnNorms(rule::UntypedPortRule, j) =
    vec(sum(abs2, rule.L; dims = 1))
Quadratics.ruleWitnesses(rule::UntypedPortRule, ϑ, count) = nothing

@testset "a rule's own untyped methods meet no ambiguity" begin
    rng = Xoshiro(406)
    m = 6
    R₀ = randomHermitian(rng, Float64, m)
    fused = FusedOperatorRule(R₀)
    ϑ = DiagonalParameter(0.5, randn(rng, m))
    X = randn(rng, m, 2)
    @test applyRule!(similar(X), fused, ϑ, X) ≈ 0.5 .* (R₀ * X) .+ ϑ.d .* X
    @test rulePreconditioner(fused, ϑ, 0.1) isa
          Quadratics._IdentityPreconditioner
    @test Quadratics.ruleWitnesses(fused, ϑ, 1) == ones(m, 1)
    port = UntypedPortRule(randn(rng, m, m))
    pϑ = PortParameter(randomPortBlocks(rng, Float64, m, 2))
    @test ruleNormBound(port, pϑ) > 0
    @test rulePreconditioner(port, pϑ, 0.1) isa
          Quadratics._DiagonalPreconditioner
    @test Quadratics.ruleWitnesses(port, pϑ, 2) === nothing
    # And in a quadratic: TwoPathDavidson starts from the witness.
    q = Quadratic(m + 2; D = vcat(zeros(m), ones(2)), blockSizes = [m, 2],
                  rules = RuleTerm(1, fused, DiagonalParameter(1.0,
                                                               fill(5.0, m))))
    check = definiteCheck(q; method = TwoPathDavidson())
    A = cat(R₀ + 5I, Matrix(1.0I, 2, 2); dims = (1, 2))
    @test check.λ ≈ eigmin(Hermitian(A)) rtol = 1e-10
end

@testset "hasNormBound: whether the norm's bound is one" begin
    rng = Xoshiro(407)
    m = 6
    R₀ = randomHermitian(rng, Float64, m)
    L = randn(rng, m, m)
    ϑ = DiagonalParameter(0.5, randn(rng, m))
    pϑ = PortParameter(randomPortBlocks(rng, Float64, m, 2))
    quadratic(rule, parameter) =
        Quadratic(m + 2; D = vcat(zeros(m), ones(2)), blockSizes = [m, 2],
                  rules = RuleTerm(1, rule, parameter))
    # Without rule parts the bounds are the structure's.
    @test hasNormBound(Quadratic(3; D = ones(3)))
    # An operator rule bounds with its ‖R₀‖ (the reference gives it), or
    # where its weight is zero; from products alone its norm is an estimate.
    @test hasNormBound(quadratic(DenseRule(R₀), ϑ))
    @test !hasNormBound(quadratic(FusedOperatorRule(R₀), ϑ))
    @test hasNormBound(quadratic(FusedOperatorRule(R₀),
                                 DiagonalParameter(0.0, ϑ.d)))
    # A port rule bounds with every port's norm.
    @test hasNormBound(quadratic(DensePortRule(L), pϑ))
    @test hasNormBound(quadratic(UntypedPortRule(L), pϑ))
    @test !hasNormBound(quadratic(DiagonalKnowingPortRule(L), pϑ))
    # Where it holds, the bounds hold the dense spectrum.
    for q in (quadratic(DenseRule(R₀), ϑ),
              quadratic(DensePortRule(L), pϑ))
        lower, upper = spectrumBounds(q)
        extremes = extrema(eigvals(Hermitian(denseRuleA(q))))
        slack = 1e-12 * normBound(q)
        @test lower <= extremes[1] + slack && upper >= extremes[2] - slack
    end
end
