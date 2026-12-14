# Tests for the filtered one-sided certificate (src/certificate.jl): it
# certifies definite quadratics, with and without rule parts and on the
# device, never an indefinite one (even with a wrong interval), and its step
# count and degree follow their formulas. Helpers (ruleQuadratic,
# denseRuleA, …) come from helpers.jl.

using Quadratics: filteredCertificate, CertificateReport

@testset "filtered certificate: the step count and the degree" begin
    # Kuczyński–Woźniakowski at n = 10⁷, δ = 10⁻¹⁰: 2k − 1 ≥ 44.7.
    @test Quadratics._certificateSteps(10^7, 1e-10) == 23
    @test Quadratics._certificateSteps(100, 1e-10) == 19   # 2k − 1 ≥ 36.5
    # The degree: the least d with cosh(d·acosh|x(0)|) ≥ growth.
    q = Quadratic(3; D = [1.0, 2.0, 100.0])
    report = filteredCertificate(q; lower = 0.5, upper = 101.0)
    atZero = (101 + 0.5) / (101 - 0.5)
    @test cosh(report.degree * acosh(atZero)) >= 2 >
          cosh((report.degree - 1) * acosh(atZero))
    @test report.certified && report.products ==
          2 * report.degree * report.steps + 1
    # Certifying no eigenvalue at or below `below`: the degree reaches the
    # growth at x(below), and below = 0 is the certificate at zero, bit for
    # bit.
    atBelow = (101 + 0.5 - 2 * 0.25) / (101 - 0.5)
    shifted = filteredCertificate(q; lower = 0.5, upper = 101.0, below = 0.25)
    @test cosh(shifted.degree * acosh(atBelow)) >= 2 >
          cosh((shifted.degree - 1) * acosh(atBelow))
    @test shifted.certified && shifted.below == 0.25
    explicit = filteredCertificate(q; lower = 0.5, upper = 101.0, below = 0)
    @test explicit.estimate == report.estimate &&
          explicit.degree == report.degree && report.below == 0
    # Near the wall upper/lower is large and 1 + δ rounds in the working
    # precision; the degree, computed in BigFloat, still reaches the growth
    # (it had come out too small, or thrown an InexactError).
    for (lower, upper) in ((1.0, 1e4), (1.0, 1e8), (1.0, 1e12),
                           (1e-6, 1e6), (3.0, 1e13))
        d = Quadratics._filterDegree(lower, upper, 2)
        x₀ = (big(lower) + big(upper)) / (big(upper) - big(lower))
        @test cosh(d * acosh(x₀)) >= 2 > cosh((d - 1) * acosh(x₀))
    end
    # A lower end below what products resolve (100ε·upper) is refused:
    # rounding could move an eigenvalue at zero into [lower, upper].
    @test_throws ArgumentError filteredCertificate(q; lower = 1e-13,
                                                   upper = 101.0)
    @test_throws ArgumentError filteredCertificate(
        Quadratic{Float32}(3; D = [1, 2, 100]); lower = 1e-4, upper = 101)
    @test_throws ArgumentError filteredCertificate(q; lower = 2.0, upper = 1.0)
    @test_throws ArgumentError filteredCertificate(q; lower = 0.5,
                                                   failureProbability = 0)
    # `lower` must exceed `below` by what products resolve.
    @test_throws ArgumentError filteredCertificate(q; lower = 0.5,
                                                   upper = 101.0, below = 0.5)
    @test_throws ArgumentError filteredCertificate(
        q; lower = 0.5, upper = 101.0, below = 0.5 - 1e-13)
end

@testset "filtered certificate: definite and indefinite quadratics \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(800)
    for shape in RULE_SHAPES[[1, 4, 7]], shift in (8.0, 0.0)
        qc = ruleQuadratic(rng, T; shape..., factorization = false, shift)
        q = B.to(qc)
        A = denseRuleA(qc)
        values = real(T) <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin, normA = minimum(values), maximum(abs, values)
        if λmin > 0
            report = filteredCertificate(q; lower = λmin / 2,
                                         upper = 1.1 * normA)
            @test report.certified
            @test report.quotient >= λmin - 1e-8 * normA
        else
            # Never certified, with the interval right or wrong, and the
            # top Ritz vector finds the negative eigenvalue.
            for (lower, upper) in ((1.0, 1.1 * normA), (1e-3, normA / 4))
                report = filteredCertificate(q; lower, upper)
                @test !report.certified
                @test report.estimate > report.threshold
            end
            report = filteredCertificate(q; lower = 1.0, upper = 1.1 * normA)
            @test report.quotient < 0
            w = Array(report.vector)
            @test within(real(dot(w, A * w)), report.quotient) rtol = 1e-8
        end
    end
end

@testset "filtered certificate: a plain quadratic near the wall \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Subset sum's level zero just inside the wall: definite, with λ_min
    # small against ‖A‖, so that the degree grows as √(upper/lower).
    rng = Xoshiro(801)
    n = 12
    s = Float64.(rand(rng, 1:30, n))
    λ = 0.5 .+ rand(rng, n)
    wall = -s[1]^2 / (1 + sum(s[2:end] .^ 2 ./ λ[2:end]))
    λ[1] = 0.9 * wall
    q = B.to(weightedSum([1, 1],
                         [Quadratic{T}(n; lowRank = LowRank(T.(s), T(-50))),
                          Quadratic{T}(n; b = T.(λ ./ 2), D = λ)]))
    check = definiteCheck(q)
    @test check.λ > 0
    report = filteredCertificate(q; lower = check.λ / 2)
    @test report.certified
    @test report.degree >= 0.6 * sqrt(normBound(q) / (check.λ / 2)) - 1
end

@testset "filtered certificate: no eigenvalue at or below `below` \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Certified where λ_min lies above `below` and in [lower, upper]; never
    # where an eigenvalue lies at or below it (developer notes §11, "A
    # positive lower end").
    rng = Xoshiro(802)
    for shape in RULE_SHAPES[[1, 4]]
        qc = ruleQuadratic(rng, T; shape..., factorization = false,
                           shift = 8.0)
        q = B.to(qc)
        A = denseRuleA(qc)
        values = real(T) <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin, normA = Float64(minimum(values)), Float64(maximum(abs, values))
        @test λmin > 0
        report = filteredCertificate(q; lower = λmin / 2, below = λmin / 4,
                                     upper = 1.1 * normA)
        @test report.certified && report.below == λmin / 4
        atZero = filteredCertificate(q; lower = λmin / 2, upper = 1.1 * normA)
        @test report.degree > atZero.degree
        for below in (λmin, 1.2 * λmin)
            report = filteredCertificate(q; lower = 1.5 * λmin, below,
                                         upper = 1.1 * normA)
            @test !report.certified
        end
    end
end
