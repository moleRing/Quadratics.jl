# Tests for mixed real and complex quadratics: layouts with a field for each
# block, the conversions between coordinates and realified rows, and every
# operation on a mixed quadratic (developer notes §3; the plan,
# docs/plans/mixedFields.md). A mixed quadratic's element type is real, and
# each battery runs in the real types of a backend's element types
# (`mixedTypes`).

using Quadratics: blockField, blockSize, complexView, coordinates, isMixed,
    realified, DenseRule, DiagonalParameter, Lagrangian, RuleTerm,
    ScalarConstraint

# =============================================================================
# Layouts with fields
# =============================================================================

@testset "mixed layouts" begin
    layout = BlockLayout([2, 3, 1]; fields = [:real, :complex, :complex])
    @test isMixed(layout) && !isMixed(BlockLayout([2, 3, 1]))
    @test blockCount(layout) == 3
    # The layout keeps rows: a complex block of nₖ coordinates has 2nₖ.
    @test layout.sizes == [2, 6, 2] && layout.offsets == [0, 2, 8]
    @test blockRange(layout, 2) == 3:8 && blockRange(layout, 3) == 9:10
    @test [blockSize(layout, k) for k in 1:3] == [2, 3, 1]
    @test [blockField(layout, k) for k in 1:3] == [:real, :complex, :complex]
    @test blockField(BlockLayout([2]), 1) === nothing
    @test_throws BoundsError blockSize(layout, 4)
    @test_throws BoundsError blockField(layout, 0)

    # Equality and hashing see the fields; printing gives coordinates.
    @test layout ==
          BlockLayout([2, 3, 1]; fields = [:real, :complex, :complex])
    @test layout != BlockLayout([2, 6, 2]) &&
          hash(layout) != hash(BlockLayout([2, 6, 2]))
    @test BlockLayout([2]; fields = [:real]) != BlockLayout([2])
    @test sprint(show, layout) ==
          "BlockLayout([2, 3, 1]; fields = [:real, :complex, :complex])"
    @test sprint(show, BlockLayout([2, 3])) == "BlockLayout([2, 3])"

    @test_throws ArgumentError BlockLayout([2]; fields = [:quaternion])
    @test_throws ArgumentError BlockLayout([2]; fields = :real)
    @test_throws DimensionMismatch BlockLayout([2, 3]; fields = [:real])
    @test_throws ArgumentError BlockLayout([0]; fields = [:complex])

    # Runs of blocks of one field that follow one another: (coordinates of
    # the support's stacking, rows, complex?).
    runs = Quadratics._fieldRuns
    @test runs(layout, nothing) == [(1:2, 1:2, false), (3:6, 3:10, true)]
    @test runs(layout, [1, 3]) == [(1:2, 1:2, false), (3:3, 9:10, true)]
    @test runs(layout, [2, 3]) == [(1:4, 3:10, true)]
    gapped = BlockLayout([1, 1, 1]; fields = [:complex, :real, :complex])
    @test runs(gapped, [1, 3]) == [(1:1, 1:2, true), (2:2, 4:5, true)]

    # A layout without fields: every block has the quadratic's field.
    q = Quadratic(5; blockSizes = [2, 3])
    @test !isMixed(q) && blockField(q, 2) === :real && blockSize(q, 2) == 3
    qc = ComplexQuadratic(5; blockSizes = [2, 3])
    @test blockField(qc, 1) === :complex && blockSize(qc, 1) == 2
end

# =============================================================================
# Coordinates and realified rows
# =============================================================================

@testset "coordinates and realified rows ($(B.name))" for B in BACKENDS
    rng = MersenneTwister(1)
    to = B.to
    layout = BlockLayout([2, 3, 1, 2]; fields = [:real, :complex, :complex,
                                                 :real])
    # Coordinates by hand: real values on real blocks.
    Z = randn(rng, ComplexF64, 8, 3)
    Z[[1, 2, 7, 8], :] .= real.(Z[[1, 2, 7, 8], :])
    X = zeros(12, 3)
    X[1:2, :] .= real.(Z[1:2, :])
    X[3:2:9, :] .= real.(Z[3:6, :])
    X[4:2:10, :] .= imag.(Z[3:6, :])
    X[11:12, :] .= real.(Z[7:8, :])

    gather = Quadratics._gatherCoordinates
    @test Array(gather(to(X), layout, nothing)) == Z
    @test Array(gather(to(X[:, 1]), layout, nothing)) == Z[:, 1]
    @test Array(gather(to(X), layout, [2, 4])) == Z[[3, 4, 5, 7, 8], :]
    @test gather(to(X), layout, nothing) isa B.array{ComplexF64}

    # The scatter adds α·Π(W): real parts alone on real blocks.
    out = to(zeros(12, 3))
    W = randn(rng, ComplexF64, 4, 3)               # blocks 3 and 4
    Quadratics._addRealified!(out, layout, [3, 4], to(W), 2.0)
    expect = zeros(12, 3)
    expect[9, :] .= 2 .* real.(W[1, :])
    expect[10, :] .= 2 .* imag.(W[1, :])
    expect[11:12, :] .= 2 .* real.(W[2:3, :])
    @test Array(out) == expect
    @test out isa B.array{Float64}

    # A pure complex quadratic's coordinates are its vectors; its realified
    # arrays interleave every block.
    qc = ComplexQuadratic(4; blockSizes = [3, 1])
    z = randn(rng, ComplexF64, 4, 2)
    x = realified(qc, to(z))
    @test x isa B.array{Float64} && Array(x)[1:2:end, :] == real.(z) &&
          Array(x)[2:2:end, :] == imag.(z)
    @test Array(coordinates(qc, x)) == z
    @test Array(realified(qc, to(z[:, 1]))) == vec(Array(x[:, 1]))
    @test complexView(to(z), qc, 2) == to(z)[4:4, :]
    @test_throws DimensionMismatch realified(qc, to(z[1:3, :]))
    @test_throws DimensionMismatch coordinates(qc, to(zeros(7)))
    @test_throws ArgumentError coordinates(qc, to(zeros(ComplexF64, 8)))

    # A pure real quadratic's are its vectors either way, and refuse
    # imaginary parts, naming the block.
    q = Quadratic(4; blockSizes = [3, 1])
    xr = randn(rng, 4)
    @test Array(realified(q, to(xr))) == xr
    @test Array(coordinates(q, to(xr))) == xr
    @test_throws ArgumentError complexView(to(xr), q, 1)
    err = try
        realified(q, to(ComplexF64[1, 2, 3, 4im]))
    catch e
        e
    end
    @test err isa ArgumentError && occursin("block 2", err.msg)
end

# =============================================================================
# Construction
# =============================================================================

include(joinpath(@__DIR__, "mixedReference.jl"))

# The package's quadratic of the reference's data (mixedReference.jl), of
# element type T: b per coordinate, or on the rows where the data have
# parts there too (b's rows from the reference's layout, summed in
# BigFloat); the diagonal's parts as OffsetDiagonals, per coordinate or on
# the rows (D and DRows with zero offsets); the groups and couplings as they
# are. Without completed squares unless asked, so that the stored parts are
# the data's.
function mixedQuadratic(data, ::Type{T} = Float64;
                        completeSquares = false) where {T}
    L = mixedLayout(data)
    b, bRows = mixedPart(data, :b), mixedPart(data, :bRows)
    if b !== nothing && bRows !== nothing
        rowsB = big.(bRows)
        for (p, rows) in enumerate(L.rows)
            rowsB[rows[1]] += real(big(b[p]))
            length(rows) == 2 && (rowsB[rows[2]] += imag(big(b[p])))
        end
        b = T.(rowsB)
    elseif b === nothing
        b = bRows
    end
    parts = OffsetDiagonal[]
    for (d, count) in ((mixedPart(data, :D), L.N),
                       (mixedPart(data, :DRows), L.nR))
        d === nothing || push!(parts, OffsetDiagonal(d, zeros(count)))
    end
    for part in vcat(something(mixedPart(data, :offsets), []),
                     something(mixedPart(data, :offsetsRows), []))
        push!(parts, OffsetDiagonal(part.d, part.o))
    end
    groups = [LowRank(g.U, something(get(g, :β, nothing),
                                     zeros(eltype(g.U), size(g.U, 2))),
                      g.C; support = g.support)
              for g in vcat(something(mixedPart(data, :groups), []),
                            something(mixedPart(data, :groupsRows), []))]
    couplings = [PointwiseCoupling(x.k, x.l, x.rows, x.cols, x.ξ)
                 for x in something(mixedPart(data, :couplings), [])]
    return Quadratic{T}(L.nR; c = data.c, b,
                        D = isempty(parts) ? nothing : parts,
                        lowRank = isempty(groups) ? nothing : groups,
                        couplings = isempty(couplings) ? nothing : couplings,
                        blockSizes = data.sizes, fields = data.fields,
                        completeSquares)
end

@testset "mixed construction" begin
    rng = MersenneTwister(2)
    sizes, fields = [2, 3, 1], [:real, :complex, :complex]
    n = 10                                         # 2 + 2·3 + 2·1 rows
    z = vcat(randn(rng, 2), randn(rng, ComplexF64, 4))
    d = rand(rng, 6)

    # The vector and diagonal parts, per coordinate or on the rows.
    q = Quadratic(n; b = z, D = d, blockSizes = sizes, fields)
    @test eltype(q) == Float64 && q.n == n && isMixed(q)
    @test q.b == realified(q, z)
    @test q.D.diag == [d[1], d[2], d[3], d[3], d[4], d[4], d[5], d[5], d[6],
                       d[6]]
    rows = randn(rng, n)
    q = Quadratic(n; b = rows, D = abs.(rows), blockSizes = sizes, fields)
    @test q.b == rows && q.D.diag == abs.(rows)
    # One complex block by default, of n/2 coordinates.
    @test blockSize(Quadratic(4; fields = [:complex]), 1) == 2
    @test_throws DimensionMismatch Quadratic(5; fields = [:complex])

    # Groups in their fields: complex data and real data on coordinates are
    # complex groups (proper), real data on the rows a real one (improper on
    # its complex blocks); one support and one field merge.
    groups = [LowRank(randn(rng, ComplexF64, 4, 2), randn(rng, ComplexF64, 2),
                      [2.0 0.5im; -0.5im 1.0]; support = [2, 3]),
              LowRank(randn(rng, 5, 1), [0.1], ones(1, 1); support = [1, 2]),
              LowRank(randn(rng, 8, 2), zeros(2), Matrix(1.0I, 2, 2);
                      support = [1, 2]),
              LowRank(randn(rng, ComplexF64, 4, 1), [0im], ones(1, 1);
                      support = [2, 3])]
    q = Quadratic(n; lowRank = groups, blockSizes = sizes, fields)
    @test [eltype(g) for g in q.lowRank] == [ComplexF64, ComplexF64, Float64]
    @test [size(g.U) for g in q.lowRank] == [(4, 3), (5, 1), (8, 2)]
    @test q.lowRank[2].U == complex.(groups[2].U)
    # The realification: one group per support, a complex group's 2r
    # columns.
    R = Quadratics._realification(q)
    @test !isMixed(R) && R.layout == BlockLayout([2, 6, 2])
    @test [size(g.U) for g in R.lowRank] == [(8, 6), (8, 4)]

    # Couplings join coordinates: complex where a block is complex.
    couplings = [PointwiseCoupling(1, 2, [1, 2], [3, 1], [0.5, -0.25]),
                 PointwiseCoupling(3, 2, [1], [2], [0.3 + 0.2im])]
    q = Quadratic(n; couplings, blockSizes = sizes, fields)
    @test [eltype(x) for x in q.couplings] == [ComplexF64, ComplexF64]
    @test q.couplings[2].k == 2 && q.couplings[2].ξ == [0.3 - 0.2im]
    # Their global indices are coordinates: block 2 starts at coordinate 3.
    @test collect(q.couplings[1].globalCols) == [5, 3]
    @test q.pointwise isa Quadratics._MixedStructure
    @test Quadratics._pointwiseOf(q).largest == 4

    # Completed squares on real groups only: −4 + 4sᵀr − (sᵀr)² is
    # −(sᵀr − 2)², and a complex group keeps its terms.
    s = randn(rng, 2)
    square = LowRank(reshape(s, 2, 1), [0.0], ones(1, 1); support = [1])
    q = Quadratic(n; c = -4.0, b = vcat(2 .* s, zeros(8)), lowRank = square,
                  blockSizes = sizes, fields)
    @test q.lowRank[1].β ≈ [-2.0] && abs(q.c) < 1e-12 &&
          maximum(abs, q.b) < 1e-12
    qz = Quadratic(n; c = -1.0, b = vcat(zeros(2), 1.0, zeros(7)),
                   lowRank = LowRank(randn(rng, ComplexF64, 3, 1), [0im],
                                     ones(1, 1); support = [2]),
                   blockSizes = sizes, fields)
    @test qz.c == -1 && qz.lowRank[1].β == [0im]

    # copy, adapt and show keep the fields.
    q = Quadratic(n; b = z, lowRank = groups, couplings, blockSizes = sizes,
                  fields)
    q2 = copy(q)
    @test q2.b == q.b && q2.b !== q.b && q2.lowRank[1].U !== q.lowRank[1].U
    @test [eltype(g) for g in q2.lowRank] == [eltype(g) for g in q.lowRank]
    qd = adapt(JLArray, q)
    @test qd.b isa JLArray{Float64} && qd.lowRank[1].U isa JLArray{ComplexF64}
    @test qd.couplings[1].ξ isa JLArray{ComplexF64} && isMixed(qd)
    @test Array(adapt(Array, qd).lowRank[3].U) == q.lowRank[3].U
    @test occursin("mixed: 2 real and 4 complex coordinates", sprint(show, q))

    # The pure complex quadratic as a mixed one, every block complex.
    qc = ComplexQuadratic(4; b = randn(rng, ComplexF64, 4), D = rand(rng, 4),
                          blockSizes = [3, 1],
                          couplings = PointwiseCoupling(1, 2, [2], [1],
                                                        [0.4 - 0.1im]))
    qr = realified(qc)
    @test isMixed(qr) && eltype(qr) == Float64 && qr.n == 8
    @test all(k -> blockField(qr, k) === :complex, 1:2)
    @test qr.b == realified(qc, qc.b)
    @test realified(qr) === qr && realified(q) === q
    @test realified(Quadratic(3)) isa Quadratic{Float64}

    # Refusals, each naming what is wrong.
    @test_throws ArgumentError Quadratic{ComplexF64}(n; blockSizes = sizes,
                                                     fields)
    @test_throws ArgumentError ComplexQuadratic(n; blockSizes = sizes, fields)
    @test_throws DimensionMismatch Quadratic(9; blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(n; b = vcat(1im, zeros(5)),
                                         blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(n; b = complex(randn(n)),
                                         blockSizes = sizes, fields)
    @test_throws DimensionMismatch Quadratic(n; b = randn(7),
                                             blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(n; D = vcat(1im, ones(5)),
                                         blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(
        n; lowRank = LowRank(randn(rng, ComplexF64, 8, 1), [0im], ones(1, 1);
                             support = [1, 2]),
        blockSizes = sizes, fields)
    @test_throws DimensionMismatch Quadratic(
        n; lowRank = LowRank(randn(rng, 6, 1), [0.0], ones(1, 1);
                             support = [1, 2]),
        blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(
        n; couplings = PointwiseCoupling(1, 2, [1], [4], [0.5]),
        blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(
        5; couplings = PointwiseCoupling(1, 2, [1], [1], [0.5im]),
        blockSizes = [2, 3], fields = [:real, :real])
    @test_throws RuleUndefinedError evaluate(
        Quadratic(n; blockSizes = sizes, fields, labels = fill(:rule, 3, 3)),
        zeros(n))
    # Mixed vectors are real.
    q = Quadratic(n; b = z, blockSizes = sizes, fields)
    @test_throws ArgumentError evaluate(q, complex(zeros(n)))
    @test_throws ArgumentError applyA(q, complex(zeros(n)))
    # Rule parts and Lagrangians wait for mixed rules (stage 3 of the plan).
    rule = DenseRule(Matrix(1.0I, 3, 3))
    @test_throws ArgumentError Quadratic(
        n; rules = RuleTerm(2, rule, DiagonalParameter(1.0, zeros(3))),
        blockSizes = sizes, fields)
    @test_throws ArgumentError ScalarConstraint(q; label = :equality)
    @test_throws ArgumentError Lagrangian(
        q, [ScalarConstraint(Quadratic(n); label = :equality)];
        multipliers = [1.0])
end

# =============================================================================
# Every operation against the reference
# =============================================================================

# The reference's data for a battery in T: Float64 data, or for a wider T
# data with bits beyond Float64's (stored in T, so rounded to it once).
mixedData(rng, T; kwargs...) =
    randomMixedData(rng; T = T == Float64 ? Float64 : BigFloat, kwargs...)

@testset "mixed operations against the reference ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    for seed in 1:(EXTENDED ? 16 : 4)
        rng = MersenneTwister(seed)
        data = mixedData(rng, T; rows = isodd(seed))
        Q, M = denseMixed(data)
        scale = maximum(M)
        q = B.to(mixedQuadratic(data, T))
        n = q.n
        # The stored parts, through the realification, against the data:
        # equal but for the rounding of parts that merge (and of the data
        # to T).
        R, _ = denseHomogeneous(Quadratics._realification(q))
        @test maximum(abs, R - Q) <= tol * scale
        @test maximum(abs, BigFloat.(Array(homogeneousMatrix(q))) - Q) <=
              tol * scale

        # The pairings and products, at random points.
        x, Y = rnd(rng, T, n), rnd(rng, T, n, 2)
        t, body = rnd(rng, T, 2), rnd(rng, T, n, 2)
        x̂ = vcat(1, big.(x))
        F̂ = vcat(transpose(big.(t)), big.(body))
        magnitude(f̂) = sum(abs.(f̂) .* (M * abs.(f̂)))
        @test within(evaluate(q, B.to(x)), dot(x̂, Q * x̂);
                     atol = tol * magnitude(x̂))
        Ŷ = vcat(zeros(BigFloat, 1, 2), big.(Y))
        @test within(pair(q, B.to(x), B.to(Y)),
                     dot(x̂, Q * x̂) + sum(Ŷ .* (Q * Ŷ));
                     atol = tol * (magnitude(x̂) + magnitude(Ŷ)))
        @test within(hPair(q, Lifted(B.to(t), B.to(body))), sum(F̂ .* (Q * F̂));
                     atol = tol * magnitude(F̂))
        Ĝ = hMul(q, Lifted(B.to(t), B.to(body)))
        @test Ĝ.body isa B.array && eltype(Ĝ.body) == T
        @test all(abs.(dense(Ĝ) - Q * F̂) .<= tol .* (M * abs.(F̂)))
        V = rnd(rng, T, n, 2)
        AV = applyA(q, B.to(V))
        @test AV isa B.array{T}
        @test all(abs.(Array(AV) + Q[2:end, 2:end] * V) .<=
                  tol .* (M[2:end, 2:end] * abs.(V)))
        @test all(abs.(Array(linearTerm(q)) - Q[2:end, 1]) .<=
                  tol .* M[2:end, 1])
        @test within(constantTerm(q), Q[1, 1]; atol = tol * M[1, 1])
        @test within(traceInner(q, q), sum(Q .^ 2); atol = tol * sum(M .^ 2))

        # The bounds bound the spectrum of the realified A.
        λ = eigvals(Symmetric(Float64.(-Q[2:end, 2:end])))
        lower, upper = spectrumBounds(q)
        width = maximum(abs, λ)
        @test lower <= minimum(λ) + 1e-12 * width &&
              upper >= maximum(λ) - 1e-12 * width
        @test normBound(q) >= width * (1 - 1e-12)
    end
end

# =============================================================================
# Solves and definiteness checks, on the realification
# =============================================================================

@testset "mixed solves and checks ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    for seed in 1:(EXTENDED ? 8 : 3)
        rng = MersenneTwister(100 + seed)
        data = mixedData(rng, T; rows = isodd(seed))
        Q, _ = denseMixed(data)
        A = -Q[2:end, 2:end]
        λ = eigvals(Symmetric(Float64.(A)))
        # Shifted to definite by a diagonal on the rows, so that the solve
        # has one stationary point.
        shift = max(0, -minimum(λ)) + 1
        rows = something(mixedPart(data, :DRows), zeros(size(A, 1)))
        definite = merge(data, (DRows = rows .+ shift,))
        Qd, _ = denseMixed(definite)
        Ad, ℓ = -Qd[2:end, 2:end], Qd[2:end, 1]
        stationary = Ad \ ℓ
        q = B.to(mixedQuadratic(definite, T))
        n = q.n

        result = solve(q)
        @test result.status == :converged && result.x isa B.array{T}
        @test norm(BigFloat.(Array(result.x)) - stationary) <=
              sqrt(tol) * norm(stationary)
        # Counts in real dimensions: none negative.
        @test result.negativeCount === nothing || result.negativeCount == 0
        x = B.to(zeros(T, n))
        @test solve!(x, q).x === x && Array(x) == Array(result.x)
        W = rnd(rng, T, n, 2)
        fields = solve(q, B.to(W))
        @test norm(BigFloat.(Array(fields.x)) - Ad \ big.(W)) <=
              sqrt(tol) * norm(Ad \ big.(W))
        @test solve(q; method = ConjugateGradient(T)).status == :converged

        # The minimum eigenvalue, with every method, on the unshifted
        # quadratic, and the realified count of negative eigenvalues.
        q = B.to(mixedQuadratic(data, T))
        check = definiteCheck(q)
        @test within(check.λ, minimum(λ); atol = sqrt(tol) * maximum(abs, λ))
        @test check.w isa B.array{T}
        for method in (PreconditionedLanczos(T), InertiaCount(T))
            result = definiteCheck(q; method)
            method isa InertiaCount ||
                @test within(result.λ, minimum(λ);
                             atol = sqrt(sqrt(tol)) * maximum(abs, λ))
        end
        counted = solve(q; method = DirectSolve(T; statusCounts = true))
        @test counted.negativeCount == count(<(0), λ)
        # A block plan of a mixed quadratic is its realification's.
        plan = blockPlan(q; path = :grouped)
        @test solve(q; plan).x ≈ solve(q).x
    end
end

# A plan with a border: block 2's complex group and the real group on its
# rows merge in the realification, so q's global group 5 is its group 4.
# Blocks 1 and 3 are coupled, and the global group joins every block, so
# setting it aside leaves the chunks {1, 3}, {2} and {4}, and block 5
# loose.
@testset "a mixed block plan and its border ($(B.name))" for B in BACKENDS
    rng = Xoshiro(95)
    core(r) = (M = randn(rng, r, r); Hermitian(M * M' / r))
    groups = [LowRank(randn(rng, ComplexF64, 3, 2), randn(rng, ComplexF64, 2),
                      core(2); support = [2]),
              LowRank(randn(rng, 6, 1), randn(rng, 1), core(1);
                      support = [2]),
              LowRank(randn(rng, 3, 2), randn(rng, 2), core(2);
                      support = [3]),
              LowRank(randn(rng, ComplexF64, 3, 1), randn(rng, ComplexF64, 1),
                      core(1); support = [4]),
              LowRank(randn(rng, ComplexF64, 15, 1) ./ 2,
                      randn(rng, ComplexF64, 1), ones(1, 1))]
    q = B.to(Quadratic(21; D = 8 .+ rand(rng, 15), b = randn(rng, 21),
                       lowRank = groups, blockSizes = fill(3, 5),
                       fields = [:real, :complex, :real, :complex, :real],
                       couplings = [PointwiseCoupling(1, 3,
                                                      randn(rng, 3) ./ 4)]))
    @test Quadratics._realifiedBorder(q, [5]) == [4]
    @test Quadratics._realifiedBorder(q, [1, 2]) == [1]
    plan = blockPlan(q; path = :blocks)
    @test plan.border == [4]
    @test sort([chunk.blocks for chunk in plan.chunks]) == [[1, 3], [2], [4]]
    @test plan.loose == [5]
    @test blockPlan(q; path = :blocks, border = [5]).border == [4]
    @test isempty(blockPlan(q; path = :blocks, border = Int[]).border)
    @test_throws ArgumentError blockPlan(q; path = :blocks, border = [6])
    x = solve(q).x
    @test norm(solve(q; plan).x - x) <= 1e-12 * norm(x)
    @test definiteCheck(q; plan).λ ≈ definiteCheck(q).λ
end

# =============================================================================
# The complex-path oracle
# =============================================================================

# A pure complex quadratic and its realification, `realified(q)`, the mixed
# quadratic with every block complex, must agree on every value, solve and
# eigenvalue, the realified counts doubling the complex ones (plan §5).
@testset "the complex-path oracle ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    rng = MersenneTwister(7)
    for qc in (coupledQuadratic(rng, Complex{T}, 0.5),
               randomQuadratic(rng, Complex{T}, 6))
        qc = B.to(qc)
        qr = realified(qc)
        @test isMixed(qr) && eltype(qr) == T && qr.n == 2 * qc.n
        z = B.to(rnd(rng, Complex{T}, qc.n))
        x = realified(qc, z)
        scale = sum(abs, Array(homogeneousMatrix(qc))) * (1 + norm(z))^2
        @test within(evaluate(qr, x), evaluate(qc, z); atol = tol * scale)
        @test Array(coordinates(qc, applyA(qr, x))) ≈ Array(applyA(qc, z))
        sc, sr = solve(qc), solve(qr)
        @test sr.status == sc.status
        @test Array(coordinates(qc, sr.x)) ≈ Array(sc.x) rtol = sqrt(tol)
        counted(q) = solve(q; method = DirectSolve(T; statusCounts = true))
        @test counted(qr).negativeCount == 2 * counted(qc).negativeCount
        ec, er = definiteCheck(qc), definiteCheck(qr)
        @test within(er.λ, ec.λ; atol = sqrt(tol) * normBound(qc))
    end
end

# =============================================================================
# The false violation of plan §1.3
# =============================================================================

# On V = ℝ² ⊕ ℂ, a complex group on the real block, −C|uᴴr|² with u = (1, i)
# and C = −γ, is γ|r|² on real r but has the eigenvalues 0 and 2γ on ℂ²:
# the all-complex embedding of the form, treating the real block as complex,
# has λ_min = 1 − 2γ < 0 where the form on V has λ_min = 1 − γ > 0. The
# mixed quadratic must certify what the embedding calls violated, by every
# method (in a real core every coefficient is real; plan §1.3).
@testset "the false violation of plan §1.3" begin
    γ, d, ξ = 0.6, 2.0, 0.1 + 0.05im
    group = LowRank(reshape([1.0, 1.0im], 2, 1), [0im], fill(-γ, 1, 1);
                    support = [1])
    coupling = PointwiseCoupling(1, 2, [1], [1], [ξ])
    mixed = Quadratic(4; D = [1.0, 1.0, d], lowRank = group,
                      couplings = coupling, blockSizes = [2, 1],
                      fields = [:real, :complex])
    embedding = ComplexQuadratic(3; D = [1.0, 1.0, d], lowRank = group,
                                 couplings = coupling, blockSizes = [2, 1])
    data = (sizes = [2, 1], fields = [:real, :complex], D = [1.0, 1.0, d],
            groups = [(U = reshape([1.0, 1.0im], 2, 1), β = nothing,
                       C = fill(-γ + 0im, 1, 1), support = [1])],
            couplings = [(k = 1, l = 2, rows = [1], cols = [1], ξ = [ξ])])
    Q, _ = denseMixed(data)
    λV = minimum(eigvals(Symmetric(Float64.(-Q[2:end, 2:end]))))
    @test λV > 0.3 && definiteCheck(embedding).λ < -0.1
    for method in (DirectEigen(Float64), PreconditionedLanczos(Float64),
                   SplitLanczos(Float64))
        @test definiteCheck(mixed; method).λ ≈ λV rtol = 1e-6
    end
    @test solve(mixed; method = DirectSolve(Float64; statusCounts = true)
                ).negativeCount == 0
end

# =============================================================================
# Sums, placement and embedding
# =============================================================================

@testset "mixed sums and placement ($(B.name))" for B in BACKENDS
    rng = MersenneTwister(11)
    sizes, fields = [2, 3, 1], [:real, :complex, :complex]
    n = 10
    term() = B.to(Quadratic(
        n; c = randn(rng), b = vcat(randn(rng, 2), randn(rng, ComplexF64, 4)),
        D = rand(rng, 6),
        lowRank = [LowRank(randn(rng, ComplexF64, 4, 2),
                           randn(rng, ComplexF64, 2), [2.0 0.5im; -0.5im 1.0];
                           support = [2, 3]),
                   LowRank(randn(rng, 8, 1), [0.3], ones(1, 1);
                           support = [1, 2])],
        couplings = [PointwiseCoupling(1, 2, [1, 2], [3, 1], randn(rng, 2)),
                     PointwiseCoupling(2, 3, [2], [1], [0.3 + 0.2im])],
        blockSizes = sizes, fields))
    q1, q2 = term(), term()
    x = B.to(randn(rng, n))
    value(q) = evaluate(q, x)
    # A sum keeps the fields, a group per support and field, and a coupling
    # per pattern.
    s = weightedSum([0.5, -2.0], [q1, q2])
    @test isMixed(s) && s.layout == q1.layout
    @test [eltype(g) for g in s.lowRank] == [ComplexF64, Float64]
    @test [size(g.U, 2) for g in s.lowRank] == [4, 2]
    @test length(s.couplings) == 2 && eltype(s.couplings[2]) == ComplexF64
    @test value(s) ≈ 0.5 * value(q1) - 2 * value(q2)
    @test Array(applyA(s, x)) ≈ 0.5 * Array(applyA(q1, x)) -
                                2 * Array(applyA(q2, x))
    @test value(q1 + q2) ≈ value(q1) + value(q2)
    @test value(-q1) ≈ -value(q1) && value(2 * q1) ≈ 2 * value(q1)
    # In place, from the terms or from a plan.
    weightedSum!(s, [1.0, 1.0], [q1, q2])
    @test value(s) ≈ value(q1) + value(q2)
    plan = sumPlan([q1, q2])
    s2 = weightedSum([2.0, 3.0], plan)
    weightedSum!(s2, [1.5, -0.5], plan)
    @test value(s2) ≈ 1.5 * value(q1) - 0.5 * value(q2)
    # The sum's realification is the sum of the realifications.
    sR = weightedSum([1.5, -0.5], [Quadratics._realification(q1),
                                   Quadratics._realification(q2)])
    @test Array(homogeneousMatrix(s2)) ≈ Array(homogeneousMatrix(sR))

    # Embedded into a larger mixed container, its blocks reordered: block k
    # of q1 becomes block into[k], and the other blocks are free.
    into = [2, 1, 4]
    big4 = embed(q1, [3, 2, 1, 1], into;
                 fields = [:complex, :real, :real, :complex])
    @test isMixed(big4) && big4.n == 11
    y = randn(rng, 11)
    yq = vcat(y[7:8], y[1:6], y[10:11])       # q1's blocks, from big4's rows
    @test evaluate(big4, B.to(y)) ≈ evaluate(q1, B.to(yq))
    # A pure complex term enters as realified(q), every block complex; a
    # real one onto real blocks.
    qc = B.to(ComplexQuadratic(4; b = randn(rng, ComplexF64, 4),
                               D = rand(rng, 4), blockSizes = [3, 1]))
    qr = Quadratic(2; b = randn(rng, 2)) |> B.to
    s3 = weightedSum([1, 1, 1], [q1, place(realified(qc), [2, 3]),
                                 place(qr, [1])])
    z = vcat(Array(x)[3:8], Array(x)[9:10])
    @test evaluate(s3, x) ≈ value(q1) + evaluate(realified(qc), B.to(z)) +
                            evaluate(qr, x[1:2])
    @test_throws ArgumentError weightedSum([1, 1], [q1, place(qc, [2, 3])])
    @test_throws ArgumentError weightedSum([1, 1], [q1, place(qr, [3])])
    @test_throws ArgumentError embed(q1, [2, 6, 2], [1, 2, 3])
    @test_throws ArgumentError weightedSum([1], [q1]; fields)
end
