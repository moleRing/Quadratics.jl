# Tests for block plans (developer notes §6, "Block plans"): the plan's
# structure (the pairs of groups that share rows, the chunks and their runs),
# and the block path, each chunk a quadratic of its own, against the whole
# quadratic and against exact references (BigFloat, as in
# test_blockedSolve.jl). Helpers (rnd, exactSystem, relativeError, ε) come
# from the files before this one.

# A quadratic of five chunks: blocks 1 and 2 joined by a group and coupled
# entrywise (pairs); block 3 with a group of its own, indefinite; blocks 4,
# 5 and 6 joined by couplings into larger components, with a group on 4 and
# 6; block 9 with a group of its own; and blocks 7 and 8, which nothing
# joins, one diagonal chunk. `shift` moves the diagonal: at 8, A ≻ 0; at 0,
# A is indefinite. With `loose`, block 7's diagonal is zero, which makes A
# singular.
function chunkedQuadratic(rng, T, shift; loose = false)
    sizes = [3, 3, 4, 5, 5, 5, 2, 3, 4]
    n = sum(sizes)
    RealT = real(T)
    couplings = [PointwiseCoupling(1, 2, rnd(rng, T, 3)),
                 PointwiseCoupling(4, 5, randperm(rng, 5)[1:4],
                                   randperm(rng, 5)[1:4], rnd(rng, T, 4)),
                 PointwiseCoupling(5, 6, randperm(rng, 5)[1:3],
                                   randperm(rng, 5)[1:3], rnd(rng, T, 3)),
                 PointwiseCoupling(4, 6, [1, 2], [3, 4], rnd(rng, T, 2))]
    M = rnd(rng, T, 2, 2)
    groups = [LowRank(rnd(rng, T, 6, 2), rnd(rng, T, 2), Hermitian(M * M');
                      support = [1, 2]),
              LowRank(rnd(rng, T, 4, 1), rnd(rng, T, 1),
                      -fill(RealT(0.05), 1, 1); support = [3]),
              LowRank(rnd(rng, T, 10, 2), rnd(rng, T, 2),
                      Matrix{RealT}(I, 2, 2); support = [4, 6]),
              LowRank(rnd(rng, T, 4, 1), rnd(rng, T, 1), ones(RealT, 1, 1);
                      support = [9])]
    d = RealT.(shift .+ rand(rng, n))
    loose && (d[blockRange(BlockLayout(sizes), 7)] .= 0)
    return Quadratic{T}(n; c = rnd(rng, RealT), b = rnd(rng, T, n),
                        D = Diagonal(d), lowRank = groups, couplings,
                        blockSizes = sizes)
end

@testset "block plans: structure" begin
    rng = Xoshiro(90)
    q = chunkedQuadratic(rng, Float64, 8.0)
    plan = blockPlan(q)
    @test plan isa BlockPlan
    @test [chunk.blocks for chunk in plan.chunks] ==
          [[1, 2], [3], [4, 5, 6], [7, 8], [9]]
    @test [chunk.groups for chunk in plan.chunks] == [[1], [2], [3], [], [4]]
    @test [chunk.couplings for chunk in plan.chunks] ==
          [[1], [], [2, 3, 4], [], []]
    @test all(chunk.path === :blocks for chunk in plan.chunks)
    @test plan.pairs == [(1, 1), (2, 2), (3, 3), (4, 4)]
    @test vcat(plan.runs...) == 1:5
    @test occursin("5 chunks", sprint(show, plan))
    # The path :whole: one chunk, the pairs the same.
    whole = blockPlan(q; path = :whole)
    @test length(whole.chunks) == 1 && whole.chunks[1].path === :whole
    @test whole.pairs == plan.pairs
    # Groups that share a block pair up through it, and only those.
    layout = BlockLayout([1, 1, 1, 1])
    @test Quadratics._groupPairs(layout, [[1, 2], [2], [3], [3, 4], [4]]) ==
          [(1, 1), (1, 2), (2, 2), (3, 3), (3, 4), (4, 4), (4, 5), (5, 5)]
    # One component has nothing to split, whatever the path asked.
    single = Quadratic(4; D = ones(4), blockSizes = [2, 2],
                       lowRank = [LowRank(ones(4), 0.0, 1.0)])
    @test only(blockPlan(single; path = :blocks).chunks).path === :whole
    # A plan serves every quadratic of its structure, whatever the values:
    # the same draws at another shift solve as with a plan of their own.
    shifted = chunkedQuadratic(Xoshiro(90), Float64, 9.0)
    reused = solve(shifted; plan)
    @test reused.status === :converged && reused.x == solve(shifted).x
    # A plan of another structure is refused: another layout, or couplings
    # drawn at other coordinates of the same blocks (couplings 2 and 3).
    other = chunkedQuadratic(rng, Float64, 8.0)
    @test_throws ArgumentError solve(other; plan)
    @test_throws ArgumentError solve(single; plan)
    @test_throws ArgumentError definiteCheck(single; plan)
    # A coupling moved within its blocks is another structure too: the
    # chunk would apply it where the plan put it (a false λ_min of 0.1 for a
    # true 1.0, before the check compared the couplings' coordinates).
    coupled(r) = Quadratic(6; b = ones(6), D = [1.0, 3.0, 1.0, 3.0, 5.0, 5.0],
                           blockSizes = [2, 2, 2],
                           couplings = PointwiseCoupling(1, 2, [r], [r], [0.9]),
                           lowRank = LowRank([1.0, 1.0], 0.0; support = [3]))
    moved, elsewhere = coupled(2), blockPlan(coupled(1))
    @test definiteCheck(moved; plan = blockPlan(moved)).λ ≈ 1.0
    @test_throws ArgumentError definiteCheck(moved; plan = elsewhere)
    @test_throws ArgumentError solve(moved; plan = elsewhere)
    # Exact counts (a window of zero) on the block path, as on the whole: an
    # indefinite A of two chunks is not called definite.
    indefinite = Quadratic(4; D = [2.0, 3.0, -1.0, 4.0], blockSizes = [2, 2],
                           lowRank = LowRank([1.0, 1.0], 0.0; support = [1]))
    exact = InertiaCount(Float64; singularTolerance = 0)
    for path in (:blocks, :whole)
        check = definiteCheck(indefinite; method = exact,
                              plan = blockPlan(indefinite; path))
        @test check.status === :notConcave && check.negativeCount == 1
    end
    @test_throws ArgumentError blockPlan(q; path = :grouped)
end

@testset "block path against the whole and exact references: $(B.name), \
          $T" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(91)
    for (shift, loose) in ((8.0, false), (0.0, false), (8.0, true))
        q = B.to(chunkedQuadratic(rng, T, shift; loose))
        blocks, whole = blockPlan(q), blockPlan(q; path = :whole)
        @test length(blocks.chunks) == 5
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        normA = normBound(q)
        separated = minimum(abs, λexact) > 1e6 * ε(T) * normA

        # The stationary point and the fields.
        byChunks, byWhole = solve(q; plan = blocks), solve(q; plan = whole)
        @test B.name == "CPU" || byChunks.x isa B.array
        @test byChunks.status === byWhole.status
        @test byChunks.negativeCount == byWhole.negativeCount
        @test byChunks.coreRank == byWhole.coreRank
        @test byChunks.factorizationError <= 100 * ε(T)
        if loose
            @test byChunks.status === :singular
        else
            condition = Float64(maximum(abs, λexact) /
                                minimum(abs, λexact))
            @test relativeError(byChunks.x, A \ rhs) <=
                  1e3 * condition * ε(T)
            @test byChunks.residual <= 100 * ε(T)
            separated && @test byChunks.negativeCount ==
                               count(<(0), λexact)
            W = rnd(rng, T, q.n, 2)
            fields = solve(q, B.to(W); plan = blocks)
            @test relativeError(fields.x, A \ big.(W)) <=
                  1e3 * condition * ε(T)
            # The combined solve, bit for bit the two apart.
            x, Y = similar(fields.x, q.n), similar(fields.x)
            stationary, both = solve!(x, Y, q, B.to(W); plan = blocks)
            @test Array(x) == Array(byChunks.x) && Array(Y) == Array(fields.x)
            @test stationary.status === byChunks.status
        end

        # λ_min, its eigenvector and the counts.
        eigen = definiteCheck(q; plan = blocks)
        reference = definiteCheck(q; plan = whole)
        @test eigen.status === :converged
        @test abs(eigen.λ - λexact[1]) <= 1e3 * ε(T) * normA
        @test abs(eigen.λ - reference.λ) <= 1e3 * ε(T) * normA
        @test eigen.bracket[1] <= λexact[1] + 1e3 * ε(T) * normA
        @test eigen.bracket[2] >= λexact[1] - 1e3 * ε(T) * normA
        @test eigen.negativeCount == reference.negativeCount
        @test eigen.coreRank == reference.coreRank
        @test eigen.residual <= 1e3 * ε(T)
        @test norm(Array(eigen.w)) ≈ 1 rtol = 100 * ε(T)
        @test B.name == "CPU" || eigen.w isa B.array
        separated && @test eigen.negativeCount == count(<(0), λexact)
        counts = definiteCheck(q; method = InertiaCount(T), plan = blocks)
        @test counts.status ===
              definiteCheck(q; method = InertiaCount(T), plan = whole).status
        @test counts.status === (loose ? :singular :
                                 shift > 0 ? :definite : :notConcave)
        @test counts.negativeCount == eigen.negativeCount ||
              counts.status === :definite

        # A workspace reused keeps every result.
        workspace = Workspace()
        solve(q; plan = blocks, workspace)
        definiteCheck(q; plan = blocks, workspace)
        @test isequal(Array(solve(q; plan = blocks, workspace).x),
                      Array(byChunks.x))
        @test definiteCheck(q; plan = blocks, workspace).λ == eigen.λ
    end
end

@testset "block path: results independent of the runs" begin
    rng = Xoshiro(92)
    for shift in (8.0, 0.0)
        q = chunkedQuadratic(rng, Float64, shift)
        plan = blockPlan(q)
        results = map(([1:5], [1:2, 3:5], [1:1, 2:2, 3:3, 4:4, 5:5])) do runs
            planned = BlockPlan(plan.layout, plan.supports, plan.closures,
                                plan.pairs, plan.chunks, runs)
            (solve(q; plan = planned), definiteCheck(q; plan = planned),
             definiteCheck(q; method = InertiaCount(), plan = planned))
        end
        for (x, eigen, counts) in results[2:end]
            @test x.x == results[1][1].x && x.residual == results[1][1].residual
            @test eigen.λ == results[1][2].λ && eigen.w == results[1][2].w
            @test eigen.bracket == results[1][2].bracket
            @test counts.status === results[1][3].status
        end
    end
end

@testset "block path: statuses and options compose" begin
    rng = Xoshiro(93)
    q = chunkedQuadratic(rng, Float64, 8.0)
    plan = blockPlan(q)
    # Without status counts only the count at 0 is taken, as for the whole.
    method = DirectSolve(Float64; statusCounts = false)
    @test solve(q; method, plan).x ==
          solve(q; plan).x
    # A chunk with a negative eigenvalue makes the whole not concave.
    indefinite = chunkedQuadratic(Xoshiro(93), Float64, 8.0)
    indefinite.lowRank[2].C .= -1e3
    result = solve(indefinite; plan)
    @test result.status === :notConcave && result.negativeCount == 1
    @test definiteCheck(indefinite; plan).negativeCount == 1
    @test definiteCheck(indefinite; plan).λ < 0
    # The iterative methods ignore the plan.
    @test solve(q; method = ConjugateGradient(), plan).status === :converged
    @test definiteCheck(q; method = PreconditionedLanczos(), plan).status ===
          :converged
end
