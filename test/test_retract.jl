# Retraction (`retract`, src/placement.jl and src/qcqp/lagrangian.jl): a
# quadratic and a Lagrangian on some of their blocks, the others fixed at
# zero or at given values, the inverse of embedding (developer notes §4,
# "Retraction", and §10). The references: the dense homogeneous matrix with
# the other blocks fixed, PᴴQ̂P (`fixedReference`, from denseHomogeneous's
# Q̂, of the realification for a mixed quadratic), and, for retraction after
# embedding, the quadratic or the Lagrangian itself, bit for bit.

using Quadratics: retract, isMixed, blockField, blockSize, BarrierOptions,
    setBarrier!, barrierBudget

# Q̂ of q with the blocks not in `blocks` fixed at v (zero for nothing; v is
# over q's rows and zero on `blocks`), on the rows of `blocks` in their
# order: PᴴQ̂P, with P's first column (1, v) and its others the rows of
# `blocks`; and its magnitudes |P|ᴴM|P|.
function fixedReference(q, blocks, v)
    Q, M = denseHomogeneous(isMixed(q) ? Quadratics._realification(q) : q)
    rows = reduce(vcat, (collect(blockRange(q, k)) for k in blocks))
    P = zeros(eltype(Q), size(Q, 1), 1 + length(rows))
    P[1, 1] = 1
    foreach(((j, r),) -> (P[1 + r, 1 + j] = 1), enumerate(rows))
    v === nothing || (P[2:end, 1] .= big.(Array(v)))
    return P' * Q * P, abs.(P)' * M * abs.(P)
end

# Whether q′'s Q̂ is the reference's, entry by entry, within tolerance(T) of
# both magnitudes.
function matchesReference(q′, (R, MR), T)::Bool
    Q, M = denseHomogeneous(isMixed(q′) ? Quadratics._realification(q′) : q′)
    size(Q) == size(R) || return false
    return all(abs.(Q .- R) .<= tolerance(T) .* (M .+ MR))
end

# A quadratic with every kind of part on four blocks: ruleQuadratic's (a port
# rule on block 1 with a plain coupling and one on its second port, couplings
# between the other blocks, groups on every block, on blocks 1 and 3 and on
# 2 and 3), and a diagonal part with offsets on blocks 2 to 4, a group on
# block 4 alone and one on blocks 3 and 4.
function everyPart(rng, T)
    RealT = real(T)
    q = ruleQuadratic(rng, T; kind = :ports, m = 5, n₂ = 3, n₃ = 4, n₄ = 2)
    sizes, n = q.layout.sizes, q.n
    extra = Quadratic{T}(
        n; blockSizes = sizes, completeSquares = false,
        D = [OffsetDiagonal(rand(rng, RealT, n) .+ 1, rnd(rng, T, n);
                            support = [2, 4]),
             OffsetDiagonal(rand(rng, RealT, n) .+ 1, rnd(rng, T, n);
                            support = [3])],
        lowRank = [LowRank(rnd(rng, T, sizes[4], 1), rnd(rng, T, 1),
                           ones(T, 1, 1); support = [4]),
                   LowRank(rnd(rng, T, sizes[3] + sizes[4], 2),
                           rnd(rng, T, 2), T[2 0; 0 -1]; support = [3, 4])])
    return weightedSum([1, 1], [q, extra])
end

# Values over q's rows, zero on `blocks`, and the same with entries there
# too, which retract must not read.
function fixedValues(rng, q, blocks, T)
    v = rnd(rng, T, q.n)
    foreach(k -> (v[blockRange(q, k)] .= 0), blocks)
    w = copy(v)
    foreach(k -> (w[blockRange(q, k)] .= rnd(rng, T, length(blockRange(q, k)))),
            blocks)
    return v, w
end

# Block sizes and fields of q for embed (coordinates, and the fields of a
# mixed q), with two blocks of its own at the ends: a layout of K + 2 blocks
# and where q's go, shuffled.
function largerLayout(rng, q)
    K = blockCount(q)
    into = shuffle(rng, 2:K+1)
    sizes = fill(2, K + 2)
    sizes[into] = [blockSize(q, k) for k in 1:K]
    fields = isMixed(q) ? fill(:complex, K + 2) : nothing
    isMixed(q) && (fields[into] = [blockField(q, k) for k in 1:K];
                   fields[1] = :real)
    return sizes, fields, into
end

@testset "retracting a quadratic ($(B.name), $T)" for B in BACKENDS,
                                                     T in B.eltypes
    rng = Xoshiro(7101)
    q = B.to(everyPart(rng, T))
    K = blockCount(q)
    @test K == 4 && q.offsets !== nothing && length(q.lowRank) == 5

    # Retraction undoes embedding, and keeps every block's own, bit for bit.
    sizes, _, into = largerLayout(rng, q)
    @test sameStructure(retract(embed(q, sizes, into), into), q)
    @test sameStructure(retract(q, 1:K), q)
    # c is a copy where nothing is added to it, the sign of a zero included.
    z = copy(q)
    z.c = -zero(z.c)
    @test sameStructure(retract(z, 1:K), z)

    # Against PᴴQ̂P: the blocks kept in another order, the rule block kept
    # alone or dropped (its energy at v in c, its couplings' products in b),
    # every block reordered; at zero and at values.
    for blocks in ([3, 1], [2, 4], [1], [4, 2, 3, 1])
        q′ = retract(q, blocks)
        @test blockCount(q′) == length(blocks) &&
              q′.layout.sizes == q.layout.sizes[blocks]
        @test matchesReference(q′, fixedReference(q, blocks, nothing), T)
        v, w = fixedValues(rng, q, blocks, T)
        q′ = retract(q, blocks; at = B.to(w))
        @test matchesReference(q′, fixedReference(q, blocks, v), T)
        @test B.name == "CPU" || q′.b isa B.array
        # `at` on the host, for q on a device: copied to q's.
        if B.name != "CPU"
            q′ = retract(q, blocks; at = w)
            @test q′.b isa B.array &&
                  matchesReference(q′, fixedReference(q, blocks, v), T)
        end
        # The rule goes with its block, and its parameter is a copy.
        if 1 in blocks
            term = only(q′.rules)
            @test term.block == findfirst(==(1), blocks) &&
                  term.rule === only(q.rules).rule &&
                  term.ϑ !== only(q.rules).ϑ
        else
            @test q′.rules === nothing
        end
    end
    # Groups whose supports became one merged: of q's five, on blocks 3 and
    # 1 the groups on every block and on (1, 3) share a support, as do those
    # on (2, 3) and (3, 4); the one on block 4 alone left with its block.
    @test sort([size(g.U, 2) for g in retract(q, [3, 1]).lowRank]) == [3, 4]
    # Without offsets left, the diagonal is plain.
    @test retract(q, [1]).offsets === nothing

    # A copy: changing it leaves q as it was.
    x = B.to(rnd(rng, T, q.n))
    value = evaluate(q, x)
    scale!(2, retract(q, 1:K))
    @test evaluate(q, x) == value

    # Parts of the diagonal whose offsets differed only on a block that
    # leaves come to agree there, and merge as the constructor merges them.
    RealT = real(T)
    o = rnd(rng, T, 5)
    d, d′ = rand(rng, RealT, 5) .+ 1, rand(rng, RealT, 5) .+ 1
    p = B.to(Quadratic{T}(5; blockSizes = [3, 2],
                          D = [OffsetDiagonal(d, o),
                               OffsetDiagonal(d′, [o[1:3]; rnd(rng, T, 2)])]))
    p′ = retract(p, [1])
    @test length(p.offsets) == 2 && length(p′.offsets) == 1 &&
          Array(only(p′.offsets).d) == d[1:3] .+ d′[1:3]
    @test matchesReference(p′, fixedReference(p, [1], nothing), T)
    # A result with no part left keeps q's device, in a zero b.
    g = B.to(Quadratic{T}(5; blockSizes = [3, 2], completeSquares = false,
                          lowRank = LowRank(rnd(rng, T, 3, 1), rnd(rng, T, 1),
                                            ones(T, 1, 1); support = [1])))
    g′ = retract(g, [2])
    @test iszero(Array(g′.b)) && (B.name == "CPU" || g′.b isa B.array) &&
          matchesReference(g′, fixedReference(g, [2], nothing), T)
    # Without a linear part, and with no coupling across, values fixed leave
    # b zero, not −0.
    r = B.to(Quadratic{T}(5; blockSizes = [2, 2, 1],
                          D = Diagonal(ones(RealT, 5)),
                          couplings = PointwiseCoupling(1, 2, T[0.5, 0.25])))
    b = Array(retract(r, [1, 2]; at = B.to(ones(T, 5))).b)
    @test iszero(b) && !any(z -> signbit(real(z)) || signbit(imag(z)), b)

    # The checks.
    @test_throws ArgumentError retract(q, Int[])
    @test_throws ArgumentError retract(q, [1, 1])
    @test_throws ArgumentError retract(q, [K + 1])
    @test_throws DimensionMismatch retract(q, [1]; at = B.to(zeros(T, 3)))
    undefinedRule = Quadratic{T}(4; blockSizes = [2, 2],
                                 labels = [:rule :matrix; :matrix :matrix])
    @test_throws RuleUndefinedError retract(undefinedRule, [1])
end

@testset "retracting a quadratic in the high-precision tiers \
          ($T)" for T in (EXTENDED ? () : (Double64, BigFloat))
    rng = Xoshiro(7104)
    q = everyPart(rng, T)
    sizes, _, into = largerLayout(rng, q)
    @test sameStructure(retract(embed(q, sizes, into), into), q)
    for blocks in ([3, 1], [4, 2, 3, 1])
        @test matchesReference(retract(q, blocks),
                               fixedReference(q, blocks, nothing), T)
        v, w = fixedValues(rng, q, blocks, T)
        @test matchesReference(retract(q, blocks; at = w),
                               fixedReference(q, blocks, v), T)
    end
end

@testset "retracting a mixed quadratic ($(B.name), $T)" for B in BACKENDS,
                                                           T in mixedTypes(B)
    rng = Xoshiro(7102)
    for seed in 1:4
        data = randomMixedData(Xoshiro(seed); rules = true)
        q = B.to(mixedQuadratic(data, T))
        K = blockCount(q)
        sizes, fields, into = largerLayout(rng, q)
        # q as a sum stores it: a sum types its vectors of groups and of
        # couplings by their common supertype, where the constructor of a
        # mixed quadratic gives a union; the parts are q's.
        own = embed(q, [blockSize(q, k) for k in 1:K], 1:K;
                    fields = [blockField(q, k) for k in 1:K])
        @test sameStructure(retract(embed(q, sizes, into; fields), into),
                            own)
        @test sameStructure(retract(q, 1:K), q)
        for _ in 1:3
            blocks = shuffle(rng, 1:K)[1:rand(rng, 1:K-1)]
            q′ = retract(q, blocks)
            @test isMixed(q′) &&
                  [blockField(q′, k) for k in eachindex(blocks)] ==
                  [blockField(q, k) for k in blocks]
            @test matchesReference(q′, fixedReference(q, blocks, nothing),
                                   T)
            v, w = fixedValues(rng, q, blocks, T)
            @test matchesReference(retract(q, blocks; at = B.to(w)),
                                   fixedReference(q, blocks, v), T)
        end
    end
end

@testset "retracting a Lagrangian ($(B.name), $T)" for B in BACKENDS,
                                                      T in B.eltypes
    rng = Xoshiro(7103)
    RealT = real(T)
    n = 6
    s = Float64.(rand(rng, 1:30, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    F = length(families)
    # Two instances and two stores of each family but the scalar one, the
    # second instance of family 1 written and folded into its second store.
    L = Lagrangian(B.to(objective), families;
                   multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                   instances = 2, stores = 2, evalSlots = 3, wallCapacity = 5)
    foreach(μ -> addWallSource!(L, B.to(rnd(rng, T, n)); μ), (0.3, 0.2, 0.1))
    compress!(L; families = [2, 5])
    updateRepresentative!(L, 1, rand(rng, n) .+ 0.5)
    updateRepresentative!(L, 1, rand(rng, n) .+ 0.5; instance = 2)
    compress!(L; instances = [1 => (2 => 2)])
    M, Mν = length(L.representatives), length(L.compressed)
    for k in 1:3
        setMultipliers!(L, k,
                        multipliers(L, k) .*
                        (1 .+ 0.1 .* k .* [ones(M); zeros(Mν)]))
    end
    accept!(L, 2)
    aux = DiagonalFamily(zeros(RealT, 3), zeros(T, 3), ones(RealT, 3);
                         label = :equality, into = [1])
    E = embed(L, [3, n], [2]; families = [aux], multipliers = [1.0])

    # Retraction undoes embedding: the new family leaves with its block, and
    # what remains is L's, bit for bit, certificates included.
    X = retract(E, [2])
    @test sameStructure(X.objective, L.objective) &&
          length(X.families) == F && X.into == L.into
    @test all(sameStructure(R, RL)
              for (R, RL) in zip(X.representatives, L.representatives)) &&
          X.written == L.written && X.folded == L.folded &&
          all(sameStructure(Q, QL)
              for (Q, QL) in zip(X.compressed, L.compressed))
    @test all(multipliers(X, k) == multipliers(L, k) for k in 1:3) &&
          currentEvalSlot(X) == 2
    (Ŵ, μ), (ŴL, μL) = wallSources(X), wallSources(L)
    @test μ == μL && Array(Ŵ) == Array(ŴL)
    for k in 1:3
        retracted, original = solved!(X, k), solved!(L, k)
        @test all(name -> isequal(getfield(retracted, name),
                                  getfield(original, name)),
                  (:dual, :rawDual, :energy, :penalizedDual, :shor, :gap,
                   :pointErrors))
    end

    # Evaluation slots chosen, in another order: their multipliers, and the
    # current one where it is among them.
    X = retract(E, [2]; evalSlots = [3, 2])
    @test multipliers(X, 1) == multipliers(L, 3) &&
          multipliers(X, 2) == multipliers(L, 2) && currentEvalSlot(X) == 2
    @test currentEvalSlot(retract(E, [2]; evalSlots = [3])) == 1

    # Every block kept, in the other order: the same Lagrangian with its
    # blocks swapped, and so the same certificates, to rounding.
    P = retract(E, [2, 1])
    @test P.into == [map(b -> 3 - b, into) for into in E.into]
    for k in 1:3
        swapped, original = solved!(P, k), solved!(E, k)
        @test within(swapped.dual, original.dual; rtol = tolerance(T)) &&
              within(swapped.penalizedDual, original.penalizedDual;
                     rtol = tolerance(T))
    end

    # Onto the auxiliary block alone, where the objective, a factor group on
    # L's block, holds no part: the Lagrangian stays on L's device, its
    # objective's b zero.
    A = retract(E, [1]; wallSources = Int[])
    @test length(A.families) == 1 && iszero(Array(A.objective.b)) &&
          (B.name == "CPU" || A.objective.b isa B.array)

    # A wall source with weight on the block that leaves is renormalized,
    # μŵ kept on the block that stays; one with none there is refused.
    w = B.to(rnd(rng, T, n + 3))
    addWallSource!(E, w; μ = 0.7)
    X = retract(E, [2])
    Ŵ, μ = wallSources(X)
    ŵ = Array(wallSources(E)[1])[:, end]
    @test isapprox(μ[end] .* Array(Ŵ)[:, end], 0.7 .* ŵ[4:end];
                   rtol = tolerance(T)) &&
          within(norm(Array(Ŵ)[:, end]), 1; rtol = tolerance(T))
    addWallSource!(E, B.to([rnd(rng, T, 3); zeros(T, n)]); μ = 0.5)
    @test_throws ArgumentError retract(E, [2])
    @test length(wallSources(retract(E, [2]; wallSources = 1:4))[2]) == 4

    # Families chosen, in either order, and the multipliers that go with
    # them: each family's λ, then each family's ν, in the order chosen.
    m, ME = multipliers(E, 1), length(E.representatives)
    λs(f) = E.offsets[f] .+ (1:E.instances[f])
    νs(f) = ME .+ E.storeOffsets[f] .+ (1:E.stores[f])
    for chosen in ([1, F + 1], [F + 1, 1])
        Y = retract(E, [1, 2]; families = chosen)
        @test length(Y.families) == 2 && Y.into == E.into[chosen] &&
              multipliers(Y, 1) ==
              m[[reduce(vcat, λs.(chosen)); reduce(vcat, νs.(chosen))]]
    end

    # A direction whose weight on the block kept is far below one keeps its
    # bits; the barrier model's options are carried, the memory's capacity
    # at most the rows kept.
    E2 = embed(L, [3, n], [2]; families = [aux], multipliers = [1.0])
    addWallSource!(E2, B.to([rnd(rng, T, 3); 1e-160 .* rnd(rng, T, n)]);
                   μ = 0.4)
    Ŵ, μ = wallSources(retract(E2, [2]))
    ŵ = Array(wallSources(E2)[1])[:, end]
    @test within(norm(Array(Ŵ)[:, end]), 1; rtol = tolerance(T)) &&
          isapprox(μ[end] .* Array(Ŵ)[:, end], 0.4 .* ŵ[4:end];
                   rtol = tolerance(T))
    setBarrier!(E2, BarrierOptions(; budget = 1.0, memoryCapacity = n + 3))
    X2 = retract(E2, [2]; wallCapacity = 4)
    @test X2.barrier.configuration.memoryCapacity == n &&
          barrierBudget(X2) == barrierBudget(E2)

    # The objective fixed at a point.
    v = B.to([rnd(rng, T, 3); zeros(T, n)])
    Z = retract(E, [2]; objective = retract(E.objective, [2]; at = v),
                wallSources = 1:4)
    @test matchesReference(Z.objective, fixedReference(E.objective, [2], v),
                           T)

    # The checks.
    @test_throws ArgumentError retract(E, [3])
    @test_throws ArgumentError retract(E, [2, 2])
    @test_throws ArgumentError retract(E, [2]; families = [F + 1])
    @test_throws DimensionMismatch retract(E, [2]; wallSources = 1:4,
                                           objective = Quadratic{T}(n + 3))
    @test_throws BoundsError retract(E, [2]; wallSources = [6])
end
