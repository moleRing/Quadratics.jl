# Equalities (`Equalities`, src/quadratic.jl): the linear equalities a
# quadratic is held to, Fᴴx + φ = 0, as equality groups among its factor
# groups (developer notes §2, "Equalities"). The references: the quadratic
# without them, whose function theirs is; the equalities' dense homogeneous
# columns f̂ = (conj(φ), f), built from the stored parts by loops in BigFloat
# (`denseEqualities`, test/helpers.jl), against which every operation that
# makes a quadratic from another is checked, column by column; and, for the
# solves and checks on S, a basis of S's directions in BigFloat.

using Quadratics: Equalities, isEquality, equalityCount, equalityErrors,
    equalityProjector, ontoEqualities!, EqualityProjector,
    retract, realified, isMixed, DiagonalFamily, ScalarConstraint, Lagrangian,
    filteredCertificate

# A quadratic on three blocks with a diagonal, a coupling, a factor group on
# every block and one on block 2, and the same held to four equalities: a
# group of two on blocks 1 and 2, one on every block (beside the factor
# group there: the two kinds on one support stay apart) and one on block 3.
# Returns (held, plain, the equality groups as given).
function heldQuadratic(rng, T; sizes = [3, 2, 4])
    RealT = real(T)
    n = sum(sizes)
    parts = (; c = randn(rng), b = rnd(rng, T, n),
             D = RealT.(2 .+ rand(rng, n)), blockSizes = sizes,
             couplings = [PointwiseCoupling(1, 3, [1, 2], [2, 4],
                                            rnd(rng, T, 2) ./ 4)])
    soft = [LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2),
                    RealT[1 1//5; 1//5 -1//2]),
            LowRank(rnd(rng, T, sizes[2]), T(3 // 10); support = [2])]
    equalities = [Equalities(rnd(rng, T, sizes[1] + sizes[2], 2),
                             rnd(rng, T, 2); support = [1, 2]),
                  Equalities(rnd(rng, T, n), T(1 // 4)),
                  Equalities(rnd(rng, T, sizes[3]); support = [3])]
    plain = Quadratic{T}(n; parts..., lowRank = soft)
    held = Quadratic{T}(n; parts...,
                        lowRank = [soft[1], equalities[1], soft[2],
                                   equalities[2], equalities[3]])
    return held, plain, equalities
end

@testset "equalities: the constructor ($(B.name), $T)" for B in BACKENDS,
                                                         T in B.eltypes
    rng = Xoshiro(8100)
    RealT = real(T)
    F, φ = rnd(rng, T, 5, 2), rnd(rng, T, 2)
    group = Equalities(B.to(F), B.to(φ); support = [1, 3])
    @test group isa LowRank{T} && isEquality(group) &&
          group.support == [1, 3]
    @test B.name == "CPU" || (group.U isa B.array && group.β isa B.array &&
                              group.C isa B.array)
    @test Array(group.U) == F && Array(group.β) == φ &&
          all(iszero, Array(group.C)) && size(group.C) == (2, 2)
    # The arguments are copied.
    host = Equalities(F, φ)
    @test host.U !== F && host.β !== φ && host.support === nothing
    # No offsets: zeros. One equality from a vector, its offset a number.
    @test all(iszero, Equalities(F).β) && length(Equalities(F).β) == 2
    one = Equalities(F[:, 1], φ[1])
    @test isEquality(one) && size(one.U) == (5, 1) && one.β == [φ[1]] &&
          one.U[:, 1] == F[:, 1]
    @test Equalities(F[:, 1]).β == [zero(T)]
    # Integers become floats; the element type is promoted.
    whole = Equalities([1 0; 0 1; -1 0], [0, 2])
    @test eltype(whole) == Float64 && isEquality(whole)
    @test eltype(Equalities(real.(F), φ)) == T
    # A factor group is no equality group.
    @test !isEquality(LowRank(F, φ, zeros(RealT, 2, 2)))
    @test_throws DimensionMismatch Equalities(F, rnd(rng, T, 3))
    @test_throws ArgumentError Equalities(F, φ; support = [3, 1])
    # In a quadratic: checked against the layout as a factor group is.
    @test equalityCount(Quadratic{T}(
        7; blockSizes = [3, 2, 2], lowRank = Equalities(F, φ; support = [1, 3]),
        D = ones(RealT, 7))) == 2
    @test_throws DimensionMismatch Quadratic{T}(
        7; blockSizes = [3, 2, 2], lowRank = Equalities(F, φ; support = [2, 3]),
        D = ones(RealT, 7))
    @test_throws ArgumentError Quadratic{T}(
        7; blockSizes = [3, 2, 2], lowRank = Equalities(F, φ; support = [1, 4]),
        D = ones(RealT, 7))
end

@testset "equalities: the quadratic's function is unchanged \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8101)
    held, plain, equalities = heldQuadratic(rng, T)
    held, plain = B.to(held), B.to(plain)
    n = held.n
    # The groups in the order given, the two kinds on every block apart.
    @test [isEquality(group) for group in held.lowRank] ==
          [false, true, false, true, true]
    @test [group.support for group in held.lowRank] ==
          [[1, 2, 3], [1, 2], [2], [1, 2, 3], [3]]
    @test equalityCount(held) == 4 && equalityCount(plain) == 0
    @test all(group -> all(iszero, Array(group.C)),
              filter(isEquality, held.lowRank))
    @test occursin("held to 4 equalities", sprint(show, held)) &&
          occursin("rank-3 factored in 2 groups", sprint(show, held)) &&
          !occursin("held", sprint(show, plain))
    # Every operation of the function is the plain quadratic's, to the bit.
    x, Y = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 2))
    F̂ = lift(x, Y)
    @test evaluate(held, x) == evaluate(plain, x)
    @test pair(held, x, Y) == pair(plain, x, Y)
    @test hPair(held, F̂) == hPair(plain, F̂)
    @test Array(applyA(held, Y)) == Array(applyA(plain, Y))
    Ĝ, Ĝplain = hMul(held, F̂), hMul(plain, F̂)
    @test Array(Ĝ.top) == Array(Ĝplain.top) &&
          Array(Ĝ.body) == Array(Ĝplain.body)
    @test Array(homogeneousMatrix(held)) == Array(homogeneousMatrix(plain))
    @test constantTerm(held) == constantTerm(plain) &&
          Array(linearTerm(held)) == Array(linearTerm(plain))
    @test within(normBound(held), normBound(plain); rtol = tolerance(T))
    @test traceInner(held, held) == traceInner(plain, plain)
    @test denseHomogeneous(held)[1] == denseHomogeneous(plain)[1]

    # The equalities' errors, against the dense columns: Fᴴx + φ at a
    # point, and the homogeneous forms of a lifted array's columns.
    F̂ref = denseEqualities(held)
    @test size(F̂ref) == (n + 1, 4) && size(denseEqualities(plain)) == (n + 1, 0)
    e = equalityErrors(held, x)
    @test B.name == "CPU" || e isa B.array
    @test eltype(e) == T && length(e) == 4
    x̂ = [1; big.(Array(x))]
    @test all(abs.(big.(Array(e)) .- F̂ref' * x̂) .<=
              tolerance(T) .* (abs.(F̂ref)' * abs.(x̂)))
    E = equalityErrors(held, F̂)
    @test B.name == "CPU" || E isa B.array
    lifted = big.(dense(F̂))
    @test size(E) == (4, 3) &&
          all(abs.(big.(Array(E)) .- F̂ref' * lifted) .<=
              tolerance(T) .* (abs.(F̂ref)' * abs.(lifted)))
    # A point on the host is copied to the quadratic's device, as for
    # evaluate; without equalities, no error.
    @test isempty(equalityErrors(plain, x)) &&
          size(equalityErrors(plain, F̂)) == (0, 3)
    @test_throws DimensionMismatch equalityErrors(held,
                                                  B.to(rnd(rng, T, n + 1)))
end

@testset "equalities: carried by what makes a quadratic from another \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8102)
    RealT = real(T)
    held, plain, _ = heldQuadratic(rng, T)
    held, plain = B.to(held), B.to(plain)
    n, layout = held.n, held.layout
    F̂ = denseEqualities(held)
    marks = [isEquality(group) for group in held.lowRank]
    sameFunction(a, b) = denseHomogeneous(a)[1] == denseHomogeneous(b)[1]

    # A copy: its own arrays, the same equalities.
    C = copy(held)
    @test denseEqualities(C) == F̂ && sameFunction(C, held) &&
          [isEquality(group) for group in C.lowRank] == marks
    @test all(a.U !== b.U && a.β !== b.β
              for (a, b) in zip(C.lowRank, held.lowRank))
    # Another device and back; a group alone.
    A = adapt(Array, held)
    @test denseEqualities(A) == F̂ && A.lowRank[2].U isa Array
    back = B.to(A)
    @test denseEqualities(back) == F̂ &&
          (B.name == "CPU" || back.lowRank[2].U isa B.array)
    @test isEquality(adapt(Array, held.lowRank[2])) &&
          !isEquality(adapt(Array, held.lowRank[1]))

    # Scaling scales the function, not the equalities.
    S = scale!(-3, copy(held))
    @test denseEqualities(S) == F̂ &&
          sameFunction(S, scale!(-3, copy(plain)))

    # A weighted sum, whatever the weights' signs: the terms' equalities,
    # all of them, each on its support beside the factor groups there. Two
    # terms' equality groups on one support merge among themselves.
    other, otherPlain, _ = heldQuadratic(Xoshiro(8103), T)
    other, otherPlain = B.to(other), B.to(otherPlain)
    for α in ([2, -3], [0, 1], [-1, -1])
        Σ = weightedSum(α, [held, other])
        @test sameEqualities(denseEqualities(Σ),
                             hcat(F̂, denseEqualities(other)), T; tol = 0)
        @test sameFunction(Σ, weightedSum(α, [plain, otherPlain]))
        @test [(group.support, isEquality(group)) for group in Σ.lowRank] ==
              [([1, 2, 3], false), ([1, 2], true), ([2], false),
               ([1, 2, 3], true), ([3], true)]
    end
    Σ = weightedSum([2, -3], [held, plain])
    @test denseEqualities(Σ) == F̂ &&
          sameFunction(Σ, weightedSum([2, -3], [plain, plain]))
    # In place, into a quadratic of the sum's structure; one with other
    # equality groups is refused.
    dest = weightedSum([1, 1], [held, plain])
    weightedSum!(dest, [2, -3], [held, plain])
    @test denseEqualities(dest) == F̂ && sameFunction(dest, Σ)
    @test_throws ArgumentError weightedSum!(
        weightedSum([1, 1], [plain, plain]), [2, -3], [held, plain])

    # Embedded among other blocks: the columns' rows on their new blocks.
    sizes, into = [2, 4, 3, 1, 2], [3, 5, 2]
    E = embed(held, sizes, into)
    expected = zeros(eltype(F̂), sum(sizes) + 1, size(F̂, 2))
    expected[homogeneousRows(E.layout, into), :] .=
        F̂[homogeneousRows(layout, 1:3), :]
    @test sameEqualities(denseEqualities(E), expected, T; tol = 0) &&
          sameFunction(E, embed(plain, sizes, into))
    # And back: the quadratic's own, bit for bit.
    R = retract(E, into)
    @test denseEqualities(R) == F̂ && sameFunction(R, retract(embed(plain,
                                                     sizes, into), into))

    # Retracted onto blocks 3 and 1, block 2 fixed at values: an equality
    # that reaches block 2 holds there at those values (:held), its offset
    # φ + F₂ᴴv rounded at the size of its terms; or leaves with the block
    # (:within). The function's parts are the plain quadratic's either way.
    v = B.to(rnd(rng, T, n))
    v̂ = [0; big.(Array(v))]
    v̂[homogeneousRows(layout, [3, 1])[2:end]] .= 0
    kept = homogeneousRows(layout, [3, 1])
    expected = F̂[kept, :]
    expected[1, :] .+= vec(v̂' * F̂)                # conj(φ + F₂ᴴv)
    sizesOf = vec(abs.(F̂[1:1, :]) .+ abs.(v̂)' * abs.(F̂))
    X = retract(held, [3, 1]; at = v)
    G = denseEqualities(X)
    @test equalityCount(X) == 4 && G[2:end, :] == expected[2:end, :] &&
          all(abs.(G[1, :] .- expected[1, :]) .<= tolerance(T) .* sizesOf)
    @test sameFunction(X, retract(plain, [3, 1]; at = v))
    @test [isEquality(group) for group in X.lowRank] ==
          [false, true, true, true]
    # At zero the offsets are copies.
    X = retract(held, [3, 1])
    @test denseEqualities(X) == F̂[kept, :] &&
          sameFunction(X, retract(plain, [3, 1]))
    # Within: the equality on block 3 alone stays.
    for at in (nothing, v)
        X = retract(held, [3, 1]; at, equalities = :within)
        @test equalityCount(X) == 1 &&
              denseEqualities(X) == F̂[kept, 4:4] &&
              sameFunction(X, retract(plain, [3, 1]; at))
    end
    # An equality on the blocks left out alone is dropped; one kept block
    # of every equality's support keeps them all.
    X = retract(held, [1, 2])
    @test equalityCount(X) == 3 &&
          denseEqualities(X) == F̂[homogeneousRows(layout, [1, 2]), 1:3]
    @test equalityCount(retract(held, [2]; equalities = :within)) == 0
    @test_throws ArgumentError retract(held, [1]; equalities = :dropped)
end

@testset "equalities: a method holds them or refuses \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8104)
    RealT = real(T)
    held, plain, _ = heldQuadratic(rng, T)
    held, plain = B.to(held), B.to(plain)
    n = held.n
    W = B.to(rnd(rng, T, n, 2))
    x, Y = B.to(zeros(T, n)), B.to(zeros(T, n, 2))
    refused(f) = try
        f()
        false
    catch err
        err isa ArgumentError && occursin("Equalities", err.msg)
    end
    for method in (DirectSolve(T), ConjugateGradient(T))
        Quadratics._holdsEqualities(method) && continue
        @test refused(() -> solve(held; method))
        @test refused(() -> solve(held, W; method))
        @test refused(() -> solve!(x, held; method))
        @test refused(() -> solve!(Y, held, W; method))
        @test refused(() -> solve!(x, Y, held, W; method))
        @test solve(plain; method) isa Quadratics.SolveResult
    end
    for method in (DirectEigen(T), InertiaCount(T), PreconditionedLanczos(T),
                   SplitLanczos(T))
        Quadratics._holdsEqualities(method) && continue
        @test refused(() -> definiteCheck(held; method))
        @test refused(() -> definiteCheck!(x, held; method))
    end
    @test refused(() -> filteredCertificate(held; lower = 1.0))
    # A family's representative holds none; a Lagrangian holds its
    # objective's by methods that do (test_heldLagrangian.jl).
    @test refused(() -> ScalarConstraint(held; label = :inequality))
    family = DiagonalFamily(zeros(RealT, 3), fill(T(1 // 2), 3),
                            ones(RealT, 3); label = :equality, into = [1])
    @test refused(() -> Lagrangian(held, B.to(family); multipliers = [0.3],
                                   solveMethod = ConjugateGradient(T)))
    @test Lagrangian(held, B.to(family); multipliers = [0.3]) isa Lagrangian
    @test Lagrangian(plain, B.to(family); multipliers = [0.3]) isa Lagrangian
end

@testset "equalities: the projector onto S and onto its directions \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8105)
    RealT = real(T)
    held, plain, _ = heldQuadratic(rng, T)
    held, plain = B.to(held), B.to(plain)
    n = held.n
    F̂ = denseEqualities(held)
    F, φ = F̂[2:end, :], conj.(F̂[1, :])
    condition = cond(ComplexF64.(F' * F))
    projector = equalityProjector(held)
    @test projector isa EqualityProjector &&
          equalityProjector(plain) === nothing
    # Onto the directions, Pv = v − F(FᴴF)⁻¹Fᴴv, against the dense
    # projector in BigFloat; again, the same to rounding.
    V = rnd(rng, T, n, 3)
    expected = big.(V) .- F * ((F' * F) \ (F' * big.(V)))
    X = ontoEqualities!(B.to(copy(V)), projector)
    @test B.name == "CPU" || X isa B.array
    @test relativeError(X, expected) <= 1e3 * condition * ε(T)
    @test maximum(abs, F' * big.(Array(X))) <=
          1e3 * condition * ε(T) * norm(V)
    @test relativeError(ontoEqualities!(copy(X), projector),
                        big.(Array(X))) <= 1e3 * condition * ε(T)
    # Onto S, the nearest point: v − F(FᴴF)⁻¹(Fᴴv + φ).
    point = big.(V[:, 1]) .- F * ((F' * F) \ (F' * big.(V[:, 1]) .+ φ))
    x = ontoEqualities!(B.to(V[:, 1]), projector; offsets = true)
    @test x isa AbstractVector && relativeError(x, point) <=
                                  1e3 * condition * ε(T)
    @test maximum(abs, Array(equalityErrors(held, x))) <=
          1e3 * condition * ε(T) * (norm(V[:, 1]) + norm(φ))
    # With the quadratic in the projector's place, the same bits; without
    # equalities, the identity.
    @test Array(ontoEqualities!(B.to(copy(V)), held)) == Array(X)
    Y = B.to(copy(V))
    @test ontoEqualities!(Y, nothing) === Y &&
          ontoEqualities!(Y, plain) === Y && Array(Y) == V
    # What is refused: other rows, a real array for complex equalities,
    # dependent columns.
    @test_throws DimensionMismatch ontoEqualities!(B.to(rnd(rng, T, n + 1)),
                                                   projector)
    T <: Complex && @test_throws ArgumentError ontoEqualities!(
        B.to(real.(V)), projector)
    dependent = Quadratic{T}(n; D = ones(RealT, n), lowRank = Equalities(
        hcat(V[:, 1], 2 .* V[:, 1])))
    @test_throws ArgumentError equalityProjector(B.to(dependent))
end

@testset "equalities on a mixed quadratic \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(8105)
    C = complex(T)
    # A real block of two coordinates and a complex one of three (two rows
    # each): a complex equality on the complex block's coordinates, which
    # is two real ones, and a real one on the rows of both blocks, which is
    # real-linear on the complex block (improper).
    Fc, φc = rnd(rng, C, 3, 1), rnd(rng, C, 1)
    Fr, φr = rnd(rng, T, 8, 1), rnd(rng, T, 1)
    parts = (; blockSizes = [2, 3], fields = [:real, :complex],
             D = T.(1 .+ rand(rng, 5)), b = rnd(rng, T, 8))
    held = B.to(Quadratic{T}(
        8; parts..., lowRank = [Equalities(Fc, φc; support = [2]),
                                Equalities(Fr, φr)]))
    plain = B.to(Quadratic{T}(8; parts...))
    @test isMixed(held) && equalityCount(held) == 2 &&
          [eltype(group) for group in held.lowRank] == [C, T]
    x = B.to(rnd(rng, T, 8))
    @test evaluate(held, x) == evaluate(plain, x)
    # By hand, in BigFloat: the complex coordinates z of block 2 from its
    # rows, the real and the imaginary part of each side by side.
    xb = big.(Array(x))
    z = complex.(xb[3:2:7], xb[4:2:8])
    complexError = only(big.(Fc)' * z) + big(only(φc))
    realError = only(big.(Fr)' * xb) + big(only(φr))
    e = Array(equalityErrors(held, x))
    @test eltype(e) == C && within(e[1], Complex{T}(complexError);
                                   atol = tolerance(T)) &&
          within(real(e[2]), T(realError); atol = tolerance(T)) &&
          iszero(imag(e[2]))
    # Its realification holds three real equalities: the complex one's real
    # and imaginary parts, and the real one.
    R = Quadratics._realification(held)
    @test !isMixed(R) && equalityCount(R) == 3 &&
          all(isEquality, R.lowRank)
    r = sort(big.(Array(equalityErrors(R, x))))
    @test all(abs.(r .- sort([real(complexError), imag(complexError),
                              realError])) .<= tolerance(T))
    @test evaluate(R, x) == evaluate(Quadratics._realification(plain), x)
    # A complex quadratic realified: every complex equality two real ones.
    held, plain, _ = heldQuadratic(rng, C)
    M = realified(B.to(held))
    @test isMixed(M) && equalityCount(M) == 4 &&
          equalityCount(Quadratics._realification(M)) == 8
end

# =============================================================================
# The direct methods on S
# =============================================================================

# The reference of a quadratic held to equalities, in BigFloat from its
# stored parts (`denseHomogeneous`, `denseEqualities`): the function's
# constant c, linear part b and A (q(x) = c + 2Re(bᴴx) − xᴴAx, the factor
# groups' offsets expanded), the equalities' F and φ, an orthonormal basis
# Z of S's directions {v : Fᴴv = 0}, the eigenvalues of ZᴴAZ with their
# vectors in the quadratic's coordinates, and the saddle-point matrix
# K = [A F; Fᴴ 0], whose solves give the maximizer over S, K⁻¹[b; −φ], and
# the fields of W, K⁻¹[W; 0], with its condition number in the 1-norm.
function heldReference(q)
    Q, _ = denseHomogeneous(q)
    c, A, b = real(Q[1, 1]), -Q[2:end, 2:end], Q[2:end, 1]
    F̂ = denseEqualities(q)
    F, φ = F̂[2:end, :], conj.(F̂[1, :])
    n, m = size(F)
    Z = (qr(F).Q * Matrix{eltype(F)}(I, n, n))[:, m+1:n]
    restricted = Z' * A * Z
    values, vectors = m < n ?
        hermitianEigen(JuliaBackend(), (restricted .+ restricted') ./ 2) :
        (BigFloat[], zeros(eltype(F), 0, 0))
    K = [A F; F' zeros(eltype(F), m, m)]
    condition = Float64(opnorm(K, 1) * opnorm(inv(K), 1))
    return (; c, A, b, F, φ, Z, values, vectors = Z * vectors, K, condition,
            n, m)
end

# The maximizer over S and the fields of W, by the saddle-point matrix.
onS(ref) = (ref.K \ [ref.b; -ref.φ])[1:ref.n]
fieldsOnS(ref, W) = (ref.K \ [big.(W); zeros(eltype(ref.K), ref.m,
                                              size(W, 2))])[1:ref.n, :]

# A quadratic on blocks of sizes [3, 2, 4] whose diagonal has one negative
# entry, at coordinate 2, a positive factor group, and by `structure` no
# couplings, couplings in pairs (the factorization of the pointwise part
# holds at every shift) or a component of three coordinates (it is factored
# at each shift); held to two equalities on blocks 1 and 2 and one on every
# block, with offsets or without, and, with `pinned`, to x₂ = −φ, which
# takes the negative coordinate out of S's directions: A is then indefinite
# and its restriction to them positive definite. Without the pin the
# equalities do not read coordinate 2, so that it is a direction of S, and
# one of negative curvature. Returns (held, plain).
function definiteOnS(rng, T; structure = :none, offsets = true,
                     pinned = true)
    RealT = real(T)
    sizes, n = [3, 2, 4], 9
    d = RealT.(2 .+ rand(rng, n))
    d[2] = -30
    couplings = structure === :none ? nothing :
        [PointwiseCoupling(1, 3, [1, 3], [2, 4], rnd(rng, T, 2) ./ 4);
         structure === :chain ?
         [PointwiseCoupling(2, 3, [1], [2], rnd(rng, T, 1) ./ 4)] : []]
    parts = (; c = randn(rng), b = rnd(rng, T, n), D = d, blockSizes = sizes,
             couplings)
    soft = LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2), RealT[1 1//5; 1//5 1//2])
    offset(k) = offsets ? rnd(rng, T, k) : zeros(T, k)
    columns(rows, k) = (F = rnd(rng, T, rows, k);
                        pinned || (F[2, :] .= 0); F)
    equalities = [Equalities(columns(5, 2), offset(2); support = [1, 2]),
                  Equalities(columns(n, 1), offset(1))]
    pinned && push!(equalities, Equalities(T[0, 1, 0], only(offset(1));
                                           support = [1]))
    return Quadratic{T}(n; parts..., lowRank = [soft; equalities]),
           Quadratic{T}(n; parts..., lowRank = soft)
end

@testset "equalities: the direct solve on S against the saddle-point \
          reference ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(8110)
    for structure in (:none, :pairs, :chain), offsets in (true, false)
        held, plain = definiteOnS(rng, T; structure, offsets)
        held, plain = B.to(held), B.to(plain)
        ref = exactly(() -> heldReference(held), T)
        (; F, φ, n, m, condition) = ref
        x = onS(ref)
        # A is indefinite, and positive definite on S's directions.
        @test solve(plain).status === :notConcave && ref.values[1] > 0
        result = solve(held)
        @test result.status === :converged && result.negativeCount == 0
        @test B.name == "CPU" || result.x isa B.array
        @test relativeError(result.x, x) <= 1e3 * condition * ε(T)
        @test result.residual <= 100 * ε(T)
        # The equalities' own error, at the size of their terms, and the
        # same from the accessor.
        terms = Float64(maximum(abs.(F)' * abs.(x) .+ abs.(φ)))
        @test result.equalityError <= 100 * ε(T) * terms
        @test maximum(abs, F' * big.(Array(result.x)) .+ φ) <=
              100 * ε(T) * terms
        @test within(Float64(maximum(abs, Array(equalityErrors(held,
                                                               result.x)))),
                     result.equalityError; atol = 100 * ε(T) * terms)
        # The equalities' columns are among the core's values kept.
        @test result.coreRank == 2 + m
        # The value there is the function's, at the size of its terms.
        value = ref.c + 2 * real(ref.b' * x) - real(x' * ref.A * x)
        terms = Float64(abs(ref.c) + 2 * abs.(ref.b)' * abs.(x) +
                        abs.(x)' * abs.(ref.A) * abs.(x))
        @test within(evaluate(held, result.x), real(T)(value);
                     atol = 1e3 * condition * ε(T) * terms)

        # The fields: K⁻¹[W; 0], on S's directions.
        W = rnd(rng, T, n, 2)
        fields = solve(held, B.to(W))
        Y = fieldsOnS(ref, W)
        @test fields.status === :converged &&
              relativeError(fields.x, Y) <= 1e3 * condition * ε(T)
        @test fields.residual <= 100 * ε(T)
        fieldTerms = Float64(maximum(abs.(F)' * abs.(Y)))
        @test fields.equalityError <= 100 * ε(T) * fieldTerms &&
              maximum(abs, F' * big.(Array(fields.x))) <=
              100 * ε(T) * fieldTerms
        @test norm(ref.Z' * (big.(W) .- ref.A * Y)) <=
              1e-40 * norm(big.(W))             # the reference's own check

        # Into the caller's arrays, alone and from one setup: the same bits.
        x!, Y! = similar(result.x), similar(fields.x)
        alone = solve!(x!, held)
        @test isequal(Array(x!), Array(result.x)) &&
              alone.equalityError == result.equalityError
        fill!(x!, 0)
        both = solve!(x!, Y!, held, B.to(W))
        @test isequal(Array(x!), Array(result.x)) &&
              isequal(Array(Y!), Array(fields.x)) &&
              both[1].equalityError == result.equalityError &&
              both[2].equalityError == fields.equalityError
    end
end

@testset "equalities: the direct definite checks on S \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(8111)
    RealT = real(T)
    for structure in (:none, :pairs, :chain), pinned in (true, false)
        held, plain = definiteOnS(rng, T; structure, pinned)
        held, plain = B.to(held), B.to(plain)
        ref = exactly(() -> heldReference(held), T)
        (; A, F, Z, values) = ref
        negative = count(<(0), values)
        # Pinned, A on S is definite; without the pin the negative
        # coordinate is a direction of S.
        @test (negative == 0) == pinned && (pinned || negative == 1)
        scale = normBound(held)
        check = definiteCheck(held; method = DirectEigen(T))
        @test check.status === :converged && check.λ isa RealT
        @test abs(check.λ - values[1]) <= 1e3 * ε(T) * scale
        @test check.bracket[1] - 1e3 * ε(T) * scale <= values[1] <=
              check.bracket[2] + 1e3 * ε(T) * scale
        @test check.negativeCount == negative
        @test B.name == "CPU" || check.w isa B.array
        # The eigenvector: a unit direction of S, and an eigenvector of
        # the restriction (the residual projected onto S's directions).
        w = big.(Array(check.w))
        @test within(Float64(norm(w)), 1.0; rtol = 10 * ε(T))
        @test maximum(abs, F' * w) <= 100 * ε(T) * maximum(abs.(F)' * abs.(w))
        @test check.details.equalityError <=
              100 * ε(T) * Float64(maximum(abs.(F)' * abs.(w)))
        @test norm(Z' * (A * w .- check.λ .* w)) <= 1e3 * ε(T) * scale
        @test check.residual <= 1e3 * ε(T)
        if values[2] - values[1] > 1e-3 * scale
            @test abs(dot(w, ref.vectors[:, 1])) ≈ 1 rtol =
                1e3 * ε(T) * scale / Float64(values[2] - values[1])
        end
        # By counts alone, and the solve's own count and status.
        counted = definiteCheck(held; method = InertiaCount(T))
        @test counted.status === (pinned ? :definite : :notConcave) &&
              counted.negativeCount == negative
        result = solve(held)
        @test result.negativeCount == negative &&
              result.status === (pinned ? :converged : :notConcave)
        # Without the equalities A has its negative eigenvalue either way.
        @test definiteCheck(plain; method = InertiaCount(T)).status ===
              :notConcave
        # The eigenvector into the caller's vector: the same bits.
        w! = similar(check.w)
        again = definiteCheck!(w!, held; method = DirectEigen(T))
        @test isequal(Array(w!), Array(check.w)) && again.λ == check.λ
    end
end

@testset "equalities: the direct methods' edge cases \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8112)
    RealT = real(T)
    n = 6
    # Equalities and a diagonal alone, no linear part: the point of S
    # nearest the origin in the diagonal's norm.
    q = B.to(Quadratic{T}(n; D = RealT.(1 .+ rand(rng, n)),
                          lowRank = Equalities(rnd(rng, T, n, 2),
                                               rnd(rng, T, 2))))
    ref = heldReference(q)
    result = solve(q)
    @test result.status === :converged &&
          relativeError(result.x, onS(ref)) <= 1e3 * ref.condition * ε(T)
    check = definiteCheck(q)
    @test abs(check.λ - ref.values[1]) <= 1e3 * ε(T) * normBound(q)

    # No diagonal: a factor group of full rank beside the equalities (the
    # eigenvalues are those of the restriction, not of the factored form).
    q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                          lowRank = [LowRank(rnd(rng, T, n, n),
                                             Matrix{RealT}(I, n, n)),
                                     Equalities(rnd(rng, T, n, 2),
                                                rnd(rng, T, 2))]))
    ref = heldReference(q)
    result = solve(q)
    @test result.status === :converged &&
          relativeError(result.x, onS(ref)) <= 1e3 * ref.condition * ε(T)
    check = definiteCheck(q)
    @test check.status === :converged &&
          abs(check.λ - ref.values[1]) <= 1e3 * ε(T) * normBound(q)
    @test check.negativeCount == 0

    # As many independent equalities as coordinates: S is one point, which
    # the solve gives, and A has no eigenvalue on it.
    q = B.to(Quadratic{T}(n; D = ones(RealT, n), b = rnd(rng, T, n),
                          lowRank = Equalities(rnd(rng, T, n, n),
                                               rnd(rng, T, n))))
    ref = heldReference(q)
    result = solve(q)
    @test relativeError(result.x, onS(ref)) <= 1e3 * ref.condition * ε(T) &&
          result.negativeCount == 0
    @test_throws ArgumentError definiteCheck(q; method = DirectEigen(T))

    # Equalities that are not independent, or with a zero column, are
    # refused where a method takes them.
    F = rnd(rng, T, n, 2)
    for columns in ([F F[:, 1:1]], [F F * T[1, -2]], [F zeros(T, n)])
        q = B.to(Quadratic{T}(n; D = ones(RealT, n),
                              lowRank = Equalities(columns)))
        @test_throws ArgumentError solve(q)
        @test_throws ArgumentError definiteCheck(q; method = InertiaCount(T))
    end

    # The block path does not hold them: a plan is the whole path's, where
    # the same blocks without equalities split, and a block path is refused.
    blocks = (; blockSizes = [3, 3], D = RealT.(1 .+ rand(rng, n)),
              b = rnd(rng, T, n))
    groups = [LowRank(rnd(rng, T, 3), zero(T); support = [k]) for k in 1:2]
    split = B.to(Quadratic{T}(n; blocks..., lowRank = groups))
    held = B.to(Quadratic{T}(n; blocks...,
                             lowRank = [groups;
                                        Equalities(rnd(rng, T, 3, 1);
                                                   support = [2])]))
    @test Quadratics._isChunked(blockPlan(split; path = :blocks)) &&
          !Quadratics._isChunked(blockPlan(held))
    @test_throws ArgumentError blockPlan(held; path = :blocks)
    @test_throws ArgumentError blockPlan(held; path = :grouped)
    ref = heldReference(held)
    @test relativeError(solve(held).x, onS(ref)) <=
          1e3 * ref.condition * ε(T)

    # With rule parts no method holds equalities.
    ruled = ruleQuadratic(rng, T)
    only = Quadratic{T}(ruled.n; blockSizes = ruled.layout.sizes,
                        lowRank = Equalities(rnd(rng, T, ruled.n)))
    q = B.to(weightedSum([1, 1], [ruled, only]))
    @test equalityCount(q) == 1 && q.rules !== nothing
    @test_throws ArgumentError solve(q)
    @test_throws ArgumentError definiteCheck(q; method = InertiaCount(T))
end

@testset "equalities: a mixed quadratic's direct solve on S \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(8113)
    C = complex(T)
    # A real block of two coordinates and a complex one of three, a real
    # factor group on the rows, a complex equality on the complex block and
    # a real one on every row: solved on the realification, whose
    # reference is the dense one of its stored parts.
    q = B.to(Quadratic{T}(
        8; blockSizes = [2, 3], fields = [:real, :complex],
        D = T.(1 .+ rand(rng, 5)), b = rnd(rng, T, 8),
        lowRank = [LowRank(rnd(rng, T, 8), T(1 // 5)),
                   Equalities(rnd(rng, C, 3, 1), rnd(rng, C, 1);
                              support = [2]),
                   Equalities(rnd(rng, T, 8, 1), rnd(rng, T, 1))]))
    ref = heldReference(Quadratics._realification(q))
    @test ref.m == 3
    result = solve(q)
    @test result.status === :converged && result.negativeCount == 0 &&
          relativeError(result.x, onS(ref)) <= 1e3 * ref.condition * ε(T)
    @test maximum(abs, Array(equalityErrors(q, result.x))) <= 1e3 * ε(T)
    check = definiteCheck(q; method = DirectEigen(T))
    @test abs(check.λ - ref.values[1]) <= 1e3 * ε(T) * normBound(q)
end
