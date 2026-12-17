# The families of a lift along directions (src/qcqp/families.jl; developer
# notes §10, "Lifted copies"): the lifted copies of a pointwise structure's
# constraints between two columns of the lift's moment (LiftedFamily) and
# the definitions of a variable field (DefinitionFamily), against the copies
# formed densely from first principles, in BigFloat; and a lift in a
# Lagrangian held to the identities between its fields (developer notes
# §10, "Equalities"), against the program reduced to S.

using Quadratics: LiftedFamily, DefinitionFamily, Equalities, errorsAlong!,
    gradientNorms!, crossPairings!, pairings!, updateRepresentative!

# The homogeneous matrix Q̂ᵢ = [cᵢ bᵢᵀ; bᵢ −Aᵢ] of constraint i of a pointwise
# structure on m blocks of n coordinates, qᵢ = cᵢ + 2Σₖ Bᵢₖzₖᵢ − Σₖ Dᵢₖzₖᵢ²
# − 2Σ₍ₖ,ₗ₎ Ξᵢ,ₖₗzₖᵢzₗᵢ, entry by entry.
function denseStructure(data, i)
    (; c, B, D, pairs, Ξ) = data
    n, m = size(B)
    Q = zeros(BigFloat, 1 + m * n, 1 + m * n)
    at(k) = 1 + (k - 1) * n + i
    Q[1, 1] = c[i]
    for k in 1:m
        Q[1, at(k)] = Q[at(k), 1] = B[i, k]
        Q[at(k), at(k)] = -big(D[i, k])
    end
    for (p, (k, l)) in enumerate(pairs)
        Q[at(k), at(l)] = Q[at(l), at(k)] = -big(Ξ[i, p])
    end
    return Q
end

# The map H from a lifted family's homogeneous variable, (1, x, y, (y′)) on
# N rows, to a homogeneous column of the structure: the point's, (1, x_F)
# with x_F the structure's blocks of x (rows `at`), or the column of field
# `field` along w, (wᵀx, the field's blocks).
function columnMap(n, m, nx, N, at; w = nothing, field = 0)
    H = zeros(BigFloat, 1 + m * n, 1 + N)
    if w === nothing
        H[1, 1] = 1
        for k in 1:m, i in 1:n
            H[1 + (k-1)*n + i, 1 + at[k][i]] = 1
        end
    else
        H[1, 2:1+nx] .= w
        for k in 1:m, i in 1:n
            H[1 + (k-1)*n + i, 1 + nx + ((field-1)*m + k - 1)*n + i] = 1
        end
    end
    return H
end

# The lifted copies of a structure's constraints between two columns, each
# as its homogeneous matrix on the family's variable,
# P̂ᵢ = ½(HₐᵀQ̂ᵢH_b + H_bᵀQ̂ᵢHₐ), with the magnitudes of its entries' terms:
# x has blocks of `sizes`, the structure is on its blocks `blocks`, and the
# columns are the point's (w = nothing) or a field's.
function denseLifted(data, sizes, blocks, w, w′)
    n, m = size(data.B)
    nx = sum(sizes)
    starts = cumsum([0; sizes[1:end-1]])
    at = [starts[k] .+ (1:n) for k in blocks]
    kind = w === nothing ? :point : w == w′ ? :square : :cross
    N = nx + (kind === :cross ? 2 : 1) * m * n
    Hₐ = kind === :point ? columnMap(n, m, nx, N, at) :
                           columnMap(n, m, nx, N, at; w, field = 1)
    H_b = columnMap(n, m, nx, N, at; w = w′,
                    field = kind === :cross ? 2 : 1)
    return map(1:n) do i
        Q = denseStructure(data, i)
        ((Hₐ' * Q * H_b + H_b' * Q * Hₐ) / 2,
         (abs.(Hₐ)' * abs.(Q) * abs.(H_b) + abs.(H_b)' * abs.(Q) * abs.(Hₐ)) /
         2)
    end
end

# The definitions yᵢ = xᵢ(wᵀx) of a variable field, each as its homogeneous
# matrix on (1, x, y).
function denseDefinitions(w)
    nx = length(w)
    return map(1:nx) do i
        P = zeros(BigFloat, 1 + 2nx, 1 + 2nx)
        P[1, 1 + nx + i] += big(1) / 2
        P[1 + nx + i, 1] += big(1) / 2
        for j in 1:nx
            P[1 + i, 1 + j] -= big(w[j]) / 2
            P[1 + j, 1 + i] -= big(w[j]) / 2
        end
        (P, abs.(P))
    end
end

# A lift's families with their dense constraints: a pointwise structure on
# two of x's three blocks, with a coupling, and a diagonal one on a third
# of them, lifted along two dense directions, random or the given pair
# (on x's 2 + 2n rows). Each entry is (name, family, its dense
# constraints, its blocks in the lifted variable [x; y¹; y²], three
# blocks each).
function liftedFamilies(rng, ::Type{RealT}; n = 3,
                        directions = nothing) where {RealT}
    sizes, at = [2, n, n], [3, 2]
    nx = sum(sizes)
    w₁, w₂ = directions === nothing ?
             (rnd(rng, RealT, nx), rnd(rng, RealT, nx)) : directions
    data = (c = rnd(rng, RealT, n), B = rnd(rng, RealT, n, 2),
            D = rnd(rng, RealT, n, 2), pairs = [(1, 2)],
            Ξ = rnd(rng, RealT, n, 1))
    pointwise = PointwiseFamily(
        n; fields = [:real, :real], c = data.c,
        b = [data.B[:, 1], data.B[:, 2]], d = [data.D[:, 1], data.D[:, 2]],
        couplings = [(1, 2) => data.Ξ[:, 1]], label = :equality)
    c₀, b₀, d₀ = rnd(rng, RealT, n), rnd(rng, RealT, n), rnd(rng, RealT, n)
    diagonal = DiagonalFamily(c₀, b₀, d₀; label = :equality)
    own = (c = c₀, B = reshape(b₀, n, 1), D = reshape(d₀, n, 1),
           pairs = Tuple{Int, Int}[], Ξ = zeros(RealT, n, 0))
    x, y¹, y² = 1:3, 4:6, 7:9
    lifted(base, a, b; at) = LiftedFamily(base, a, b; blockSizes = sizes, at)
    return [
        ("point", lifted(pointwise, nothing, w₂; at),
         denseLifted(data, sizes, at, nothing, w₂), [x; y²[at]]),
        ("square", lifted(pointwise, w₁, w₁; at),
         denseLifted(data, sizes, at, w₁, w₁), [x; y¹[at]]),
        ("cross", lifted(pointwise, w₁, w₂; at),
         denseLifted(data, sizes, at, w₁, w₂), [x; y¹[at]; y²[at]]),
        ("diagonal point", lifted(diagonal, nothing, w₁; at = [2]),
         denseLifted(own, sizes, [2], nothing, w₁), [x; y¹[2]]),
        ("diagonal square", lifted(diagonal, w₂, w₂; at = [2]),
         denseLifted(own, sizes, [2], w₂, w₂), [x; y²[2]]),
        ("diagonal cross", lifted(diagonal, w₂, w₁; at = [2]),
         denseLifted(own, sizes, [2], w₂, w₁), [x; y²[2]; y¹[2]]),
        ("definitions", DefinitionFamily(w₁; blockSizes = sizes),
         denseDefinitions(w₁), [x; y¹])]
end

# Σᵢ rᵢ times dense constraints, and the magnitudes of the sum's terms.
weighted(dense, r) = (sum(big(r[i]) .* dense[i][1] for i in eachindex(r)),
                      sum(abs(big(r[i])) .* dense[i][2] for i in eachindex(r)))

DEBUGGING &&
@testset "lifted copies and definitions: the representative, the combine \
          rule and the fixed columns against the copies formed densely \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(1601)
    tol = 1e2 * eps(T)
    for (name, built, dense, _) in liftedFamilies(rng, T)
        family = B.to(built)
        n = family.count
        @test n == length(dense) &&
              (name == "definitions" ? family isa DefinitionFamily :
                                       family isa LiftedFamily)
        # The first representative is the sum of the constraints.
        reference, terms = weighted(dense, ones(n))
        found, _ = exactly(() -> denseHomogeneous(family.representative), T)
        @test all(abs.(found .- reference) .<= tol .* terms)
        # At a vector r, part by part where the update writes.
        r, r′ = rnd(rng, T, n), rnd(rng, T, n)
        R, Q = copy(family.representative), copy(family.representative)
        fixed(q) = [Array(group.U)[:, columns]
                    for (group, columns) in zip(something(q.lowRank, ()),
                                                something(family.fixedColumns,
                                                          ()))]
        before = fixed(R)
        @test family.update!(R, B.to(r)) === R
        family.update!(Q, B.to(r′))
        reference, terms = weighted(dense, r)
        found, _ = exactly(() -> denseHomogeneous(R), T)
        @test all(abs.(found .- reference) .<= tol .* terms)
        @test fixed(R) == before && fixed(Q) == before
        @test B.name == "CPU" ||
              Quadratics._deviceArray(R) isa B.array
        # λR + νQ within the structure, into a third copy and into Q itself.
        λ, ν = T(0.7), T(-0.3)
        other, otherTerms = weighted(dense, r′)
        combined = λ .* reference .+ ν .* other
        scale = abs(λ) .* terms .+ abs(ν) .* otherTerms
        target = copy(family.representative)
        @test family.combine!(target, λ, R, ν, Q) === target
        found, _ = exactly(() -> denseHomogeneous(target), T)
        @test all(abs.(found .- combined) .<= tol .* scale)
        family.combine!(Q, λ, R, ν, Q)
        found, _ = exactly(() -> denseHomogeneous(Q), T)
        @test all(abs.(found .- combined) .<= tol .* scale)
        @test fixed(target) == before && fixed(Q) == before
    end
end

DEBUGGING &&
@testset "lifted copies and definitions built from data on a device, or \
          on two ($(B.name), $T)" for B in BACKENDS[2:end],
                                     T in mixedTypes(B)
    # Families built where their data live, as a program on a device builds
    # them, against the same dense copies: the base family and the
    # directions on the device, and a direction on the host beside one
    # there, as a caller's policy may give it. Until 2026-12-16 the
    # constructor compared two such directions across the bus, which CUDA
    # refuses (JLArrays' memory is the host's, where it passed).
    rng = Xoshiro(1604)
    tol = 1e2 * eps(T)
    n, sizes = 3, [3]
    w₁, w₂ = rnd(rng, T, n), rnd(rng, T, n)
    c₀, b₀, d₀ = rnd(rng, T, n), rnd(rng, T, n), rnd(rng, T, n)
    base = DiagonalFamily(B.to(c₀), B.to(b₀), B.to(d₀); label = :equality)
    own = (c = c₀, B = reshape(b₀, n, 1), D = reshape(d₀, n, 1),
           pairs = Tuple{Int, Int}[], Ξ = zeros(T, n, 0))
    cases = (
        ("point", LiftedFamily(base, nothing, B.to(w₂)),
         denseLifted(own, sizes, [1], nothing, w₂)),
        ("square, two arrays", LiftedFamily(base, B.to(w₁), B.to(copy(w₁))),
         denseLifted(own, sizes, [1], w₁, w₁)),
        ("square, the host and the device", LiftedFamily(base, w₁, B.to(w₁)),
         denseLifted(own, sizes, [1], w₁, w₁)),
        ("cross, the device and the host", LiftedFamily(base, B.to(w₁), w₂),
         denseLifted(own, sizes, [1], w₁, w₂)),
        ("definitions", DefinitionFamily(B.to(w₁)), denseDefinitions(w₁)))
    for (name, family, dense) in cases
        @test Quadratics._deviceArray(family.representative) isa B.array
        reference, terms = weighted(dense, ones(n))
        found, _ = exactly(() -> denseHomogeneous(family.representative), T)
        @test size(found) == size(reference) &&
              all(abs.(found .- reference) .<= tol .* terms)
    end
end

# The dense constraints of a family placed on a Lagrangian's variable: the
# family's blocks `into` of `layout`.
function placedConstraints(dense, layout, into)
    N = sum(layout.sizes)
    rows = reduce(vcat, [collect(blockRange(layout, b)) for b in into])
    index = [1; 1 .+ rows]
    return map(dense) do (P, M)
        Q, terms = zeros(BigFloat, N + 1, N + 1), zeros(BigFloat, N + 1, N + 1)
        Q[index, index] .= P
        terms[index, index] .= M
        (Q, terms)
    end
end

# Everything a Lagrangian gives of a family at the factor [x Y] and along
# the motion Z, from the family's dense constraints on the Lagrangian's
# variable: the point errors, the pairings, the largest cross pairings,
# the derivative along Z and the gradients' norms, each with the magnitudes
# of its terms.
function denseOperations(constraints, x, Y, Z)
    K = size(Y, 2)
    W = eltype(x) <: Complex || eltype(Y) <: Complex ? Complex{BigFloat} :
                                                         BigFloat
    Ẑ = [one(W) zeros(W, 1, K); W.(x) W.(Y)]
    Zb = W.(Z)
    count = length(constraints)
    P, Pterms = zeros(BigFloat, count, 1 + K, 1 + K),
                zeros(BigFloat, count, 1 + K, 1 + K)
    dE, dEterms, N, Nterms = (zeros(BigFloat, count, 1 + K) for _ in 1:4)
    for (i, (Q, M)) in enumerate(constraints)
        P[i, :, :] .= real.(Ẑ' * Q * Ẑ)
        Pterms[i, :, :] .= abs.(Ẑ)' * M * abs.(Ẑ)
        g, gTerms = (Q * Ẑ)[2:end, :], (M * abs.(Ẑ))[2:end, :]
        for k in 1:1+K
            dE[i, k] = 2 * real(dot(g[:, k], Zb[:, k]))
            dEterms[i, k] = 2 * dot(gTerms[:, k], abs.(Zb[:, k]))
            N[i, k] = sum(abs2, g[:, k])
            Nterms[i, k] = sum(abs2, gTerms[:, k])
        end
    end
    return (; P, Pterms, dE, dEterms, N, Nterms)
end

DEBUGGING &&
@testset "a lift in a Lagrangian: the slot's quadratic, the point errors, \
          the pairings, their derivative and the gradients' norms against \
          the copies formed densely ($(B.name), $T)" for B in BACKENDS,
                                                         T in B.eltypes
    # In a complex Lagrangian the real families are the Hermitian forms of
    # their quadratics, and the dense copies pair complex columns.
    rng = Xoshiro(1602)
    RealT = real(T)
    tol = 1e2 * eps(RealT)
    K = 2
    cases = liftedFamilies(rng, RealT)
    sizes = repeat([2, 3, 3], 3)
    N, F = sum(sizes), length(cases)
    objective = Quadratic{T}(N; blockSizes = sizes, b = rnd(rng, T, N),
                             D = 30 .+ rand(rng, RealT, N),
                             lowRank = LowRank(rnd(rng, T, N), rnd(rng, T),
                                               RealT(0.5)))
    families = [Quadratics._familyWith(family; into)
                for (_, family, _, into) in cases]
    λ = RealT.(0.02 .+ 0.03 .* rand(rng, F)) .* rand(rng, (-1, 1), F)
    L = Lagrangian(B.to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = K)
    r = [rnd(rng, RealT, family.count) for family in families]
    foreach(f -> updateRepresentative!(L, f, r[f]), 1:F)
    foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    solved!(L, 1)
    @test definiteness(L, 1) !== :violated
    layout = L.objective.layout
    constraints = [placedConstraints(cases[f][3], layout, L.into[f])
                   for f in 1:F]

    # The slot's quadratic: the objective and every family's term, with the
    # directions' columns merged where the copies share them.
    reference, terms = exactly(T) do
        Q̂, M̂ = denseHomogeneous(L.objective)
        Q̂, M̂ = Matrix{Complex{BigFloat}}(Q̂), Matrix{BigFloat}(M̂)
        for f in 1:F, i in eachindex(r[f])
            weight = big(λ[f]) * big(r[f][i])
            Q̂ .+= weight .* constraints[f][i][1]
            M̂ .+= abs(weight) .* constraints[f][i][2]
        end
        Q̂, M̂
    end
    dense, _ = exactly(() -> denseHomogeneous(quadratic(L, 1)), T)
    @test all(abs.(dense .- reference) .<= tol .* terms)

    x, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
    Z = rnd(rng, T, N, 1 + K)
    for f in 1:F
        count = L.families[f].count
        ref = exactly(() -> denseOperations(constraints[f], x, Y, Z), T)
        agrees(found, value, scale) =
            all(abs.(big.(Array(found)) .- value) .<= tol .* scale)
        E = errors!(B.to(zeros(RealT, count, 1 + K)), L, 1, f)
        @test B.name == "CPU" || E isa B.array
        @test agrees(E, [ref.P[i, k, k] for i in 1:count, k in 1:1+K],
                     [ref.Pterms[i, k, k] for i in 1:count, k in 1:1+K])
        P = pairings!(B.to(zeros(RealT, count, 1 + K, 1 + K)), L, 1, f)
        @test B.name == "CPU" || P isa B.array
        @test agrees(P, ref.P, ref.Pterms)
        # Symmetric to the bit, the errors on the diagonal to the bit.
        host = Array(P)
        @test host == permutedims(host, (1, 3, 2)) &&
              [host[i, k, k] for i in 1:count, k in 1:1+K] == Array(E)
        cross = crossPairings!(zeros(RealT, K, K), L, 1, f)
        largest(A) = [maximum(abs.(A[:, 1 + k, 1 + l])) for k in 1:K, l in 1:K]
        @test all(abs.(big.(cross) .- largest(ref.P)) .<=
                  tol .* largest(ref.Pterms))
        dE = errorsAlong!(B.to(zeros(RealT, count, 1 + K)), L, 1, f, B.to(Z))
        @test B.name == "CPU" || dE isa B.array
        @test agrees(dE, ref.dE, ref.dEterms)
        norms = gradientNorms!(B.to(zeros(RealT, count, 1 + K)), L, 1, f)
        @test B.name == "CPU" || norms isa B.array
        @test agrees(norms, ref.N, ref.Nterms) && all(>=(0), Array(norms))
    end

    # Given fields and a given point: the same at the factor [x′ Y′].
    fields, point = rnd(rng, T, N, 3), x .+ rnd(rng, T, N)
    motion = rnd(rng, T, N, 4)
    for f in 1:F
        count = L.families[f].count
        ref = exactly(
            () -> denseOperations(constraints[f], point, fields, motion), T)
        P = pairings!(B.to(zeros(RealT, count, 4, 4)), L, 1, f;
                      fields = B.to(fields), point = B.to(point))
        @test all(abs.(big.(Array(P)) .- ref.P) .<= tol .* ref.Pterms)
        dE = errorsAlong!(B.to(zeros(RealT, count, 4)), L, 1, f, B.to(motion);
                          fields = B.to(fields), point = B.to(point))
        @test all(abs.(big.(Array(dE)) .- ref.dE) .<= tol .* ref.dEterms)
        norms = gradientNorms!(B.to(zeros(RealT, count, 4)), L, 1, f;
                               fields = B.to(fields), point = B.to(point))
        @test all(abs.(big.(Array(norms)) .- ref.N) .<= tol .* ref.Nterms)
    end
end

@testset "a lift held to the identity between its fields: the program on \
          S against its reduction, and below the identity's square \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # The families above on [x; y¹; y²], the objective held to the identity
    # w₁ᵀy² = w₂ᵀy¹ (one column, −w₂ on y¹'s blocks and w₁ on y²'s), and two
    # wall sources, which the Lagrangian keeps on S's directions. The
    # reference is the copies formed densely, weighted and placed, reduced
    # to S (`programOnS`).
    rng = Xoshiro(1605)
    RealT = real(T)
    K = 2
    w₁, w₂ = rnd(rng, RealT, 8), rnd(rng, RealT, 8)
    cases = liftedFamilies(rng, RealT; directions = (w₁, w₂))
    sizes = repeat([2, 3, 3], 3)
    N, F = sum(sizes), length(cases)
    b₀, D₀ = rnd(rng, T, N), 30 .+ rand(rng, RealT, N)
    group₀ = LowRank(rnd(rng, T, N), rnd(rng, T), RealT(0.5))
    identity = Equalities(T.([-w₂; w₁]); support = collect(4:9))
    objective = Quadratic{T}(N; blockSizes = sizes, b = b₀, D = D₀,
                             lowRank = [group₀, identity])
    families = [Quadratics._familyWith(family; into)
                for (_, family, _, into) in cases]
    λ = RealT.(0.02 .+ 0.03 .* rand(rng, F)) .* rand(rng, (-1, 1), F)
    L = Lagrangian(B.to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = K)
    r = [rnd(rng, RealT, family.count) for family in families]
    foreach(f -> updateRepresentative!(L, f, r[f]), 1:F)
    foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    solved!(L, 1)
    check = definiteCheck!(L, 1)
    c = certificates(L, 1)

    # The program from first principles: the objective's matrix and, at its
    # multiplier, each family's representative Σᵢ rᵢP̂ᵢ, placed.
    layout, m = L.objective.layout, big.(multipliers(L, 1))
    program, magnitudes, terms = exactly(T) do
        W = T <: Complex ? Complex{BigFloat} : BigFloat
        Q̂, M̂ = denseHomogeneous(L.objective)
        Q̂, M̂ = Matrix{W}(Q̂), Matrix{BigFloat}(M̂)
        terms = Tuple{Int, Matrix{W}}[]
        for f in 1:F
            j = L.offsets[f] + 1
            placed = placedConstraints(cases[f][3], layout, L.into[f])
            term = sum(big(r[f][i]) .* placed[i][1] for i in eachindex(r[f]))
            Q̂ .+= m[j] .* term
            M̂ .+= sum(abs(m[j] * big(r[f][i])) .* placed[i][2]
                      for i in eachindex(r[f]))
            push!(terms, (j, Matrix{W}(term)))
        end
        Q̂, M̂, terms
    end
    F̂ = denseEqualities(L.objective)
    ref = exactly(() -> programOnS(program, terms, F̂, storedSources(L)...),
                  T)
    κ = ref.condition
    # The slot's quadratic is that program, held to the identity.
    dense, _ = exactly(() -> denseHomogeneous(quadratic(L, 1)), T)
    @test all(abs.(dense .- program) .<= 1e2 * ε(T) .* magnitudes)
    @test sameEqualities(denseEqualities(quadratic(L, 1)), F̂, T; tol = 0)

    # On S: the check, the point and fields, the certificates and the
    # derivatives are the reduced program's.
    x, Ŷ = moments(L, 1)
    @test definiteness(L, 1) === :verified &&
          within(check.λ, RealT(ref.values[1]); rtol = 1e3 * κ * ε(T))
    @test relativeError(x, ref.x) <= 1e3 * κ * ε(T) &&
          relativeError(Ŷ, ref.Ŷ) <= 1e3 * κ * ε(T)
    @test c.certified && ref.D <= c.dual &&
          c.rawDual - ref.D <= c.dualRounding + c.dualCorrection
    @test within(c.rawDual, RealT(ref.D); atol = 1e3 * κ * ε(T) * ref.scale)
    @test abs(c.energy - ref.R) <= c.energyError + 1e3 * κ * ε(T) * ref.R
    g = gradient!(zeros(RealT, length(m)), L, 1)
    @test all(abs(g[i] - ref.g[i]) <=
              c.gradientError + 1e3 * ε(T) * (abs(ref.g[i]) + 1)
              for i in ref.active)
    H = hessian!(zeros(RealT, length(m), length(m)), L, 1)
    HScale = maximum(abs(ref.H[i, j]) for i in ref.active, j in ref.active)
    @test maximum(abs(H[i, j] - ref.H[i, j])
                  for i in ref.active, j in ref.active) <=
          1e3 * κ * ε(T) * HScale
    # The identity holds at the point, to the rounding of its terms.
    y¹, y² = big.(Array(x))[9:16], big.(Array(x))[17:24]
    @test abs(dot(w₁, y²) - dot(w₂, y¹)) <=
          100 * ε(T) * (dot(abs.(w₁), abs.(y²)) + dot(abs.(w₂), abs.(y¹)))

    # Held exactly, the identity bounds the dual below what its square does
    # at any multiplier ν ≥ 0: the same program with the constraint
    # −(w₁ᵀy² − w₂ᵀy¹)² ≥ 0 in the identity's stead, the bound closing as
    # ν grows.
    square = ScalarConstraint{T}(
        Quadratic{T}(N; blockSizes = sizes,
                     lowRank = LowRank(T.([zeros(RealT, 8); -w₂; w₁])));
        label = :inequality)
    plain = Quadratic{T}(N; blockSizes = sizes, b = b₀, D = D₀,
                         lowRank = [group₀])
    gaps = map((0.0, 100.0)) do ν
        S = Lagrangian(B.to(plain), [families; square];
                       multipliers = [λ; ν], evalSlots = 1)
        foreach(f -> updateRepresentative!(S, f, r[f]), 1:F)
        solved!(S, 1)
        definiteCheck!(S, 1)
        cS = certificates(S, 1)
        @test definiteness(S, 1) === :verified
        @test c.rawDual <= cS.rawDual + cS.dualCorrection + cS.dualRounding +
                           c.dualCorrection + c.dualRounding
        cS.rawDual - c.rawDual
    end
    @test gaps[2] < gaps[1]
end

DEBUGGING &&
@testset "at a lifted point a copy is the scalars' product times the \
          constraint, and the definitions hold" begin
    rng = Xoshiro(1603)
    n = 4
    c₀, b₀, d₀ = randn(rng, n), randn(rng, n), randn(rng, n)
    base = DiagonalFamily(c₀, b₀, d₀; label = :equality)
    data = (c = c₀, B = reshape(b₀, n, 1), D = reshape(d₀, n, 1),
            pairs = Tuple{Int, Int}[], Ξ = zeros(n, 0))
    w, w′ = randn(rng, n), randn(rng, n)
    x = randn(rng, n)
    t, t′ = dot(big.(w), big.(x)), dot(big.(w′), big.(x))
    q = big.(c₀) .+ 2 .* big.(b₀) .* x .- big.(d₀) .* big.(x) .^ 2
    y, y′ = big.(x) .* t, big.(x) .* t′
    for (a, b, V, factor) in ((nothing, w′, [x; y′], t′), (w, w, [x; y], t^2),
                              (w, w′, [x; y; y′], t * t′))
        # The dense copies in BigFloat, then the family's errors in Float64.
        dense = denseLifted(data, [n], [1], a, b)
        V̂ = [big(1); V]
        @test all(abs(V̂' * dense[i][1] * V̂ - factor * q[i]) <=
                  1e-60 * (abs.(V̂)' * dense[i][2] * abs.(V̂))
                  for i in 1:n)
        family = LiftedFamily(base, a, b)
        E = zeros(n, 1)
        family.errors!(E, Float64.(V), zeros(length(V), 0))
        @test all(abs(E[i, 1] - factor * q[i]) <=
                  1e2 * eps() * (abs.(V̂)' * dense[i][2] * abs.(V̂))
                  for i in 1:n)
    end
    definitions = DefinitionFamily(w)
    E = zeros(n, 1)
    definitions.errors!(E, Float64.([x; y]), zeros(2n, 0))
    @test maximum(abs, E) <=
          1e2 * eps() * (maximum(abs, y) +
                         maximum(abs, x) * dot(abs.(w), abs.(x)))
    # Off the lift the definitions are the differences yᵢ − xᵢ(wᵀx).
    z = randn(rng, n)
    definitions.errors!(E, [x; z], zeros(2n, 0))
    @test E[:, 1] ≈ z .- x .* dot(w, x) rtol = 1e-13
end

DEBUGGING &&
@testset "lifted copies and definitions: the kinds, the labels and what \
          is refused" begin
    n = 3
    equality = DiagonalFamily(zeros(n), fill(0.5, n), ones(n);
                              label = :equality)
    inequality = DiagonalFamily(ones(n), zeros(n), ones(n);
                                label = :inequality)
    w, w′ = [1.0, 2.0, 3.0], [0.5, -1.0, 2.0]
    blocksOf(family) = family.representative.layout.sizes
    # The kinds, by their columns: x, then the base's blocks of each field.
    @test blocksOf(LiftedFamily(equality, nothing, w)) == [n, n] &&
          blocksOf(LiftedFamily(equality, w, copy(w))) == [n, n] &&
          blocksOf(LiftedFamily(equality, w, w′)) == [n, n, n]
    @test LiftedFamily(equality, w, w′).errors!.data.kind === :cross &&
          LiftedFamily(equality, w, copy(w)).errors!.data.kind === :square &&
          LiftedFamily(equality, nothing, w).errors!.data.kind === :point
    wide = LiftedFamily(equality, nothing, [w; w′]; blockSizes = [n, n],
                        at = [2])
    @test blocksOf(wide) == [n, n, n] && wide.count == n
    # The label is the base's for an equality and for a column with itself;
    # an inequality between two columns needs its sign stated.
    @test LiftedFamily(equality, w, w′).label === :equality &&
          LiftedFamily(inequality, w, w).label === :inequality
    @test_throws ArgumentError LiftedFamily(inequality, nothing, w)
    @test_throws ArgumentError LiftedFamily(inequality, w, w′)
    @test LiftedFamily(inequality, nothing, w; label = :inequality).label ===
          :inequality
    # The directions are fixed columns; the written ones are not.
    @test LiftedFamily(inequality, w, w′;
                       label = :inequality).fixedColumns == [[1, 2]] &&
          LiftedFamily(equality, w, w′).fixedColumns == [[2], [2]] &&
          LiftedFamily(equality, nothing, w).fixedColumns == [[2]]
    # Parts that the data leave zero are no part of the structure.
    squares = DiagonalFamily(zeros(n), zeros(n), ones(n); label = :equality)
    @test LiftedFamily(squares, w, w′).representative.lowRank === nothing &&
          length(LiftedFamily(squares, w, w′).representative.couplings) == 1
    @test LiftedFamily(inequality, nothing, w;
                       label = :equality).representative.lowRank === nothing
    @test sprint(show, LiftedFamily(equality, w, w′)) ==
          "LiftedFamily{Float64}(3 equality constraints on blocks of " *
          "sizes [3, 3, 3])"
    @test sprint(show, DefinitionFamily(w)) ==
          "DefinitionFamily{Float64}(3 equality constraints on blocks of " *
          "sizes [3, 3])"
    @test LiftedFamily{Float32}(equality, w, w′) isa LiftedFamily{Float32} &&
          DefinitionFamily{Float32}(w) isa DefinitionFamily{Float32}
    # Refused: complex data and element types, mixed blocks, other
    # structures, and sizes that do not fit.
    @test_throws ArgumentError LiftedFamily{ComplexF64}(equality, w, w′)
    @test_throws ArgumentError DefinitionFamily{ComplexF64}(w)
    @test_throws ArgumentError LiftedFamily(equality, w, [1.0im, 2.0, 3.0])
    @test_throws ArgumentError DefinitionFamily([1.0im, 2.0])
    complexBase = DiagonalFamily(zeros(n), fill(0.5im, n), ones(n);
                                 label = :equality)
    @test_throws ArgumentError LiftedFamily(complexBase, w, w′)
    mixedBase = PointwiseFamily(n; fields = [:real, :complex], b = [2.0, 0],
                                d = [0, 1], label = :inequality)
    @test_throws ArgumentError LiftedFamily(mixedBase, nothing,
                                            ones(3n); label = :inequality)
    product = ProductFamily(ones(n), zeros(n), ones(n), -1.0;
                            label = :inequality)
    @test_throws ArgumentError LiftedFamily(product, w, w)
    @test_throws DimensionMismatch LiftedFamily(equality, w, ones(n + 1))
    @test_throws DimensionMismatch LiftedFamily(equality, nothing, ones(2n);
                                                blockSizes = [n - 1, n + 1],
                                                at = [1])
    @test_throws ArgumentError LiftedFamily(equality, nothing, ones(2n);
                                            blockSizes = [n, n], at = [3])
    @test_throws DimensionMismatch DefinitionFamily(w; blockSizes = [2, 2])
end

# =============================================================================
# A randomized campaign
# =============================================================================

# A random lift in a Lagrangian, and how far its operations are from the
# copies formed densely, in units of the tolerance (at most 1 passes): x on
# two or three blocks, a pointwise structure on two of them in either
# order, parts of its data zero at random, two directions, each dense or a
# coordinate's, the three kinds of copy and a field's definitions, and up
# to two wall sources. A finding is reproduced by `liftedProbe(seed, T)`.
function liftedProbe(seed, ::Type{T}; to = identity) where {T}
    rng = Xoshiro(seed)
    RealT = real(T)
    tol = 1e2 * eps(RealT)
    n, extra = rand(rng, 2:4), rand(rng, 0:2)
    sizes = extra > 0 ? [extra, n, n] : [n, n]
    Kx, nx = length(sizes), sum(sizes)
    at = shuffle(rng, [Kx - 1, Kx])
    sometimes(v) = rand(rng) < 0.25 ? zero(v) : v
    D = rnd(rng, RealT, n, 2)
    rand(rng) < 0.25 && (D[:, rand(rng, 1:2)] .= 0)
    coupled = rand(rng, Bool)
    data = (c = sometimes(rnd(rng, RealT, n)),
            B = sometimes(rnd(rng, RealT, n, 2)), D,
            pairs = coupled ? [(1, 2)] : Tuple{Int, Int}[],
            Ξ = rnd(rng, RealT, n, coupled ? 1 : 0))
    base = PointwiseFamily(
        n; fields = [:real, :real], c = data.c,
        b = [data.B[:, 1], data.B[:, 2]], d = [data.D[:, 1], data.D[:, 2]],
        couplings = coupled ? [(1, 2) => data.Ξ[:, 1]] : (),
        label = :equality)
    direction() = rand(rng) < 0.3 ? RealT.(1:nx .== rand(rng, 1:nx)) :
                                    rnd(rng, RealT, nx)
    w₁, w₂ = direction(), direction()
    w₁ == w₂ && (w₂ = rnd(rng, RealT, nx))
    x, y¹, y² = 1:Kx, Kx+1:2Kx, 2Kx+1:3Kx
    lifted(a, b) = LiftedFamily(base, a, b; blockSizes = sizes, at)
    cases = [(lifted(nothing, w₂), denseLifted(data, sizes, at, nothing, w₂),
              [x; y²[at]]),
             (lifted(w₁, w₁), denseLifted(data, sizes, at, w₁, w₁),
              [x; y¹[at]]),
             (lifted(w₁, w₂), denseLifted(data, sizes, at, w₁, w₂),
              [x; y¹[at]; y²[at]]),
             (DefinitionFamily(w₂; blockSizes = sizes), denseDefinitions(w₂),
              [x; y²])]
    N, F, K = 3nx, length(cases), rand(rng, 0:2)
    objective = Quadratic{T}(N; blockSizes = repeat(sizes, 3),
                             b = rnd(rng, T, N),
                             D = 30 .+ rand(rng, RealT, N))
    families = [Quadratics._familyWith(family; into)
                for (family, _, into) in cases]
    λ = RealT.(0.02 .+ 0.03 .* rand(rng, F)) .* rand(rng, (-1, 1), F)
    L = Lagrangian(to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = max(K, 1))
    r = [rnd(rng, RealT, family.count) for family in families]
    foreach(f -> updateRepresentative!(L, f, r[f]), 1:F)
    foreach(_ -> addWallSource!(L, to(rnd(rng, T, N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    solved!(L, 1)
    constraints = [placedConstraints(cases[f][2], L.objective.layout,
                                     L.into[f]) for f in 1:F]
    # The largest excess of |found − value| over the tolerance times the
    # terms; an entry with no term must be zero.
    excess(found, value, terms) = maximum(
        (t > 0 ? Float64(abs(a - b) / (tol * t)) : a == b ? 0.0 : Inf)
        for (a, b, t) in zip(big.(Array(found)), value, terms); init = 0.0)
    worst = exactly(T) do
        Q̂, M̂ = denseHomogeneous(L.objective)
        Q̂, M̂ = Matrix{Complex{BigFloat}}(Q̂), Matrix{BigFloat}(M̂)
        for f in 1:F, i in eachindex(r[f])
            weight = big(λ[f]) * big(r[f][i])
            Q̂ .+= weight .* constraints[f][i][1]
            M̂ .+= abs(weight) .* constraints[f][i][2]
        end
        excess(denseHomogeneous(quadratic(L, 1))[1], Q̂, M̂)
    end
    point, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
    Z = rnd(rng, T, N, 1 + K)
    for f in 1:F
        count = L.families[f].count
        ref = exactly(() -> denseOperations(constraints[f], point, Y, Z), T)
        P = pairings!(to(zeros(RealT, count, 1 + K, 1 + K)), L, 1, f)
        dE = errorsAlong!(to(zeros(RealT, count, 1 + K)), L, 1, f, to(Z))
        norms = gradientNorms!(to(zeros(RealT, count, 1 + K)), L, 1, f)
        worst = max(worst, excess(P, ref.P, ref.Pterms),
                    excess(dE, ref.dE, ref.dEterms),
                    excess(norms, ref.N, ref.Nterms))
        if K > 0
            cross = crossPairings!(zeros(RealT, K, K), L, 1, f)
            largest(A) = [maximum(abs.(A[:, 1 + k, 1 + l]))
                          for k in 1:K, l in 1:K]
            worst = max(worst, excess(cross, largest(ref.P),
                                      largest(ref.Pterms)))
        end
    end
    return worst
end

@testset "lifted programs at random: the slot's quadratic and every \
          operation of the families against the copies formed densely" begin
    for seed in 1:(EXTENDED ? 200 : 12)
        worst = liftedProbe(seed, Float64)
        worst <= 1 || @info "liftedProbe($seed, Float64) is $worst times " *
                            "its tolerance"
        @test worst <= 1
    end
end
