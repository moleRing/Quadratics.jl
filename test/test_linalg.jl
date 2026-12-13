# Tests for src/linalg: the pipelines are checked against each other, against
# LinearAlgebra where it applies, and against residuals where it does not
# (eigendecompositions in BigFloat).

const MACHINE_TYPES = (Float32, Float64, ComplexF32, ComplexF64)
const DOUBLE_TYPES = (Double64, Complex{Double64})  # double-double: pure Julia
const HOST_BACKENDS = (FaerBackend(), LapackBackend(), JuliaBackend())

randomHermitianPD(rng, T, n) = (M = rnd(rng, T, n, n); M * M' + n * I)

# The host backends with the element types each one supports.
hostCases(types) = [(backend, T) for backend in HOST_BACKENDS for T in types
                    if backend isa JuliaBackend || T <: Quadratics._FaerTypes]

@testset "backend selection" begin
    A, x = randn(4, 3), randn(4)
    cpu = cpuBackend()  # faer, unless QUADRATICS_CPU_BACKEND says lapack
    @test cpu isa Union{FaerBackend, LapackBackend}
    @test linearAlgebraBackend(A) === cpu
    @test linearAlgebraBackend(A', x) === cpu
    @test linearAlgebraBackend(transpose(A), x) === cpu
    @test linearAlgebraBackend(view(A, 1:2:3, :), x[1:2]) === cpu
    @test linearAlgebraBackend(ComplexF32.(A)) === cpu
    # BigFloat: pure Julia
    @test linearAlgebraBackend(big.(A)) isa JuliaBackend
    # double-double: pure Julia
    @test linearAlgebraBackend(Double64.(A)) isa JuliaBackend
    # mixed element types
    @test linearAlgebraBackend(A, Float32.(x)) isa JuliaBackend
    # integers
    @test linearAlgebraBackend(rand(1:3, 3, 3)) isa JuliaBackend
    @test linearAlgebraBackend(JLArray(A), JLArray(x)) isa DeviceBackend
    @test linearAlgebraBackend(JLArray(A)', JLArray(x)) isa DeviceBackend
    # The switch: process-wide, returning the previous backend.
    other = cpu isa FaerBackend ? LapackBackend() : FaerBackend()
    @test setCPUBackend!(other) === cpu
    @test cpuBackend() === other && linearAlgebraBackend(A) === other
    @test setCPUBackend!(cpu) === other
    @test cpuBackend() === cpu
end

@testset "LAPACK: operands BLAS cannot read are copied, and counted" begin
    # BLAS needs unit stride down the columns; anything else would go to
    # Julia's generic loops, so it is copied first. The solvers never need it
    # (checked in test_blockedSolve.jl).
    rng = Xoshiro(26)
    backend = LapackBackend()
    for T in MACHINE_TYPES
        tol = tolerance(T)
        A, B = rnd(rng, T, 6, 3), rnd(rng, T, 6, 4)
        copies = Quadratics._blasCopies[]
        C = multiply(backend, A', B)  # adjoints and plain matrices: no copy
        c = multiply(backend, A', B[:, 1])
        V = multiply(backend, view(A, 2:5, :), B[1:3, 1:2])
        @test Quadratics._blasCopies[] == copies
        @test C ≈ A' * B rtol = tol
        @test c ≈ A' * B[:, 1] rtol = tol
        @test V ≈ A[2:5, :] * B[1:3, 1:2] rtol = tol
        strided = view(A, 1:2:5, :)   # stride 2 down the columns
        @test multiply(backend, strided', B[1:2:5, :]) ≈
              A[1:2:5, :]' * B[1:2:5, :] rtol = tol
        @test Quadratics._blasCopies[] == copies + 1
        out = zeros(T, 8, 4)
        # the output, written through a copy
        multiply!(backend, view(out, 1:2:8, :), A[1:4, :], B[1:3, :], 2, 0)
        @test out[1:2:8, :] ≈ 2 * (A[1:4, :] * B[1:3, :]) rtol = tol
        @test all(iszero, out[2:2:8, :])
        @test Quadratics._blasCopies[] == copies + 2
        @test innerProduct(backend, A, A) ≈ dot(A, A) rtol = tol
    end
end

@testset "products: $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat))
    rng = Xoshiro(20)
    A, B, x = rnd(rng, T, 5, 3), rnd(rng, T, 5, 4), rnd(rng, T, 5)
    tol = tolerance(T)
    @test multiply(backend, A', B) ≈ A' * B rtol = tol
    @test multiply(backend, transpose(A), B) ≈ transpose(A) * B rtol = tol
    @test multiply(backend, B', A) ≈ B' * A rtol = tol
    @test multiply(backend, A', x) ≈ A' * x rtol = tol
    @test multiply(backend, A, multiply(backend, A', B)) ≈
          A * (A' * B) rtol = tol

    # α and β: β = 0 overwrites without reading, β = 1 accumulates.
    C = fill(T(NaN), 3, 4)
    @test multiply!(backend, C, A', B, 2, 0) ≈ 2 * (A' * B) rtol = tol
    C0 = rnd(rng, T, 3, 4)
    @test multiply!(backend, copy(C0), A', B, 1, 1) ≈ A' * B + C0 rtol = tol
    @test multiply!(backend, copy(C0), A', B, -0.5, 0.25) ≈
          -0.5 * (A' * B) + 0.25 * C0 rtol = tol

    # Strided views with non-unit strides, as operands and as destination.
    wide = rnd(rng, T, 9, 8)
    V = view(wide, 1:2:9, 2:2:8)  # 5 × 4, strides (2, 18)
    @test multiply(backend, A', V) ≈ A' * Matrix(V) rtol = tol
    Cv = view(zeros(T, 7, 9), 2:4, 1:2:7)
    multiply!(backend, Cv, A', B, 1, 0)
    @test Cv ≈ A' * B rtol = tol

    # A destination that shares memory with an operand, also through an
    # adjoint and with β ≠ 0 (the operand is copied before C is scaled).
    S = rnd(rng, T, 3, 3)
    expected = S * S
    @test multiply!(backend, S, S, copy(S), 1, 0) ≈ expected rtol = tol
    S, R = rnd(rng, T, 3, 3), rnd(rng, T, 3, 3)
    expected = S' * R + 2 * S
    @test multiply!(backend, S, S', R, 1, 2) ≈ expected rtol = tol

    # Empty inner dimension.
    @test multiply!(backend, ones(T, 2, 2), zeros(T, 2, 0), zeros(T, 0, 2),
                    1, 3) == fill(T(3), 2, 2)
    @test_throws DimensionMismatch multiply(backend, A, B)

    @test within(innerProduct(backend, x, x), dot(x, x)) rtol = tol
    @test within(innerProduct(backend, A, A), dot(A, A)) rtol = tol
    @test within(innerProduct(backend, V, V),
                 dot(Matrix(V), Matrix(V))) rtol = tol
    @test_throws DimensionMismatch innerProduct(backend, A, B)
end

@testset "solvers: $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat,
                    Complex{BigFloat}))
    rng = Xoshiro(21)
    n = 6
    tol = tolerance(T)
    M = rnd(rng, T, n, n)
    H = randomHermitianPD(rng, T, n)
    b, B = rnd(rng, T, n), rnd(rng, T, n, 3)

    @test norm(M * solveLU(backend, M, b) - b) <=
          tol * norm(M) * norm(solveLU(backend, M, b))
    # An adjoint is its conjugate transpose, not the data as stored.
    @test norm(M' * solveLU(backend, M', b) - b) <=
          tol * norm(M) * norm(solveLU(backend, M', b))
    X = solveLU(backend, M, B)
    @test size(X) == size(B) && norm(M * X - B) <= tol * norm(M) * norm(X)
    @test_throws SingularException solveLU(backend, T[1 2; 2 4], T[1, 1])
    # So is a solution that overflows, on every backend (BigFloat's range
    # holds this one).
    real(T) === BigFloat ||
        @test_throws SingularException solveLU(backend, T[1e-300 0; 0 1],
                                               T[1e300, 1])
    # A kept factorization solves as often as asked, bit for bit as the
    # one-shot does; a singular matrix throws at its solves, not before.
    F = factorLU(backend, M)
    @test F isa LUFactorization{T}
    @test isequal(solveLU(F, B), X) && isequal(solveLU(F, B), X) &&
          isequal(solveLU(F, b), solveLU(backend, M, b))
    @test_throws SingularException solveLU(factorLU(backend, T[1 2; 2 4]),
                                           T[1, 1])
    # The zero pivot decides, whatever the right-hand side: an empty one
    # throws on every backend too (faer's returned before it factored), and
    # every backend reports the step of the zero pivot.
    @test factorLU(backend, T[1 2; 2 4]).info == 2
    @test_throws SingularException solveLU(backend, T[1 2; 2 4],
                                           zeros(T, 2, 0))
    @test_throws SingularException solveLU(factorLU(backend, T[1 2; 2 4]),
                                           zeros(T, 2, 0))
    @test size(solveLU(backend, M, zeros(T, n, 0))) == (n, 0)
    @test_throws DimensionMismatch solveLU(F, rnd(rng, T, n + 1))
    T <: Real && @test_throws ArgumentError solveLU(F, complex.(b))

    X = choleskySolve(backend, H, B)
    @test norm(H * X - B) <= tol * norm(H) * norm(X)
    @test choleskySolve(backend, H', B) ≈ X rtol = tol
    # Only the lower triangle is read.
    garbage = copy(H)
    for j in 2:n, i in 1:j-1
        garbage[i, j] = T(NaN)
    end
    @test choleskySolve(backend, garbage, B) ≈ X rtol = tol
    @test isPositiveDefinite(backend, H)
    @test !isPositiveDefinite(backend, -H)
    @test_throws PosDefException choleskySolve(backend, -H, B)
end

@testset "Hermitian eigendecomposition: \
          $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat,
                    Complex{BigFloat}))
    rng = Xoshiro(22)
    n = 7
    tol = tolerance(T)
    M = rnd(rng, T, n, n)
    H = (M + M') / 2                                         # indefinite
    values, V = hermitianEigen(backend, H)
    @test values isa Vector{real(T)}
    @test issorted(values)
    @test norm(H * V - V * Diagonal(values)) <= tol * norm(H)
    @test norm(V' * V - I) <= tol
    valuesᴴ, Vᴴ = hermitianEigen(backend, H')        # H' == H
    @test norm(H * Vᴴ - Vᴴ * Diagonal(valuesᴴ)) <= tol * norm(H)
    # The minimum eigenpair, as at the PSD wall.
    @test within(real(dot(V[:, 1], H * V[:, 1])),
                 values[1]) atol = tol * norm(H)
    # Only the lower triangle is read.
    garbage = copy(H)
    garbage[1, end] = T(NaN)
    @test hermitianEigen(backend, garbage)[1] ≈ values rtol = tol
    # The eigenvalues alone: the decomposition's to rounding, in the Julia
    # pipeline bit for bit, and from the lower triangle too.
    eigenvalues = hermitianEigenvalues(backend, H)
    @test eigenvalues isa Vector{real(T)} && issorted(eigenvalues)
    @test eigenvalues ≈ values rtol = tol
    backend isa JuliaBackend && @test eigenvalues == values
    @test hermitianEigenvalues(backend, garbage) ≈ values rtol = tol
    # Diagonals whose product overflows still rotate (the Jacobi reference
    # had skipped every pair).
    huge, off = floatmax(real(T)) / 4, real(T)(0.1)
    values₂ = hermitianEigen(backend, huge .* T[1 off; off 1])[1]
    @test values₂ ≈ huge .* [1 - off, 1 + off] rtol = tol
end

@testset "Hermitian inertia: $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat,
                    Complex{BigFloat}))
    rng = Xoshiro(26)
    @test hermitianInertia(backend, zeros(T, 0, 0)) == (0, 0, 0)
    # Q diag(λ) Qᴴ with known signs, eigenvalues spread over four orders.
    for n in (1, 2, 5, 12), trial in 1:4
        λ = rand(rng, (-1, 1), n) .* 10.0 .^ (4 .* rand(rng, n) .- 2)
        Q = Matrix(qr(randn(rng, T <: Complex ? ComplexF64 : Float64, n, n)).Q)
        H = T.(Q * Diagonal(λ) * Q')
        H = (H + H') / 2
        @test hermitianInertia(backend, H) ==
              (count(>(0), λ), count(<(0), λ), 0)
        garbage = copy(H)  # only the lower triangle is read
        n > 1 && (garbage[1, end] = T(NaN))
        @test hermitianInertia(backend, garbage) == hermitianInertia(backend, H)
    end
    # Zero diagonals force 2 × 2 pivots; exact zeros count as zero eigenvalues.
    @test hermitianInertia(backend, T[0 1; 1 0]) == (1, 1, 0)
    @test hermitianInertia(backend, T[0 1 0; 1 0 0; 0 0 0]) == (1, 1, 1)
    @test hermitianInertia(backend, zeros(T, 3, 3)) == (0, 0, 3)
    @test hermitianInertia(backend, T[1e-8 1; 1 2e-8]) == (1, 1, 0)
    # An arrowhead, like the bordered systems of the direct methods: diagonal
    # entries of both signs, tiny next to the dense border but resolvable
    # (their eigenvalues, interlaced with them, are far above ε‖B‖).
    m = 30
    δ = rand(rng, (-1, 1), m) .* 1e4 .* eps(real(T)) .* (1 .+ rand(rng, m))
    u = rnd(rng, T, m)
    B = zeros(T, m + 1, m + 1)
    B[1:m, 1:m] .= Diagonal(δ)
    B[1:m, end] .= u
    B[end, 1:m] .= conj.(u)
    B[end, end] = -1
    expected = count(<(0), hermitianEigen(JuliaBackend(), big.(B))[1])
    @test hermitianInertia(backend, B)[2] == expected
end

@testset "Hermitian inertia on every backend: $(B.name), $T" for B in BACKENDS,
                                                               T in B.eltypes
    # A device's inertia is counted on the host (its matrices are small),
    # from the lower triangle as there.
    rng = Xoshiro(27)
    λ = [-2.0, -0.5, 1e-3, 1.0, 3.0, 7.0]
    Q = Matrix(qr(randn(rng, T <: Complex ? ComplexF64 : Float64, 6, 6)).Q)
    H = T.(Q * Diagonal(λ) * Q')
    H = (H + H') / 2
    @test hermitianInertia(B.to(H)) == (4, 2, 0)
    @test hermitianInertia(B.to(T[0 1 0; 1 0 0; 0 0 0])) == (1, 1, 1)
    @test hermitianInertia(B.to(zeros(T, 0, 0))) == (0, 0, 0)
end

@testset "LBLᴴ kept for the inertia and the solves: \
          $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat,
                    Complex{BigFloat}))
    # One factorization gives a small system's count and its solves (the
    # bordered systems', developer notes §6): the inertia is
    # hermitianInertia's, and the solves are backward stable.
    rng = Xoshiro(28)
    tol = tolerance(T)
    for n in (1, 2, 7, 30), zeroDiagonal in (false, true)
        M = rnd(rng, T, n, n)
        H = (M + M') / 2
        zeroDiagonal && foreach(i -> H[i, i] = 0, 1:n)  # 2 × 2 pivots
        n == 1 && zeroDiagonal && continue              # singular
        F = Quadratics._factorLBLt(backend, H)
        @test F.inertia == hermitianInertia(backend, H) && F.info == 0
        @test sum(F.inertia) == n
        B = rnd(rng, T, n, 3)
        X = Quadratics._solveLBLt(F, B)
        @test X isa Matrix{T} && size(X) == size(B)
        @test norm(H * X - B) <= tol * (norm(H) * norm(X) + norm(B))
        # A vector, solved again with the same factors, as the matrix's
        # first column.
        x = Quadratics._solveLBLt(F, B[:, 1])
        @test x isa Vector{T} && x == Quadratics._solveLBLt(F, B[:, 1:1])[:, 1]
        @test size(Quadratics._solveLBLt(F, zeros(T, n, 0))) == (n, 0)
        # Only the lower triangle is read.
        garbage = copy(H)
        n > 1 && (garbage[1, end] = T(NaN))
        @test Quadratics._solveLBLt(Quadratics._factorLBLt(backend, garbage),
                                    B) == X
        # A complex right-hand side of a real matrix: its real and imaginary
        # parts by the real factors.
        if T <: Real
            C = complex.(B, rnd(rng, T, n, 3))
            Y = Quadratics._solveLBLt(F, C)
            @test Y isa Matrix{complex(T)}
            @test Y ≈ complex.(X, Quadratics._solveLBLt(F, imag.(C))) rtol = tol
            @test Quadratics._solveLBLt(F, C[:, 1]) ≈ Y[:, 1] rtol = tol
        end
        # One of a wider type does not convert: factor in that type.
        real(T) === BigFloat ||
            @test_throws ArgumentError Quadratics._solveLBLt(F, big.(B))
        @test_throws DimensionMismatch Quadratics._solveLBLt(
            F, rnd(rng, T, n + 1))
    end
    # Exactly singular: the solves throw, whatever the right-hand side, and
    # `info` is the first row of a block of B with a zero eigenvalue.
    for (A, info) in ((T[1 0; 0 0], 2), (zeros(T, 3, 3), 1),
                      (T[0 1 0; 1 0 0; 0 0 0], 3))
        F = Quadratics._factorLBLt(backend, A)
        @test F.info == info && F.inertia[3] >= 1
        m = size(A, 1)
        @test_throws SingularException Quadratics._solveLBLt(F, ones(T, m))
        @test_throws SingularException Quadratics._solveLBLt(F,
                                                             zeros(T, m, 0))
    end
    # So is a solution that overflows (BigFloat's range holds this one).
    tiny = Quadratics._factorLBLt(backend, T[1e-300 0; 0 1])
    real(T) === BigFloat ||
        @test_throws SingularException Quadratics._solveLBLt(tiny, T[1e300, 1])
    @test Quadratics._factorLBLt(backend, zeros(T, 0, 0)).inertia == (0, 0, 0)
    # Rook pivoting, where the backend has it: the same inertia and solves to
    # rounding; the reference pivots by partial pivoting only.
    M = rnd(rng, T, 20, 20)
    H = (M + M') / 2
    if backend isa JuliaBackend
        @test_throws ArgumentError Quadratics._factorLBLt(backend, H;
                                                          rook = true)
    else
        F = Quadratics._factorLBLt(backend, H; rook = true)
        @test F.inertia == hermitianInertia(backend, H)
        B = rnd(rng, T, 20, 2)
        X = Quadratics._solveLBLt(F, B)
        @test norm(H * X - B) <= tol * (norm(H) * norm(X) + norm(B))
    end
end

@testset "LBLᴴ: the reference keeps its Schur complements Hermitian" begin
    # The reference's 2 × 2 pivots updated the two triangles of the Schur
    # complement apart and read the rows of the next 2 × 2 pivot from the
    # upper one; the triangles drifted apart, and the drift compounded: at
    # n = 150 with a zero diagonal, which takes a 2 × 2 pivot in about every
    # third step, its solves had backward errors of 50ε to 450ε in
    # ComplexF64, where faer's and LAPACK's have about ε.
    rng = Xoshiro(29)
    for T in (Float64, ComplexF64), trial in 1:2
        M = rnd(rng, T, 150, 150)
        H = (M + M') / 2
        foreach(i -> H[i, i] = 0, 1:150)
        B = rnd(rng, T, 150, 2)
        error(backend) = (X = Quadratics._solveLBLt(
                              Quadratics._factorLBLt(backend, H), B);
                          norm(H * X - B) / (norm(H) * norm(X) + norm(B)))
        @test error(JuliaBackend()) <= 10 * eps()
        @test error(cpuBackend()) <= 10 * eps()
    end
end

@testset "LBLᴴ on every backend: $(B.name), $T" for B in BACKENDS,
                                                   T in B.eltypes
    # A device's matrix is factored on the host, and a right-hand side on
    # the device is solved there and comes back.
    rng = Xoshiro(30)
    M = rnd(rng, T, 6, 6)
    H = (M + M') / 2
    F = Quadratics._factorLBLt(B.to(H))
    @test F.inertia == hermitianInertia(H)
    b = rnd(rng, T, 6, 2)
    X = Quadratics._solveLBLt(F, B.to(b))
    @test B.name == "CPU" || X isa B.array
    @test norm(H * Array(X) - b) <= tolerance(T) * norm(H) * norm(Array(X))
end

@testset "faer, LAPACK and Julia agree" begin
    rng = Xoshiro(23)
    for T in MACHINE_TYPES, backend in (FaerBackend(), LapackBackend())
        tol = tolerance(T)
        H = randomHermitianPD(rng, T, 8)
        B = rnd(rng, T, 8, 2)
        @test hermitianEigen(backend, H)[1] ≈
              hermitianEigen(JuliaBackend(), H)[1] rtol = tol
        @test hermitianEigenvalues(backend, H) ≈
              hermitianEigenvalues(JuliaBackend(), H) rtol = tol
        @test choleskySolve(backend, H, B) ≈
              choleskySolve(JuliaBackend(), H, B) rtol = tol
        @test solveLU(backend, H, B) ≈ solveLU(JuliaBackend(), H, B) rtol = tol
        M = rnd(rng, T, 8, 8)
        S = (M + M') / 2
        @test Quadratics._solveLBLt(Quadratics._factorLBLt(backend, S), B) ≈
              Quadratics._solveLBLt(Quadratics._factorLBLt(JuliaBackend(), S),
                                    B) rtol = tol * cond(Matrix{ComplexF64}(S))
    end
end

@testset "BigFloat reference: Float64 errors at the expected scale" begin
    # The pure-Julia BigFloat pipeline as a reference for the faer Float64 one:
    # the Float64 solve should be off by about cond(A)·eps, not more.
    rng = Xoshiro(24)
    n = 10
    M = randn(rng, n, n - 2)
    # rank n − 2 plus a small shift: cond ~1e7
    H = M * M' + 1e-6 * I
    b = randn(rng, n)
    xFaer = choleskySolve(H, b)
    xReference = choleskySolve(big.(H), big.(b))
    relativeError = Float64(norm(xFaer - xReference) / norm(xReference))
    conditionNumber = Float64(maximum(hermitianEigen(big.(H))[1]) /
                              minimum(hermitianEigen(big.(H))[1]))
    @test relativeError <= 100 * conditionNumber * eps(Float64)
    # the reference resolves the error
    @test relativeError > eps(Float64)
end

@testset "device backend (JLArray)" begin
    rng = Xoshiro(25)
    for T in (Float64, ComplexF64)
        tol = tolerance(T)
        A, B, x = rnd(rng, T, 5, 3), rnd(rng, T, 5, 4), rnd(rng, T, 5)
        Ad, Bd, xd = JLArray(A), JLArray(B), JLArray(x)
        P = multiply(Ad', Bd)
        @test P isa JLArray
        @test Array(P) ≈ A' * B rtol = tol
        C = JLArray(zeros(T, 3, 4))
        multiply!(C, Ad', Bd, 2, 0)
        @test Array(C) ≈ 2 * (A' * B) rtol = tol
        @test innerProduct(xd, xd) ≈ dot(x, x) rtol = tol

        # Small factorizations go through the host and come back on the device.
        H = randomHermitianPD(rng, T, 4)
        Hd, bd = JLArray(H), JLArray(rnd(rng, T, 4))
        for X in (solveLU(Hd, bd), choleskySolve(Hd, bd))
            @test X isa JLArray
            @test norm(H * Array(X) - Array(bd)) <=
                  tol * norm(H) * norm(Array(X))
        end
        X = solveLU(factorLU(Hd), bd)
        @test X isa JLArray && isequal(Array(X), Array(solveLU(Hd, bd)))
        values, V = hermitianEigen(Hd)
        @test values isa JLArray && V isa JLArray
        @test Array(values) ≈ hermitianEigen(H)[1] rtol = tol
        @test isPositiveDefinite(Hd) && !isPositiveDefinite(-Hd)
    end
end

# -----------------------------------------------------------------------------
# Structured matrices, every host backend against Julia's built-ins
# -----------------------------------------------------------------------------

@testset "structured matrices: $(nameof(typeof(backend))), \
          $T" for (backend, T) in hostCases(MACHINE_TYPES)
    ε = eps(real(T))
    for family in FAMILIES, n in (1, 2, 20, 100), seed in 1:2
        rng = Xoshiro(seed)
        H = structuredMatrix(family, rng, T, n)
        B = randn(rng, T, n, 2)
        λLapack = eigvals(Hermitian(H))
        wellPosed = λLapack[1] > 0 && λLapack[end] / λLapack[1] * ε < 1e-2

        # Eigendecomposition: residual, orthonormality, and agreement with
        # LAPACK on the scale of Weyl's bound, at any conditioning.
        λ, V = hermitianEigen(backend, H)
        @test norm(H * V - V * Diagonal(λ)) <= 10n * ε * norm(H)
        @test norm(V' * V - I) <= 50n * ε
        @test maximum(abs, λ - λLapack) <= 10n * ε * norm(H)

        # Solves against the exact answer, where the problem is well posed
        # (positive definite and cond(H)·ε small in this precision).
        if wellPosed
            condition = λLapack[end] / λLapack[1]
            xExact = big.(H) \ big.(B)
            for x in (solveLU(backend, H, B), choleskySolve(backend, H, B))
                @test Float64(norm(big.(x) - xExact) / norm(xExact)) <=
                      20 * condition * ε
            end
        end
    end
end

@testset "structured matrices: BigFloat against \
          LinearAlgebra's generic routines" begin
    for T in (BigFloat, Complex{BigFloat}), family in FAMILIES, n in (1, 5, 20)
        rng = Xoshiro(1)
        H64 = structuredMatrix(family, rng, T <: Complex ? ComplexF64 : Float64,
                               n)
        H, B = T.(H64), T.(randn(rng, n, 2))
        ε = eps(BigFloat)
        condition = cond(H64)
        @test Float64(norm(solveLU(JuliaBackend(), H, B) - H \ B) /
                      norm(H \ B)) <= 20 * condition * ε
        @test Float64(norm(choleskySolve(JuliaBackend(), H, B) -
                           cholesky(Hermitian(H)) \ B) / norm(H \ B)) <=
              20 * condition * ε
        λ, V = hermitianEigen(JuliaBackend(), H)
        @test norm(H * V - V * Diagonal(λ)) <= 10n * ε * norm(H)
        @test norm(V' * V - I) <= 50n * ε
        # LinearAlgebra has no BigFloat eigensolver, so compare with Float64
        # LAPACK.
        @test Float64(maximum(abs, λ - eigvals(Hermitian(H64)))) <=
              10n * eps(Float64) * norm(H64)
    end
end

@testset "structured matrices: double-double \
          against BigFloat, $T" for T in DOUBLE_TYPES
    # No LAPACK in double-double, so the references are BigFloat:
    # LinearAlgebra's generic LU for solves, and the (separately validated)
    # BigFloat Jacobi method for eigenvalues.
    ε = eps(real(T))
    for family in FAMILIES, n in (1, 2, 20, 40)
        rng = Xoshiro(1)
        H = T.(structuredMatrix(family, rng,
                                T <: Complex ? ComplexF64 : Float64, n))
        B = T.(randn(rng, n, 2))
        λExact = hermitianEigen(JuliaBackend(), big.(H))[1]

        λ, V = hermitianEigen(H)
        @test norm(H * V - V * Diagonal(λ)) <= 10n * ε * norm(H)
        @test norm(V' * V - I) <= 50n * ε
        @test Float64(maximum(abs, big.(λ) - λExact)) <= 10n * ε * norm(H)

        condition = Float64(λExact[end] / λExact[1])
        if λExact[1] > 0 && condition * ε < 1e-2
            xExact = big.(H) \ big.(B)
            for x in (solveLU(H, B), choleskySolve(H, B))
                @test Float64(norm(big.(x) - xExact) / norm(xExact)) <=
                      20 * condition * ε
            end
        end
    end
end

@testset "precision ladder: Float64 fails where double-double succeeds" begin
    # The 12 × 12 Hilbert matrix, stored in Float64, has condition number
    # ~1.7e16: past what Float64 can resolve (cond·ε ≈ 4), well within
    # double-double (cond·ε ≈ 1e-15). The reference is exact for the stored
    # matrix.
    n = 12
    H = [1 / (i + j - 1) for i in 1:n, j in 1:n]
    b = ones(n)
    xExact = big.(H) \ big.(b)
    condition = Float64(cond(big.(H)))
    relativeError(x) = Float64(norm(big.(x) - xExact) / norm(xExact))
    errorFloat64 = relativeError(solveLU(H, b))                          # faer
    # pure Julia
    errorDouble64 = relativeError(solveLU(Double64.(H), Double64.(b)))
    @test errorDouble64 <= 20 * condition * eps(Double64)
    @test errorFloat64 > 1000 * errorDouble64
end
