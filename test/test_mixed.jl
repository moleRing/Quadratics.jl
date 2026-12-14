# Tests for mixed real and complex quadratics: layouts with a field for each
# block, the conversions between coordinates and realified rows, and every
# operation on a mixed quadratic (developer notes §3; the plan,
# docs/plans/mixedFields.md). A mixed quadratic's element type is real, and
# each battery runs in the real types of a backend's element types
# (`mixedTypes`).

using Quadratics: blockField, blockSize, complexView, coordinates, isMixed,
    realified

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
