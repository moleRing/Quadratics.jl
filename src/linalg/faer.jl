# The faer pipeline: CPU arrays of Float32, Float64, ComplexF32 and
# ComplexF64, handed to the Rust library built from rust/ (rust/src/lib.rs;
# developer notes §8). Arrays are passed as a pointer, a shape and row and
# column strides, so any strided array or view goes through without a copy;
# an adjoint or a transpose is the same data with shape and strides swapped.
# Conjugation is a flag of the products only: the factorizations read the
# data as it is stored, so an adjoint of complex data is materialized first.

const _faerLibrary = normpath(joinpath(@__DIR__, "..", "..", "rust", "target",
                                       "release",
                                       (Sys.iswindows() ? "" : "lib") *
                                       "faer_bridge." * Libdl.dlext))

# The status codes the library returns, mirrored from rust/src/lib.rs.
const _faerOk = Cint(0)
const _faerNotPositiveDefinite = Cint(1)
const _faerNoConvergence = Cint(2)
const _faerPanicked = Cint(-1)

const _faerBuilt = Ref(false)

# Every call into the library, counted, so that the tests can check that the
# LAPACK route never reaches faer.
const _faerCalls = Threads.Atomic{Int}(0)

function multiply!(::FaerBackend, C::AbstractVecOrMat, A::AbstractVecOrMat,
                   B::AbstractVecOrMat, α::Real, β::Real)::AbstractVecOrMat
    _checkProduct(C, A, B)
    _requireFaer()
    A, B = _unaliased(C, A, B)
    m, n, k = size(C, 1), size(C, 2), size(A, 2)
    (m == 0 || n == 0) && return C
    if k == 0
        iszero(β) ? fill!(C, 0) : (C .*= β)
        return C
    end
    # faer forms C = αAB or C += αAB, so a general β scales C first.
    accumulate = !iszero(β)
    accumulate && !isone(β) && (C .*= β)
    T = eltype(C)
    GC.@preserve C A B begin
        _faerMatmul!(_faerView(C), _faerView(A), _faerView(B), real(T)(α),
                     accumulate)
    end
    return C
end

function innerProduct(::FaerBackend, a::AbstractArray,
                      b::AbstractArray)::Number
    _checkSameSize(a, b)
    out = zeros(eltype(a), 1, 1)
    multiply!(FaerBackend(), out, _asColumn(a)', _asColumn(b), true, false)
    return out[1]
end

# faer's partial pivoting in storage that Julia owns: the factors, and for
# pivots the row permutation and its inverse, counted from zero. faer does
# not report a zero pivot; it stays on U's diagonal (the multipliers below it
# become NaN), so `info` is the first exactly zero entry there, the step
# LAPACK's getrf reports.
function factorLU(::FaerBackend, A::AbstractMatrix)::LUFactorization
    n = _checkSquare(A)
    _requireFaer()
    factors = copyto!(Matrix{eltype(A)}(undef, n, n), A)
    permutation, inverse = zeros(Csize_t, n), zeros(Csize_t, n)
    if n > 0
        status = GC.@preserve factors _faerFactorLU!(_faerView(factors),
                                                     permutation, inverse)
        _checkFaerStatus(status, "factorLU")
    end
    info = something(findfirst(k -> iszero(factors[k, k]), 1:n), 0)
    return LUFactorization(FaerBackend(), factors, (permutation, inverse),
                           info)
end

function _substitute!(::FaerBackend, F::LUFactorization,
                      X::AbstractVecOrMat)::AbstractVecOrMat
    isempty(X) && return X
    _requireFaer()
    (; factors, pivots) = F
    status = GC.@preserve factors X _faerSolveLU!(_faerView(factors),
                                                  pivots..., _faerView(X))
    _checkFaerStatus(status, "solveLU")
    # faer does not report singularity; it shows up as non-finite entries.
    all(isfinite, X) || throw(SingularException(0))
    return X
end

function choleskySolve(::FaerBackend, A::AbstractMatrix,
                       B::AbstractVecOrMat)::AbstractVecOrMat
    _checkSquare(A)
    _checkRightHandSide(A, B)
    _requireFaer()
    X = _solutionLike(A, B)
    isempty(X) && return X
    A = _factorizable(A)
    status = GC.@preserve A X _faerCholeskySolve!(_faerView(A), _faerView(X))
    status == _faerNotPositiveDefinite && throw(PosDefException(0))
    _checkFaerStatus(status, "choleskySolve")
    return X
end

function hermitianEigen(::FaerBackend, A::AbstractMatrix)::Tuple{Vector, Matrix}
    n = _checkSquare(A)
    _requireFaer()
    T = eltype(A)
    values = Vector{real(T)}(undef, n)
    vectors = Matrix{T}(undef, n, n)
    n == 0 && return values, vectors
    A = _factorizable(A)
    status = GC.@preserve A vectors _faerEigen!(_faerView(A), values,
                                                _faerView(vectors))
    status == _faerNoConvergence &&
        error("faer's Hermitian eigensolver did not converge")
    _checkFaerStatus(status, "hermitianEigen")
    return values, vectors
end

function hermitianEigenvalues(::FaerBackend, A::AbstractMatrix)::Vector
    n = _checkSquare(A)
    _requireFaer()
    values = Vector{real(eltype(A))}(undef, n)
    n == 0 && return values
    A = _factorizable(A)
    status = GC.@preserve A _faerEigenvalues!(_faerView(A), values)
    status == _faerNoConvergence &&
        error("faer's Hermitian eigensolver did not converge")
    _checkFaerStatus(status, "hermitianEigenvalues")
    return issorted(values) ? values : sort!(values)
end

# faer's LBLᴴ (`PartialDiag`, or `Rook`) in storage that Julia owns: the
# lower triangle of A, factored in place (L's multipliers below the diagonal,
# B's diagonal on it), B's subdiagonal, and the symmetric permutation and its
# inverse, counted from zero. The steps are those of `a.lblt(Side::Lower)`,
# which `hermitianInertia` called until 2026-12-13, so its counts are the
# same bit for bit.
function _factorLBLt(::FaerBackend, A::AbstractMatrix;
                     rook::Bool = false)::_LBLtFactorization
    n = _checkSquare(A)
    _requireFaer()
    factors = _lowerTriangle(A)
    subdiagonal = zeros(eltype(A), n)
    permutation, inverse = zeros(Csize_t, n), zeros(Csize_t, n)
    if n > 0
        status = GC.@preserve factors subdiagonal _faerFactorLBLt!(
            _faerView(factors), subdiagonal, permutation, inverse, rook)
        _checkFaerStatus(status, "the LBLᴴ factorization")
    end
    inertia, info = _blockInertia(real.(diag(factors)), subdiagonal)
    return _LBLtFactorization(FaerBackend(), factors,
                              (subdiagonal, permutation, inverse), inertia,
                              info)
end

function _substituteLBLt!(::FaerBackend, F::_LBLtFactorization,
                          X::AbstractVecOrMat)::AbstractVecOrMat
    isempty(X) && return X
    _requireFaer()
    (; factors) = F
    subdiagonal, permutation, inverse = F.pivots
    status = GC.@preserve factors subdiagonal X _faerSolveLBLt!(
        _faerView(factors), subdiagonal, permutation, inverse, _faerView(X))
    _checkFaerStatus(status, "the LBLᴴ solve")
    return X
end

# Approximate minimum degree ordering (faer) for the pattern of A + Aᵀ, with A
# given by 1-based compressed-column arrays. Returns the elimination order:
# order[k] is the variable eliminated k-th. Only the pattern is read, so it
# serves every element type.
function _amdOrder(::FaerBackend, n::Integer,
                   colPtr::AbstractVector{<:Integer},
                   rowIdx::AbstractVector{<:Integer})::Vector{Int}
    _requireFaer()
    order, inverse = zeros(Csize_t, n), zeros(Csize_t, n)
    zeroBased(v)::Vector{Csize_t} = Csize_t[i - 1 for i in v]
    status = ccall((:faerAmdOrder, _faerLibrary), Cint,
                   (Csize_t, Ptr{Csize_t}, Ptr{Csize_t}, Ptr{Csize_t},
                    Ptr{Csize_t}),
                   n, zeroBased(colPtr), zeroBased(rowIdx), order, inverse)
    _checkFaerStatus(status, "the minimum degree ordering")
    return Int.(order) .+ 1
end

# =============================================================================
# Helpers: the calls into the library
# =============================================================================

function _requireFaer()::Nothing
    Threads.atomic_add!(_faerCalls, 1)
    _faerBuilt[] && return nothing
    _faerBuilt[] = isfile(_faerLibrary)
    _faerBuilt[] || error(
        "The faer library is not built (expected $_faerLibrary). Run " *
        "`using Pkg; Pkg.build(\"Quadratics\")`, which needs Rust's cargo.")
    return nothing
end

function _checkFaerStatus(status::Cint, routine::String)::Nothing
    status == _faerOk && return nothing
    status == _faerPanicked &&
        error("faer panicked in $routine; see the message printed above")
    error("faer returned status $status in $routine")
end

# A matrix for faer's factorizations, which read pointer and strides only:
# an adjoint of complex data (conjugation flagged) is materialized.
_factorizable(A::AbstractMatrix)::AbstractMatrix =
    _faerView(A).conjugate ? copy(A) : A

# Strided views (the type _FaerView is in src/types.jl).
(_faerView(A::StridedMatrix{T})::_FaerView{T}) where {T} =
    _FaerView{T}(pointer(A), size(A, 1), size(A, 2), stride(A, 1),
                 stride(A, 2), false)
(_faerView(v::StridedVector{T})::_FaerView{T}) where {T} =
    _FaerView{T}(pointer(v), length(v), 1, stride(v, 1),
                 stride(v, 1) * max(length(v), 1), false)
_faerView(A::Adjoint)::_FaerView = _transposed(_faerView(parent(A)), true)
_faerView(A::Transpose)::_FaerView = _transposed(_faerView(parent(A)), false)

(_transposed(V::_FaerView{T}, conjugate::Bool)::_FaerView{T}) where {T} =
    _FaerView{T}(V.pointer, V.cols, V.rows, V.colStride, V.rowStride,
                 V.conjugate ⊻ conjugate)

for (T, suffix) in ((Float32, "F32"), (Float64, "F64"), (ComplexF32, "C32"),
                    (ComplexF64, "C64"))
    RealT = real(T)
    matmulName = Symbol("faerMatmul", suffix)
    luFactorName = Symbol("faerLuFactor", suffix)
    luSolveName = Symbol("faerLuFactoredSolve", suffix)
    choleskyName = Symbol("faerCholeskySolve", suffix)
    eigenName = Symbol("faerHermitianEigen", suffix)
    eigenvaluesName = Symbol("faerHermitianEigenvalues", suffix)
    lbltFactorName = Symbol("faerLbltFactor", suffix)
    lbltSolveName = Symbol("faerLbltSolve", suffix)
    @eval begin
        function _faerMatmul!(C::_FaerView{$T}, A::_FaerView{$T},
                              B::_FaerView{$T}, α::$RealT,
                              accumulate::Bool)::Nothing
            status = ccall(($(QuoteNode(matmulName)), _faerLibrary), Cint,
                           (Ptr{$T}, Csize_t, Csize_t, Cssize_t, Cssize_t,
                            Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Bool,
                            Ptr{$T}, Cssize_t, Cssize_t, Bool,
                            $RealT, Bool),
                           C.pointer, C.rows, C.cols, C.rowStride,
                           C.colStride,
                           A.pointer, A.cols, A.rowStride, A.colStride,
                           A.conjugate,
                           B.pointer, B.rowStride, B.colStride, B.conjugate,
                           α, accumulate)
            _checkFaerStatus(status, "matmul")
        end

        function _faerFactorLU!(A::_FaerView{$T},
                                permutation::Vector{Csize_t},
                                inverse::Vector{Csize_t})::Cint
            ccall(($(QuoteNode(luFactorName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{Csize_t},
                   Ptr{Csize_t}),
                  A.pointer, A.rows, A.rowStride, A.colStride, permutation,
                  inverse)
        end

        function _faerSolveLU!(A::_FaerView{$T}, permutation::Vector{Csize_t},
                               inverse::Vector{Csize_t},
                               X::_FaerView{$T})::Cint
            ccall(($(QuoteNode(luSolveName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{Csize_t},
                   Ptr{Csize_t}, Ptr{$T}, Csize_t, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride, permutation,
                  inverse, X.pointer, X.cols, X.rowStride, X.colStride)
        end

        function _faerCholeskySolve!(A::_FaerView{$T},
                                     X::_FaerView{$T})::Cint
            ccall(($(QuoteNode(choleskyName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$T}, Csize_t, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride,
                  X.pointer, X.cols, X.rowStride, X.colStride)
        end

        function _faerEigen!(A::_FaerView{$T}, values::Vector{$RealT},
                             V::_FaerView{$T})::Cint
            ccall(($(QuoteNode(eigenName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$RealT}, Ptr{$T}, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride,
                  values, V.pointer, V.rowStride, V.colStride)
        end

        function _faerEigenvalues!(A::_FaerView{$T},
                                   values::Vector{$RealT})::Cint
            ccall(($(QuoteNode(eigenvaluesName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{$RealT}),
                  A.pointer, A.rows, A.rowStride, A.colStride, values)
        end

        function _faerFactorLBLt!(A::_FaerView{$T}, subdiagonal::Vector{$T},
                                  permutation::Vector{Csize_t},
                                  inverse::Vector{Csize_t}, rook::Bool)::Cint
            ccall(($(QuoteNode(lbltFactorName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{$T},
                   Ptr{Csize_t}, Ptr{Csize_t}, Bool),
                  A.pointer, A.rows, A.rowStride, A.colStride, subdiagonal,
                  permutation, inverse, rook)
        end

        function _faerSolveLBLt!(A::_FaerView{$T}, subdiagonal::Vector{$T},
                                 permutation::Vector{Csize_t},
                                 inverse::Vector{Csize_t},
                                 X::_FaerView{$T})::Cint
            ccall(($(QuoteNode(lbltSolveName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{$T},
                   Ptr{Csize_t}, Ptr{Csize_t}, Ptr{$T}, Csize_t, Cssize_t,
                   Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride, subdiagonal,
                  permutation, inverse, X.pointer, X.cols, X.rowStride,
                  X.colStride)
        end
    end
end
