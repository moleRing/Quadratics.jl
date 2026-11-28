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

function solveLU(::FaerBackend, A::AbstractMatrix,
                 B::AbstractVecOrMat)::AbstractVecOrMat
    X, _ = _faerSolveCopy(:lu, A, B)
    # faer does not report singularity; it shows up as non-finite entries.
    all(isfinite, X) || throw(SingularException(0))
    return X
end

function choleskySolve(::FaerBackend, A::AbstractMatrix,
                       B::AbstractVecOrMat)::AbstractVecOrMat
    X, status = _faerSolveCopy(:cholesky, A, B)
    status == _faerNotPositiveDefinite && throw(PosDefException(0))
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

function hermitianInertia(::FaerBackend, A::AbstractMatrix)::NTuple{3, Int}
    n = _checkSquare(A)
    n == 0 && return (0, 0, 0)
    _requireFaer()
    T = eltype(A)
    diagonal, subdiagonal = Vector{real(T)}(undef, n), Vector{T}(undef, n)
    A = _factorizable(A)
    status = GC.@preserve A _faerLblt!(_faerView(A), diagonal, subdiagonal)
    _checkFaerStatus(status, "hermitianInertia")
    return _blockInertia(diagonal, subdiagonal)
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

function _faerSolveCopy(kind::Symbol, A::AbstractMatrix,
                        B::AbstractVecOrMat)::Tuple{AbstractVecOrMat, Cint}
    _checkSquare(A)
    _checkRightHandSide(A, B)
    _requireFaer()
    X = copyto!(similar(B, eltype(A), size(B)), B)
    isempty(X) && return X, _faerOk
    A = _factorizable(A)
    status = GC.@preserve A X _faerSolve!(Val(kind), _faerView(A),
                                          _faerView(X))
    status == _faerPanicked && _checkFaerStatus(status, String(kind))
    return X, status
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
    luName = Symbol("faerLuSolve", suffix)
    choleskyName = Symbol("faerCholeskySolve", suffix)
    eigenName = Symbol("faerHermitianEigen", suffix)
    lbltName = Symbol("faerLblt", suffix)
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

        function _faerSolve!(::Val{:lu}, A::_FaerView{$T},
                             X::_FaerView{$T})::Cint
            ccall(($(QuoteNode(luName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$T}, Csize_t, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride,
                  X.pointer, X.cols, X.rowStride, X.colStride)
        end

        function _faerSolve!(::Val{:cholesky}, A::_FaerView{$T},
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

        function _faerLblt!(A::_FaerView{$T}, diagonal::Vector{$RealT},
                            subdiagonal::Vector{$T})::Cint
            ccall(($(QuoteNode(lbltName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{$RealT},
                   Ptr{$T}),
                  A.pointer, A.rows, A.rowStride, A.colStride, diagonal,
                  subdiagonal)
        end
    end
end
