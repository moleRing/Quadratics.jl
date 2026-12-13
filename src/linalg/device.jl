# The device pipeline, GPU arrays, and the copies between host and device
# (developer notes §8 and §9). Products stay on the device and go through
# `mul!` (CUBLAS for CUDA); inner products are one reduction of their
# broadcast (`_sumOf`, developer notes §9).
# Factorizations are only ever needed for the small r × r systems of the
# factored parts, so they are copied to the host, solved there with the
# backend that suits the element type (faer for machine floats), and copied
# back.

function multiply!(::DeviceBackend, C::AbstractVecOrMat, A::AbstractVecOrMat,
                   B::AbstractVecOrMat, α::Real, β::Real)::AbstractVecOrMat
    _checkProduct(C, A, B)
    A, B = _unaliased(C, A, B)
    return mul!(C, A, _apartFrom(A, B), α, β)
end

# One reduction of the broadcast aᴴb, which forms no product array
# (developer notes §9).
function innerProduct(::DeviceBackend, a::AbstractArray,
                      b::AbstractArray)::Number
    _checkSameSize(a, b)
    return _sumOf(_innerTerm, a, b)
end

solveLU(::DeviceBackend, A::AbstractMatrix,
        B::AbstractVecOrMat)::AbstractVecOrMat =
    _onDeviceOf(B, solveLU(Array(A), Array(B)))

factorLU(::DeviceBackend, A::AbstractMatrix)::LUFactorization =
    factorLU(Array(A))

choleskySolve(::DeviceBackend, A::AbstractMatrix,
              B::AbstractVecOrMat)::AbstractVecOrMat =
    _onDeviceOf(B, choleskySolve(Array(A), Array(B)))

isPositiveDefinite(::DeviceBackend, A::AbstractMatrix)::Bool =
    isPositiveDefinite(Array(A))

hermitianInertia(::DeviceBackend, A::AbstractMatrix)::NTuple{3, Int} =
    hermitianInertia(Array(A))

function hermitianEigen(::DeviceBackend, A::AbstractMatrix
                        )::Tuple{AbstractVector, AbstractMatrix}
    values, vectors = hermitianEigen(Array(A))
    return _onDeviceOf(A, values), _onDeviceOf(A, vectors)
end

hermitianEigenvalues(::DeviceBackend, A::AbstractMatrix)::AbstractVector =
    _onDeviceOf(A, hermitianEigenvalues(Array(A)))

# =============================================================================
# Helpers: copies between host and device
# =============================================================================

# B, or a copy of it where one side is the adjoint or transpose of the other:
# LinearAlgebra takes AᴴA and AAᴴ of one array to syrk or herk, which GPU
# arrays leave to a generic kernel of one thread per entry, each summing all
# n rows. On CUDA the Gram matrix of a 10⁶ × 2 column block took 300 ms that
# way (1 s in ComplexF64), and 4 ms (9 ms) by gemm once the two sides are two
# arrays (developer notes §9).
_apartFrom(A::LinearAlgebra.AdjOrTrans,
           B::AbstractVecOrMat)::AbstractVecOrMat =
    parent(A) === B ? copy(B) : B
_apartFrom(A::AbstractVecOrMat,
           B::LinearAlgebra.AdjOrTrans)::AbstractVecOrMat =
    parent(B) === A ? copy(B) : B
_apartFrom(A::LinearAlgebra.AdjOrTrans,
           B::LinearAlgebra.AdjOrTrans)::AbstractVecOrMat = B
_apartFrom(A::AbstractVecOrMat, B::AbstractVecOrMat)::AbstractVecOrMat = B

# Copy a host result into a new array on the device of `like`.
_onDeviceOf(like, X::AbstractArray)::AbstractArray =
    copyto!(similar(_storage(like), eltype(X), size(X)), X)

# A host array for reading on the device of `like`: copied there for a GPU
# array, and the array itself on the host; and an array for reading on the
# host, copied there only if it is not.
_readableOn(like, X::Array)::AbstractArray =
    _storage(like) isa AnyGPUArray ? _onDeviceOf(like, X) : X
_readableOn(like, X::AbstractArray)::AbstractArray =
    _storage(like) isa AnyGPUArray ? _onDeviceOf(like, Array(X)) : X
_onHost(X::Array)::Array = X
_onHost(X::AbstractArray)::Array = Array(X)

# Host indices for gathers and scatters on the device of `like`: a range when
# they are contiguous and ascending, so that views through them are strided
# on any device, and a device copy otherwise.
function _indexSet(like, indices::AbstractVector{<:Integer}
                   )::AbstractVector{<:Integer}
    isempty(indices) && return 1:0
    contiguous = indices == first(indices):last(indices)
    return contiguous ? (first(indices):last(indices)) :
                        _onDeviceOf(like, collect(Int, indices))
end

# -----------------------------------------------------------------------------
# Where arrays live, and the copies an operation makes between devices
# -----------------------------------------------------------------------------
#
# All arrays of a quadratic live on one device. An operation given an
# argument on another device copies it to the quadratic's device (and copies
# a result into an output that lives elsewhere); the parts of something being
# built (a quadratic, a factored part, a lifted array, a weighted sum, a
# Lagrangian's families) meet on a GPU if any of them is on one. Such copies
# cross between host and device on every call, so each operation warns the
# first time it makes one in a session.

# The array that holds X's data, through views, adjoints, reshapes and
# Hermitian wrappers, and through Diagonal (whose `parent` Julia 1.10 lacks).
_dataArray(D::Diagonal)::AbstractArray = _dataArray(D.diag)
function _dataArray(X::AbstractArray)::AbstractArray
    data = parent(X)
    return data === X ? X : _dataArray(data)
end

# Whether X's data is on a GPU, and whether two arrays live in the same place
# (both on the host, or both on a GPU).
_isOnDevice(X::AbstractArray)::Bool = _dataArray(X) isa AbstractGPUArray
_sameDevice(A::AbstractArray, B::AbstractArray)::Bool =
    _isOnDevice(A) == _isOnDevice(B)

# Where X lives, for messages: "the host", or "the GPU (CuArray)".
_deviceName(X::AbstractArray)::String =
    _isOnDevice(X) ? "the GPU ($(nameof(typeof(_dataArray(X)))))" : "the host"

# An uninitialized array on the device of `like`, with X's element type and
# size.
_similarOnDeviceOf(like::AbstractArray, X::AbstractArray)::AbstractArray =
    similar(_dataArray(like), eltype(X), size(X))

# A dense copy of X, with its element type and size, on the device of `like`
# (the host when `like` is there). Host data goes over as one Array and
# device data comes back as one dense array, so views and other wrappers move
# too.
function _copyToDeviceOf(like::AbstractArray,
                         X::AbstractArray)::AbstractArray
    _isOnDevice(like) &&
        return copyto!(_similarOnDeviceOf(like, X), X isa Array ? X : Array(X))
    return Array(X isa AbstractGPUArray ? X : (_similarOnDeviceOf(X, X) .= X))
end

# X, or for a wrapped device array (a view, say) a dense copy on its device,
# for a reduction along `dims`: CUDA's (AcceleratedKernels') takes a pointer
# of its input, which a range of rows of a device matrix does not have
# (developer notes §9, the test suites on a GPU). Host arrays and whole
# device arrays reduce as they are.
function _reducible(X::AbstractArray)::AbstractArray
    (X isa AbstractGPUArray || !_isOnDevice(X)) && return X
    return _similarOnDeviceOf(X, X) .= X
end

# The adaptor that moves arrays to the device of `like`: its array type
# (CuArray, JLArray, …), or Array for the host.
_adaptorOf(like::AbstractArray)::Type =
    _isOnDevice(like) ? Base.typename(typeof(_dataArray(like))).wrapper : Array

# X on the device of `like`, without a warning (the caller gives it): X itself
# when it is there already, or when there is no `like` (nothing: a quadratic
# that holds no arrays, which works with any device). A quadratic moves by
# adapt, which rebuilds it there, its pointwise structure included.
_movedTo(like, X::AbstractArray)::AbstractArray =
    (like === nothing || _sameDevice(like, X)) ? X : _copyToDeviceOf(like, X)
function _movedTo(like, q::Quadratic)::Quadratic
    array = _deviceArray(q)
    (like === nothing || array === nothing || _sameDevice(like, array)) &&
        return q
    return adapt(_adaptorOf(like), q)
end

# An argument of `operation` where `reference` (the quadratic) is: itself when
# it is there already, and otherwise a copy there, with a warning.
_matchDevice(like, ::Nothing, operation::String, name::String,
             reference::String = "the quadratic")::Nothing = nothing
function _matchDevice(like, X::AbstractArray, operation::String,
                      name::String,
                      reference::String = "the quadratic")::AbstractArray
    (like === nothing || _sameDevice(like, X)) && return X
    _warnDeviceCopy(
        operation,
        "$name is on $(_deviceName(X)) but $reference is on " *
        "$(_deviceName(like)), so $name is copied there")
    return _copyToDeviceOf(like, X)
end
function _matchDevice(like, q::Quadratic, operation::String, name::String,
                      reference::String = "the quadratic")::Quadratic
    array = _deviceArray(q)
    (like === nothing || array === nothing || _sameDevice(like, array)) &&
        return q
    _warnDeviceCopy(
        operation,
        "$name is on $(_deviceName(array)) but $reference is on " *
        "$(_deviceName(like)), so $name is copied there")
    return _movedTo(like, q)
end
_matchDevice(like, F̂::Lifted, operation::String, name::String,
             reference::String = "the quadratic")::Lifted =
    Lifted(_matchDevice(like, F̂.top, operation, name, reference),
           _matchDevice(like, F̂.body, operation, name, reference))

# Where the parts of something new meet: the first of their arrays on a GPU,
# or the first of all when none is; nothing when they hold no arrays. Warns
# when some part is elsewhere, since it is copied there.
function _meetingArray(operation::String,
                       parts...)::Union{Nothing, AbstractArray}
    arrays = _collectArrays!(AbstractArray[], parts)
    isempty(arrays) && return nothing
    like = arrays[something(findfirst(_isOnDevice, arrays), 1)]
    all(array -> _sameDevice(array, like), arrays) || _warnDeviceCopy(
        operation,
        "its arguments are on different devices, so those on the host are " *
        "copied to $(_deviceName(like))")
    return like
end

# Whether every array of `parts` lives where `like` does (true without
# `like`).
_allOnDeviceOf(like, parts)::Bool =
    like === nothing ||
    all(array -> _sameDevice(array, like),
        _collectArrays!(AbstractArray[], parts))

# The arrays of a part, pushed onto `arrays`: an array of numbers, the
# diagonal of a Diagonal, the arrays of a factor group or coupling, one array
# of a quadratic (all of them live on one device), or those of every element
# of a collection. Anything else holds none here (and is refused by later
# checks).
_collectArrays!(arrays::Vector{AbstractArray},
                part)::Vector{AbstractArray} = arrays
_collectArrays!(arrays::Vector{AbstractArray},
                D::Diagonal)::Vector{AbstractArray} = push!(arrays, D.diag)
_collectArrays!(arrays::Vector{AbstractArray},
                group::LowRank)::Vector{AbstractArray} =
    push!(arrays, group.U, group.β, group.C)
_collectArrays!(arrays::Vector{AbstractArray},
                x::PointwiseCoupling)::Vector{AbstractArray} =
    push!(arrays, x.ξ)
_collectArrays!(arrays::Vector{AbstractArray},
                part::OffsetDiagonal)::Vector{AbstractArray} =
    push!(arrays, part.d, part.o)
_collectArrays!(arrays::Vector{AbstractArray},
                term::PlacedQuadratic)::Vector{AbstractArray} =
    _collectArrays!(arrays, term.q)
function _collectArrays!(arrays::Vector{AbstractArray},
                         q::Quadratic)::Vector{AbstractArray}
    array = _deviceArray(q)
    return array === nothing ? arrays : push!(arrays, array)
end
function _collectArrays!(arrays::Vector{AbstractArray},
                         parts::Union{AbstractArray, Tuple}
                         )::Vector{AbstractArray}
    parts isa AbstractArray{<:Number} && return push!(arrays, parts)
    foreach(part -> _collectArrays!(arrays, part), parts)
    return arrays
end

# The warning for an implicit copy between host and device: the first one
# that each operation makes in a session (`maxlog` counts per id).
function _warnDeviceCopy(operation::String, what::String)::Nothing
    @warn "$operation: $what. Copying between host and device on every " *
          "call degrades performance; keep the arrays on one device " *
          "(`adapt` moves arrays and quadratics). This warning is shown " *
          "once per session." _id = Symbol("deviceCopy_", operation) maxlog = 1
    return nothing
end
