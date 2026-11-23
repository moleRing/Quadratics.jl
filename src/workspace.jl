# Workspaces: storage that the solvers and the pointwise factorization's maps
# reuse across calls instead of allocating arrays of size n.

"""
    Workspace()

Storage that [`solve`](@ref) and [`definiteCheck`](@ref) reuse instead of
allocating their arrays of size n: the right-hand sides and solutions in the
factor basis, the intermediates of the bordered solves, the errors and
candidates of refinement, the iterates of inverse iteration, the
temporaries of the iterative methods' products and the host blocks that the
maps of a sparse factorization work on. Fresh arrays of that size cost
more than the arithmetic that fills them (first-touch page faults: 36 ms for
122 MB, where writing into a reused array takes 22 ms), so pass one workspace
to every call of a dual loop,

    workspace = Workspace()
    x = solve(q; workspace)
    Y = solve(q, W; workspace)

and only the first call allocates. A call without one uses a fresh workspace.

A workspace keeps arrays by role, element type, size and device, so calls of
different shapes share it. It holds no results, since what a call returns is
its own array, and nothing numerical carries over from one call to the next:
the results are bit-for-bit those of a fresh workspace. It serves one call at
a time: computations that run at once, in Julia tasks (several duals on one
machine), take one workspace each. `empty!(workspace)` releases the arrays.
"""
Workspace()::Workspace = Workspace(Dict{Any, Any}())

Base.empty!(workspace::Workspace)::Workspace = (empty!(workspace.arrays); workspace)

"""
    workspaceArray(workspace, role, like, T, dims...)

The array that `role` keeps in `workspace`: element type `T`, size `dims`, on
the device of `like`; the one kept from an earlier use when there is one, and
a new one (then kept) otherwise. Its contents are whatever the last use left.
This is how the layers built on the solvers keep their own storage in a
workspace (a Lagrangian's, for instance). A role is any value; the solvers' own
roles are symbols and tuples that start with a symbol of theirs, so other
layers use tuples that start with their own name, such as
`(:lagrangian, :fields)`.
"""
(workspaceArray(workspace::Workspace, role, like, ::Type{T}, dims::Integer...)::AbstractArray{T}) where {T} =
    _scratch(workspace, role, like, T, dims...)

Base.show(io::IO, workspace::Workspace)::Nothing = print(io, "Workspace(", length(workspace.arrays), " arrays)")

# =============================================================================
# Helpers
# =============================================================================

# A workspace held by `workspace`, for storage that must coexist with the
# parent's: the factorization of a count, made while the one a solve works in
# is still needed.
_subWorkspace(workspace::Workspace, name)::Workspace =
    get!(() -> Workspace(), workspace.arrays, (:workspace, name))::Workspace

# A vector of element type T that `role` resizes as it needs (resize! keeps the
# memory), for outputs whose length is not known in advance.
(_scratchVector(workspace::Workspace, role, ::Type{T})::Vector{T}) where {T} =
    get!(() -> T[], workspace.arrays, (role, T, :vector))::Vector{T}

# The array that `role` uses in the workspace: element type T, size `dims`, on
# the device of `like`; the one kept from an earlier use when there is one,
# and a new one (then kept) otherwise. Its contents are whatever the last use
# left. The type assertion (that of `similar`, inferred) keeps the callers
# type-stable although the workspace stores arrays of any type.
function _scratch(workspace::Workspace, role, like, ::Type{T}, dims::Integer...)::AbstractArray{T} where {T}
    storage = _storage(like)
    key = (role, T, dims, typeof(storage).name.wrapper)
    array = get!(() -> similar(storage, T, dims), workspace.arrays, key)
    return array::Base.promote_op(similar, typeof(storage), Type{T}, typeof(dims))
end
