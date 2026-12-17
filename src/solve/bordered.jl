# The bordered systems of the direct methods (developer notes §6): the
# products with the compressed factor, the small set, the system B(σ),
# its equilibration, its inertia and its solves.

# =============================================================================
# The direct methods: the bordered system and its inertia
# =============================================================================

# The stacked U₊ times a block of host coefficients (p × m), into `out`
# (n × m).
function _factorTimes!(out::AbstractMatrix, compressed::_Compressed,
                       coefficients::AbstractMatrix)::AbstractMatrix
    (; layout, groups, d) = compressed
    if length(groups) == 1 && size(only(groups).U, 1) == length(d)
        return multiply!(out, only(groups).U, _onDeviceOf(out, coefficients))
    end
    fill!(out, 0)
    for group in groups
        _addFactorProduct!(out, layout, group,
                           _onDeviceOf(out, coefficients[group.columns, :]),
                           true)
    end
    return out
end

# The diagonal of U₊ΛU₊ᴴ, on the device (an equality's columns, which add
# nothing to A, left out: `_finiteCore`); with `absolute`, that of U₊|Λ|U₊ᴴ,
# the magnitude of the factored part at each coordinate, which does not
# cancel where the core is indefinite (`_smallPivots`).
function _factorDiagonal(compressed::_Compressed;
                         absolute::Bool = false)::AbstractVector
    (; layout, groups, d) = compressed
    Λ = absolute ? abs.(_finiteCore(compressed.Λ)) :
                   _finiteCore(compressed.Λ)
    diagonalOf(group)::AbstractVector =
        vec(sum(abs2.(group.U) .* transpose(view(Λ, group.columns));
                dims = 2))
    if length(groups) == 1 && size(only(groups).U, 1) == length(d)
        return vec(sum(abs2.(only(groups).U) .* transpose(Λ); dims = 2))
    end
    out = _zerosLike(d, eltype(d), length(d))
    for group in groups
        part = diagonalOf(group)
        for (rowsU, rows) in _sharedRuns(layout, group.support,
                                         _allBlocks(layout))
            view(out, rows) .+= view(part, rowsU)
        end
    end
    return out
end

# The rows S (global indices, on the host) of the stacked U₊, |S| × p on the
# host.
function _factorRows(compressed::_Compressed, S)::Matrix
    (; layout, groups, d) = compressed
    if length(groups) == 1 && size(only(groups).U, 1) == length(d)
        return Array(only(groups).U[S, :])
    end
    Shost = Array(S)
    rows = zeros(eltype(compressed.prototype), length(Shost),
                 length(compressed.Λhost))
    for group in groups
        positions, local₀ = _localRows(layout, group.support, Shost)
        isempty(positions) && continue
        rows[positions, group.columns] .= Array(group.U[local₀, :])
    end
    return rows
end

# For global indices on the host: the positions of those that lie in the
# support's blocks, and their rows in the support's stacking.
function _localRows(layout::BlockLayout, support,
                    indices)::Tuple{Vector{Int}, Vector{Int}}
    start, _ = _stackingStarts(layout.sizes, support)
    positions, local₀ = Int[], Int[]
    for (position, i) in enumerate(indices)
        k = searchsortedlast(layout.offsets, i - 1)
        haskey(start, k) || continue
        push!(positions, position)
        push!(local₀, start[k] + i - layout.offsets[k])
    end
    return positions, local₀
end

# U₊ᴴ diag(w) U₊ over the stacked groups, on the host (p × p), from the
# scratch blocks work_h = w .* U_h, over the compression's pairs of groups
# that may share a block; the blocks of the others are zero.
function _weightedGram(compressed::_Compressed, work)::Matrix
    (; layout, groups, d) = compressed
    if length(groups) == 1 && size(only(groups).U, 1) == length(d)
        return Array(multiply(only(groups).U', only(work)))
    end
    p = length(compressed.Λhost)
    G = zeros(eltype(compressed.prototype), p, p)
    for (g, h) in compressed.pairs
        runs = _sharedRuns(layout, groups[g].support, groups[h].support)
        isempty(runs) && continue
        block = fill!(similar(work[h], size(groups[g].U, 2), size(work[h], 2)),
                      0)
        for (rowsG, rowsH) in runs
            multiply!(block, view(groups[g].U, rowsG, :)',
                      view(work[h], rowsH, :), true, true)
        end
        blockHost = Array(block)
        G[groups[g].columns, groups[h].columns] .= blockHost
        g == h || (G[groups[h].columns, groups[g].columns] .= blockHost')
    end
    return G
end

# The partition at `center` (the shifted diagonal's zero): the small set S
# of the coordinates with |dᵢ − center| ≤ threshold, those that fail the
# pivot test at `pivot` (`_smallPivots`; none at 0), and those of `forced`
# (a device mask, or nothing: the rows that keep a rule's reduced parameter
# proper, src/rules/coupled.jl), with U's rows on S.
function _partition(compressed::_Compressed{RealT}, center::Real,
                    threshold::Real; forced = nothing, pivot::Real = 0
                    )::_Partition where {RealT}
    (; d) = compressed
    small = abs.(d .- RealT(center)) .<= threshold
    pivot > 0 && (small .|= _smallPivots(compressed, center, pivot))
    forced === nothing || (small .|= forced)
    S = findall(small)
    isempty(S) && return _Partition(small, S,
                                    zeros(eltype(compressed.prototype), 0,
                                          length(compressed.Λhost)),
                                    RealT[])
    return _Partition(small, S, _factorRows(compressed, S), Array(d[S]))
end

# The pivot test of the small set (the methods' `smallPivot`), a device
# mask: the coordinates with |dᵢ − center| < pivot·aᵢ, where
# aᵢ = Σⱼ |Λⱼ||U₊ᵢⱼ|² is the magnitude of what eliminating i through the
# diagonal couples. Such an elimination amplifies the rounding of the
# factored part by up to aᵢ/|dᵢ − center|, however large dᵢ − center is
# against d_max, and the refinement, through the same elimination, does not
# remove it (the plan's W17).
_smallPivots(compressed::_Compressed{RealT}, center::Real,
             pivot::Real) where {RealT} =
    abs.(compressed.d .- RealT(center)) .<
    RealT(pivot) .* _factorDiagonal(compressed; absolute = true)

# The bordered system B of A − σI. The coordinates of S stay in the system;
# those of S̄ are eliminated through the diagonal. With η = Λζ, stationarity
# (D − σ)x + Uη = rhs and ζ = Uᴴx + β become
#
#     [ D_S − σ   U_S ] [ x_S ]   [ rhs_S                         ]
#     [ U_Sᴴ      −G  ] [ η   ] = [ −(U_S̄ᴴ(D_S̄ − σ)⁻¹rhs_S̄ + β) ]
#
# with G = Λ⁻¹ + U_S̄ᴴ(D_S̄ − σ)⁻¹U_S̄, and x_S̄ = (D_S̄ − σ)⁻¹(rhs_S̄ − U_S̄ η).
# U is the stacked U₊ of the factor groups; its weighted Gram matrix is
# formed from the pairs of groups whose supports share blocks. B is the Schur
# complement onto (S, core) of H = [D − σ, U; Uᴴ, −Λ⁻¹], whose other Schur
# complement is A − σI, so by Haynsworth's inertia additivity
# (supportingMaterial.tex)
#
#     #{eigenvalues of A below σ} = #{i ∈ S̄: dᵢ < σ} + i₋(B) − i₊(Λ),
#
# and A − σI is singular exactly when B is. An equality's columns F have
# Λ = ∞ (`_compress`): their corner of the core is zero, the stationarity
# system is the saddle-point system of A on {x : Fᴴx + φ = 0}, and the same
# count, the columns among i₊(Λ), is that of the eigenvalues below σ of A
# restricted to {v : Fᴴv = 0} (developer notes §6, "Equalities"). No division by a small dᵢ − σ
# ever happens. B is equilibrated by a congruence with a diagonal of powers of
# two (`_equilibration`), which introduces no rounding and changes neither
# the solution (rescaled back) nor the inertia.
_borderedSystem(compressed::_Compressed, σ::Real, threshold::Real,
                workspace::Workspace = Workspace();
                forSolving::Bool = true, pivot::Real = 0)::_BorderedSystem =
    _borderedSystem(compressed, σ, _partition(compressed, σ, threshold;
                                              pivot),
                    workspace; forSolving)

function _borderedSystem(compressed::_Compressed{RealT}, σ::Real,
                         part::_Partition, workspace::Workspace = Workspace();
                         forSolving::Bool = true
                         )::_BorderedSystem where {RealT}
    (; layout, d, groups, Λhost) = compressed
    T = eltype(compressed.prototype)
    σ = RealT(σ)
    inverseDiagonal = forSolving ?
                      _scratch(workspace, :inverseDiagonal, d, RealT,
                               length(d)) : nothing
    forSolving && (inverseDiagonal .= ifelse.(part.small, zero(RealT),
                                              inv.(d .- σ)))
    # #{i ∈ S̄: dᵢ < σ}, as the count over all i less the count over S.
    negativeRest = count(<(σ), d) - count(<(σ), part.dS)
    m, p = length(part.S), length(Λhost)
    B = zeros(T, m + p, m + p)
    for i in 1:m
        B[i, i] = part.dS[i] - σ
    end
    if p > 0
        B[1:m, m+1:m+p] .= part.US
        B[m+1:m+p, 1:m] .= part.US'
        # U_S̄ᴴ(D_S̄ − σ)⁻¹U_S̄ through the scratch blocks (D_S̄ − σ)⁻¹U_S̄.
        work = [_scratch(workspace, (:weightedGroup, g), group.U,
                         eltype(group.U), size(group.U)...)
                for (g, group) in enumerate(groups)]
        for (group, scratch) in zip(groups, work)
            if forSolving
                scratch .= _supportRows(inverseDiagonal, layout,
                                        group.support) .* group.U
            else
                scratch .= ifelse.(_supportRows(part.small, layout,
                                                group.support),
                                   zero(T),
                                   group.U ./ (_supportRows(d, layout,
                                                            group.support)
                                               .- σ))
            end
        end
        weightedGram = _weightedGram(compressed, work)
        core = view(B, m+1:m+p, m+1:m+p)
        core .= .-(weightedGram .+ weightedGram') ./ 2
        for i in 1:p
            core[i, i] -= inv(Λhost[i])
        end
    end
    equilibration = _equilibration(B, m)
    B .= equilibration .* B .* transpose(equilibration)
    return _BorderedSystem(inverseDiagonal, part.S, B, equilibration,
                           negativeRest, _noFactorization())
end

# The powers of two that equilibrate a bordered matrix B = [D_S − σ, U_S;
# U_Sᴴ, −G] by a congruence, m the size of S. Each row of the core (the last
# p) is scaled by the largest entry of its row of G, 1/√(maxⱼ |Gᵢⱼ|), so that
# the core has entries of order one whatever the size of U_S; then each row
# of S by its largest entry against the scaled core, its own diagonal or its
# row of U_S. The core's scale is its own on purpose: a row scaled by the
# largest entry of its whole row leaves a core that is small beside U_S as
# small as it was, and the elimination then loses it to U_S's rounding,
# although with more columns than S has coordinates that core is all that
# makes B nonsingular (developer notes §6). Without S the two scalings are
# the same. A row of S whose entries are all subnormal (a zero dᵢ − σ beside
# a subnormal row of U_S) takes the largest power of two, where its own
# reciprocal would overflow to Inf.
function _equilibration(B::AbstractMatrix{T},
                        m::Integer)::Vector{real(T)} where {T}
    RealT = real(T)
    largestExponent = exponent(floatmax(RealT))
    n = size(B, 1)
    scaling = ones(RealT, n)
    core = m+1:n
    # The largest entry of each row, swept down the columns: a maximum is
    # exact in any order, and a row of a column-major B is a strided walk. A
    # core row that is zero within the core takes its whole row's.
    rowMaxima(columns)::Vector{RealT} =
        isempty(columns) || isempty(core) ? zeros(RealT, length(core)) :
        vec(maximum(abs, view(B, core, columns); dims = 2))
    coreMaxima, borderMaxima = rowMaxima(core), rowMaxima(1:m)
    for (k, i) in enumerate(core)
        largest = coreMaxima[k] > 0 ? coreMaxima[k] : borderMaxima[k]
        if largest > 0 && isfinite(largest)
            scaling[i] = RealT(2)^(-fld(exponent(largest), 2))
        end
    end
    for i in 1:m
        largest = sqrt(abs(B[i, i]))
        for j in core
            largest = max(largest, abs(B[i, j]) * scaling[j])
        end
        if largest > 0 && isfinite(largest)
            scaling[i] = RealT(2)^min(-exponent(largest), largestExponent)
        end
    end
    return scaling
end

# The number of eigenvalues of A below the shift of `system`, with i₋(B)
# from an LBLᴴ factorization of B (Sylvester's law of inertia), certified
# (`_negativeInertia`).
function _inertiaCount(compressed::_Compressed,
                       system::_BorderedSystem)::_Count
    negativeB = isempty(system.B) ? _Count(0) : _negativeInertia(system.B)
    return _offsetCount(negativeB,
                        system.negativeRest - count(>(0), compressed.Λhost))
end

# i₋(B) of a bordered matrix as stored, certified (developer notes §6,
# "Certified counts"). The working precision's factorization counts where
# the certificate of its inertia holds (`_inertiaCertificate`: no eigenvalue
# of B within the factorization's backward error of zero); otherwise the
# same B, exactly, is factored again in the extended precision
# (`_extendedType`: Double64 for Float64) by the Julia pipeline, whose count
# stands where its certificate holds, and where neither does, the count is
# the extended factorization's with the bounds its backward error leaves
# (`_inertiaBounds`). Rows of B that are exactly zero (of the Hermitian
# matrix its lower triangle describes, which is what the factorizations
# read) are set aside first: each is an exact zero eigenvalue, which no
# rounding moves and which a certificate could not see past (a zero pivot).
# A B on a device is counted on the host. B must be finite: factoring a
# matrix with an entry that is not finite gives pivots that are not
# numbers, each backend its own, and counting the negative ones would count
# nothing. Finite parts get here only where their scales overflow in B (a
# square, or the reciprocal of a subnormal).
function _negativeInertia(B::AbstractMatrix)::_Count
    all(isfinite, B) || throw(ArgumentError(
        "the bordered system of A − σ has entries that are not finite: the " *
        "scales of A's parts overflow in it, so no count can be trusted; " *
        "rescale the quadratic"))
    host = B isa Matrix ? B : Matrix(B)
    N = size(host, 1)
    rows = findall(i -> any(!iszero, view(host, i, 1:i)) ||
                        any(!iszero, view(host, i+1:N, i)), 1:N)
    kept = length(rows) < N ? host[rows, rows] : host
    isempty(kept) && return _Count(0)
    # Compiled for the matrices that arrive and never inferred for a
    # caller's, as `_countBelow` (src/solve/direct.jl): the factorizations,
    # the certificate and the extended precision's elimination.
    count = Base.inferencebarrier(_certifiedNegativeInertia)
    return count(kept)::_Count
end

# i₋(B) of a B without zero rows, on the host (`_negativeInertia`). Its own
# function so that the closure below captures nothing that is reassigned:
# a captured variable that is would be boxed, and its type lost to the
# inference of every caller.
function _certifiedNegativeInertia(B::Matrix{T})::_Count where {T}
    F = _factorLBLt(B)
    _certified(B, F) && return _Count(F.inertia[2])
    return _extended(real(T)) do
        wide = _extendedType(T).(B)
        G = _factorLBLt(wide)
        _certified(wide, G) && return _Count(G.inertia[2])
        low, high = _inertiaBounds(wide, G)
        return _Count(G.inertia[2], low, high)
    end
end

# Whether an LBLᴴ factorization's inertia is certified for A: by the bound
# with L's comparison matrix (`_inertiaCertificate`), O(N²), and where that
# fails, the same with L⁻¹ formed (O(N³/3)), which the comparison matrix
# overestimates by orders where L is dense (developer notes §6, "Certified
# counts").
_certified(A::AbstractMatrix, F::_LBLtFactors)::Bool =
    _inertiaCertificate(A, F) <= 1 / 2 ||
    _inertiaCertificate(A, F; inverse = true) <= 1 / 2

# A certified count.
_Count(value::Integer)::_Count = _Count(value, value, value)

# The count from i₋(B) and the rest of Haynsworth's formula, `offset` =
# #{i ∈ S̄: dᵢ < σ} − i₊(Λ): A's count, or a block plan's border's term of
# it, which can be negative (`_borderedShift`).
_offsetCount(negativeB::_Count, offset::Integer)::_Count =
    _Count(negativeB.value + offset, negativeB.low + offset,
           negativeB.high + offset)

# Counts add (a block plan's chunks and its border), and a chunk's counts in
# complex dimensions count twice.
Base.:+(a::_Count, b::_Count)::_Count =
    _Count(a.value + b.value, a.low + b.low, a.high + b.high)
Base.:*(k::Integer, c::_Count)::_Count =
    _Count(k * c.value, k * c.low, k * c.high)

# Whether a count certainly finds no eigenvalue below its shift, whether it
# certainly finds some, and whether it is certified exactly; the count where
# it is, nothing where it is not.
_noneBelow(c::_Count)::Bool = c.high <= 0
_someBelow(c::_Count)::Bool = c.low >= 1
_isCertain(c::_Count)::Bool = c.low == c.high
_certainValue(c::_Count)::Union{Int, Nothing} =
    _isCertain(c) ? c.value : nothing

_inertiaCount(compressed::_Compressed, σ::Real, threshold::Real,
              workspace::Workspace = Workspace(); pivot::Real = 0)::_Count =
    _inertiaCount(compressed, _borderedSystem(compressed, σ, threshold,
                                              workspace; forSolving = false,
                                              pivot))

# Solve (A − σI) X = rhs (offsets = false), or the stationarity system with
# the groups' offsets β (offsets = true, solve(q)), through the bordered
# system of the shift, into X (which must not alias rhs; element type that of
# rhs and the factored part promoted), with the factored correction formed in
# workspace storage. Throws SingularException when the small system is
# singular.
function _borderedSolve!(X::AbstractMatrix, compressed::_Compressed,
                         system::_BorderedSystem, rhs::AbstractMatrix,
                         offsets::Bool, workspace::Workspace)::AbstractMatrix
    (; layout, groups, Λhost) = compressed
    (; inverseDiagonal, S, B) = system
    m, p = length(S), length(Λhost)
    rhs = _lessRemainder(rhs, compressed, offsets, workspace)
    X .= inverseDiagonal .* rhs              # (D_S̄ − σ)⁻¹ rhs_S̄, zero on S
    m + p == 0 && return X
    smallRhs = zeros(promote_type(eltype(rhs), eltype(B)), m + p, size(rhs, 2))
    m > 0 && (smallRhs[1:m, :] .= Array(rhs[S, :]))
    for group in groups
        top = _measure(layout, group, X)
        offsets && (top .+= group.β)
        smallRhs[m .+ group.columns, :] .= .-Array(top)
    end
    solution = _smallSolve(system, smallRhs)
    if p > 0
        correction = _scratch(workspace, :factorTimes, X,
                              promote_type(eltype(compressed.prototype),
                                           eltype(solution)), size(X)...)
        X .= X .- inverseDiagonal .*
                  _factorTimes!(correction, compressed, solution[m+1:m+p, :])
    end
    m > 0 && (view(X, S, :) .+= _onDeviceOf(rhs, solution[1:m, :]))
    return X
end

# B⁻¹·rhs for the small matrix B of a bordered or coupled system, through
# its equilibration. The first call factors B and the system keeps the
# factorization, so that a system is factored once however many right-hand
# sides it solves: the refinement steps of a solve, the fields, and for a
# Lagrangian's slot the Hessian's columns and products (developer notes §6).
# A right-hand side of another element type than B's is solved as before,
# with `solveLU`'s promotion of both. Throws SingularException when B is
# singular.
function _smallSolve(system::Union{_BorderedSystem, _CoupledSystem},
                     rhs::AbstractMatrix)::Matrix
    (; B, equilibration, factorization) = system
    scaled = equilibration .* rhs
    eltype(scaled) === eltype(B) ||
        return equilibration .* solveLU(B, scaled)
    F = factorization[]
    F === nothing && (F = factorization[] = factorLU(B))
    return equilibration .* solveLU(F, scaled)
end

# The place of a system's factorization before its first solve.
_noFactorization()::Base.RefValue{Union{Nothing, LUFactorization}} =
    Ref{Union{Nothing, LUFactorization}}(nothing)

# The right-hand side of the stationarity system (`offsets`): rhs less the
# linear part of the columns the compression removed (`_reduceGroup`), in
# workspace storage; rhs itself otherwise.
function _lessRemainder(rhs::AbstractMatrix, compressed::_Compressed,
                        offsets::Bool, workspace::Workspace)::AbstractMatrix
    (offsets && compressed.remainder !== nothing) || return rhs
    out = _scratch(workspace, :lessRemainder, rhs,
                   promote_type(eltype(rhs), eltype(compressed.remainder)),
                   size(rhs)...)
    out .= rhs .- compressed.remainder
    return out
end

# T⁻ᴴX, TX and TᴴX of the factor basis of P − σ = T D_T Tᴴ, into new
# arrays, for the Lanczos congruence and `_diagonalEigen` (the solves map
# through `_transform!` into workspace storage).
_applyTInverseAdjoint(factor::_PointwiseFactor, q, Z)::AbstractVecOrMat =
    _transform(factor, q.pointwise, Z, :inverseAdjoint)
_applyT(factor::_PointwiseFactor, q, Z)::AbstractVecOrMat =
    _transform(factor, q.pointwise, Z, :multiply)
_applyTAdjoint(factor::_PointwiseFactor, q, X)::AbstractVecOrMat =
    _transform(factor, q.pointwise, X, :adjoint)
