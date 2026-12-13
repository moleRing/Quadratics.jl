# The pure-Julia pipeline: plain loops for any element type, in particular
# the high-precision tiers Double64 and BigFloat (developer notes §8). It
# deliberately uses neither faer nor LinearAlgebra's factorizations, so that
# it is an independent reference for testing: each routine is the textbook
# algorithm, written for clarity over speed.

function multiply!(::JuliaBackend, C::AbstractVecOrMat, A::AbstractVecOrMat,
                   B::AbstractVecOrMat, α::Real, β::Real)::AbstractVecOrMat
    _checkProduct(C, A, B)
    A, B = _unaliased(C, A, B)
    T = eltype(C)
    for j in 1:size(C, 2), i in 1:size(C, 1)
        s = zero(T)
        for l in 1:size(A, 2)
            s += A[i, l] * B[l, j]
        end
        C[i, j] = iszero(β) ? α * s : α * s + β * C[i, j]
    end
    return C
end

function innerProduct(::JuliaBackend, a::AbstractArray,
                      b::AbstractArray)::Number
    _checkSameSize(a, b)
    s = zero(promote_type(eltype(a), eltype(b)))
    for (x, y) in zip(a, b)
        s += conj(x) * y
    end
    return s
end

# LU with partial pivoting, in the promoted element type of A and B.
function solveLU(::JuliaBackend, A::AbstractMatrix,
                 B::AbstractVecOrMat)::AbstractVecOrMat
    _checkSquare(A)
    _checkRightHandSide(A, B)
    T = promote_type(eltype(A), eltype(B))
    return solveLU(factorLU(JuliaBackend(), eltype(A) === T ? A : Matrix{T}(A)),
                   B)
end

# At step k, swap the row with the largest entry in column k (on and below
# the diagonal) to the pivot position, then eliminate, each row's multiplier
# kept in place of the entry it removes. The pivots are the rows swapped,
# and the multipliers stay in the rows they were formed in: a solve replays
# the steps on its right-hand side (`_substitute!`).
function factorLU(::JuliaBackend, A::AbstractMatrix)::LUFactorization
    n = _checkSquare(A)
    M = copyto!(Matrix{eltype(A)}(undef, n, n), A)
    pivots = collect(1:n)
    for k in 1:n
        p = k - 1 + argmax([abs(M[i, k]) for i in k:n])
        iszero(M[p, k]) && return LUFactorization(JuliaBackend(), M, pivots, k)
        pivots[k] = p
        if p != k
            for j in k:n
                M[k, j], M[p, j] = M[p, j], M[k, j]
            end
        end
        for i in k+1:n
            factor = M[i, k] / M[k, k]
            M[i, k] = factor
            for j in k+1:n
                M[i, j] -= factor * M[k, j]
            end
        end
    end
    return LUFactorization(JuliaBackend(), M, pivots, 0)
end

function _substitute!(::JuliaBackend, F::LUFactorization,
                      X::AbstractVecOrMat)::AbstractVecOrMat
    M, n = F.factors, size(F.factors, 1)
    for k in 1:n                                     # the elimination's steps
        p = F.pivots[k]
        if p != k
            for j in 1:size(X, 2)
                X[k, j], X[p, j] = X[p, j], X[k, j]
            end
        end
        for i in k+1:n, j in 1:size(X, 2)
            X[i, j] -= M[i, k] * X[k, j]
        end
    end
    for j in 1:size(X, 2), i in n:-1:1               # back substitution
        s = X[i, j]
        for l in i+1:n
            s -= M[i, l] * X[l, j]
        end
        X[i, j] = s / M[i, i]
    end
    # A solution that is not finite is a singular system, as faer's and
    # LAPACK's substitutions say (the docstring of solveLU).
    all(isfinite, X) || throw(SingularException(0))
    return X
end

# Cholesky A = LLᴴ from the lower triangle, then forward and back
# substitution.
function choleskySolve(::JuliaBackend, A::AbstractMatrix,
                       B::AbstractVecOrMat)::AbstractVecOrMat
    n = _checkSquare(A)
    _checkRightHandSide(A, B)
    T = promote_type(eltype(A), eltype(B))
    L = zeros(T, n, n)
    for j in 1:n
        d = real(A[j, j])
        for l in 1:j-1
            d -= abs2(L[j, l])
        end
        d > 0 || throw(PosDefException(j))
        L[j, j] = sqrt(d)
        for i in j+1:n
            s = T(A[i, j])
            for l in 1:j-1
                s -= L[i, l] * conj(L[j, l])
            end
            L[i, j] = s / L[j, j]
        end
    end
    X = Array{T}(B)
    for j in 1:size(X, 2)
        for i in 1:n                                 # L y = b
            s = X[i, j]
            for l in 1:i-1
                s -= L[i, l] * X[l, j]
            end
            X[i, j] = s / L[i, i]
        end
        for i in n:-1:1                              # Lᴴ x = y
            s = X[i, j]
            for l in i+1:n
                s -= conj(L[l, i]) * X[l, j]
            end
            X[i, j] = s / conj(L[i, i])
        end
    end
    return X
end

"""
Cyclic Jacobi method for a Hermitian matrix (lower triangle read).

Each rotation zeroes one off-diagonal pair (p, q). The pair's phase
`e = cis(angle(a_pq))` is removed first, which reduces the 2 × 2 block to a
real symmetric one; that block is diagonalized by the rotation with
`t = tan θ` the smaller root of `t² + 2τt − 1 = 0`,
`τ = (a_qq − a_pp) / (2|a_pq|)`. The combined unitary is
`J = [c s; −s·ē c·ē]` on coordinates (p, q).

A pair is skipped when it is negligible relative to its diagonal,
`|a_pq| ≤ eps · √|a_pp a_qq|` (Demmel and Veselić's criterion, which keeps
small eigenvalues accurate relative to their own size), or when it is so
small that rotating on it would only add rounding error. The phase is
computed with `cis(angle(·))` so that it has unit modulus even for subnormal
entries. Sweeps stop when one makes no rotation.
"""
function hermitianEigen(::JuliaBackend, A::AbstractMatrix;
                        maxSweeps::Integer = 100)::Tuple{Vector, Matrix}
    n = _checkSquare(A)
    H = _hermitianFromLower(A)
    V = Matrix{eltype(H)}(I, n, n)
    _jacobi!(H, V, maxSweeps)
    values = [real(H[i, i]) for i in 1:n]
    order = sortperm(values)
    return values[order], V[:, order]
end

# The eigenvalues alone: the same sweeps without accumulating V, so that
# they are `hermitianEigen`'s bit for bit.
function hermitianEigenvalues(::JuliaBackend, A::AbstractMatrix;
                              maxSweeps::Integer = 100)::Vector
    n = _checkSquare(A)
    H = _hermitianFromLower(A)
    _jacobi!(H, nothing, maxSweeps)
    return sort!([real(H[i, i]) for i in 1:n])
end

# The cyclic Jacobi sweeps of `hermitianEigen` (its docstring) on H in place,
# with the rotations accumulated into V unless V is nothing, until a sweep
# makes no rotation.
function _jacobi!(H::AbstractMatrix, V::Union{Nothing, AbstractMatrix},
                  maxSweeps::Integer)::Nothing
    n = size(H, 1)
    T = eltype(H)
    RealT = real(T)
    tiny = floatmin(RealT) / eps(RealT)       # below this, a rotation is noise
    converged = false
    for sweep in 1:maxSweeps
        rotated = false
        for p in 1:n-1, q in p+1:n
            magnitude = abs(H[p, q])
            # √(|a_pp||a_qq|), from the factors where the product overflows
            # (an infinite threshold would skip every pair).
            diagonals = abs(real(H[p, p])) * abs(real(H[q, q]))
            scale = isfinite(diagonals) ? sqrt(diagonals) :
                    sqrt(abs(real(H[p, p]))) * sqrt(abs(real(H[q, q])))
            if magnitude <= eps(RealT) * scale || magnitude < tiny
                continue
            end
            rotated = true
            e = _unitPhase(H[p, q])                  # ±1 when real
            τ = (real(H[q, q]) - real(H[p, p])) / (2 * magnitude)
            t = abs(τ) > inv(sqrt(eps(RealT))) ? inv(2τ) :
                (τ >= 0 ? one(RealT) : -one(RealT)) /
                (abs(τ) + sqrt(1 + τ^2))
            c = inv(sqrt(1 + t^2))
            s = t * c
            J11, J12, J21, J22 = T(c), T(s), -s * conj(e), c * conj(e)
            for k in 1:n                             # columns p, q of H and V
                hp, hq = H[k, p], H[k, q]
                H[k, p], H[k, q] = hp * J11 + hq * J21, hp * J12 + hq * J22
                V === nothing && continue
                vp, vq = V[k, p], V[k, q]
                V[k, p], V[k, q] = vp * J11 + vq * J21, vp * J12 + vq * J22
            end
            for k in 1:n                             # rows p, q of H
                hp, hq = H[p, k], H[q, k]
                H[p, k], H[q, k] = conj(J11) * hp + conj(J21) * hq,
                                   conj(J12) * hp + conj(J22) * hq
            end
            H[p, q] = H[q, p] = zero(T)
            H[p, p], H[q, q] = real(H[p, p]), real(H[q, q])
        end
        if !rotated
            converged = true
            break
        end
    end
    converged || error(
        "the Jacobi eigenvalue method did not converge in $maxSweeps sweeps")
    return nothing
end

# Bunch–Kaufman with partial pivoting (Bunch and Kaufman 1977), eliminating
# in place on a full copy of the Hermitian matrix that the lower triangle of
# A describes. At step k, with γ = maxᵢ₍ᵢ>ₖ₎ |aᵢₖ| attained at row r, γᵣ the
# largest |aᵣⱼ| off the diagonal of row r in the active part, and
# α = (1 + √17)/8, the pivot is
#   - aₖₖ (1 × 1) if |aₖₖ| ≥ αγ, or if |aₖₖ|γᵣ ≥ αγ²;
#   - aᵣᵣ (1 × 1, k and r swapped) if |aᵣᵣ| ≥ αγᵣ;
#   - [aₖₖ aₖᵣ; aᵣₖ aᵣᵣ] (2 × 2, k + 1 and r swapped) otherwise,
# which bounds the growth of the entries per step; a 2 × 2 pivot has
# determinant below −(1 − α²)γ², so one eigenvalue of each sign. Each step
# forms the lower triangle of the Schur complement and mirrors it. A swap
# exchanges whole rows and columns, the multipliers already formed included,
# so the factors are those of PAPᵀ = LBLᴴ for the product P of the swaps in
# their order: B's diagonal on the diagonal and its subdiagonal apart, L's
# multipliers below the diagonal (a 1 × 1 pivot's divided by it after the
# update they take part in, which the elimination's arithmetic, and so the
# inertia, does not see), and for each row j the row it was swapped with
# when it was the pivot's (`exchanges[j]`, j itself for none).
function _factorLBLt(::JuliaBackend, A::AbstractMatrix;
                     rook::Bool = false)::_LBLtFactorization
    rook && throw(ArgumentError(
        "the reference pipeline's LBLᴴ pivots by Bunch–Kaufman's partial " *
        "pivoting only"))
    n = _checkSquare(A)
    H = _hermitianFromLower(A)
    T, RealT = eltype(H), real(eltype(H))
    α = _bunchKaufmanα(RealT)
    d, s = zeros(RealT, n), zeros(T, n)      # the diagonal and subdiagonal of B
    exchanges = collect(1:n)
    k = 1
    while k <= n
        γ, r = zero(RealT), k
        for i in k+1:n
            abs(H[i, k]) > γ && ((γ, r) = (abs(H[i, k]), i))
        end
        step = 1
        if abs(real(H[k, k])) < α * γ
            γᵣ = maximum(j -> j == r ? zero(RealT) : abs(H[r, j]), k:n)
            if abs(real(H[k, k])) * γᵣ < α * γ^2
                if abs(real(H[r, r])) >= α * γᵣ
                    _swapRowsColumns!(H, k, r)
                    exchanges[k] = r
                else
                    _swapRowsColumns!(H, k + 1, r)
                    exchanges[k+1] = r
                    step = 2
                end
            end
        end
        if step == 1           # a 1 × 1 pivot p: Hᵢⱼ −= Hᵢₖ conj(Hⱼₖ)/p
            p = d[k] = real(H[k, k])
            if !iszero(p)      # (a zero pivot has a zero column)
                for j in k+1:n, i in j:n
                    H[i, j] -= H[i, k] * conj(H[j, k]) / p
                end
                for i in k+1:n
                    H[i, k] /= p
                end
            end
        else                   # a 2 × 2 pivot P = [a conj(b); b c]
            a, c, b = real(H[k, k]), real(H[k+1, k+1]), H[k+1, k]
            d[k], d[k+1], s[k] = a, c, b
            det = a * c - abs2(b)
            # The multipliers [lᵢ₁ lᵢ₂] = [Hᵢₖ Hᵢ,ₖ₊₁] P⁻¹.
            for i in k+2:n
                w₁, w₂ = H[i, k], H[i, k+1]
                H[i, k], H[i, k+1] = (w₁ * c - w₂ * b) / det,
                                     (w₂ * a - w₁ * conj(b)) / det
            end
            # Hᵢⱼ −= lᵢ₁ conj(Hⱼₖ) + lᵢ₂ conj(Hⱼ,ₖ₊₁), the conjugates of
            # the columns before the multipliers replaced them, which rows k
            # and k + 1 hold.
            for j in k+2:n, i in j:n
                H[i, j] -= H[i, k] * H[k, j] + H[i, k+1] * H[k+1, j]
            end
        end
        # The Schur complement's upper triangle, the mirror of the lower one
        # just formed: the active part stays exactly Hermitian, so that the
        # rows the next 2 × 2 pivot reads are its columns conjugated. (The
        # triangles had been updated apart, which a 1 × 1 pivot does
        # symmetrically, Hᵢₖconj(Hⱼₖ) being the conjugate of Hⱼₖconj(Hᵢₖ)
        # bit for bit, and a 2 × 2 pivot does not: they drifted apart, and
        # the drift compounded through the next 2 × 2 pivots, to 10⁴ε at
        # n = 150; developer notes §8.)
        for j in k+step:n
            H[j, j] = real(H[j, j])
            for i in j+1:n
                H[j, i] = conj(H[i, j])
            end
        end
        k += step
    end
    inertia, info = _blockInertia(d, s)
    return _LBLtFactorization(JuliaBackend(), H, (d, s, exchanges), inertia,
                              info)
end

# X ← PᵀL⁻ᴴB⁻¹L⁻¹PX with the factors of `_factorLBLt`: the swaps in the
# elimination's order, the multipliers block column by block column, each
# block of B by its inverse (a 2 × 2 block [a conj(b); b c] by
# [c −conj(b); −b a]/(ac − |b|²)), Lᴴ's back substitution, and the swaps
# undone in reverse.
function _substituteLBLt!(::JuliaBackend, F::_LBLtFactorization,
                          X::AbstractVecOrMat)::AbstractVecOrMat
    M = F.factors
    d, s, exchanges = F.pivots
    n, m = size(M, 1), size(X, 2)
    # The blocks of B: (first row, order).
    blocks = Tuple{Int, Int}[]
    k = 1
    while k <= n
        order = k < n && !iszero(s[k]) ? 2 : 1
        push!(blocks, (k, order))
        k += order
    end
    for j in 1:n
        exchanges[j] == j || _swapRows!(X, j, exchanges[j])
    end
    for (k, order) in blocks, c in 1:m, i in k+order:n          # L⁻¹
        for t in k:k+order-1
            X[i, c] -= M[i, t] * X[t, c]
        end
    end
    for (k, order) in blocks, c in 1:m                          # B⁻¹
        if order == 1
            X[k, c] /= d[k]
        else
            a, b, e = d[k], s[k], d[k+1]
            det = a * e - abs2(b)
            x₁, x₂ = X[k, c], X[k+1, c]
            X[k, c], X[k+1, c] = (e * x₁ - conj(b) * x₂) / det,
                                 (a * x₂ - b * x₁) / det
        end
    end
    for (k, order) in Iterators.reverse(blocks), c in 1:m       # L⁻ᴴ
        for t in k:k+order-1, i in k+order:n
            X[t, c] -= conj(M[i, t]) * X[i, c]
        end
    end
    for j in n:-1:1
        exchanges[j] == j || _swapRows!(X, j, exchanges[j])
    end
    return X
end

# =============================================================================
# Helpers
# =============================================================================

# Swap rows i and j of a vector or matrix.
function _swapRows!(X::AbstractVecOrMat, i::Integer,
                    j::Integer)::AbstractVecOrMat
    for c in axes(X, 2)
        X[i, c], X[j, c] = X[j, c], X[i, c]
    end
    return X
end

# Swap rows and columns i and j of a matrix in full storage.
function _swapRowsColumns!(H, i, j)::AbstractMatrix
    i == j && return H
    for col in axes(H, 2)
        H[i, col], H[j, col] = H[j, col], H[i, col]
    end
    for row in axes(H, 1)
        H[row, i], H[row, j] = H[row, j], H[row, i]
    end
    return H
end
