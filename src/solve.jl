# Solving with A and checking its definiteness (developer notes §6 for the
# direct methods, §7 for the iterative ones). The types are in src/types.jl.
#
# For a quadratic q(x) = c + 2 Re(bᴴx) − xᴴAx with A = D + Ξ + UCUᴴ:
#
#   solve(q)           the stationary point x⊛ = A⁻¹(b − UCβ), the maximizer
#                      of q when A ≻ 0;
#   solve(q, W)        A⁻¹W, the fields yₖ = A⁻¹wₖ of the wall sources wₖ;
#   definiteCheck(q)   the minimum eigenvalue of A and its eigenvector (q is
#                      concave exactly when A ⪰ 0; the eigenvector is the
#                      wall direction, the candidate wall source).
#
# Each has direct methods, which use the structure of A and are the ground
# truth, and iterative methods, which touch A only through `applyA!` and so
# carry over to rule parts. Methods and their tolerances are explicit
# arguments, and every result carries its certificates. Throughout, ‖A‖
# means `normBound(q)`.
#
# With couplings, the direct methods work in the factor basis of the
# pointwise part P = D + Ξ: for each shift σ they need, they factor
# P − σ = T D_T Tᴴ (src/pointwise.jl), and in z = Tᴴx the quadratic is again
# diagonal plus factored, with D_T for D − σ and T⁻¹E_gU_g for U_g on the
# closure of supp(g), so everything below applies to it unchanged. Results
# map back by x = T⁻ᴴz, and the certificates are computed on the raw q in x.
# The iterative methods stay in x and use the factorization only in their
# preconditioners.
#
# Everything of size n stays on the device and is handled with broadcasts,
# reductions, gathers and products. What goes to the host is small: the r × r
# cores, the bordered systems of order |S| + r, the projected matrices of
# Rayleigh–Ritz, and one scalar per column.

# =============================================================================
# Entry points
# =============================================================================

"""
    solve(q; method = DirectSolve(eltype(q)), workspace = Workspace(),
          deflation = nothing, plan = nothing)
    solve(q, W; method, workspace, deflation, plan)

`solve(q)` is the stationary point x⊛ = A⁻¹(b − UCβ) of q, its maximizer when
A ≻ 0; `solve(q, W)` is A⁻¹W, the fields yₖ = A⁻¹wₖ of the wall sources wₖ,
the columns of `W` (a vector or a matrix). Returns a [`SolveResult`](@ref),
the solution with its certificates; `q` is not modified. See
[`DirectSolve`](@ref) and [`ConjugateGradient`](@ref); pass a
[`Workspace`](@ref) to reuse storage across calls. The solution lives on the
quadratic's device, and a `W` elsewhere is copied there, with a warning.
`solve` is [`solve!`](@ref) into new arrays.

`deflation`, a vector or an n × k matrix, names directions for
[`ConjugateGradient`](@ref) to deflate besides its stiff columns: the
near-null space of A, such as the fields of the wall sources at a nearby
point (developer notes §7). It changes how fast the iteration converges, not
what it converges to, except that a direction of negative curvature among
them ends the solve as the iteration's own would; the direct methods ignore
it. One elsewhere than the quadratic is copied there, with a warning.

`plan`, a [`BlockPlan`](@ref) of q's structure ([`blockPlan`](@ref)), says
how the direct methods split q's blocks into chunks; a call without one
makes one. The iterative methods ignore it.
"""
function solve(q::Quadratic; method::SolveMethod = DirectSolve(eltype(q)),
               workspace::Workspace = Workspace(),
               deflation::Union{Nothing, AbstractVecOrMat} = nothing,
               plan::Union{Nothing, BlockPlan} = nothing)::SolveResult
    _checkRules(q, "solve")
    deflation = _checkDeflation(q, deflation, "solve")
    return _solve!(method, q, similar(_prototype(q), eltype(q), q.n),
                   nothing, workspace; deflation, plan)
end

function solve(q::Quadratic, W::AbstractVecOrMat;
               method::SolveMethod = DirectSolve(eltype(q)),
               workspace::Workspace = Workspace(),
               deflation::Union{Nothing, AbstractVecOrMat} = nothing,
               plan::Union{Nothing, BlockPlan} = nothing)::SolveResult
    _checkRules(q, "solve")
    size(W, 1) == q.n || throw(DimensionMismatch(
        "W has $(size(W, 1)) rows; expected n = $(q.n)"))
    W = _matchDevice(_deviceArray(q), W, "solve", "W")
    deflation = _checkDeflation(q, deflation, "solve")
    return _solve!(method, q,
                   similar(W, promote_type(eltype(q), eltype(W)), size(W)),
                   W, workspace; deflation, plan)
end

"""
    solve!(x, q; method = DirectSolve(eltype(q)), workspace = Workspace(),
           deflation = nothing, plan = nothing)
    solve!(Y, q, W; method, workspace, deflation, plan)
    solve!(x, Y, q, W; method, workspace, deflation, plan)

[`solve`](@ref) into the caller's arrays: `solve!(x, q)` writes x⊛ into the
vector `x` and `solve!(Y, q, W)` writes A⁻¹W into `Y`, of the shape of `W`,
each returning its [`SolveResult`](@ref); `solve!(x, Y, q, W)` does both from
one setup and returns the pair `(stationary, fields)`. The `x` of every
result is the caller's array, and the results are bit for bit those of
`solve(q)` and `solve(q, W)`.

The combined call builds once what both solves need: for the direct solve,
the compression, the factorization of the pointwise part, the partition, the
bordered system and the counts (so the two results share `negativeCount`,
the status and `factorizationError`), each right-hand side keeping its own
refinement; for conjugate gradients, the preconditioner and its
factorization, the two solves running one after the other.

The arrays must have the solution's element type, `eltype(q)` for x⊛ and
`promote_type(eltype(q), eltype(W))` for the fields, and share no memory
with each other, with `W`, or with the linear part or the diagonal of `q`.
They should live on the quadratic's device: an array elsewhere receives a
copy of the solution, formed there, with a warning.
"""
function solve!(x::AbstractVector, q::Quadratic;
                method::SolveMethod = DirectSolve(eltype(q)),
                workspace::Workspace = Workspace(),
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                plan::Union{Nothing, BlockPlan} = nothing)::SolveResult
    _checkRules(q, "solve!")
    _checkSolution(q, x, nothing, "x")
    _checkUnaliased(q, nothing, x)
    deflation = _checkDeflation(q, deflation, "solve!")
    return _intoCallerArrays(q, "solve!", x) do X
        _solve!(method, q, X, nothing, workspace; deflation, plan)
    end
end

function solve!(Y::AbstractVecOrMat, q::Quadratic, W::AbstractVecOrMat;
                method::SolveMethod = DirectSolve(eltype(q)),
                workspace::Workspace = Workspace(),
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                plan::Union{Nothing, BlockPlan} = nothing)::SolveResult
    _checkRules(q, "solve!")
    _checkSolution(q, Y, W, "Y")
    _checkUnaliased(q, W, Y)
    W = _matchDevice(_deviceArray(q), W, "solve!", "W")
    deflation = _checkDeflation(q, deflation, "solve!")
    return _intoCallerArrays(q, "solve!", Y) do X
        _solve!(method, q, X, W, workspace; deflation, plan)
    end
end

function solve!(x::AbstractVector, Y::AbstractVecOrMat, q::Quadratic,
                W::AbstractVecOrMat;
                method::SolveMethod = DirectSolve(eltype(q)),
                workspace::Workspace = Workspace(),
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                plan::Union{Nothing, BlockPlan} = nothing
                )::Tuple{SolveResult, SolveResult}
    _checkRules(q, "solve!")
    _checkSolution(q, x, nothing, "x")
    _checkSolution(q, Y, W, "Y")
    _checkUnaliased(q, W, x, Y)
    W = _matchDevice(_deviceArray(q), W, "solve!", "W")
    deflation = _checkDeflation(q, deflation, "solve!")
    return _intoCallerArrays(q, "solve!", x, Y) do X, Z
        _solveBoth!(method, q, X, Z, W, workspace; deflation, plan)
    end
end

"""
    definiteCheck(q; method = DirectEigen(eltype(q)), warmStart = nothing,
                  rng = Xoshiro(0), workspace = Workspace(), plan = nothing)

The minimum eigenvalue of A and a unit eigenvector, with the convention that
a positive definite A has positive eigenvalues (q is concave exactly when
A ⪰ 0). The eigenvector is the wall direction, the candidate wall source.
Returns an [`EigenResult`](@ref); see [`DirectEigen`](@ref),
[`PreconditionedLanczos`](@ref) and [`InertiaCount`](@ref).

`warmStart` is a vector or a block of vectors (e.g. `[x⊛ Y]`) that the
iterative method starts from, filled up with random vectors from `rng` to the
block size (a larger block is first reduced by Rayleigh–Ritz); the direct
method starts inverse iteration from a random vector and ignores it. A
[`Workspace`](@ref) reuses storage across calls. The eigenvector lives on the
quadratic's device, and a warm start elsewhere is copied there, with a
warning. `plan`, a [`BlockPlan`](@ref) of q's structure, says how the
direct methods ([`DirectEigen`](@ref), [`InertiaCount`](@ref)) split q's
blocks into chunks; a call without one makes one, and the other methods
ignore it.
"""
function definiteCheck(q::Quadratic;
                       method::EigenMethod = DirectEigen(eltype(q)),
                       warmStart = nothing, rng::AbstractRNG = Xoshiro(0),
                       workspace::Workspace = Workspace(),
                       plan::Union{Nothing, BlockPlan} = nothing
                       )::EigenResult
    return _checkedDefiniteCheck(q, method, warmStart, rng, workspace, nothing;
                                 plan)
end

"""
    definiteCheck!(w, q; method = DirectEigen(eltype(q)), warmStart = nothing,
                   rng = Xoshiro(0), workspace = Workspace(), plan = nothing)

[`definiteCheck`](@ref) with the unit eigenvector written into the caller's
vector `w`, of length n and element type `eltype(q)`, and returned as the
result's `w`; the result is otherwise that of `definiteCheck`, bit for bit.
`w` may be part of the warm start, which is read first. On another device
than the quadratic, `w` receives a copy, with a warning.
"""
function definiteCheck!(w::AbstractVector, q::Quadratic;
                        method::EigenMethod = DirectEigen(eltype(q)),
                        warmStart = nothing, rng::AbstractRNG = Xoshiro(0),
                        workspace::Workspace = Workspace(),
                        plan::Union{Nothing, BlockPlan} = nothing
                        )::EigenResult
    return _definiteCheckInto!(w, q, method, warmStart, rng, workspace,
                               nothing; plan)
end

# =============================================================================
# Methods: options and defaults
# =============================================================================

"""
    DirectSolve(T = Float64; smallDiagonal, coreTolerance, singularTolerance,
                refinementSteps, pointwise, statusCounts)

The direct solve (developer notes §6). The core C is compressed to an
invertible diagonal Λ₊; the coordinates whose diagonal entry is not small are
eliminated through D (Woodbury), and the rest stay, with the core, in one
small Hermitian system, the bordered system, which also gives the inertia of
A (Haynsworth), so the result reports how many eigenvalues of A are negative.

The defaults scale with the precision of the element type `T` (`solve(q)`
uses `DirectSolve(eltype(q))`); ε is `eps(real(T))`. The tolerances are
relative to the diagonal scale d_max = max|dᵢ| = ‖D‖ (‖A‖ when D is zero or
absent), not to ‖A‖: the factored part can dominate ‖A‖ by many orders of
magnitude without making the structured solve any less accurate, and a
threshold relative to ‖A‖ would then move every coordinate into the small
system.

- `smallDiagonal = √ε`: coordinates with |dᵢ| ≤ smallDiagonal·d_max form the
  small set S and join the bordered system instead of being divided by.
  Eliminating through a small dᵢ amplifies rounding by up to d_max/|dᵢ|, which
  the threshold caps at 1/smallDiagonal and one refinement step removes. The
  cost is O(n r²) and a dense solve of order |S| + r; `smallDiagonal = Inf`
  keeps every coordinate in the system, the dense bordered solve, as a
  reference.
- `coreTolerance = 100ε`: the compression's resolution. Columns of a group
  that are parallel to within coreTolerance collapse into one, and in each
  connected component of a group's core a value, or an entry formed while
  factoring it, at or below coreTolerance times the magnitude of the terms
  it was formed from is zero to its rounding and dropped. Every decision is
  relative to the component it is about, never to ‖C‖, since a component's
  small values decide λ_min when D is as small. `weightedSum` keeps the
  columns of zero-weight terms, so C can be singular; dropping its null
  space is exact.
- `singularTolerance = 100ε`: A counts as singular when it has an eigenvalue
  in [−singularTolerance·d_max, singularTolerance·d_max), decided by inertia
  counts.
- `refinementSteps = 1`: at most this many steps of iterative refinement,
  taken only while the residual is above ε. Each computes the errors
  e = rhs − Ax from the parts of q (the factored form, so that β is never
  expanded), solves for a correction with the same system, and keeps it in
  the columns whose residual it reduces.
- `pointwise = PointwiseFactorization()`: with couplings, the solve runs in
  the factor basis of P − σ = T D_T Tᴴ, with D_T in place of D − σ and d_max
  bounded by ‖D + Ξ‖ (row sums). It factors at σ = 0 for the solve and the
  count of negative eigenvalues, and once more at ∓singularTolerance·d_max
  for the status; the errors, the residual and the refinement use the raw q
  in x, so they cover any error in T.
- `statusCounts = true`: decide the status by one more count, at
  −singularTolerance·d_max when the count at zero finds a negative
  eigenvalue and at +singularTolerance·d_max otherwise. With `false` the
  solve keeps only its count at zero, `negativeCount`, which comes from the
  systems it solves, and skips the count that classifies the status (one
  more bordered system, or one more factorization of the pointwise part where
  it has components larger than pairs). The status is then `:converged`, or
  `:singular` for a breakdown,
  and, as for conjugate gradients, certifies nothing about definiteness. x is
  bit for bit the same either way. This is the solve of a dual loop that
  checks definiteness only when it asks for it ([`InertiaCount`](@ref) gives
  the classification on its own).
- `ruleTolerance = √ε`, `ruleIterations = 1000`, `ruleRefinementSteps = 10`:
  with rule parts (developer notes §11) the package side is eliminated
  exactly and each rule block solved with its own factorization; a rule
  without one ([`hasRuleFactorization`](@ref)) is solved instead by MINRES
  preconditioned with its [`rulePreconditioner`](@ref), to `ruleTolerance`
  relative in the preconditioner's norm in at most `ruleIterations`
  iterations, inside up to `ruleRefinementSteps` steps of refinement on the
  true residual. Such a solve has no counts: `negativeCount` is `nothing` and
  the status is `:converged` once the residual is at most `ruleTolerance`,
  `:maxIterations` otherwise.

The elimination is accurate unless the right-hand side forces cancellation
between D⁻¹rhs and the factored correction: a right-hand side along a
dominant factored direction of a graded problem can lose digits, which the
reported `residual` shows and `smallDiagonal = Inf` avoids.
"""
DirectSolve(T::Type{<:Number} = Float64; smallDiagonal = sqrt(eps(real(T))),
            coreTolerance = 100 * eps(real(T)),
            singularTolerance = 100 * eps(real(T)), refinementSteps = 1,
            pointwise = PointwiseFactorization(),
            statusCounts = true, ruleTolerance = sqrt(eps(real(T))),
            ruleIterations = 1000, ruleRefinementSteps = 10)::DirectSolve =
    DirectSolve(smallDiagonal, coreTolerance, singularTolerance,
                refinementSteps, pointwise, statusCounts, ruleTolerance,
                ruleIterations, ruleRefinementSteps)

"""
    ConjugateGradient(T = Float64; tolerance, maxIterations,
                      curvatureTolerance, preconditioner, pointwise,
                      stiffness, coreTolerance)

Preconditioned conjugate gradients on A x = rhs, each column of the
right-hand side run independently, with one product with A for all columns
per iteration (developer notes §7). Three outcomes, not two:

- `:converged`: ‖Ax − rhs‖ ≤ tolerance·‖rhs‖ in every column. Conjugate
  gradients can converge on an indefinite A, so this is **not** a certificate
  of definiteness; use [`definiteCheck`](@ref) for that.
- `:negativeCurvature`: a search direction p with
  pᴴAp < −curvatureTolerance·‖A‖·‖p‖², which proves that A is not positive
  definite; p, normalized, is returned as `direction`: a candidate wall
  source, found for free. The solve stops there.
- `:unresolvedCurvature`: a direction with |pᴴAp| ≤ curvatureTolerance·‖A‖·
  ‖p‖², zero to the products' rounding: it proves nothing either way, and no
  direction is returned. The solve stops there; with stiff factored columns
  that are not deflated (`stiffness = Inf`), this is where products with A
  run out of resolution.
- `:maxIterations`: ambiguous. A is near the wall or badly conditioned, not
  proven indefinite; the caller decides.

Defaults for the precision of `T` (ε = `eps(real(T))`):

- `tolerance = ε^(2/3)`: the relative residual to reach, as tracked by the
  recurrence; the reported `residual` is recomputed from the parts of q.
- `maxIterations = 1000`.
- `curvatureTolerance = 100ε`: curvature within this of zero, relative to
  ‖A‖ (to the deflated operator's scale where columns are deflated), is
  unresolved, and below it negative.
- `preconditioner = :diagonal`: `:none`, or `:diagonal` for |D| (‖A‖ where
  dᵢ = 0). With |D|, A = D + (rank r) converges in at most r + 1 iterations
  in exact arithmetic when D ≻ 0. With couplings the preconditioner is
  T⁻ᴴ|D_T|⁻¹T⁻¹ from the factorization P = T D_T Tᴴ at σ = 0, the
  absolute-value preconditioner of Gill, Murray, Ponceleón and Saunders.
- `pointwise = PointwiseFactorization()`: how that factorization is computed.

- `stiffness = 1/√ε`: the factored columns of the direct methods'
  compression (developer notes §6) whose share of A, |Λᵢ|‖uᵢ‖², is at least
  stiffness·d_max are deflated (developer notes §7): their products with a
  direction round beyond what the rest of A resolves, so the part of the
  solution along them comes from the exact coarse system ZᴴAZ, the iteration
  runs A-orthogonally to them with a coarse correction at every step, and
  `solve(q)` starts from the point where their factored arguments vanish,
  keeping their offsets factored as the direct method does. Its error is
  then about ε²‖A‖/d_max (the complement's curvature still passes through
  the stiff columns' rounding), where without deflation it was of order one.
  `Inf` deflates nothing.
- `coreTolerance = 100ε`: the compression's resolution, as for
  `DirectSolve`.

Without deflated columns, `solve(q)` forms the right-hand side b − UCβ
explicitly, which loses the precision that the factored offset keeps when β
is large; the direct method avoids this.
"""
ConjugateGradient(T::Type{<:Number} = Float64;
                  tolerance = eps(real(T))^(2 / 3), maxIterations = 1000,
                  curvatureTolerance = 100 * eps(real(T)),
                  preconditioner = :diagonal,
                  pointwise = PointwiseFactorization(),
                  stiffness = inv(sqrt(eps(real(T)))),
                  coreTolerance = 100 * eps(real(T)))::ConjugateGradient =
    ConjugateGradient(tolerance, maxIterations, curvatureTolerance,
                      preconditioner, pointwise, stiffness, coreTolerance)

"""
    DirectEigen(T = Float64; tolerance, maxBisections, inverseIterations,
                smallDiagonal, coreTolerance, pointwise)

The direct eigenvalue method (developer notes §6): Haynsworth inertia counts,
`count(σ)` the number of eigenvalues of A below the shift σ, from the same
bordered system as [`DirectSolve`](@ref); bisection on `count` for the
minimum eigenvalue, from Weyl and Rayleigh-quotient bounds; inverse iteration
for its eigenvector. `negativeCount = count(0)` decides definiteness exactly
up to rounding in the small system, which the sign of a computed λ_min
cannot. Bisection tests σ = 0 first when the bracket contains it, takes
geometric midpoints while the bracket spans more than a factor of two, and
arithmetic ones after.

Defaults for the precision of `T` (ε = `eps(real(T))`, d_max as in
`DirectSolve`):

- `tolerance = 4ε`: bisection stops when the bracket is below
  tolerance·max(|λ|, d_max): relative accuracy, with the diagonal scale as the
  floor near zero.
- `maxBisections = 2⌈log₂(2/tolerance)⌉ + 100`: a safeguard.
- `inverseIterations = 3`: at most this many steps of inverse iteration, with
  the shift just below the bracket, stopping once
  ‖Aw − λw‖ ≤ tolerance·max(|λ|, d_max).
- `smallDiagonal = √ε`, `coreTolerance = 100ε`: as in `DirectSolve`, for the
  shifted diagonal dᵢ − σ.
- `pointwise = PointwiseFactorization()`: with couplings, every count factors
  P − σ = T D_T Tᴴ and runs in its factor basis; the bracket starts from
  Gershgorin's bound for D + Ξ, and inverse iteration maps its iterates back,
  w = T⁻ᴴw_T, with the residual on the raw q.

Where the couplings form components larger than pairs, so that every count
is a new factorization, bisection is accelerated by Rayleigh quotient
iteration: each factorization also solves (A − σ)y = w for the next vector,
whose Rayleigh quotient σ + Re(yᴴw)/‖y‖², from the structured solve rather
than a product with A, is the next shift when it lies inside the bracket.
Once the quotient settles, two counts within the resolution around it close
the bracket: the certificate of bisection, with about a quarter of the
counts.
"""
function DirectEigen(T::Type{<:Number} = Float64; tolerance = 4 * eps(real(T)),
                     maxBisections = 2 * ceil(Int, log2(2 / tolerance)) + 100,
                     inverseIterations = 3,
                     smallDiagonal = sqrt(eps(real(T))),
                     coreTolerance = 100 * eps(real(T)),
                     pointwise = PointwiseFactorization())::DirectEigen
    return DirectEigen(tolerance, maxBisections, inverseIterations,
                       smallDiagonal, coreTolerance, pointwise)
end

"""
    PreconditionedLanczos(T = Float64; blockSize, tolerance, krylovDimension,
                          maxIterations, innerTolerance, preconditioner,
                          smallDiagonal, pointwise, signCounts,
                          singularTolerance)

Preconditioned block Lanczos with shift updates (after Morgan and Scott
1993), through `applyA!` only (developer notes §7). For a shift σ and a
positive definite preconditioner M_σ, block Lanczos with full
reorthogonalization runs on the Hermitian operator

    N_σ = M_σ^(−1/2) (A − σ) M_σ^(−1/2);

its lowest Ritz vector x̃ gives x = M_σ^(−1/2) x̃, the shift moves to the
Rayleigh quotient of A at x, and Lanczos restarts from the lowest Ritz
vectors. Why this is reliable:

- By Sylvester's law of inertia N_σ has exactly as many negative eigenvalues
  as A − σ, and the same null vectors (mapped by M_σ^(1/2)), for any M_σ ≻ 0:
  the preconditioner changes the speed, never the answer.
- The restart block contains the previous x, whose Rayleigh quotient is σ, so
  the shifts decrease monotonically from above λ_min, and a shift stops
  decreasing only where N_σ has no negative eigenvalue: at λ_min. Near it the
  update is like Rayleigh quotient iteration, quadratic.
- Convergence is confirmed by an inertia test: a run at σ − resolvable
  (resolvable the tolerance, or 100ε‖A‖ if that is larger, the rounding of a
  Rayleigh quotient from products) from the current vector and fresh random
  directions, carried to invariance, that finds no negative eigenvalue of N.
  By Sylvester's law no eigenvalue of A then lies below σ − resolvable. A run
  that finds no decrease at all (possible only through rounding) is confirmed
  the same way rather than restarted; if the confirmed fixed point still
  misses the residual tolerance, the status is `:stagnated`: λ_min as far as
  products with A resolve it, the tolerance out of reach.
- The test rounds as the run's Ritz values do, at 100ε‖N‖, which is
  100ε‖N‖‖M_σ‖ for A − σ: the lower end of the bracket is σ less the
  larger of that and resolvable. For M_σ of unit range it is the products'
  rounding and resolvable holds it; an entry of M_σ at its floor under a
  factored part that is not small there makes ‖N‖ ≈ 1/smallDiagonal, and
  the lower end then lies far below what the eigenpair resolves
  (`SplitLanczos`, whose bound comes from products with A alone, is tight
  there). A lower end that the returned λ refutes is not reported: −Inf.
- The returned λ is the Rayleigh quotient of the returned vector, from a
  product with A, and the residual is measured against it; the shifts steer
  the iteration but are not reported, as they round at ε‖A‖.
- The sign of λ_min where products cannot resolve it: the bracket (the
  confirming shift, λ) is resolved to about 100ε‖A‖, which says nothing about
  the sign when d_max ≪ ‖A‖ and λ_min is of the order of d_max. Where the
  bracket meets the window ±singularTolerance·d_max, its upper end λ to
  within that rounding, the direct method's structured counts decide
  (`InertiaCount`'s, developer notes §6): no eigenvalue below +window
  raises the bracket's lower end to it, one below −window lowers its upper
  end there, and otherwise the bracket closes on the window;
  `negativeCount` and `coreRank` then come from those counts.
  An end the products gave that contradicts a count (λ below a certified
  lower end, or with no eigenvalue below it: it is right to its product's
  rounding only) gives way to a bound the counts certify: −window where
  they found an eigenvalue below it, and otherwise the direct methods'
  bound from the structure. Both ends then hold λ_min to the window, and λ
  can lie outside the bracket by that rounding.

The structure enters through the preconditioner. With `:diagonal`,
M_σ = |D − σ|, so N_σ = sign(D − σ) + (rank r) has at most 2r + 2 distinct
eigenvalues and each run terminates in at most 2r + 2 steps for any shift;
entries with |dᵢ − σ| below smallDiagonal·d_max are raised to that floor,
each adding at most one eigenvalue. With couplings, M_σ^(−1/2) becomes
F_σ = T⁻ᴴ max(|D_T|, floor)^(−1/2) from the factorization of P − σ at each
shift, N_σ = F_σᴴ(A − σ)F_σ is still sign(D_T) + (rank r), and x = F_σx̃.
With `:none`, M = I: restarted block Lanczos on A itself.

Defaults (ε = `eps(real(T))`):

- `blockSize = 2`: columns per block; restarts keep this many Ritz vectors.
- `tolerance = ε^(2/3)`: the target for ‖Aw − λw‖/‖A‖, checked against a
  fresh product before convergence is declared.
- `krylovDimension = 40`: the largest basis before a restart; the basis and
  its image under N are stored, 2·n·krylovDimension numbers.
- `maxIterations = 200`: shift updates (outer iterations).
- `innerTolerance = 1e-2`: a run ends, and the shift moves, once the lowest
  Ritz pair of N_σ has ‖N x̃ − θ x̃‖ ≤ innerTolerance·|θ|.
- `preconditioner = :diagonal`, or `:none`.
- `smallDiagonal = √ε`: the floor of |dᵢ − σ|, relative to d_max (to ‖A‖ for
  a zero diagonal).
- `pointwise = PointwiseFactorization()`: with couplings, how P − σ is
  factored.
- `signCounts = true`: decide the sign by structured counts where the bracket
  meets the window, its upper end to within 100ε‖A‖, the rounding of a
  quotient from products, and certify both of its ends to the window there
  (not with rule parts, nor without a diagonal, where the counts would be
  dense).
- `singularTolerance = 100ε`: the window ±singularTolerance·d_max, as for
  `InertiaCount`.
"""
PreconditionedLanczos(T::Type{<:Number} = Float64; blockSize = 2,
                      tolerance = eps(real(T))^(2 / 3), krylovDimension = 40,
                      maxIterations = 200, innerTolerance = 1e-2,
                      preconditioner = :diagonal,
                      smallDiagonal = sqrt(eps(real(T))),
                      pointwise = PointwiseFactorization(),
                      signCounts = true,
                      singularTolerance = 100 * eps(real(T))
                      )::PreconditionedLanczos =
    PreconditionedLanczos(blockSize, tolerance, krylovDimension,
                          maxIterations, innerTolerance, preconditioner,
                          smallDiagonal, pointwise, signCounts,
                          singularTolerance)

"""
    InertiaCount(T = Float64; singularTolerance, smallDiagonal, coreTolerance,
                 pointwise)

The definite check by inertia counts alone: the classification that
[`DirectSolve`](@ref) makes for its status, without the solve, and the
cheaper check when no wall direction is needed (developer notes §6). It
counts the eigenvalues of A below +singularTolerance·d_max and, when there
are some, below −singularTolerance·d_max (d_max as for `DirectSolve`), each
count from the bordered system at its shift, plus a factorization of the
pointwise part where it has components larger than pairs. The
[`EigenResult`](@ref) has no eigenpair (λ and w are `nothing`, the residual
`NaN`, and [`definiteCheck!`](@ref) leaves its vector untouched); its status
is

- `:definite`: no eigenvalue below +singularTolerance·d_max (one count), so
  A ≻ 0, certified;
- `:notConcave`: some below −singularTolerance·d_max, `negativeCount` of them,
  so A has a negative eigenvalue, certified;
- `:singular`: some below +singularTolerance·d_max, none below
  −singularTolerance·d_max: the sign of λ_min is not resolved at the
  tolerance (A = 0 counts here too);

and its bracket says the same in numbers. Defaults, with ε = `eps(real(T))`:
`singularTolerance = 100ε`, `smallDiagonal = √ε` and `coreTolerance = 100ε`,
as in `DirectSolve`, and `pointwise = PointwiseFactorization()`.
"""
InertiaCount(T::Type{<:Number} = Float64;
             singularTolerance = 100 * eps(real(T)),
             smallDiagonal = sqrt(eps(real(T))),
             coreTolerance = 100 * eps(real(T)),
             pointwise = PointwiseFactorization())::InertiaCount =
    InertiaCount(singularTolerance, smallDiagonal, coreTolerance, pointwise)

# The result of a method without counts of its own beyond its fields: the
# details empty.
EigenResult(λ, w, residual::Real, status::Symbol, iterations::Integer,
            products::Integer, negativeCount, factorizationError::Real,
            coreRank, bracket::Tuple)::EigenResult =
    EigenResult(λ, w, residual, status, iterations, products, negativeCount,
                factorizationError, coreRank, bracket, NamedTuple())

function Base.show(io::IO, result::SolveResult)::Nothing
    print(io, "SolveResult(status = :", result.status, ", residual = ",
          result.residual, ", iterations = ", result.iterations,
          ", products = ", result.products)
    result.negativeCount === nothing ||
        print(io, ", negativeCount = ", result.negativeCount)
    result.direction === nothing || print(io, ", direction found")
    iszero(result.factorizationError) ||
        print(io, ", factorizationError = ", result.factorizationError)
    result.coreRank === nothing || print(io, ", coreRank = ", result.coreRank)
    print(io, ")")
end

function Base.show(io::IO, result::EigenResult)::Nothing
    if result.λ === nothing                # InertiaCount: counts, no eigenpair
        print(io, "EigenResult(status = :", result.status,
              ", negativeCount = ", result.negativeCount, ", bracket = ",
              result.bracket, ", counts = ", result.iterations)
        iszero(result.factorizationError) ||
            print(io, ", factorizationError = ", result.factorizationError)
        print(io, ")")
        return nothing
    end
    print(io, "EigenResult(λ = ", result.λ, ", status = :", result.status,
          ", residual = ", result.residual, ", iterations = ",
          result.iterations, ", products = ", result.products)
    result.negativeCount === nothing ||
        print(io, ", negativeCount = ", result.negativeCount)
    iszero(result.factorizationError) ||
        print(io, ", factorizationError = ", result.factorizationError)
    isempty(result.details) || print(io, ", details = ", result.details)
    print(io, ")")
end

# =============================================================================
# The direct solve
# =============================================================================

# One right-hand side (x⊛ for W = nothing, or the fields of W) into X, the
# solution in the shape the caller asked for; or both, from one setup.
# (A deflation space is a hint for the iterative methods: ignored here.)
function _solve!(method::DirectSolve, q::Quadratic, X, W,
                 workspace::Workspace; deflation = nothing,
                 plan::Union{Nothing, BlockPlan} = nothing)::SolveResult
    return _directSolve!(X, _directSetup(method, q, workspace, plan), method,
                         q, W, workspace)
end

function _solveBoth!(method::DirectSolve, q::Quadratic, x, Y, W,
                     workspace::Workspace; deflation = nothing,
                     plan::Union{Nothing, BlockPlan} = nothing
                     )::Tuple{SolveResult, SolveResult}
    setup = _directSetup(method, q, workspace, plan)
    return _directSolve!(x, setup, method, q, nothing, workspace),
           _directSolve!(Y, setup, method, q, W, workspace)
end

# solve!(x, q), and with wall sources solve!(x, Y, q, W), by the direct method
# with its setup built in `setupWorkspace` and returned with the results, for
# a caller that keeps it: a Lagrangian's evaluation slot, for its Hessian and
# its definite checks. The arrays must live on the quadratic's device (no copy
# is made), and the results are those of solve! bit for bit.
function _solveKeepingSetup!(x::AbstractVector, Y, q::Quadratic, W,
                             method::DirectSolve, workspace::Workspace,
                             setupWorkspace::Workspace)::Tuple
    _checkRules(q, "solve!")
    _checkSolution(q, x, nothing, "x")
    Y === nothing || _checkSolution(q, Y, W, "Y")
    _checkUnaliased(q, W, (Y === nothing ? (x,) : (x, Y))...)
    # The slot's Hessian and checks read the whole quadratic's setup.
    setup = _directSetup(method, q, setupWorkspace,
                         blockPlan(q; path = :whole))
    stationary = _directSolve!(x, setup, method, q, nothing, workspace)
    fields = Y === nothing ? nothing :
             _directSolve!(Y, setup, method, q, W, workspace)
    return stationary, fields, setup
end

# What every right-hand side of a direct solve shares, at σ = 0 (with
# couplings, in the factor basis of P = T D_T Tᴴ): the shifted systems, the
# factorization and compression, the partition and the bordered system that
# the solves use, the count of negative eigenvalues and the status from the
# counts.
# `scales`, when given, are a larger quadratic's (a block plan's chunk takes
# the whole quadratic's).
function _directSetup(method::DirectSolve, q::Quadratic{T},
                      workspace::Workspace,
                      plan::Union{Nothing, BlockPlan} = nothing;
                      scales::Union{Nothing, NamedTuple} = nothing
                      )::Union{_DirectSetup, _ChunkedSetup} where {T}
    RealT = real(T)
    plan = _planOf(q, plan)
    _isChunked(plan) && return _chunkedSetup(method, q, workspace, plan)
    systems = _ShiftedSystems(q, method, workspace, plan; scales)
    factor, compressed, _ = _shifted(systems, zero(RealT))
    systems.rules === nothing ||
        return _ruleDirectSetup(method, systems, factor, compressed)
    threshold = _threshold(systems)
    part = _partition(compressed, zero(RealT), threshold)
    system = _borderedSystem(compressed, zero(RealT), part, workspace)

    # Definiteness from inertia counts, which grow with the shift: besides
    # the count at 0, one count decides the status, below −window when A has
    # a negative eigenvalue (:notConcave if one lies below −window,
    # :singular if not) and below +window when it has none (:singular or
    # :converged). The partition at 0 serves ±window too while window <
    # threshold (then |dᵢ ∓ window| > 0 on S̄), and so does the compression
    # when it holds at every shift; otherwise the count factors P − σ anew.
    negativeCount = _inertiaCount(compressed, system)
    window = RealT(method.singularTolerance) * compressed.dMax
    if !method.statusCounts              # the count at 0 only: no status
        status = :converged
    else
        σ = negativeCount > 0 ? -window : window
        count = systems.fixed === nothing ? _countBelow(systems, σ) :
                _inertiaCount(compressed,
                              _borderedSystem(compressed, σ,
                                              window < threshold ? part :
                                              _partition(compressed, σ,
                                                         threshold),
                                              workspace; forSolving = false))
        status = negativeCount > 0 ? (count > 0 ? :notConcave : :singular) :
                                     (count > 0 ? :singular : :converged)
    end
    return _DirectSetup(systems, factor, compressed, part, system,
                        negativeCount, status)
end

# The solve of one right-hand side from the setup, into Xout (a vector for x⊛
# or a vector W, otherwise a matrix), with its own refinement.
function _directSolve!(Xout::AbstractVecOrMat,
                       setup::Union{_DirectSetup, _ChunkedSetup},
                       method::DirectSolve, q::Quadratic{T}, W,
                       workspace::Workspace)::SolveResult where {T}
    RealT = real(T)
    (; negativeCount) = setup
    normA = _setupNormA(setup)
    status = setup.status
    Wmatrix = _columns(q, W)
    if W === nothing                     # rhs b, the offsets β kept apart
        b = _explicitLinear(q)           # b, the diagonal's offsets as D_t o_t
        rhs = _asMatrix(b === nothing ?
                        fill!(_scratch(workspace, :zeroRhs, _prototype(q), T,
                                       q.n), 0) : b)
        offsets = true
        rhsNorms = [norm(_stationaryRightHandSide!(
            _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q,
            b))]
    else
        rhs, offsets, rhsNorms = Wmatrix, false, _columnNorms(Wmatrix)
    end

    X = _asMatrix(Xout)          # the caller's array, the only one returned
    try
        _setupSolve!(X, setup, q, rhs, offsets, workspace)
    catch err
        err isa SingularException || rethrow()
        fill!(X, NaN)
        return SolveResult(Xout, :singular, Inf, 0, 0, nothing, negativeCount,
                           _setupFactorizationError(setup),
                           _setupCoreRank(setup))
    end

    # Iterative refinement, column by column, keeping only improvements. The
    # errors come from the raw q in x, so refinement also corrects the
    # rounding of the factorization. A rule block solved by MINRES (no
    # factorization) takes the rule's steps of refinement.
    inexact = _setupInexact(setup)
    TE = promote_type(T, eltype(X))
    E = _solveErrors!(_scratch(workspace, :errors, X, TE, size(X)...), q, X,
                      Wmatrix)
    residuals = _residuals(E, X, normA, rhsNorms)
    products = size(X, 2)
    steps = 0
    for step in 1:(inexact ? method.ruleRefinementSteps :
                             method.refinementSteps)
        maximum(residuals) <= eps(RealT) && break   # at the rounding level
        correction = _scratch(workspace, :correction, E,
                              _setupEltype(setup, E), size(E)...)
        try                                         # A·correction = E
            _setupSolve!(correction, setup, q, E, false, workspace)
        catch err
            err isa SingularException || rethrow()
            break                                   # keep the solution we have
        end
        candidate = _scratch(workspace, :candidate, X,
                             promote_type(eltype(X), eltype(correction)),
                             size(X)...)
        candidate .= X .+ correction
        candidateE = _solveErrors!(_scratch(workspace, :candidateErrors, X, TE,
                                            size(X)...), q, candidate, Wmatrix)
        candidateResiduals = _residuals(candidateE, candidate, normA,
                                        rhsNorms)
        products += size(X, 2)
        steps += 1
        better = candidateResiduals .< residuals
        any(better) || break
        betterRow = _deviceRow(X, better)
        X .= ifelse.(betterRow, candidate, X)
        E .= ifelse.(betterRow, candidateE, E)
        residuals = min.(residuals, candidateResiduals)
    end
    any(!isfinite, residuals) && (status = :singular)
    inexact && status !== :singular &&
        (status = maximum(residuals) <= method.ruleTolerance ? :converged :
                                                              :maxIterations)
    return SolveResult(Xout, status, Float64(maximum(residuals)), steps,
                       products, nothing, negativeCount,
                       _setupFactorizationError(setup), _setupCoreRank(setup))
end

# What _directSolve! reads of a setup: ‖A‖, the largest backward error of the
# pointwise factorizations, the rank of the compressed core, whether a rule
# block is solved inexactly (by MINRES), the element type of a solve with
# the right-hand side E, and the solve (A − 0)X = rhs itself (with the
# offsets β for solve(q)). A block plan's chunked setup has its own
# (src/blockPlan.jl).
_setupNormA(setup::_DirectSetup)::Real = setup.compressed.normA
_setupFactorizationError(setup::_DirectSetup)::Float64 =
    setup.systems.factorizationError[]
_setupCoreRank(setup::_DirectSetup)::Int = length(setup.compressed.Λhost)
_setupInexact(setup::_DirectSetup)::Bool =
    setup.system isa _CoupledSystem && !setup.system.counted
_setupEltype(setup::_DirectSetup, E::AbstractArray)::Type =
    _shiftedEltype(setup.factor, setup.compressed, E)
_setupSolve!(X::AbstractMatrix, setup::_DirectSetup, q::Quadratic,
             rhs::AbstractMatrix, offsets::Bool,
             workspace::Workspace)::AbstractMatrix =
    _shiftedSolve!(X, setup.factor, setup.compressed, setup.system, q, rhs,
                   offsets, workspace)

# =============================================================================
# The energy split: A⁻¹ read through given columns
# =============================================================================
#
# The Hessian of a Lagrangian's dual reads A⁻¹ only through GᴴA⁻¹G for its
# columns G (developer notes §10). For a column g, the bordered system of the
# direct solve gives x = A⁻¹g (at σ = 0; with couplings in the factor basis,
# g → T⁻¹g) as x_S, from its solution (x_S, η), and x_S̄ = Wg′, with
# g′ = g_S̄ − U_S̄η and W = (D_S̄)⁻¹: the elimination read before its division
# by D. The energy of x splits along the parts of A = D + UΛUᴴ, with
# ζ = Uᴴx = Λ⁻¹η:
#
#     gᴴA⁻¹g = xᴴAx = g′ᴴWg′ + x_SᴴD_S x_S + ηᴴΛ⁻¹η,
#
# and bilinearly g_iᴴA⁻¹g_j = x_iᴴAx_j. The three terms are Gram matrices, so
# the compression is Hermitian by construction, and each is positive
# semidefinite when D and Λ are: the terms cannot cancel then. The solve's own
# form gᴴx = g_S̄ᴴWg_S̄ − (U_S̄ᴴWg_S̄)ᴴη + g_Sᴴx_S cancels instead wherever g
# lies along a dominant factored direction, losing ε times about ΛUᴴWU (for
# subset sum Σᵢsᵢ²/dᵢ, ‖s‖² over the multipliers), and stationarity puts the
# binary family's half-gradient exactly along s. In the split such a column
# leaves a small g′, whose rounding enters squared.

# The pieces of the energy split of the columns of G (n × N, in x): g′ and
# Wg′ on the device (their rows on S are not read: W is zero there), and on
# the host the columns' rows on S in the factor basis, x_S and η. With
# couplings the columns go into the factor basis first, T⁻¹G, and nothing
# comes back. g′ is formed in place of the columns in the factor basis, in
# workspace storage under `role`, or in G itself when `overwrite` (G is then
# lost, as the Lagrangian's Hessian allows), with fused multiply-adds for the
# groups of one column (`_subtractGroupProduct!`): where uη cancels g, a
# product rounded before the subtraction would leave ε|uη| in the small g′,
# which enters the energy at first order (developer notes §10). The
# measurements U_S̄ᴴWg_S̄ are (W ∘ U)ᴴg, so that no n × N array is weighted
# before the solve. Throws SingularException when the bordered system is
# singular.
function _energySplit!(setup::_DirectSetup, q::Quadratic, G::AbstractMatrix,
                       workspace::Workspace, role::Symbol;
                       overwrite::Bool = false)::NamedTuple
    (; factor, compressed, system) = setup
    (; layout, groups, Λhost) = compressed
    (; inverseDiagonal, S, B) = system
    T = _solveEltype(compressed, factor === nothing ? G :
                                 _transformEltype(factor, G))
    P = overwrite && factor === nothing && eltype(G) === T ? G :
        _scratch(workspace, (role, :split), G, T, size(G)...)
    if factor !== nothing
        _transform!(P, factor, q.pointwise, G, :inverse, workspace)
    else
        P === G || copyto!(P, G)
    end
    s, p = length(S), length(Λhost)
    # The right-hand side of the bordered system, [g_S; −U_S̄ᴴWg_S̄].
    rhs = zeros(promote_type(T, eltype(B)), s + p, size(P, 2))
    s > 0 && (rhs[1:s, :] .= Array(P[S, :]))
    for (g, group) in enumerate(groups)
        weighted = _scratch(workspace, (role, :weightedGroup, g), group.U,
                            eltype(group.U), size(group.U)...)
        weighted .= _supportRows(inverseDiagonal, layout, group.support) .*
                    group.U
        rhs[s .+ group.columns, :] .=
            .-Array(_measure(layout, (; support = group.support,
                                      U = weighted), P))
    end
    solution = s + p == 0 ? rhs : _smallSolve(system, rhs)
    XS, xS, η = rhs[1:s, :], solution[1:s, :], solution[s+1:s+p, :]
    # g′ = g − Uη, before the division by D.
    for group in groups
        _subtractGroupProduct!(P, layout, group, η[group.columns, :])
    end
    WP = _scratch(workspace, (role, :weightedSplit), P, T, size(P)...)
    WP .= inverseDiagonal .* P
    return (; XS, P, WP, xS, η)
end

# The energy of the split between columns I and J, G_IᴴA⁻¹G_J, on the host,
# in its three parts: g′_IᴴWg′_J, x_S,IᴴD_S x_S,J and η_IᴴΛ⁻¹η_J.
function _energyParts(split::NamedTuple, setup::_DirectSetup, I,
                      J)::NTuple{3, Matrix}
    (; P, WP, xS, η) = split
    dS, Λ = setup.partition.dS, setup.compressed.Λhost
    T = eltype(xS)
    part(Z, weights) = size(Z, 1) == 0 ? zeros(T, length(I), length(J)) :
                       Matrix(multiply(Z[:, I]', weights .* Z[:, J]))
    return (Array(multiply(view(P, :, I)', view(WP, :, J))), part(xS, dS),
            part(η, inv.(Λ)))
end

# A⁻¹C into Z, for columns C (n × N, in x) whose products with other columns
# gᴴA⁻¹c are wanted (hessianTimes!): the bordered system of the energy split,
# with one step of refinement of the split itself. Its two relations,
#
#     D_S x_S + U_S η = c_S,      U_S̄ᴴWg′ = Λ⁻¹η − U_Sᴴx_S,
#
# are checked with g′ as formed, and their residuals solved for with the same
# system, (δx_S, δη), so that g′ − U_S̄δη keeps no rounding along U_S̄. That
# rounding is what a column g along U would see in gᴴWg′ (as it does in the
# solve's x_S̄ = W(c − Uη)), and what it then sees is only g′'s own. Z is
# [x_S; Wg′] in the factor basis, brought back by T⁻ᴴ; Z itself is no more
# accurate than the solve's, only its products with columns are. C is lost
# when `overwrite`, as for `_energySplit!`.
function _splitSolve!(Z::AbstractMatrix, setup::_DirectSetup, q::Quadratic,
                      C::AbstractMatrix, workspace::Workspace;
                      overwrite::Bool = false)::AbstractMatrix
    (; factor, compressed, partition, system) = setup
    (; layout, groups, Λhost) = compressed
    (; inverseDiagonal, S) = system
    (; XS, P, WP, xS, η) = _energySplit!(setup, q, C, workspace, :splitSolve;
                                         overwrite)
    s, p = length(S), length(Λhost)
    if s + p > 0
        # The residuals of the two relations, [c_S − D_S x_S − U_S η;
        # Λ⁻¹η − U_Sᴴx_S − U_S̄ᴴWg′].
        residual = zeros(eltype(xS), s + p, size(C, 2))
        s > 0 && (residual[1:s, :] .= XS .- partition.dS .* xS)
        s > 0 && p > 0 && (residual[1:s, :] .-= multiply(partition.US, η))
        for group in groups
            residual[s .+ group.columns, :] .=
                view(η, group.columns, :) ./ view(Λhost, group.columns) .-
                Array(_measure(layout, group, WP))
        end
        s > 0 && p > 0 &&
            (residual[s+1:s+p, :] .-= multiply(partition.US', xS))
        correction = _smallSolve(system, residual)
        xS .+= correction[1:s, :]
        for group in groups
            _subtractGroupProduct!(P, layout, group,
                                   correction[s .+ group.columns, :])
        end
    end
    inner = factor === nothing ? Z :
            _scratch(workspace, (:splitSolve, :solution), P, eltype(P),
                     size(P)...)
    inner .= inverseDiagonal .* P
    s > 0 && (view(inner, S, :) .= _onDeviceOf(inner, xS))
    factor === nothing && return Z
    return _transform!(Z, factor, q.pointwise, inner, :inverseAdjoint,
                       workspace)
end

# =============================================================================
# The direct eigenvalue method
# =============================================================================

# Bisection on the counts for λ_min, then inverse iteration for its
# eigenvector. With couplings every count runs in the factor basis of
# P − σ = T D_T Tᴴ at its shift (and factors P − σ anew unless the components
# are all pairs), and the largest backward error of the factorizations is
# reported. `systems` may come from an earlier call at the same quadratic
# (`_ShiftedSystems(systems, method, workspace)`).
function _definiteCheck(method::DirectEigen, q::Quadratic{T}, warmStart, rng,
                        workspace::Workspace,
                        systems::_ShiftedSystems =
                            _ShiftedSystems(q, method, workspace)
                        )::EigenResult where {T}
    RealT = real(T)
    if systems.fixed !== nothing                 # the trivial structures
        factor, compressed = systems.fixed
        isempty(compressed.Λhost) &&
            return _diagonalEigen(q, compressed, factor,
                                  systems.factorizationError[])
        # A diagonal that is identically zero is no diagonal: on the general
        # path it would leave the bisection no scale but normBound(q), which
        # can exceed ‖A‖ by orders (a large core value on a short column).
        (q.couplings === nothing &&
         (q.D === nothing || !any(!iszero, q.D.diag))) &&
            return _factoredEigen(q, compressed, method, rng)
    end
    tolerance = RealT(method.tolerance)
    # The count at 0, which bisection takes first when the bracket holds 0
    # and negativeCount reads at the end, is taken once.
    countAtZero = Ref(-1)
    below(σ)::Int = !iszero(σ) ? _countBelow(systems, σ) :
                    countAtZero[] >= 0 ? countAtZero[] :
                    (countAtZero[] = _countBelow(systems, σ))
    # The bracket is resolved when it is below tolerance·max(|λ|, d_max):
    # relative accuracy for λ, with the diagonal scale as the floor near zero.
    resolved(lo, hi)::Bool =
        hi - lo <= tolerance * max(abs(lo), abs(hi), systems.dMax)

    # The bracket, widened where rounding in the counts disagrees (count(lo)
    # must be 0 and count(hi) at least 1).
    lo, hi = _bracket(systems)
    step = max(tolerance * systems.dMax, floatmin(RealT))
    lo = _widen(lo, -step, σ -> below(σ) > 0)
    hi = _widen(hi, step, σ -> below(σ) == 0)

    if systems.fixed === nothing         # every count factors P − σ: accelerate
        lo, hi, bisections, start = _acceleratedBisection(systems, lo, hi, rng)
    else
        bisections, start = 0, nothing
        while !resolved(lo, hi) && bisections < method.maxBisections
            σ = _bisectionPoint(lo, hi)
            (σ <= lo || σ >= hi) && break    # no representable point inside
            below(σ) >= 1 ? (hi = σ) : (lo = σ)
            bisections += 1
        end
    end
    σ = _bisectionPoint(lo, hi)
    status = (resolved(lo, hi) || σ <= lo || σ >= hi) ? :converged :
                                                         :maxIterations
    λ = (lo + hi) / 2
    # With count 0 at lo ≥ 0 no eigenvalue is negative (and P − σ need not be
    # factored at 0).
    negativeCount = (systems.fixed === nothing && lo >= 0) ? 0 :
                    below(zero(RealT))

    w, residual, products = _inverseIteration(systems, λ, lo, hi, rng; start)
    return EigenResult(λ, w, residual, status, bisections, products,
                       negativeCount, systems.factorizationError[],
                       systems.coreRank[], (lo, hi))
end

# =============================================================================
# The definite check by inertia counts
# =============================================================================

# One count below +window, and a second below −window when the first finds
# eigenvalues (window = singularTolerance·d_max). `systems` as for
# DirectEigen.
function _definiteCheck(method::InertiaCount, q::Quadratic{T}, warmStart, rng,
                        workspace::Workspace,
                        systems::_ShiftedSystems =
                            _ShiftedSystems(q, method, workspace)
                        )::EigenResult where {T}
    RealT = real(T)
    if iszero(systems.dMax)              # A = 0: every eigenvalue is zero
        return EigenResult(nothing, nothing, NaN, :singular, 0, 0, 0,
                           systems.factorizationError[],
                           max(systems.coreRank[], 0),
                           (zero(RealT), zero(RealT)))
    end
    window = RealT(method.singularTolerance) * systems.dMax
    if _countBelow(systems, window) == 0
        counts, negativeCount = 1, 0
        status, bracket = :definite, (window, RealT(Inf))
    else
        negativeCount = _countBelow(systems, -window)
        counts = 2
        status, bracket = negativeCount > 0 ?
                          (:notConcave, (RealT(-Inf), -window)) :
                          (:singular, (-window, window))
    end
    return EigenResult(nothing, nothing, NaN, status, counts, 0,
                       negativeCount, systems.factorizationError[],
                       systems.coreRank[], bracket)
end

# =============================================================================
# Conjugate gradients
# =============================================================================

# (A block plan is the direct methods': ignored here.)
function _solve!(method::ConjugateGradient, q::Quadratic, X, W,
                 workspace::Workspace; deflation = nothing,
                 plan = nothing)::SolveResult
    return _cgSolve!(X, _cgSetup(method, q, workspace; deflation), method, q,
                     W, workspace)
end

# The two solves of solve!(x, Y, q, W) share the preconditioner (and its
# factorization, with couplings) and the deflation space, and run one after
# the other.
function _solveBoth!(method::ConjugateGradient, q::Quadratic, x, Y, W,
                     workspace::Workspace; deflation = nothing, plan = nothing
                     )::Tuple{SolveResult, SolveResult}
    setup = _cgSetup(method, q, workspace; deflation)
    return _cgSolve!(x, setup, method, q, nothing, workspace),
           _cgSolve!(Y, setup, method, q, W, workspace)
end

# What the right-hand sides share: ‖A‖, the preconditioner, with couplings
# T⁻ᴴ|D_T|⁻¹T⁻¹ from the factorization at 0, and the deflation space: the
# stiff columns and the caller's directions (`deflation`), or nothing.
function _cgSetup(method::ConjugateGradient, q::Quadratic{T},
                  workspace::Workspace; deflate::Bool = true,
                  deflation = nothing)::NamedTuple where {T}
    RealT = real(T)
    normA = normBound(q)
    factor = (method.preconditioner === :diagonal && q.pointwise !== nothing) ?
             _factorPointwise(q, zero(RealT), method.pointwise; workspace) :
             nothing
    Minv = _diagonalPreconditioner(q, method.preconditioner, normA, factor)
    # With rule parts, the rule rows take each rule's preconditioner.
    rules = method.preconditioner === :diagonal ? _rulePreconditioners(q) : []
    space, setupProducts = deflate ?
                           _deflationSpace(method, q, normA, deflation) :
                           (nothing, 0)
    return (; normA, factor, Minv, rules, deflation = space, setupProducts)
end

function _cgSolve!(Xout::AbstractVecOrMat, setup::NamedTuple,
                   method::ConjugateGradient, q::Quadratic{T}, W,
                   workspace::Workspace)::SolveResult where {T}
    setup.deflation === nothing ||
        return _deflatedCGSolve!(Xout, setup, method, q, W, workspace)
    RealT = real(T)
    (; normA, factor, Minv) = setup
    Wmatrix = _columns(q, W)
    rhs = W === nothing ?
          _asMatrix(_stationaryRightHandSide!(
              _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q)) :
          Wmatrix
    m = size(rhs, 2)
    TZ = _preconditionedEltype(setup, rhs)
    precondition!(Z, E)::AbstractMatrix =
        _precondition!(Z, E, setup, q, workspace)

    # Every column runs its own iteration; E holds the errors rhs − AX of the
    # recurrence, which drift from the true errors and are recomputed for the
    # certificate. X, the caller's array, is the result; the rest is
    # workspace storage.
    X = fill!(_asMatrix(Xout), 0)
    E = copyto!(_scratch(workspace, :recurrenceErrors, rhs, eltype(rhs),
                         size(rhs)...), rhs)
    Z = precondition!(_scratch(workspace, :preconditioned, rhs, TZ,
                               size(rhs)...), E)
    P = copyto!(_scratch(workspace, :directions, rhs, TZ, size(rhs)...), Z)
    AP = _scratch(workspace, :directionProducts, rhs, TZ, size(rhs)...)
    ez = real.(_columnDots(E, Z))                # eᴴM⁻¹e per column
    rhsNorms = _columnNorms(rhs)
    _finiteRightHandSide(rhsNorms, rhs) ||
        return _nonFiniteSolve(Xout, factor)
    active = rhsNorms .> 0
    status = any(active) ? :maxIterations : :converged
    direction = nothing
    iterations = 0
    # The products the setup took (a caller's space, all of it dropped).
    products = setup.setupProducts
    while any(active) && iterations < method.maxIterations
        iterations += 1
        applyA!(AP, q, P)
        products += m
        curvature = real.(_columnDots(P, AP))
        lengths² = _columnNorms(P) .^ 2
        stop, direction = _curvatureStop(curvature, lengths², active, P,
                                         method.curvatureTolerance * normA)
        stop === nothing || ((status = stop); break)
        stepLength = _deviceRow(X, [active[k] ? ez[k] / curvature[k] :
                                                zero(RealT) for k in 1:m])
        X .+= P .* stepLength
        E .-= AP .* stepLength
        active .&= _columnNorms(E) .> method.tolerance .* rhsNorms
        if !any(active)
            status = :converged
            break
        end
        precondition!(Z, E)
        ezNext = real.(_columnDots(E, Z))
        conjugation = [active[k] ? ezNext[k] / ez[k] : zero(RealT)
                       for k in 1:m]
        P .= Z .+ P .* _deviceRow(X, conjugation)
        ez = ezNext
    end

    # Certificates from the true errors, not the recurrence.
    return _cgResult(Xout, X, q, Wmatrix, normA, rhsNorms, status,
                     iterations, products, direction, factor, workspace)
end

# The result of a conjugate-gradient solve (`_cgSolve!`,
# `_deflatedCGSolve!`) with its certificates from the true errors of X,
# not the recurrence's, which cost a product per column; a converged
# solution that is not finite (an overflow on the way) solves nothing.
function _cgResult(Xout::AbstractVecOrMat, X::AbstractMatrix,
                   q::Quadratic{T}, Wmatrix, normA::Real, rhsNorms,
                   status::Symbol, iterations::Integer, products::Integer,
                   direction, factor, workspace::Workspace
                   )::SolveResult where {T}
    errors = _solveErrors!(_scratch(workspace, :errors, X,
                                    promote_type(T, eltype(X)), size(X)...),
                           q, X, Wmatrix)
    residuals = _residuals(errors, X, normA, rhsNorms)
    products += size(X, 2)
    status === :converged && any(!isfinite, residuals) && (status = :singular)
    return SolveResult(Xout, status, Float64(maximum(residuals)), iterations,
                       products, direction, nothing,
                       factor === nothing ? 0.0 : factor.backwardError,
                       nothing)
end

# Whether a right-hand side is finite, from its columns' norms: where a norm
# is not, the entries decide (a finite right-hand side whose squares overflow
# goes on, and the iteration's own tests then find nothing resolved).
_finiteRightHandSide(rhsNorms, rhs::AbstractVecOrMat)::Bool =
    all(isfinite, rhsNorms) || all(isfinite, rhs)

# Conjugate gradients on a right-hand side that is not finite: there is
# nothing to solve, and a column the iteration never enters (its norm
# compares false with everything) must not come back as a converged zero.
# The solution is NaN and the status `:singular`, as for the direct solve's
# breakdown.
function _nonFiniteSolve(Xout::AbstractVecOrMat, factor)::SolveResult
    fill!(Xout, NaN)
    return SolveResult(Xout, :singular, Inf, 0, 0, nothing, nothing,
                       factor === nothing ? 0.0 : factor.backwardError,
                       nothing)
end

# A deflated solve whose caller's directions hold one of negative curvature
# (`_deflationSpace`): A is not positive definite, and the solve ends before
# the iteration, as at the iteration's own test, with that direction and the
# solution zero, whose residual is the right-hand side's.
function _negativeCurvatureSolve!(Xout::AbstractVecOrMat, setup::NamedTuple,
                                  q::Quadratic{T}, Wmatrix, products::Integer,
                                  workspace::Workspace
                                  )::SolveResult where {T}
    X = fill!(_asMatrix(Xout), 0)
    errors = _solveErrors!(_scratch(workspace, :errors, X,
                                    promote_type(T, eltype(X)), size(X)...),
                           q, X, Wmatrix)
    rhsNorms = _columnNorms(errors)          # the errors of 0: rhs itself
    residuals = _residuals(errors, X, setup.normA, rhsNorms)
    return SolveResult(Xout, :negativeCurvature,
                       Float64(maximum(residuals; init = 0.0)), 0,
                       products + size(X, 2), setup.deflation.negative,
                       nothing,
                       setup.factor === nothing ? 0.0 :
                                                  setup.factor.backwardError,
                       nothing)
end

# Conjugate gradients deflated by the coarse basis Z of `_deflationSpace`
# (developer notes §7): the stiff columns of the compression and the
# caller's directions. After Saad, Yeung, Erhel and Guyomarc'h (2000): the
# part of the solution along Z comes from the coarse matrix E = ZᴴAZ, and
# every search direction is made A-orthogonal to Z, so the iteration runs on
# the complement, where A is as well conditioned as its other parts. The
# recurrence's inner products are those of the preconditioned residual
# after that projection, the line search's along the direction. The
# coarse correction is applied at every step: rounding in the products AP
# leaves components of the errors along AZ, of size ε‖A‖, that the recursion
# alone never removes. With stiff columns Z_s, solve(q) starts from x_p, the
# point of least norm where their factored arguments vanish
# (Z_sᴴx_p = −β_Z), and solves A y = e(x_p), the stationarity error at x_p
# formed from the compression without the stiff terms
# (`_deflatedRightHandSide!`), so that the stiff offsets never enter a
# right-hand side; without them it starts from 0. The curvature is tested
# against the deflated operator's scale. The first coarse solve is refined
# once where the error it leaves is its own, and a column is done, besides at
# its tolerance, where its error is at the rounding of the coarse solve's
# subtraction, and where its direction is spent. A caller's direction of
# negative curvature ends the solve before the iteration, with that
# direction. Returns what `_cgSolve!` returns.
function _deflatedCGSolve!(Xout::AbstractVecOrMat, setup::NamedTuple,
                           method::ConjugateGradient, q::Quadratic{T}, W,
                           workspace::Workspace)::SolveResult where {T}
    RealT = real(T)
    (; normA, factor, deflation) = setup
    (; Z, AZ, E, gramZ, βZ, scale, stiffZ) = deflation
    Wmatrix = _columns(q, W)
    X = fill!(_asMatrix(Xout), 0)            # the caller's array: x_p + y
    products = setup.setupProducts           # AZ, formed with the setup
    deflation.negative === nothing ||
        return _negativeCurvatureSolve!(Xout, setup, q, Wmatrix, products,
                                        workspace)
    if W === nothing && stiffZ !== nothing
        multiply!(X, stiffZ,
                  _onDeviceOf(Z, reshape(-solveLU(gramZ, βZ), :, 1)))
        rhs = _deflatedRightHandSide!(
            _scratch(workspace, :shiftedRhs, X, promote_type(T, eltype(X)),
                     size(X)...), q, X, deflation, workspace)
        products += 1
        # The certificate's scale, as for every solve(q): ‖b − UCβ‖.
        given = _stationaryRightHandSide!(
            _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q)
        rhsNorms = [norm(given)]
    elseif W === nothing
        given = _stationaryRightHandSide!(
            _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q)
        rhs, rhsNorms = _asMatrix(given), [norm(given)]
    else
        rhs, rhsNorms = Wmatrix, _columnNorms(Wmatrix)
        given = Wmatrix
    end
    _finiteRightHandSide(rhsNorms, given) ||
        return _nonFiniteSolve(Xout, factor)
    m = size(rhs, 2)
    TZ = _preconditionedEltype(setup, rhs)
    # E⁻¹B on the host, and the coarse solution E⁻¹Zᴴ·R of residuals R
    # (k × m). A B that is not finite (an overflow on the way) gives NaN, so
    # that the iteration ends by its own tests rather than by an exception.
    coarseSolve(B)::Matrix = all(isfinite, B) ? solveLU(E, B) :
                             fill!(similar(B, float(eltype(B))), NaN)
    coarse(R)::Matrix = coarseSolve(Array(multiply(Z', R)))
    # The directions' projection solves with Eᴴ: (AZ)ᴴP = 0 after it.
    Eadjoint = deflation.Eadjoint
    projectionSolve(B)::Matrix =
        Eadjoint === E ? coarseSolve(B) :
        all(isfinite, B) ? solveLU(Eadjoint, B) :
        fill!(similar(B, float(eltype(B))), NaN)
    # The preconditioned residual V made A-orthogonal to Z, in place: V̂ = ΠV,
    # Π = I − Z E⁻ᴴ(AZ)ᴴ. The recurrence's inner products are eᴴV̂, which
    # is eᴴV in exact arithmetic (Zᴴe = 0 after the coarse correction) and
    # the step that minimizes along the direction in floating point: e
    # keeps parts along Z at the products' rounding, which a
    # preconditioner that is large there (|D|⁻¹ on the near-null
    # coordinates of a wall's face, 10⁸ against 1) makes most of eᴴV, a
    # step hundreds of times too long (developer notes §7).
    project!(V)::AbstractMatrix =
        multiply!(V, Z,
                  _onDeviceOf(Z, projectionSolve(Array(multiply(AZ', V)))),
                  -1, true)
    # Where the coarse solve has left nothing outside Z, V and its part
    # along Z cancel to rounding, a direction that is no direction (its
    # curvature is the stiff columns', so the curvature test would pass it,
    # and its step would be the residual's rounding divided by its own):
    # the column is spent. So is one whose eᴴV̂ is not positive: what is
    # left of its error lies along Z, to rounding.
    spent(P, vNorms, ez)::Vector{Bool} =
        (_columnNorms(P) .<= _dependenceThreshold(RealT) .* vNorms) .|
        .!(ez .> 0)

    R = copyto!(_scratch(workspace, :recurrenceErrors, rhs, eltype(rhs),
                         size(rhs)...), rhs)
    γhost = coarse(R)
    γ = _onDeviceOf(Z, γhost)                # y₀ = Z E⁻¹ Zᴴ rhs
    multiply!(X, Z, γ, true, true)
    # The error the coarse solve leaves, rhs − AZγ, is resolved only above
    # the rounding of its own formation, k + 1 terms that cancel; at or
    # below it there is nothing left to iterate on (a size that is not
    # finite sets no such level). The caller's columns count one by one:
    # their coefficients are of the solution's size, and a stiff column's
    # product, of its own scale, must not multiply them.
    ks = stiffZ === nothing ? 0 : size(stiffZ, 2)
    terms = ks == size(Z, 2) ? norm(AZ) .* _columnNorms(γ) :
            (ks == 0 ? zeros(RealT, m) :
             norm(view(AZ, :, 1:ks)) .* _columnNorms(γhost[1:ks, :])) .+
            vec(transpose(_columnNorms(view(AZ, :, ks+1:size(Z, 2)))) *
                abs.(γhost[ks+1:end, :]))
    rounding = map(r -> isfinite(r) ? r : zero(r),
                   (size(Z, 2) + 1) * eps(RealT) .*
                   (_columnNorms(R) .+ terms))
    multiply!(R, AZ, γ, -1, true)
    # The coarse solve is as accurate as E allows. With stiff columns that
    # are nearly dependent, the error it leaves holds AZ times the error of
    # γ, far above the rounding of the subtraction, where it should be
    # orthogonal to Z. A second coarse solve finds that part, and where it
    # is most of what is left it is applied: one step of iterative
    # refinement, which the iteration's own corrections would take only
    # after a step along a direction made of that error.
    AP = _scratch(workspace, :directionProducts, rhs, TZ, size(rhs)...)
    δγ = coarse(R)
    multiply!(AP, AZ, _onDeviceOf(Z, δγ))
    refined = _columnNorms(AP) .> _columnNorms(R) ./ 2
    if any(refined)
        δγ = _onDeviceOf(Z, δγ .* transpose(refined))
        multiply!(X, Z, δγ, true, true)
        multiply!(R, AZ, δγ, -1, true)
    end
    V = _precondition!(_scratch(workspace, :preconditioned, rhs, TZ,
                                size(rhs)...), R, setup, q, workspace)
    vNorms = _columnNorms(V)
    P = copyto!(_scratch(workspace, :directions, rhs, TZ, size(rhs)...),
                project!(V))
    ez = real.(_columnDots(R, V))
    # Relative to the errors left after the coarse solve, which the iteration
    # works on: the stationarity error at x_p carries the rounding of the
    # stiff arguments along Z, which the coarse solve removes exactly, and
    # measured against it every column would stop at once.
    targetNorms = _columnNorms(R)
    active = (targetNorms .> rounding) .& .!spent(P, vNorms, ez)
    status = any(active) ? :maxIterations : :converged
    direction = nothing
    iterations = 0
    while any(active) && iterations < method.maxIterations
        iterations += 1
        applyA!(AP, q, P)
        products += m
        curvature = real.(_columnDots(P, AP))
        lengths² = _columnNorms(P) .^ 2
        stop, direction = _curvatureStop(curvature, lengths², active, P,
                                         method.curvatureTolerance * scale)
        stop === nothing || ((status = stop); break)
        stepLength = _deviceRow(X, [active[k] ? ez[k] / curvature[k] :
                                                zero(RealT) for k in 1:m])
        X .+= P .* stepLength
        R .-= AP .* stepLength
        γ = _onDeviceOf(Z, coarse(R) .* transpose(active))
        multiply!(X, Z, γ, true, true)
        multiply!(R, AZ, γ, -1, true)
        active .&= _columnNorms(R) .> max.(method.tolerance .* targetNorms,
                                           rounding)
        if !any(active)
            status = :converged
            break
        end
        _precondition!(V, R, setup, q, workspace)
        vNorms = _columnNorms(V)
        project!(V)
        ezNext = real.(_columnDots(R, V))
        conjugation = [active[k] ? ezNext[k] / ez[k] : zero(RealT)
                       for k in 1:m]
        P .= V .+ P .* _deviceRow(X, conjugation)
        ez = ezNext
        active .&= .!spent(P, vNorms, ez)
        if !any(active)
            status = :converged
            break
        end
    end

    # Certificates from the true errors of x_p + y, not the recurrence.
    return _cgResult(Xout, X, q, Wmatrix, normA, rhsNorms, status,
                     iterations, products, direction, factor, workspace)
end

# The space conjugate gradients deflate (`_deflatedCGSolve!`; developer
# notes §7): the stiff columns Z_s of the compression (`_stiffColumns`) and
# the caller's directions (`deflation`, or nothing), which
# `_callerDirections` turns into Ritz vectors Q̃ A-orthogonal to Z_s. The
# coarse basis is Z = [Z_s Q̃] with AZ, and the coarse matrix E = ZᴴAZ for
# the coarse correction, with `Eadjoint` for the directions' projection: the
# stiff columns' own (Hermitian) alone, diag(θ) for Q̃ alone (θ the Ritz
# values), and for both Zᴴ(AZ) as formed, with its adjoint; the scale of the
# deflated operator is the stiff columns' (below), or ‖A‖ without them. With
# the stiff columns' own (`stiffZ`, their Gram matrix, offsets and
# compression, for solve(q)'s start) and `negative`, a caller's unit
# direction of negative curvature, which ends the solve, or nothing. Nothing
# when there is nothing to deflate. Returns the pair (space, the products
# the setup took).
function _deflationSpace(method::ConjugateGradient, q::Quadratic{T},
                         normA::Real, directions)::Tuple where {T}
    RealT = real(T)
    stiff = _stiffColumns(method, q, normA)
    scale = stiff === nothing ? RealT(normA) : stiff.scale
    caller = directions === nothing ? nothing :
             _callerDirections(method, q, directions, stiff, scale)
    products = (stiff === nothing ? 0 : size(stiff.Z, 2)) +
               (caller === nothing ? 0 : caller.products)
    if caller === nothing || (isempty(caller.θ) && caller.negative === nothing)
        stiff === nothing && return nothing, products
        return merge(stiff, (; Eadjoint = stiff.E, stiffZ = stiff.Z,
                             negative = nothing)), products
    end
    if stiff === nothing
        E = Matrix(Diagonal(eltype(caller.Q).(caller.θ)))
        return (; Z = caller.Q, AZ = caller.AQ, E, Eadjoint = E,
                gramZ = nothing, βZ = nothing, scale, compressed = nothing,
                stiff = Int[], offsets = nothing, stiffZ = nothing,
                negative = caller.negative), products
    end
    # The coarse matrix in full, as formed, E = Zᴴ(AZ), for the coarse
    # correction (ZᴴR = 0 after it), and its adjoint (AZ)ᴴZ for the
    # directions' projection ((AZ)ᴴP = 0 after it). The caller's directions
    # are A-orthogonal to the stiff columns only to the rounding of the
    # products with them, which at the stiff columns' scale is a coupling
    # far above the caller's curvature, and the two products round it
    # differently: a block-diagonal E, or one made Hermitian, broke both
    # conditions at the caller's scale, and the iteration diverged.
    Z, AZ = hcat(stiff.Z, caller.Q), hcat(stiff.AZ, caller.AQ)
    E = Array(multiply(Z', AZ))
    return merge(stiff, (; Z, AZ, E, Eadjoint = Matrix(E'),
                         stiffZ = stiff.Z, negative = caller.negative)),
           products
end

# The caller's directions Q for `_deflationSpace` (developer notes §7): made
# A-orthogonal to the stiff columns Z_s (Q − Z_sE_s⁻¹(AZ_s)ᴴQ, so that their
# curvature is the complement's, which products resolve to the deflated
# scale), given an orthonormal basis of their span (unit columns, then the
# Gram matrix's eigenvectors twice, dropping directions dependent to
# `_dependenceThreshold`), and replaced by the Ritz vectors of A in it, with
# their Ritz values θ. Those with θ > flat = curvatureTolerance·scale are
# kept, as Q̃ and AQ̃ with θ; a θ < −flat proves A indefinite to the products'
# rounding, and its unit Ritz vector is `negative`; those between, unresolved,
# are dropped. Also the products taken. Nothing for an empty space.
function _callerDirections(method::ConjugateGradient, q::Quadratic{T},
                           directions::AbstractVecOrMat, stiff,
                           scale::Real)::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    TQ = stiff === nothing ? promote_type(T, eltype(directions)) :
         promote_type(eltype(stiff.Z), eltype(directions))
    Q = copyto!(similar(directions, TQ, q.n, size(directions, 2)),
                directions)
    size(Q, 2) == 0 && return nothing
    if stiff !== nothing
        coefficients = solveLU(stiff.E, Array(multiply(stiff.AZ', Q)))
        multiply!(Q, stiff.Z, _onDeviceOf(Q, coefficients), -1, true)
    end
    Q = _orthonormalColumns(Q)
    Q === nothing && return nothing
    AQ = applyA!(similar(Q), q, Q)
    products = size(Q, 2)
    θ, V = _rayleighRitz(Q, AQ)
    flat = RealT(method.curvatureTolerance) * RealT(scale)
    negative = nothing
    if θ[1] < -flat                         # ascending: the most negative
        w = multiply(Q, _onDeviceOf(Q, V[:, 1:1]))
        negative = vec(w ./ sqrt(sum(abs2, w)))
    end
    kept = findall(>(flat), θ)
    Vkept = _onDeviceOf(Q, V[:, kept])
    return (; Q = multiply(Q, Vkept), AQ = multiply(AQ, Vkept),
            θ = θ[kept], negative, products)
end

# An orthonormal basis of the span of the columns of Q, on its device: unit
# columns (zero and non-finite ones dropped), then the Gram matrix's
# eigenvectors twice, as in Cholesky QR's second step (developer notes §10),
# dropping the directions dependent to `_dependenceThreshold`. Nothing for an
# empty span.
function _orthonormalColumns(Q::AbstractMatrix
                             )::Union{Nothing, AbstractMatrix}
    RealT = real(eltype(Q))
    norms = _columnNorms(Q)
    nonzero = findall(x -> isfinite(x) && x > 0, norms)
    isempty(nonzero) && return nothing
    Q = Q[:, _indexSet(Q, nonzero)] ./ _deviceRow(Q, norms[nonzero])
    for pass in 1:2
        G = Array(multiply(Q', Q))
        values, vectors = hermitianEigen((G + G') / 2)
        keep = findall(>(_dependenceThreshold(RealT) *
                         maximum(values; init = zero(RealT))), values)
        isempty(keep) && return nothing
        Q = multiply(Q, _onDeviceOf(
            Q, vectors[:, keep] ./ transpose(sqrt.(values[keep]))))
    end
    return Q
end

# The stiff columns conjugate gradients deflate (`_deflationSpace`;
# developer notes §7): the compressed factor columns u₊ᵢ (developer notes §6)
# with |Λᵢ|‖u₊ᵢ‖² ≥ stiffness·d_max, whose products with a direction round at
# about ε|Λᵢ|‖u₊ᵢ‖², beyond what the rest of A resolves. Returns Z (n × k)
# and AZ on the device; the coarse matrix E = ZᴴAZ, the Gram matrix ZᴴZ and
# the columns' offsets β_Z on the host; and the scale of the deflated
# operator, d_max plus the columns kept in the iteration plus ε times the
# stiff ones (their share of a deflated direction's curvature is second
# order in the rounding); and for `_deflatedRightHandSide!` the compression,
# the stiff columns' positions and every column's offset. Nothing when no
# column is stiff, when E or ZᴴZ is singular to coreTolerance, without a
# factored part, or with rule parts.
function _stiffColumns(method::ConjugateGradient, q::Quadratic{T},
                       normA::Real)::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    (isfinite(method.stiffness) && q.lowRank !== nothing &&
     q.rules === nothing) || return nothing
    compressed = _compress(q, method.coreTolerance; bracket = false)
    p = length(compressed.Λhost)
    p == 0 && return nothing
    pointwiseNorm = _pointwiseNorm(q)
    dScale = pointwiseNorm > 0 ? pointwiseNorm : RealT(normA)
    weights = zeros(RealT, p)
    offsets = zeros(eltype(compressed.prototype), p)
    for group in compressed.groups
        weights[group.columns] .= abs.(compressed.Λhost[group.columns]) .*
                                  _columnNorms(group.U) .^ 2
        offsets[group.columns] .= Array(group.β)
    end
    stiff = findall(>=(RealT(method.stiffness) * dScale), weights)
    isempty(stiff) && return nothing
    k = length(stiff)
    selection = zeros(eltype(compressed.prototype), p, k)
    for (j, i) in enumerate(stiff)
        selection[i, j] = 1
    end
    TZ = promote_type(T, eltype(compressed.prototype))
    Z = _factorTimes!(similar(compressed.prototype, TZ, q.n, k), compressed,
                      selection)
    AZ = applyA!(similar(Z), q, Z)
    E = Array(multiply(Z', AZ))
    E = (E + E') / 2
    gramZ = Array(multiply(Z', Z))
    gramZ = (gramZ + gramZ') / 2
    # Coarse systems that do not resolve their own smallest values would do
    # harm (stiff columns that are nearly dependent in A's inner product):
    # then nothing is deflated.
    for M in (E, gramZ)
        values = abs.(hermitianEigen(M)[1])
        minimum(values) > method.coreTolerance * maximum(values) ||
            return nothing
    end
    rest = setdiff(1:p, stiff)
    scale = pointwiseNorm + sum(weights[rest]; init = zero(RealT)) +
            eps(RealT) * sum(weights[stiff])
    return (; Z, AZ, E, gramZ, βZ = offsets[stiff], scale, compressed, stiff,
            offsets)
end

# The stationarity error of solve(q) at x_p, where the stiff columns'
# factored arguments vanish (`_deflatedCGSolve!`), formed from the
# compression with those terms left out: b − (D + Ξ)x_p − ρ −
# Σᵢ u₊ᵢΛᵢ(u₊ᵢᴴx_p + β₊ᵢ) over the other columns i, ρ the compression's
# remainder. Leaving them out perturbs the stiff offsets by the rounding of
# Zᴴx_p, where the raw form's evaluation of the stiff arguments adds that
# rounding, of size ε‖A‖‖x_p‖, along Z to the right-hand side. Into E.
function _deflatedRightHandSide!(E::AbstractMatrix, q::Quadratic,
                                 Xp::AbstractMatrix, deflation::NamedTuple,
                                 workspace::Workspace)::AbstractMatrix
    (; compressed, stiff, offsets) = deflation
    _pointwiseErrors!(E, q, Xp)
    compressed.remainder === nothing || (E .-= compressed.remainder)
    ζ = zeros(eltype(offsets), length(offsets), 1)
    for group in compressed.groups
        ζ[group.columns, :] .= Array(_measure(compressed.layout, group, Xp))
    end
    coefficients = compressed.Λhost .* (ζ .+ offsets)
    coefficients[stiff, :] .= 0
    terms = _scratch(workspace, :deflatedTerms, E, eltype(E), size(E)...)
    E .-= _factorTimes!(terms, compressed, coefficients)
    q.b === nothing || (E .+= q.b)
    return E
end

# Where a conjugate gradient iteration stops on a direction's curvature
# pᴴAp, among the active columns: (:negativeCurvature, the unit direction)
# where pᴴAp < −flat·‖p‖², which proves A indefinite to the products'
# rounding; (:unresolvedCurvature, nothing) where |pᴴAp| ≤ flat·‖p‖², a
# curvature the products cannot resolve; (nothing, nothing) otherwise.
function _curvatureStop(curvature::AbstractVector, lengths²::AbstractVector,
                        active::AbstractVector, P::AbstractMatrix,
                        flat::Real)::Tuple
    j = findfirst(k -> active[k] && curvature[k] < -flat * lengths²[k],
                  eachindex(curvature))
    j === nothing ||
        return :negativeCurvature, vec(P[:, j:j]) ./ sqrt(lengths²[j])
    any(k -> active[k] && curvature[k] <= flat * lengths²[k],
        eachindex(curvature)) && return :unresolvedCurvature, nothing
    return nothing, nothing
end

# Conjugate gradients on A Z = G from Z = 0, column by column as in
# `_cgSolve!`, with each column's energy gᴴA⁻¹g bracketed by Gauss quadrature
# (developer notes §10). After k steps the Gauss rule ℓ = Σᵢ αᵢ rᵢᴴM⁻¹rᵢ is a
# lower bound, gᴴA⁻¹g − ℓ = ‖e_k‖²_A being the energy of z_k's error, and for
# 0 < μ ≤ λ_min(M⁻¹A) the Gauss–Radau rule bounds that energy above,
# ‖e_k‖²_A ≤ b_k = γ_k r_kᴴM⁻¹r_k (Meurant and Tichý 2013), with γ₀ = 1/μ and
#
#     γ_{k+1} = (γ_k − α_k)/(μ(γ_k − α_k) + δ_{k+1}),
#     δ_{k+1} = r_{k+1}ᴴM⁻¹r_{k+1} / r_kᴴM⁻¹r_k.
#
# The columns come in groups of equal size, `groups[j]` that of column j, and
# column j stops once (group size)·b_j ≤ tolerance·Σ ℓ over its group, so
# that each group's summed energy is bracketed to the relative tolerance. A
# column without a bound (μ = 0, or γ − α no longer positive, which rounding
# alone can make so) stops when its recurrence residual reaches
# method.tolerance relative to its right-hand side, as in solve!. With a
# bound, A ⪰ μM ≻ 0 is certified, and only a curvature pᴴAp ≤ 0 (a breakdown
# by rounding) stops the iteration as negative: the test of solve!,
# pᴴAp ≤ curvatureTolerance·‖A‖·‖p‖², would stop it wherever A's condition
# exceeds 1/curvatureTolerance, as on the stiff columns of subset sum.
#
# Only the active columns are multiplied (a last one beside a stale one).
# They form a block, the first a columns of the workspace's arrays (E, W, P
# and AP), and a column that stops leaves it for good, the block's last
# column taking its place (`_leaveBlock!`; developer notes §10). Z, the
# caller's array, holds each column's iterate in its own place. Returns the
# status, the iterations and products, each column's ℓ and b (Inf without a
# bound), the true residuals G − AZ in workspace storage (not where a
# curvature stops the iteration, :negativeCurvature or :unresolvedCurvature),
# and the number of columns active at each iteration.
function _quadratureSolve!(Z::AbstractMatrix, setup::NamedTuple,
                           method::ConjugateGradient, q::Quadratic{T},
                           G::AbstractMatrix, μ::Real,
                           groups::AbstractVector{<:Integer}, tolerance::Real,
                           workspace::Workspace)::NamedTuple where {T}
    RealT = real(T)
    μ = RealT(μ)
    c = size(G, 2)
    TZ = _preconditionedEltype(setup, G)
    fill!(Z, 0)
    E = copyto!(_scratch(workspace, :recurrenceErrors, G, eltype(G),
                         size(G)...), G)
    W = _precondition!(_scratch(workspace, :preconditioned, G, TZ, size(G)...),
                       E, setup, q, workspace)
    P = copyto!(_scratch(workspace, :directions, G, TZ, size(G)...), W)
    AP = _scratch(workspace, :directionProducts, G, TZ, size(G)...)
    # Each column's state, by its index j.
    ez = real.(_columnDots(E, W))                # rᴴM⁻¹r
    rhsNorms = _columnNorms(G)
    groupSize = [count(==(g), groups) for g in groups]
    bounded = fill(μ > 0, c)
    γ = fill(μ > 0 ? inv(μ) : RealT(Inf), c)
    lower = zeros(RealT, c)
    upper = [bounded[j] ? γ[j] * ez[j] : RealT(Inf) for j in 1:c]
    # The block: column order[p] at position p ≤ a, without the columns that
    # have nothing to solve.
    order = collect(1:c)
    idle = findall(j -> !(rhsNorms[j] > 0 && ez[j] > 0), 1:c)
    upper[idle] .= 0
    a = _leaveBlock!(order, c, idle, E, P)
    Zblock = _blockColumns(Z, order, a)
    status = a > 0 ? :maxIterations : :converged
    iterations = products = 0
    activeColumns = Int[]
    flat = μ > 0 ? zero(RealT) : RealT(method.curvatureTolerance * setup.normA)
    while a > 0 && iterations < method.maxIterations
        iterations += 1
        push!(activeColumns, a)
        columns = order[1:a]
        Pb, APb = view(P, :, 1:a), view(AP, :, 1:a)
        Eb, Wb = view(E, :, 1:a), view(W, :, 1:a)
        # A single column is multiplied beside a stale one: faer takes one
        # column through its matrix–vector kernel, which rounds differently
        # from its products of several, and the iterates would leave the
        # path they follow in a block (developer notes §10).
        width = a == 1 && c > 1 ? 2 : a
        applyA!(view(AP, :, 1:width), q, view(P, :, 1:width))
        products += width
        curvature = real.(_columnDots(Pb, APb))
        # With a certified node (flat = 0) the test is the sign alone, and
        # the lengths cost a reduction and a transfer for nothing.
        lengths² = iszero(flat) ? nothing : _columnNorms(Pb) .^ 2
        breakdown = iszero(flat) ? any(curvature .<= 0) :
                    any(curvature .<= flat .* lengths²)
        if breakdown
            # A negative curvature proves A indefinite, one within rounding
            # of zero proves nothing (`_curvatureStop`, as in the solves).
            stopLengths² = something(lengths², _columnNorms(Pb) .^ 2)
            status, _ = _curvatureStop(curvature, stopLengths², trues(a), Pb,
                                       flat)
            break
        end
        α = ez[columns] ./ curvature
        stepLength = _deviceRow(Z, α)
        Zblock .+= Pb .* stepLength
        Eb .-= APb .* stepLength
        lower[columns] .+= α .* ez[columns]
        _precondition!(Wb, Eb, setup, q, workspace; capacity = c)
        ezNext = real.(_columnDots(Eb, Wb))
        for (p, j) in enumerate(columns)
            bounded[j] || continue
            gap = γ[j] - α[p]
            if gap > 0
                γ[j] = gap / (μ * gap + ezNext[p] / ez[j])
                upper[j] = γ[j] * ezNext[p]
            else
                bounded[j], upper[j] = false, RealT(Inf)
            end
        end
        # Each group's Gauss rule, and the positions of the columns that have
        # met their share of it.
        groupLower = zeros(RealT, maximum(groups))
        for j in 1:c
            groupLower[groups[j]] += lower[j]
        end
        residualNorms = all(bounded[columns]) ? nothing : _columnNorms(Eb)
        stops = Int[]
        for (p, j) in enumerate(columns)
            done = iszero(ezNext[p]) ||
                   (bounded[j] ? groupSize[j] * upper[j] <=
                                 tolerance * groupLower[groups[j]] :
                                 residualNorms[p] <=
                                 method.tolerance * rhsNorms[j])
            done || continue
            push!(stops, p)
            iszero(ezNext[p]) && (upper[j] = zero(RealT))
        end
        if length(stops) == a
            status = :converged
            break
        end
        Pb .= Wb .+ Pb .* _deviceRow(Z, ezNext ./ ez[columns])
        ez[columns] .= ezNext
        if !isempty(stops)
            a = _leaveBlock!(order, a, stops, E, P)
            Zblock = _blockColumns(Z, order, a)
        end
    end
    if !(status in (:negativeCurvature, :unresolvedCurvature))
        applyA!(E, q, Z)
        E .= G .- E
        products += c
    end
    return (; status, iterations, products, lower, upper, errors = E,
            activeColumns)
end

# The quadrature's block (`_quadratureSolve!`) without the positions `stops`
# (ascending) among its first a: from the last of them down, each takes the
# column at the block's last position, with its error and direction (its own
# are no longer read; W and AP are recomputed before they are), and the block
# shrinks by one. Returns the new a.
function _leaveBlock!(order::Vector{Int}, a::Integer,
                      stops::AbstractVector{<:Integer}, E::AbstractMatrix,
                      P::AbstractMatrix)::Int
    for p in Iterators.reverse(stops)
        if p < a
            view(E, :, p) .= view(E, :, a)
            view(P, :, p) .= view(P, :, a)
            order[p], order[a] = order[a], order[p]
        end
        a -= 1
    end
    return a
end

# The columns of Z in the quadrature's block, in its order: a strided view
# while they are contiguous, through device indices otherwise.
_blockColumns(Z::AbstractMatrix, order::Vector{Int}, a::Integer
              )::AbstractMatrix =
    view(Z, :, _indexSet(Z, view(order, 1:a)))

# Z = M⁻¹E for the preconditioner of `setup` (`_cgSetup`): E itself without
# one, |D|⁻¹E, or with couplings T⁻ᴴ|D_T|⁻¹T⁻¹E, the inner factor in the
# workspace. Its arrays there keep `capacity` columns, of which E's are used,
# so that a caller whose block of columns shrinks (the quadrature's) keeps
# one of each.
function _precondition!(Z::AbstractMatrix, E::AbstractMatrix,
                        setup::NamedTuple, q::Quadratic, workspace::Workspace;
                        capacity::Integer = size(E, 2))::AbstractMatrix
    _preconditionPackage!(Z, E, setup, q, workspace; capacity)
    isempty(setup.rules) || _preconditionRules!(Z, E, setup.rules)
    return Z
end

# The package rows of `_precondition!` (all rows without rules).
function _preconditionPackage!(Z::AbstractMatrix, E::AbstractMatrix,
                               setup::NamedTuple, q::Quadratic,
                               workspace::Workspace;
                               capacity::Integer = size(E, 2)
                               )::AbstractMatrix
    (; factor, Minv) = setup
    Minv === nothing && return (Z .= E)
    factor === nothing && return (Z .= Minv .* E)
    inner = _scratch(workspace, :preconditionerInner, E,
                     _transformEltype(factor, E), size(E, 1),
                     max(capacity, size(E, 2)))
    size(inner, 2) == size(E, 2) || (inner = view(inner, :, axes(E, 2)))
    inner .= Minv .* _transform!(inner, factor, q.pointwise, E, :inverse,
                                 workspace; capacity)
    return _transform!(Z, factor, q.pointwise, inner, :inverseAdjoint,
                       workspace; capacity)
end

# The element type of M⁻¹E: Minv is real and keeps E's, and the factor basis
# may promote it.
function _preconditionedEltype(setup::NamedTuple, E::AbstractArray)::Type
    (; factor, Minv) = setup
    Minv === nothing && return eltype(E)
    factor === nothing && return promote_type(eltype(Minv), eltype(E))
    return _transformEltype(factor, _transformEltype(factor, E))
end

# A lower bound μ on λ_min(M⁻¹A) for the preconditioner M of `setup`
# (`_cgSetup`), the node of the Gauss–Radau bounds, certified by an inertia
# count: A − μM has no negative eigenvalue. M = |D| (with ‖A‖ for zero
# entries), or with couplings T|D_T|Tᴴ from the factorization at 0, for which
# A − μM = T(D_T − μ|D_T|)Tᴴ + UCUᴴ is congruent to the compression in the
# factor basis with the diagonal D_T − μ|D_T|; so in both cases the count is
# that of the compression with the diagonal d − μm, m = |d| (‖A‖ for zeros),
# by the bordered system with the options of a direct `eigenMethod`. The
# candidate is 7/8 of an estimate of λ_min (`_preconditionedEstimate`), at
# most 3/4, so that |dᵢ − μmᵢ| ≥ |dᵢ|/4 keeps the bordered system as small as
# A's own; after a count that fails, a quarter of it, four times. 0 when no
# bound is found: without a preconditioner, with an iterative eigenMethod,
# or where A is not certified positive definite.
function _preconditionedBound(q::Quadratic{T}, setup::NamedTuple,
                              eigenMethod::EigenMethod,
                              workspace::Workspace)::real(T) where {T}
    RealT = real(T)
    (; normA, factor, Minv) = setup
    # With rule parts the preconditioner is not diagonal: no certified node.
    (Minv === nothing || q.rules !== nothing ||
     !(eigenMethod isa Union{DirectEigen, InertiaCount})) && return zero(RealT)
    work = _subWorkspace(workspace, :preconditionedBound)
    compressed = factor === nothing ?
                 _compress(q, eigenMethod.coreTolerance; bracket = false) :
                 _compress(q, eigenMethod.coreTolerance, factor, normA,
                           _pointwiseNorm(q),
                           _groupsOnPairs(q, factor.pairs, work), work;
                           bracket = false)
    d = compressed.d
    m = ifelse.(iszero.(d), RealT(normA), abs.(d))
    estimate = _preconditionedEstimate(compressed, m, work)
    estimate > 0 || return zero(RealT)
    threshold = eigenMethod.smallDiagonal * compressed.dMax
    μ = min(7 * estimate / 8, RealT(3) / 4)
    for _ in 1:5
        _generalizedCount(compressed, m, μ, threshold, work) == 0 && return μ
        μ /= 4
    end
    return zero(RealT)
end

# An estimate of λ_min(N) for N = M^(−1/2)AM^(−1/2) = J + ŨΛŨᴴ, from the
# compression (A = D + UΛUᴴ, in the factor basis with couplings) and M's
# diagonal m: J = sign(d) and Ũ = m^(−1/2)U. In each sign class s, the
# class's coordinates orthogonal to the range of its rows Ũ_s are
# eigenvectors with eigenvalue s; on the rest N acts as
# S = diag(I, J_rest) + RΛRᴴ, with R₊ᴴR₊ = Ũ₊ᴴŨ₊ (from the eigendecomposition
# of that Gram matrix, p × p, whose null directions add eigenvalues 1 to S,
# harmless below 3/4) and the rows of the classes 0 and −1 of Ũ themselves.
# More of those than columns (p) leave a direction on which N ⪯ 0: 0.
function _preconditionedEstimate(compressed::_Compressed{RealT},
                                 m::AbstractVector,
                                 workspace::Workspace)::RealT where {RealT}
    (; layout, groups, d, Λhost) = compressed
    p = length(Λhost)
    rest = findall(d .<= 0)                      # the classes 0 and −1
    k = length(rest)
    k > p && return zero(RealT)
    p == 0 && return one(RealT)
    weights = ifelse.(d .> 0, inv.(m), zero(RealT))
    work = [_scratch(workspace, (:preconditionedGram, g), group.U,
                     eltype(group.U), size(group.U)...)
            for (g, group) in enumerate(groups)]
    for (group, scratch) in zip(groups, work)
        scratch .= _supportRows(weights, layout, group.support) .* group.U
    end
    gram = _weightedGram(compressed, work)
    values, vectors = hermitianEigen((gram + gram') / 2)
    R = sqrt.(max.(values, zero(RealT))) .* vectors'
    signs = ones(RealT, p)
    if k > 0
        R = vcat(R, _factorRows(compressed, rest) ./ sqrt.(Array(m[rest])))
        append!(signs, Array(sign.(d[rest])))
    end
    S = R * Diagonal(Λhost) * R'
    S = (S + S') / 2
    for i in eachindex(signs)
        S[i, i] += signs[i]
    end
    return min(RealT(first(hermitianEigen(S)[1])), one(RealT))
end

# The number of negative eigenvalues of the compression with the diagonal
# d − σm in place of d (A − σM, M's diagonal m), from its bordered system.
function _generalizedCount(compressed::_Compressed, m::AbstractVector,
                           σ::Real, threshold::Real,
                           workspace::Workspace)::Int
    (; layout, d, prototype, groups, pairs, Λ, Λhost, gram₊, normA, dMax,
       remainder) = compressed
    shifted = _Compressed(layout, d .- σ .* m, prototype, groups, pairs, Λ,
                          Λhost, gram₊, normA, dMax, remainder)
    return _inertiaCount(shifted, 0, threshold, workspace)
end

# =============================================================================
# Preconditioned Lanczos
# =============================================================================

function _definiteCheck(method::PreconditionedLanczos, q::Quadratic{T},
                        warmStart, rng,
                        workspace::Workspace)::EigenResult where {T}
    RealT = real(T)
    pointwiseNorm = _pointwiseNorm(q)
    # The rule terms' norms, for ‖A‖ and for the congruence at every shift.
    ruleNorms = _ruleNorms(q)
    normA = _normBound(q, pointwiseNorm, ruleNorms)
    # In the problem's precision: a Float64 target would promote the
    # confirming runs, and the returned vector, of a Float32 problem.
    target = RealT(method.tolerance) * normA
    # Decreases of the shift below this may be rounding: 100ε‖A‖ bounds the
    # error of a Rayleigh quotient computed from products with A.
    resolvable = max(target, _dependenceThreshold(RealT) * normA)
    # With couplings the congruence comes from the factorization of P − σ at
    # every shift; without, from D.
    coupled = method.preconditioner === :diagonal && q.pointwise !== nothing
    pairs = coupled ? _pairEigen(q, workspace) : nothing  # for every shift
    d = (method.preconditioner === :diagonal && q.D !== nothing && !coupled) ?
        q.D.diag : nothing
    # The floor's scale is d_max (with couplings the row-sum bound on
    # ‖D + Ξ‖), or ‖A‖ for a zero diagonal, or 1 for A = 0 (where a zero
    # floor would make M_σ^(−1/2) infinite).
    dMax = d === nothing ? zero(RealT) : _maxAbs(d)
    scale = coupled ? (pointwiseNorm > 0 ? pointwiseNorm :
                       normA > 0 ? normA : one(RealT)) :
            d === nothing ? zero(RealT) :
            dMax > 0 ? dMax : normA > 0 ? normA : one(RealT)
    floor = RealT(method.smallDiagonal) * scale
    factorizationError = 0.0

    # The start: the lowest Ritz vectors of the start block, and the Rayleigh
    # quotient of the first as the first shift.
    start, θ, products = _startBlock(q, method.blockSize, warmStart, rng)
    σ = RealT(first(θ))
    best, bestResidual = start[:, 1:1], RealT(Inf)
    status = :maxIterations
    confirming = false
    # The lower end a confirming run that found nothing below certifies: its
    # shift, or lower by its rounding (the exit test below).
    lowerBound = RealT(-Inf)
    iterations = 0
    while iterations < method.maxIterations
        iterations += 1
        # The run's shift: σ, or for a confirming run σ − resolvable, where
        # Sylvester's law turns "no negative Ritz value" into "no eigenvalue
        # below σ − resolvable" (see the exit test below).
        σRun = confirming ? σ - resolvable : σ
        if coupled
            factor = _factorPointwise(q, σRun, method.pointwise; pairs,
                                      workspace)
            factorizationError = max(factorizationError, factor.backwardError)
            scaling = inv.(sqrt.(max.(abs.(factor.d), floor)))
            q.rules === nothing || _scaleRuleRows!(scaling, q, ruleNorms)
            F = _Congruence(q, factor, scaling, σRun)
        else
            scaling = d === nothing ? nothing :
                      inv.(sqrt.(max.(abs.(d .- σRun), floor)))
            q.rules === nothing || scaling === nothing ||
                _scaleRuleRows!(scaling, q, ruleNorms)
            F = _Congruence(q, nothing, scaling, σRun)
        end

        θ₁, x̃, Nx̃, ritzVectors, runProducts, normN =
            _lanczosRun(X̃ -> _applyN(F, X̃, workspace), _toTilde(F, start),
                        method, workspace; exhaustive = confirming)
        products += runProducts
        # xᴴ(A − σRun)x = x̃ᴴNx̃ = θ₁, so the Rayleigh quotient of A at x is
        # σRun + θ₁/‖x‖². Outside a confirming run (σRun = σ) it is ≤ σ, since
        # the start block contains the previous x, whose quotient is σ.
        x = _fromTilde(F, x̃)
        x² = sum(abs2, x)
        λNext = σRun + θ₁ / x²
        xNext = x ./ sqrt(x²)
        # (A − σRun)x = F⁻ᴴNx̃, so the residual of A needs no new product.
        residual = norm(_residualMap(F, Nx̃) .+ (σRun - λNext) .* x) / sqrt(x²)
        if residual <= target
            # Confirm with a fresh product, against the Rayleigh quotient of
            # xNext that it gives: the quotient minimizes the residual, and
            # it rounds at the scale of xNext's own product. The shift λNext
            # is the same quotient in exact arithmetic but is computed through
            # the Krylov basis, whose products with A round at ε‖A‖; it steers
            # the iteration and is never reported.
            AxNext = applyA(q, xNext)
            residual = norm(AxNext .- _rayleighQuotient(xNext, AxNext) .* xNext)
            products += 1
        end
        if confirming && λNext >= σRun
            # A run at σ − resolvable, carried to invariance from fresh
            # random directions, found no negative eigenvalue of N (θ₁ ≥ 0):
            # by Sylvester's law no eigenvalue of A lies below σ − resolvable,
            # so σ is λ_min to within resolvable (the tolerance, or what
            # products with A resolve). It has converged if some vector met
            # the residual tolerance; otherwise the tolerance is out of reach.
            # Run at σ itself, the test accepted a decrease of up to
            # resolvable, which a congruence can produce from far above
            # λ_min: warm-started on a higher eigenvector, it returned that
            # eigenvalue as converged.
            residual <= target && ((best, bestResidual) = (xNext, residual))
            status = bestResidual <= target ? :converged : :stagnated
            # The test is exact to the rounding of the run's Ritz values,
            # δ = 100ε‖N‖, and x̃ᴴNx̃ ≥ −δ‖x̃‖² is xᴴ(A − σRun)x ≥ −δ‖F⁻¹x‖²:
            # no eigenvalue of A lies below σRun − δ‖F⁻¹‖². For a congruence
            # of unit range that is the products' rounding, which
            # `resolvable` holds; one of large range (a diagonal entry at
            # the floor under a factored part that is not small there)
            # raises it above, and the lower end is then σ less that
            # rounding (developer notes §7).
            rounding = _dependenceThreshold(RealT) * RealT(normN) *
                       _congruenceNorm(F, RealT)
            lowerBound = min(σRun, σ - rounding)
            break
        end
        # The new vector replaces the best one even when λNext ≥ σ: that is
        # rounding, at which the quotients cannot rank the two vectors, while
        # the new one, from the larger space, usually has the smaller
        # residual (keeping the old one instead stagnated where this
        # converges).
        best, bestResidual = xNext, residual
        # Confirm that the vector is the lowest, with a run from fresh random
        # directions, once it is an eigenpair to the tolerance, or once a run
        # finds no decrease: θ₁ ≥ 0 is impossible in exact arithmetic (the
        # start block contains x, whose pencil quotient is 0), so it means
        # rounding dominates and a restart would only regenerate the same
        # subspace. Otherwise restart from the lowest Ritz vectors at the new
        # shift.
        confirming = residual <= target || λNext >= σ
        start = confirming ?
                hcat(best, _randomBlock(rng, _prototype(q), T, q.n,
                                        method.blockSize)) :
                _fromTilde(F, ritzVectors)
        σ = λNext
    end
    # λ is reported as the Rayleigh quotient of w, from a product with w (for
    # a converged result it repeats the in-loop product), not as the last
    # shift, which rounds at ε‖A‖: on graded subset-sum Lagrangians the shift
    # was off the quotient of its own vector by up to 4e-4 at κ = 0.5 and
    # 3.5e7 at κ = 1, both below ε‖A‖ but far above the rounding of the
    # quotient.
    Aw = applyA(q, best)
    λ = _rayleighQuotient(best, Aw)
    residual = normA > 0 ? Float64(norm(Aw .- λ .* best) / normA) : 0.0
    # A confirmed fixed point whose final residual meets the tolerance has
    # converged. The in-loop test measures the residual through M_σ, whose
    # rounding can stay above a residual the final product resolves (graded
    # problems at tolerances below ε: 1e-26 against a tolerance of 1e-18).
    status === :stagnated && residual <= method.tolerance &&
        (status = :converged)
    bracket, negativeCount, coreRank =
        _lanczosSign(method, q, (lowerBound, λ), pointwiseNorm, normA,
                     workspace)
    # A lower end above λ, a Rayleigh quotient, is refuted by it (a rounding
    # beyond the one allowed for at the confirmation): where no count
    # decided, none is certified then.
    negativeCount === nothing && bracket[1] > bracket[2] &&
        (bracket = (RealT(-Inf), bracket[2]))
    return EigenResult(λ, vec(best), residual, status, iterations,
                       products + 1, negativeCount, factorizationError,
                       coreRank, bracket)
end

# The sign of λ_min where Lanczos's bracket (its lower end from the
# confirming run, λ) does not resolve it (developer notes §7): where a
# confirmed bracket meets the window ±singularTolerance·d_max, the
# structured counts of `InertiaCount` decide, one below +window and, if it
# finds eigenvalues, one below −window. The upper end λ is a Rayleigh
# quotient from products, right to their rounding 100ε‖A‖ only (normA is
# the run's ‖A‖), so it meets the window wherever it lies within that
# rounding of it; the lower end, the confirming shift or the run's rounding
# below the converged one, lies `resolvable` (at least that rounding) below
# the converged shift already. Returns the bracket, narrowed by the counts,
# the count of negative eigenvalues below −window (0 when none lies below
# +window) and the core's rank; the bracket as it is and nothing for both
# counts where no count was needed or possible (rule parts, no diagonal, or
# `signCounts = false`).
function _lanczosSign(method::PreconditionedLanczos, q::Quadratic{T},
                      bracket::Tuple, pointwiseNorm::Real, normA::Real,
                      workspace::Workspace)::Tuple where {T}
    RealT = real(T)
    lo, hi = bracket
    window = RealT(method.singularTolerance) * RealT(pointwiseNorm)
    rounding = _dependenceThreshold(RealT) * RealT(normA)
    (method.signCounts && q.rules === nothing && pointwiseNorm > 0 &&
     -Inf < lo < window && hi > -window - rounding) ||
        return bracket, nothing, nothing
    systems = _signSystems(method, q, workspace)
    # The counts certify their side of the window. The ends they leave are
    # the products': the confirming shift below and λ, a Rayleigh quotient,
    # above, each right to a product's rounding only, which in this regime
    # (d_max ≪ ‖A‖) exceeds the window. An end that contradicts a count is
    # that rounding: λ below the lower end, or with no eigenvalue below it,
    # which one count more finds. A bound the counts certify takes its
    # place, −window where they found an eigenvalue below it, and otherwise
    # the direct methods' bound from the structure (`_bracket`). Both ends
    # then hold λ_min to the window.
    if _countBelow(systems, window) == 0             # λ_min ≥ +window
        lo, negativeCount = max(lo, window), 0
        (hi < lo || (isfinite(hi) && _countBelow(systems, hi) == 0)) &&
            (hi = max(lo, RealT(last(_bracket(systems)))))
    else
        negativeCount = _countBelow(systems, -window)
        if negativeCount > 0                         # λ_min < −window
            (hi < -window && _countBelow(systems, hi) > 0) || (hi = -window)
            lo > hi && (lo = min(hi, RealT(first(_bracket(systems)))))
        else                                         # in the window
            lo, hi = max(lo, -window), min(hi, window)
            lo > hi && ((lo, hi) = (-window, window))
        end
    end
    return (lo, hi), negativeCount, systems.coreRank[]
end

# The structured counts that decide the sign below the products' resolution:
# `InertiaCount`'s shifted systems at the run's tolerance and factorization.
function _signSystems(method::PreconditionedLanczos, q::Quadratic,
                      workspace::Workspace)::_ShiftedSystems
    counter = InertiaCount(real(eltype(q));
                           singularTolerance = method.singularTolerance,
                           pointwise = method.pointwise)
    return _ShiftedSystems(q, counter, _subWorkspace(workspace, :sign))
end

# =============================================================================
# Helpers
# =============================================================================

# The checks of the methods' options.
function _checkNonnegative(; fields...)::Nothing
    for (name, value) in fields
        value >= 0 || throw(ArgumentError(
            "$name must be nonnegative; got $value"))
    end
end

_checkPreconditioner(kind::Symbol)::Bool = kind in (:none, :diagonal) ||
    throw(ArgumentError(
        "preconditioner must be :none or :diagonal; got :$kind"))

# The checks of an output of solve!: the solution's shape (x⊛ for
# W = nothing: a vector of length n; otherwise the shape of W) and element
# type.
function _checkSolution(q::Quadratic, X::AbstractVecOrMat, W,
                        name::String)::Nothing
    shape = W === nothing ? (q.n,) : size(W)
    W === nothing || size(W, 1) == q.n || throw(DimensionMismatch(
        "W has $(size(W, 1)) rows; expected n = $(q.n)"))
    size(X) == shape || throw(DimensionMismatch(
        "$name has size $(size(X)); the solution has size $shape"))
    T = W === nothing ? eltype(q) : promote_type(eltype(q), eltype(W))
    eltype(X) == T || throw(ArgumentError(
        "$name has element type $(eltype(X)); the solution has $T"))
    return nothing
end

# A deflation space for solve and solve! (`deflation`): nothing, or n rows,
# on the quadratic's device (copied there, with a warning, from elsewhere),
# as an n × k matrix.
function _checkDeflation(q::Quadratic, deflation, operation::String
                         )::Union{Nothing, AbstractMatrix}
    deflation === nothing && return nothing
    size(deflation, 1) == q.n || throw(DimensionMismatch(
        "deflation has $(size(deflation, 1)) rows; expected n = $(q.n)"))
    deflation = _matchDevice(_deviceArray(q), deflation, operation,
                             "deflation")
    return deflation isa AbstractVector ? reshape(deflation, :, 1) :
                                          deflation
end

# The outputs of solve! must not share memory with each other, with the wall
# sources W, or with the parts of q that the solve reads as right-hand sides.
function _checkUnaliased(q::Quadratic, W, outputs::AbstractArray...)::Nothing
    read = Any[W, q.b, q.D === nothing ? nothing : q.D.diag]
    foreach(part -> push!(read, part.d, part.o), something(q.offsets, ()))
    for (i, X) in enumerate(outputs)
        any(other -> other !== nothing && Base.mightalias(X, other), read) &&
            throw(ArgumentError(
                "an output of solve! shares memory with W or with the " *
                "quadratic"))
        any(j -> Base.mightalias(X, outputs[j]), 1:i-1) && throw(ArgumentError(
            "the outputs of solve! share memory"))
    end
    return nothing
end

# Run `solveInto` (outputs → results) on the quadratic's device: into the
# caller's arrays when they live there, and otherwise into arrays there,
# copied into the caller's afterwards (with a warning), the results then
# naming the caller's arrays.
function _intoCallerArrays(solveInto, q::Quadratic, operation::String,
                           outputs::AbstractArray...
                           )::Union{SolveResult, Tuple}
    like = _deviceArray(q)
    (like === nothing || all(X -> _sameDevice(like, X), outputs)) &&
        return solveInto(outputs...)
    elsewhere = first(X for X in outputs if !_sameDevice(like, X))
    _warnDeviceCopy(
        operation,
        "an output is on $(_deviceName(elsewhere)) but the quadratic is on " *
        "$(_deviceName(like)), so the solution is formed there and copied")
    inner = map(X -> _sameDevice(like, X) ? X : _similarOnDeviceOf(like, X),
                outputs)
    results = solveInto(inner...)
    for (X, Xinner) in zip(outputs, inner)
        X === Xinner || copyto!(X, _copyToDeviceOf(X, Xinner))
    end
    return results isa SolveResult ? _withSolution(results, only(outputs)) :
           Tuple(_withSolution(result, X)
                 for (result, X) in zip(results, outputs))
end

# definiteCheck and definiteCheck!, with their checks, for a direct method on
# `systems` from an earlier direct call at the same quadratic when given
# (`_ShiftedSystems(systems, method, workspace)`; built here when nothing).
function _checkedDefiniteCheck(q::Quadratic, method::EigenMethod, warmStart,
                               rng::AbstractRNG, workspace::Workspace,
                               systems;
                               plan::Union{Nothing, BlockPlan} = nothing
                               )::EigenResult
    _checkRules(q, "definiteCheck")
    q.n >= 1 || throw(ArgumentError("A is 0 × 0 and has no eigenvalues"))
    warmStart === nothing || size(warmStart, 1) == q.n ||
        throw(DimensionMismatch(
            "the warm start has $(size(warmStart, 1)) rows; expected " *
            "n = $(q.n)"))
    warmStart = _matchDevice(_deviceArray(q), warmStart, "definiteCheck",
                             "warmStart")
    # The direct methods follow the plan: by chunks, or through the shifted
    # systems of the whole quadratic.
    if systems === nothing && method isa Union{DirectEigen, InertiaCount}
        plan = _planOf(q, plan)
        _isChunked(plan) &&
            return _chunkedCheck(method, q, plan, rng, workspace)
        systems = _ShiftedSystems(q, method, workspace, plan)
    end
    systems === nothing &&
        return _definiteCheck(method, q, warmStart, rng, workspace)
    return _definiteCheck(method, q, warmStart, rng, workspace, systems)
end

function _definiteCheckInto!(w::AbstractVector, q::Quadratic,
                             method::EigenMethod, warmStart, rng::AbstractRNG,
                             workspace::Workspace, systems;
                             plan::Union{Nothing, BlockPlan} = nothing
                             )::EigenResult
    length(w) == q.n || throw(DimensionMismatch(
        "w has length $(length(w)); expected n = $(q.n)"))
    eltype(w) == eltype(q) || throw(ArgumentError(
        "w has element type $(eltype(w)); the eigenvector has the " *
        "quadratic's, $(eltype(q))"))
    result = _checkedDefiniteCheck(q, method, warmStart, rng, workspace,
                                   systems; plan)
    result.w === nothing && return result
    like = _deviceArray(q)
    like === nothing || _sameDevice(like, w) || _warnDeviceCopy(
        "definiteCheck!",
        "w is on $(_deviceName(w)) but the quadratic is on " *
        "$(_deviceName(like)), so the eigenvector is copied into w")
    copyto!(w, _sameDevice(w, result.w) ? result.w :
                                          _copyToDeviceOf(w, result.w))
    return _withEigenvector(result, w)
end

# A result with another array holding the same solution (or eigenvector).
_withSolution(r::SolveResult, X)::SolveResult =
    SolveResult(X, r.status, r.residual, r.iterations, r.products,
                r.direction, r.negativeCount, r.factorizationError,
                r.coreRank)
_withEigenvector(r::EigenResult, w)::EigenResult =
    EigenResult(r.λ, w, r.residual, r.status, r.iterations, r.products,
                r.negativeCount, r.factorizationError, r.coreRank, r.bracket,
                r.details)

# A result with `iterations` and `products` more counted: the work of the
# stages or rounds around the solve or check that gave it.
_withCounts(r::SolveResult, iterations::Integer,
            products::Integer)::SolveResult =
    SolveResult(r.x, r.status, r.residual, r.iterations + iterations,
                r.products + products, r.direction, r.negativeCount,
                r.factorizationError, r.coreRank)
_withCounts(r::EigenResult, iterations::Integer,
            products::Integer)::EigenResult =
    EigenResult(r.λ, r.w, r.residual, r.status, r.iterations + iterations,
                r.products + products, r.negativeCount, r.factorizationError,
                r.coreRank, r.bracket, r.details)

# =============================================================================
# Shared helpers (GPU safe)
# =============================================================================

(_zerosLike(proto, ::Type{T}, dims...)::AbstractArray{T}) where {T} =
    fill!(similar(proto, T, dims...), 0)

_asMatrix(V::AbstractVector)::AbstractMatrix = reshape(V, :, 1)
_asMatrix(V::AbstractMatrix)::AbstractMatrix = V

# The wall sources W as a dense matrix of the solve's element type (nothing
# for solve(q)): W itself when it is one, since it is only read, a converted
# copy otherwise.
function _columns(q::Quadratic, W)::Union{Nothing, AbstractMatrix}
    W === nothing && return nothing
    T = promote_type(eltype(q), eltype(W))
    return (W isa DenseArray && eltype(W) === T) ? _asMatrix(W) :
           _copyAs(T, _asMatrix(W))
end

# The eigenpair certificate ‖Aw − λw‖/‖A‖ of a unit vector w.
_eigenResidual(q::Quadratic, w, λ, normA)::Float64 =
    normA > 0 ? Float64(norm(applyA(q, w) .- λ .* w) / normA) : 0.0

# Column norms and column inner products, one scalar per column on the host.
_columnNorms(X::AbstractMatrix)::Vector{<:Real} =
    vec(Array(sqrt.(sum(abs2, _reducible(X); dims = 1))))
_columnDots(X::AbstractMatrix, Y::AbstractMatrix)::Vector =
    vec(Array(_columnSums(_innerTerm, X, Y)))
_columnAbsDots(X::AbstractMatrix, Y::AbstractMatrix)::Vector =
    vec(Array(_columnSums(_absTerm, X, Y)))

# The Rayleigh quotient xᴴ(Ax) of a unit column x, from x and the product Ax.
_rayleighQuotient(x::AbstractMatrix, Ax::AbstractMatrix)::Real =
    real(only(_columnDots(x, Ax)))

# A host vector as a 1 × m row on the device of `like`, for scaling columns.
_deviceRow(like, v::AbstractVector)::AbstractMatrix =
    _onDeviceOf(like, reshape(collect(v), 1, :))

# Random starting vectors: drawn on the host (in Float64, then converted, so
# that every precision sees the same numbers) and copied to the device.
(_randomBlock(rng, proto, ::Type{T}, n, k)::AbstractMatrix{T}) where {T} =
    _onDeviceOf(proto, T.(randn(rng, T <: Complex ? ComplexF64 : Float64,
                                n, k)))

# The residual of each column, its normwise backward error
# ‖eⱼ‖/(‖A‖‖xⱼ‖ + ‖rhsⱼ‖).
function _residuals(E, X, normA, rhsNorms)::Vector{<:Real}
    errorNorms = _columnNorms(E)
    scales = normA .* _columnNorms(X) .+ rhsNorms
    # A zero error is exact even when the scale is zero too (a zero column);
    # non-finite solutions stay non-finite and are reported as singular.
    return [iszero(e) ? zero(e) : e / scale
            for (e, scale) in zip(errorNorms, scales)]
end

# The errors E = rhs − A·X, computed from the parts of q into E (which must
# not alias X), of element type promote_type(eltype(q), eltype(X)). For
# `solve(q)` (W = nothing) this is b − Dx − UC(Uᴴx + β), half the gradient of
# q, in the factored form that keeps squared residuals exact, with the
# diagonal's offsets as −D_t(x − o_t); for `solve(q, W)` it is W − AX.
function _solveErrors!(E::AbstractMatrix, q::Quadratic, X::AbstractMatrix,
                       W)::AbstractMatrix
    W === nothing || return (applyA!(E, q, X); E .= W .- E)
    _pointwiseErrors!(E, q, X)
    if q.lowRank !== nothing
        for group in q.lowRank
            ζ = _measure(q.layout, group, X) .+ group.β
            _addFactorProduct!(E, q.layout, group, multiply(group.C, ζ), -1)
        end
    end
    q.rules === nothing || _applyRules!(E, q, X, -1)
    q.b === nothing || (E .+= q.b)
    return E
end

# −(D + Ξ)X into E, with the diagonal's offsets as −D_t(x − o_t), so that
# they stay with x (`_solveErrors!`).
function _pointwiseErrors!(E::AbstractMatrix, q::Quadratic,
                           X::AbstractMatrix)::AbstractMatrix
    if q.offsets !== nothing          # −D_t(x − o_t): the offsets kept with x
        fill!(E, 0)
        foreach(part -> (E .-= part.d .* (X .- part.o)), q.offsets)
    else
        q.D === nothing ? fill!(E, 0) : (E .= .-q.D.diag .* X)
    end
    q.couplings === nothing || _applyCouplings!(E, q, X, -1)
    return E
end

# The right-hand side b − UCβ of solve(q), formed explicitly (for the
# iterative methods and the scale of the residual only), into `rhs`; from
# `explicit`, b + Σₜ Dₜoₜ as `_explicitLinear(q)` gives it, when the caller
# has formed that already.
function _stationaryRightHandSide!(rhs::AbstractVector, q::Quadratic,
                                   explicit = missing)::AbstractVector
    if explicit === missing                   # b + Σₜ Dₜoₜ
        q.b === nothing ? fill!(rhs, 0) : copyto!(rhs, q.b)
        foreach(part -> (rhs .+= part.d .* part.o), something(q.offsets, ()))
    else                       # the same, already formed by _explicitLinear
        explicit === nothing ? fill!(rhs, 0) : copyto!(rhs, explicit)
    end
    if q.lowRank !== nothing
        for group in q.lowRank
            _addFactorProduct!(rhs, q.layout, group,
                               multiply(group.C, group.β), -1)
        end
    end
    return rhs
end

# The |D| preconditioner as the vector of its inverse entries, or nothing.
# With couplings these are the inverse entries of |D_T| from the
# factorization P = T D_T Tᴴ at σ = 0, the preconditioner being
# T⁻ᴴ|D_T|⁻¹T⁻¹.
function _diagonalPreconditioner(q::Quadratic, kind::Symbol, normA,
                                 factor = nothing
                                 )::Union{Nothing, AbstractVector}
    (kind === :none || iszero(normA)) && return nothing
    if factor === nothing
        q.D === nothing && return nothing
        magnitudes = abs.(q.D.diag)
    else
        magnitudes = abs.(factor.d)
    end
    return ifelse.(iszero.(magnitudes), inv(normA), inv.(magnitudes))
end

# The rank-dropping threshold of the orthonormalizations: a precision
# constant (the level at which directions are numerically dependent), not a
# tolerance.
(_dependenceThreshold(::Type{RealT})::RealT) where {RealT} = 100 * eps(RealT)

# Orthonormalize the columns of X by SVQB (Stathopoulos and Wu 2002): scale
# the columns to unit length, then with XᴴX = QΣQᴴ set X ← XQΣ^(−1/2), twice,
# for orthogonality to working precision. Directions with
# Σᵢ ≤ threshold·max Σ are numerically dependent and dropped, so the result
# may have fewer columns.
function _orthonormalize(X::AbstractMatrix)::AbstractMatrix
    RealT = real(eltype(X))
    threshold = _dependenceThreshold(RealT)
    for pass in 1:2
        size(X, 2) == 0 && break
        norms = _columnNorms(X)
        maximum(norms) > 0 || return X[:, 1:0]
        scaling = [ν > 0 ? inv(ν) : zero(ν) for ν in norms]
        σ, Q = hermitianEigen(Array(multiply(X', X)) .* scaling .*
                              transpose(scaling))
        keep = findall(>(threshold * maximum(σ)), σ)
        X = multiply(X, _onDeviceOf(X, scaling .* Q[:, keep] ./
                                       transpose(sqrt.(σ[keep]))))
    end
    return X
end

# The directions X orthonormalized against a basis V with orthonormal
# columns, for the Davidson methods' expansions: fewer columns than X has,
# or none, where they depend on V numerically. The normalization scales up
# what the projection left: of two nearly parallel directions it keeps their
# small difference, with the projection's rounding ε relative to X and so
# ε/δ relative to a difference of relative size δ; and against a basis that
# spans the whole space nothing but rounding is left at all. So the block is
# projected again while its overlap with V is above the type's resolution,
# and a column that stays there is dropped (it has nothing new). Without
# this the basis drifts from orthonormal, and a Ritz value from VᴴAV is then
# no Rayleigh quotient (developer notes §11).
function _orthonormalAgainst(V::AbstractMatrix,
                             X::AbstractMatrix)::AbstractMatrix
    new = _orthonormalize(_projectOut(_copyAs(eltype(V), X), V))
    threshold = _dependenceThreshold(real(eltype(V)))
    for pass in 1:2
        (size(new, 2) == 0 || _overlap(V, new) <= threshold) && break
        new = _orthonormalize(_projectOut(new, V))
    end
    (size(new, 2) == 0 || _overlap(V, new) <= threshold) && return new
    overlaps = vec(maximum(abs, Array(multiply(V', new)); dims = 1))
    return new[:, findall(<=(threshold), overlaps)]
end

# The largest |entry| of VᴴX for unit columns: how far X is from
# orthogonal to V.
_overlap(V::AbstractMatrix, X::AbstractMatrix)::Real =
    maximum(abs, Array(multiply(V', X)); init = zero(real(eltype(V))))

# Rayleigh–Ritz on a block V with orthonormal columns: the eigenpairs of the
# projected matrix Vᴴ(AV), on the host.
function _rayleighRitz(V::AbstractMatrix,
                       AV::AbstractMatrix)::Tuple{Vector, Matrix}
    H = Array(multiply(V', AV))
    return hermitianEigen((H + H') / 2)
end

# =============================================================================
# The direct methods: compression, the bordered system, inertia
# =============================================================================

# The structure the direct methods work with: the diagonal as a real vector
# (zeros when absent) and the factored part with its core compressed to an
# invertible diagonal, A = D + UΛUᴴ. The core is block diagonal over the
# factor groups, so each group is compressed on its own and keeps its
# support; Λ stacks the groups' values. In each group the columns that add
# nothing to A leave first, exactly zero columns and parallel columns whose
# cores cancel, and the other parallel columns collapse into one
# (`_reduceGroup`); the linear part of what leaves is kept apart, exactly,
# for the right-hand side of solve(q). Then the core is factored per
# connected component of its pattern (`_keptDecomposition`), C = QΛQᴴ with
# the values that are zero to their rounding dropped: U ← UQ₊, β ← Q₊ᴴβ.
# This is exact: (Uᴴx + β)ᴴC(Uᴴx + β) = (U₊ᴴx + β₊)ᴴΛ₊(U₊ᴴx + β₊). A column
# that no off-diagonal entry joins to another needs no factoring, so U keeps
# its stored entries exactly there, as for a diagonal core (one term, or a
# weighted sum of rank-one terms) and for an objective's column in a
# Lagrangian's group. A larger component is factored in the basis of its
# columns scaled to unit norm, to the accuracy of its entries
# (`_balancedComponent`). Every decision is relative to the scale of what it
# is about, never to the other groups' or components' (developer notes §6).
# `normA` and `dMax`, when given, are a larger quadratic's (a block plan's
# chunk takes the whole quadratic's scales).
function _compress(q::Quadratic{T}, coreTolerance::Real;
                   bracket::Bool = true,
                   pairs = _defaultPairs(q.layout, q.lowRank),
                   normA = nothing, dMax = nothing)::_Compressed where {T}
    RealT = real(T)
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) :
                          q.D.diag                    # read only
    # The compressed groups live where the factored part does.
    like = q.lowRank === nothing ? _prototype(q) : first(q.lowRank).U
    largest = _maxAbs(d)
    dMax === nothing && largest > 0 && (dMax = largest)
    return _compress(q.layout, d, q.lowRank, largest, coreTolerance,
                     _zerosLike(like, T, q.n, 0); normA, dMax, bracket,
                     pairs)
end

# The structure of q in the factor basis of P − σ = T D_T Tᴴ: the diagonal is
# D_T (already shifted, so the bordered systems take σ = 0), and group g's
# directions are T⁻¹E_gU_g on the closure of supp(g), with β_g and C_g
# unchanged, so everything below applies unchanged. `normA` = normBound(q)
# and `scale`, the row-sum bound on ‖D + Ξ‖ that serves as d_max, do not
# depend on σ and are passed in, and so can the groups' rows rotated on the
# pairs (`_groupOnPairs`), which do not depend on σ either.
function _compress(q::Quadratic{T}, coreTolerance::Real,
                   factor::_PointwiseFactor, normA, scale,
                   onPairs = _groupsOnPairs(q, factor.pairs),
                   workspace::Workspace = Workspace();
                   bracket::Bool = true,
                   pairs = _defaultPairs(q.layout,
                                         q.pointwise === nothing ? nothing :
                                         q.pointwise.closures)
                   )::_Compressed where {T}
    like = q.lowRank === nothing ? _prototype(q) : first(q.lowRank).U
    groups = q.lowRank === nothing ? nothing :
             [(U = _groupInFactorBasis(factor, closure, rows, workspace, g),
               β = group.β, C = group.C, support = closure.support)
              for (g, (group, closure, rows)) in
                  enumerate(zip(q.lowRank, q.pointwise.closures, onPairs))]
    return _compress(q.layout, factor.d, groups, scale, coreTolerance,
                     _zerosLike(like, T, q.n, 0); normA,
                     dMax = scale > 0 ? scale : normA, workspace, bracket,
                     pairs)
end

# The compression of the groups (anything with fields U, β, C and support)
# next to the real diagonal d; `pairs` lists the pairs (g, h), g ≤ h, of
# groups that may share a block (every pair that does: a block plan's).
# `pointwiseNorm` is the bound on the pointwise part that enters
# normBound(q). `normA` and `dMax`, when given, replace the
# values computed here (in the factor basis the Gram matrix of the
# transformed groups is not that of the raw ones, and d_max is the scale of
# D + Ξ), and are then not computed. The Gram matrix of U₊, which only
# DirectEigen's bracket reads (`_normU²`), is formed only with `bracket`.
function _compress(layout::BlockLayout, d, groups, pointwiseNorm,
                   coreTolerance::Real, prototype::AbstractMatrix{T};
                   normA = nothing, dMax = nothing,
                   workspace::Union{Nothing, Workspace} = nothing,
                   bracket::Bool = true,
                   pairs = _defaultPairs(layout, groups))::_Compressed where {T}
    RealT = real(T)
    TU = typeof(prototype)
    TB = typeof(_zerosLike(prototype, T, 0))
    if groups === nothing || sum(group -> size(group.U, 2), groups;
                                 init = 0) == 0
        normA = something(normA, pointwiseNorm)
        dMax = something(dMax, normA)
        return _Compressed(layout, d, prototype, _CompressedGroup{TU, TB}[],
                           Tuple{Int, Int}[], _zerosLike(prototype, RealT, 0),
                           RealT[],
                           zeros(T, 0, 0), normA, dMax, nothing)
    end
    gram = _stackedGram(layout, groups, pairs)
    # normBound(q), with the Gram matrix of the stacked U formed once.
    normA === nothing &&
        (normA = pointwiseNorm + _coreNorm(groups, RealT) *
                                 RealT(_gramNorm²(gram)))
    if dMax === nothing
        largest = _maxAbs(d)
        dMax = largest > 0 ? largest : normA
    end
    # A's norm and scale are those of the groups as given; then each group's
    # columns that add nothing to A leave, and its parallel columns collapse,
    # into a core over the columns it keeps (`_reduceColumns`).
    cores, gram, ρs = _reduceColumns(groups, gram, coreTolerance)
    remainder = _remainder(layout, groups, ρs, prototype, length(d))
    ends = cumsum([length(core.kept) for core in cores])
    rawColumns = [end_-length(core.kept)+1:end_
                  for (core, end_) in zip(cores, ends)]
    scales = _columnScales(gram)
    decompositions = [_keptDecomposition(core.C, scales[rawColumns[g]],
                                         coreTolerance)
                      for (g, core) in enumerate(cores)]
    compressedGroups = _CompressedGroup{TU, TB}[]
    kept = Int[]                                 # the groups that keep columns
    Λhost = RealT[]
    for (g, (group, core)) in enumerate(zip(groups, cores))
        values, Q, pieces = decompositions[g]
        isempty(values) && continue
        r = size(group.U, 2)
        if Q === nothing                         # every column alone
            columns = core.kept[pieces]
            U = columns == 1:r ? group.U : group.U[:, columns]
            β = length(pieces) == length(core.kept) ? core.β : core.β[pieces]
        elseif length(pieces) == 1 &&
               length(first(only(pieces))) == length(core.kept)
            # One component of every column kept: one product, U₊ = UQ̂, with
            # zero rows of Q̂ for the columns that left (so they are not
            # copied out).
            Q̂ = core.kept == 1:r ? Q :
                 (Q̂ = zeros(eltype(Q), r, size(Q, 2)); Q̂[core.kept, :] .= Q;
                  Q̂)
            Q̂device = _onDeviceOf(group.U, Q̂)
            # Into the caller's storage, per shift, when there is a workspace.
            U = workspace === nothing ? multiply(group.U, Q̂device) :
                multiply!(_scratch(workspace, (:compressedU, g), group.U,
                                   promote_type(eltype(group.U),
                                                eltype(Q̂device)),
                                   size(group.U, 1), length(values)),
                          group.U, Q̂device)
            β = multiply(_onDeviceOf(group.U, Q)', core.β)
        else                                     # several components
            U, β = _compressByPieces(group, core, pieces, workspace, g)
        end
        columns = length(Λhost)+1:length(Λhost)+length(values)
        append!(Λhost, values)
        push!(compressedGroups, _CompressedGroup(group.support, U, β, columns))
        push!(kept, g)
    end
    p = length(Λhost)
    # The pairs of the groups kept, numbered as they are kept.
    position = zeros(Int, length(groups))
    position[kept] .= eachindex(kept)
    keptPairs = Tuple{Int, Int}[(position[g], position[h])
                                for (g, h) in pairs
                                if position[g] > 0 && position[h] > 0]
    bracket || return _Compressed(layout, d, prototype, compressedGroups,
                                  keptPairs, _onDeviceOf(prototype, Λhost),
                                  Λhost, nothing, normA, dMax, remainder)
    gram₊ = _compressedGram(gram, p, keptPairs, kept, rawColumns,
                            decompositions, compressedGroups)
    return _Compressed(layout, d, prototype, compressedGroups, keptPairs,
                       _onDeviceOf(prototype, Λhost), Λhost, gram₊, normA,
                       dMax, remainder)
end

# ‖U₊‖₂² of the stacked U₊ of a compression made with `bracket`: the largest
# eigenvalue of its Gram matrix. Only the bracket of λ_min reads it, so it
# is found when a bracket is asked for, not with every compression: a solve
# never pays for its eigenvalues (developer notes §6).
function _normU²(compressed::_Compressed{RealT})::RealT where {RealT}
    gram₊ = compressed.gram₊
    return RealT(_gramNorm²((gram₊ + gram₊') / 2))
end

# The Gram matrix of a compression's stacked U₊, Q₊ᴴ(UᴴU)Q₊, block by block
# (Q₊ is block diagonal: a selection of columns for a diagonal core), over
# the pairs that may share a block and their mirrors; the other blocks are
# zero. A function of its own so that its loop, G² steps where every pair of
# groups shares a block, is compiled for the type of the Gram matrix, which
# `_reduceColumns` leaves to run time.
function _compressedGram(gram::AbstractMatrix, p::Integer, keptPairs,
                         kept::AbstractVector{<:Integer}, rawColumns,
                         decompositions, compressedGroups)::Matrix
    gram₊ = zeros(eltype(gram), p, p)
    for (a, b) in keptPairs, (g, h) in (a == b ? ((a, b),) : ((a, b), (b, a)))
        gk, hk = kept[g], kept[h]
        block = gram[rawColumns[gk], rawColumns[hk]]
        _, Qh, keepH = decompositions[hk]
        block = Qh === nothing ? block[:, keepH] : multiply(block, Qh)
        _, Qg, keepG = decompositions[gk]
        block = Qg === nothing ? block[keepG, :] : multiply(Qg', block)
        gram₊[compressedGroups[g].columns, compressedGroups[h].columns] .=
            block
    end
    return gram₊
end

# Each group's core over the columns it keeps (`_reduceGroup`), as
# (kept, β, C): the columns of U that remain, their offsets and their core,
# which are the group's own (kept = 1:r) when nothing is reduced; the stacked
# Gram matrix of the columns that remain; and for each group the coefficients
# ρ_g of the linear part of what left it (nothing for none).
function _reduceColumns(groups, gram::AbstractMatrix,
                        tolerance::Real)::Tuple
    columns = _groupColumns(groups)
    reductions = [_reduceGroup(group, gram[columns[g], columns[g]], tolerance)
                  for (g, group) in enumerate(groups)]
    cores = [reduction === nothing ?
             (kept = 1:size(group.U, 2), β = group.β, C = group.C) :
             first(reduction)
             for (group, reduction) in zip(groups, reductions)]
    ρs = [reduction === nothing ? nothing : last(reduction)
          for reduction in reductions]
    all(isnothing, reductions) && return cores, gram, ρs
    rows = reduce(vcat, [collect(columns[g][core.kept])
                         for (g, core) in enumerate(cores)])
    return cores, gram[rows, rows], ρs
end

# The linear part of what left the groups, Σ_g E_gU_gρ_g over the groups as
# given, on their device and in their basis (in a factor basis T⁻¹ applies to
# it as to the right-hand side); nothing when nothing left.
function _remainder(layout::BlockLayout, groups, ρs, prototype::AbstractMatrix,
                    n::Integer)::Union{Nothing, AbstractVector}
    all(isnothing, ρs) && return nothing
    T = promote_type(eltype(prototype),
                     mapreduce(eltype, promote_type, filter(!isnothing, ρs)))
    remainder = fill!(similar(prototype, T, n), 0)
    for (group, ρ) in zip(groups, ρs)
        ρ === nothing ||
            _addFactorProduct!(remainder, layout, group,
                               _onDeviceOf(group.U, ρ), true)
    end
    return remainder
end

# One group with the columns that add nothing to A removed and its parallel
# columns collapsed into one, as ((kept, β′, C′), ρ): the columns of U it
# keeps, their offsets and core; or nothing when it has neither. ρ (nothing
# when zero) gives the linear part Uρ that the reduced group no longer
# carries, which solve(q) takes into its right-hand side
# (`_borderedSolve!`). Columns u_c = α_c u_k (to within
# `tolerance`, coreTolerance, of ‖u_c‖, by the residual), and exactly zero
# columns (α_c = 0), give U = U′P with U′ the columns kept and P (r′ × r)
# their coefficients, so that
#
#     UCUᴴ = U′C′U′ᴴ,   C′ = PCPᴴ,   UCβ = U′c,   c = PCβ,
#
# with the entries of C′ that cancel to their rounding (at or below
# `tolerance` times the magnitude of their terms) set to zero: the cores of
# equal columns with opposite signs, which add nothing to A, leave a zero
# row. C′ is block diagonal over its connected components, so the offsets β′
# are chosen component by component, for the columns K of each:
#
# - nothing folded into K: the stored core C_KK and offsets β_K, exactly,
#   and ρ_K = Σ_{j∉K} C_Kj β_j, the coupling to the columns that left or
#   that cancel against K's;
# - folded columns, and no eigenvalue of C′_KK at or below `tolerance` times
#   its largest: β′_K = C′_KK⁻¹c_K completes the square, so A sees U′C′U′ᴴ,
#   the stationary equation the same linear part, and only the constant
#   changes, which no solve sees;
# - otherwise β′_K = 0 and ρ_K = c_K, the component's whole linear part.
#
# The columns kept are copies, so U′ is exact, and a component that keeps
# its offsets (an objective's column) keeps the factored form that protects
# x⊛ when they are large. Without the reduction, an interval's sides u and −u
# rotate together into a column of rounding noise with a large offset,
# columns in different components (a column the objective and a constraint
# share with different offsets) both reach the bordered system, singular to
# within its condition number, about uᴴD⁻¹u, and columns that cancel in A, or
# that span less than their number (two product stars on the sides u and
# −u), reach it with rows that differ only through Λ⁻¹, which it loses once
# ‖u‖²/(d − σ) exceeds 1/ε: the counts were wrong (developer notes §6).
function _reduceGroup(group, G::AbstractMatrix,
                      tolerance::Real)::Union{Nothing, Tuple}
    r = size(group.U, 2)
    r == 0 && return nothing
    norms² = real.(diag(G))
    # A zero column has a zero Gram entry; so does a column whose squares
    # underflow, so those are checked entry by entry.
    zeroColumn = falses(r)
    possible = findall(iszero, norms²)
    isempty(possible) ||
        (zeroColumn[possible] .=
             vec(Array(_columnMaxima(abs, group.U[:, possible]))) .== 0)
    into = collect(1:r)                     # u_c = α_c u_(into c)
    α = ones(eltype(G), r)
    # Parallel columns have cos² = |gᵢⱼ|²/(gᵢᵢgⱼⱼ) within the Gram matrix's
    # rounding of 1, about nε, so only pairs above 1 − 5nε (or 1/2) are tried
    # by the residual itself: a filter that saves work and decides nothing.
    candidate = max(1 - 5 * size(group.U, 1) * eps(real(eltype(G))), 1 / 2)
    for a in 1:r, b in a+1:r
        (into[a] == a && into[b] == b && norms²[a] > 0 && norms²[b] > 0) ||
            continue
        abs2(G[a, b]) >= candidate * norms²[a] * norms²[b] || continue
        ratio = G[a, b] / norms²[a]
        residual² = _sumOf((x, y, s) -> abs2(y - s * x), view(group.U, :, a),
                           view(group.U, :, b), ratio)
        residual² <= tolerance^2 * norms²[b] || continue
        into[b], α[b] = a, ratio
    end
    kept = findall(c -> into[c] == c && !zeroColumn[c], 1:r)
    length(kept) == r && return nothing
    C, β = Array(group.C), Array(group.β)
    P = zeros(promote_type(eltype(G), eltype(C)), length(kept), r)
    for c in 1:r
        zeroColumn[c] || (P[searchsortedfirst(kept, into[c]), c] = α[c])
    end
    collapsed = multiply(multiply(P, C), P')
    collapsed = (collapsed + collapsed') / 2
    # (Both triangles by one threshold: the products associate differently.)
    magnitudes = multiply(multiply(abs.(P), abs.(C)), abs.(P'))
    magnitudes = max.(magnitudes, magnitudes')
    collapsed[abs.(collapsed) .<= tolerance .* magnitudes] .= 0
    linear = multiply(P, multiply(C, β))
    offsets = zeros(eltype(linear), length(kept))
    ρ = zeros(eltype(linear), r)
    for component in _coreComponents(collapsed)
        K = kept[component]
        if !any(c -> into[c] != c && insorted(into[c], K), 1:r)
            collapsed[component, component] .= C[K, K]
            offsets[component] .= β[K]
            outside = setdiff(1:r, K)
            ρ[K] .= multiply(C[K, outside], β[outside])
        else
            block = collapsed[component, component]
            values = hermitianEigen(block)[1]
            if minimum(abs, values) > tolerance * maximum(abs, values)
                offsets[component] .= solveLU(block, linear[component])
            else
                ρ[K] .= linear[component]
            end
        end
    end
    return (kept = kept, β = _onDeviceOf(group.β, offsets), C = collapsed),
           _nonzero(ρ)
end

# A vector, or nothing when it is zero.
_nonzero(v::AbstractVector)::Union{Nothing, AbstractVector} =
    all(iszero, v) ? nothing : v

# The kept part of a group's core, per connected component of its pattern
# (two columns are joined by a nonzero off-diagonal entry), as
# (values, Q, pieces), the group's columns rotating by Q (r × p). A column
# alone keeps its diagonal entry, exactly, unless that is zero or its
# reciprocal overflows (`_invertible`); a component of several columns keeps
# the values its factorization resolves (`_balancedComponent`). A core whose
# columns are all alone gives (the values kept, nothing, their columns).
# Otherwise the values follow the components in order of their first
# columns, a component's in nondecreasing order, Q is block structured (unit
# columns for the columns alone), and `pieces` lists, for each component
# that keeps a value, its columns, its factor (nothing for a column alone)
# and the positions of its values.
function _keptDecomposition(core::AbstractMatrix, scales::AbstractVector,
                            tolerance::Real)::Tuple
    core = Array(core)
    RealT = real(eltype(core))
    components = _coreComponents(core)
    if length(components) == size(core, 1)           # every column alone
        values = RealT[real(core[j, j]) for j in axes(core, 1)]
        keep = findall(_invertible, values)
        return values[keep], nothing, keep
    end
    values = RealT[]
    pieces = Tuple{Vector{Int}, Union{Nothing, Matrix{eltype(core)}},
                   UnitRange{Int}}[]
    for columns in components
        if length(columns) == 1
            value = real(core[only(columns), only(columns)])
            _invertible(value) || continue
            λ, V = [value], nothing
        else
            λ, V = _balancedComponent(core[columns, columns],
                                      scales[columns], tolerance)
            isempty(λ) && continue
        end
        positions = length(values)+1:length(values)+length(λ)
        append!(values, λ)
        push!(pieces, (columns, V, positions))
    end
    Q = zeros(eltype(core), size(core, 1), length(values))
    for (columns, V, positions) in pieces
        V === nothing ? (Q[only(columns), only(positions)] = 1) :
                        (Q[columns, positions] .= V)
    end
    return values, Q, pieces
end

# The kept values and factor of a core component of several columns,
# factored with its columns scaled to unit norm by the powers of two N (so
# exactly): NCN = Q̃Λ̃Q̃ᴴ (`_pivotedFactor`), and C = (N⁻¹Q̃)Λ̃(N⁻¹Q̃)ᴴ, whose
# columns N⁻¹Q̃ rotate the component's. Returns (Λ̃₊, N⁻¹Q̃₊). The core's own
# eigenvectors mix columns of any scale: a product family's core [0 ½; ½ 0]
# on its written side (of norm about 10⁻³ at level one) and its fixed side 1
# (of norm √n) gives (u ± 1)/√2, two nearly parallel columns that made the
# bordered system's condition number grow like n². The factorization is
# accurate to the sizes of NCN's entries rather than to ε‖NCN‖: a product's
# written side at a tiny multiplier beside a fixed side with a diagonal entry
# has a small value far below ε times the large one that still decides
# λ_min, which a normwise eigensolver returns as rounding noise or zero
# (developer notes §6).
function _balancedComponent(core::AbstractMatrix, N::AbstractVector,
                            tolerance::Real)::Tuple{Vector, Matrix}
    values, Q = _pivotedFactor(N .* core .* transpose(N), tolerance)
    return values, Q ./ N
end

# Powers of two within a factor of two of the columns' norms, from the
# diagonal of their Gram matrix; one for a zero column.
function _columnScales(gram::AbstractMatrix)::Vector
    RealT = real(eltype(gram))
    scale(ν²)::RealT = (ν = sqrt(max(real(ν²), zero(RealT)));
                        ν > 0 && isfinite(ν) ? ldexp(one(RealT), exponent(ν)) :
                                               one(RealT))
    return [scale(gram[i, i]) for i in axes(gram, 1)]
end

# The connected components of the pattern of a Hermitian core (on the host),
# each a sorted list of columns, in order of their first columns.
function _coreComponents(core::AbstractMatrix)::Vector{Vector{Int}}
    r = size(core, 1)
    root = collect(1:r)
    for j in 1:r, i in j+1:r
        iszero(core[i, j]) && continue
        a, b = _findRoot!(root, i), _findRoot!(root, j)
        a == b || (root[max(a, b)] = min(a, b))  # the smaller column stays root
    end
    roots = [_findRoot!(root, i) for i in 1:r]
    return [findall(==(k), roots) for k in unique(roots)]
end

# U₊ and β₊ of a group whose core (over the columns `core.kept` of U, with
# the offsets `core.β`) has several components (`_keptDecomposition`): the
# column of a component of one column is copied, exactly, and a larger
# component's columns are rotated by its factor. U₊ goes into the caller's
# storage when there is a workspace.
function _compressByPieces(group, core, pieces, workspace,
                           g)::Tuple{AbstractMatrix, AbstractVector}
    T = promote_type(eltype(group.U), eltype(core.C))
    rows = size(group.U, 1)
    p = last(last(last(pieces)))
    U = workspace === nothing ? similar(group.U, T, rows, p) :
        _scratch(workspace, (:compressedU, g), group.U, T, rows, p)
    β = similar(group.β, T, p)
    for (columns, V, positions) in pieces
        if V === nothing
            j = only(columns)
            k = core.kept[j]
            view(U, :, positions) .= view(group.U, :, k:k)
            view(β, positions) .= view(core.β, j:j)
        else
            V₊ = _onDeviceOf(group.U, V)
            multiply!(view(U, :, positions), group.U[:, core.kept[columns]],
                      V₊)
            view(β, positions) .= multiply(V₊', core.β[columns])
        end
    end
    return U, β
end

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

# The diagonal of U₊ΛU₊ᴴ, on the device.
function _factorDiagonal(compressed::_Compressed)::AbstractVector
    (; layout, groups, d, Λ) = compressed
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

function _partition(compressed::_Compressed{RealT}, center::Real,
                    threshold::Real)::_Partition where {RealT}
    (; d) = compressed
    small = abs.(d .- RealT(center)) .<= threshold
    S = findall(small)
    isempty(S) && return _Partition(small, S,
                                    zeros(eltype(compressed.prototype), 0,
                                          length(compressed.Λhost)),
                                    RealT[])
    return _Partition(small, S, _factorRows(compressed, S), Array(d[S]))
end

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
# and A − σI is singular exactly when B is. No division by a small dᵢ − σ
# ever happens. B is equilibrated by a congruence with a diagonal of powers of
# two (`_equilibration`), which introduces no rounding and changes neither
# the solution (rescaled back) nor the inertia.
_borderedSystem(compressed::_Compressed, σ::Real, threshold::Real,
                workspace::Workspace = Workspace();
                forSolving::Bool = true)::_BorderedSystem =
    _borderedSystem(compressed, σ, _partition(compressed, σ, threshold),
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
# the same.
function _equilibration(B::AbstractMatrix{T},
                        m::Integer)::Vector{real(T)} where {T}
    RealT = real(T)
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
            scaling[i] = RealT(2)^(-exponent(largest))
        end
    end
    return scaling
end

# The number of eigenvalues of A below the shift of `system`, with i₋(B) from
# a Bunch–Kaufman factorization of B (Sylvester's law of inertia).
function _inertiaCount(compressed::_Compressed,
                       system::_BorderedSystem)::Int
    negativeB = isempty(system.B) ? 0 : _negativeInertia(system.B)
    return system.negativeRest + negativeB - count(>(0), compressed.Λhost)
end

# i₋(B) of a bordered matrix, which must be finite: factoring a matrix with
# an entry that is not finite gives pivots that are not numbers, each backend
# its own, and counting the negative ones would count nothing. Finite parts
# get here only where their scales overflow in B (a square, or the
# reciprocal of a subnormal).
function _negativeInertia(B::AbstractMatrix)::Int
    all(isfinite, B) || throw(ArgumentError(
        "the bordered system of A − σ has entries that are not finite: the " *
        "scales of A's parts overflow in it, so no count can be trusted; " *
        "rescale the quadratic"))
    return hermitianInertia(B)[2]
end

_inertiaCount(compressed::_Compressed, σ::Real, threshold::Real,
              workspace::Workspace = Workspace())::Int =
    _inertiaCount(compressed, _borderedSystem(compressed, σ, threshold,
                                              workspace; forSolving = false))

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

# =============================================================================
# The shifted systems of the direct methods
# =============================================================================

# The shifted systems A − σ of one call of a direct method, from which its
# counts, brackets and solves come. What does not depend on the shift is
# computed once: the compression, the scales, and with couplings the pairs'
# eigendecompositions and the groups' rows rotated on the pairs. Three cases,
# by the pointwise part P = D + Ξ:
#
# - no couplings: q's compression holds at every shift, the bordered systems
#   take the shift σ, and T is the identity (no factorization);
# - pairs only: the factorization at 0 gives P − σ = T(D_T − σ)Tᴴ at every
#   shift, so q is compressed once, in its factor basis, and the bordered
#   systems take σ;
# - larger components: P − σ is factored at each shift and q compressed in
#   that factor basis, where the bordered systems take 0 (D_T is already
#   shifted).
#
# In the first two cases `fixed` holds the factorization (nothing without
# couplings) and the compression. `method` is a DirectSolve, DirectEigen or
# InertiaCount, for smallDiagonal, coreTolerance and pointwise; `workspace`
# holds the storage of the bordered systems and solves.
function _ShiftedSystems(q::Quadratic{T}, method, workspace::Workspace,
                         plan::BlockPlan = blockPlan(q; path = :whole);
                         scales::Union{Nothing, NamedTuple} = nothing
                         )::_ShiftedSystems where {T}
    RealT = real(T)
    # With rule parts: the coupled systems (src/rules/coupled.jl).
    q.rules === nothing ||
        return _checkFinite(_ruleShiftedSystems(q, method, workspace, plan))
    if q.pointwise === nothing
        compressed = scales === nothing ?
                     _compress(q, method.coreTolerance; pairs = plan.pairs) :
                     _compress(q, method.coreTolerance; pairs = plan.pairs,
                               scales.normA, scales.dMax)
        _checkFinite(compressed.normA)
        return _ShiftedSystems(q, method, workspace, nothing, nothing,
                               (nothing, compressed), compressed.normA,
                               zero(RealT), compressed.dMax, Ref(0.0),
                               Ref(length(compressed.Λhost)), nothing, plan)
    end
    pairs = _pairEigen(q, workspace)
    onPairs = _groupsOnPairs(q, pairs, workspace)
    scale = scales === nothing ? _pointwiseNorm(q) : scales.scale
    normA = scales === nothing ? _normBound(q, scale) : scales.normA
    _checkFinite(normA)
    factorizationError = Ref(0.0)
    fixed = nothing
    coreRank = Ref(-1)                     # known at the first compression
    if _shiftInvariant(q)
        factor = _factorPointwise(q, zero(RealT), method.pointwise; pairs,
                                  workspace)
        factorizationError[] = factor.backwardError
        fixed = (factor, _compress(q, method.coreTolerance, factor, normA,
                                   scale, onPairs, workspace;
                                   pairs = plan.pairs))
        coreRank[] = length(last(fixed).Λhost)
    end
    dMax = scales === nothing ? (scale > 0 ? scale : normA) : scales.dMax
    return _ShiftedSystems(q, method, workspace, pairs, onPairs, fixed, normA,
                           scale, dMax, factorizationError, coreRank, nothing,
                           plan)
end

# The shifted systems of a later direct call at the same quadratic, from those
# of an earlier one (a solve's, kept by a Lagrangian's evaluation slot): what
# depends on neither the shift nor the method's options is shared, read only
# (the pairs' eigendecompositions, the groups' rows rotated on them and the
# scales), and so is what `fixed` holds at every shift (the factorization at 0
# and the compression) when the two methods compress with the same
# coreTolerance (`_sharesCompression`); the method, the workspace and the
# certificates are the later call's, the certificates starting as
# _ShiftedSystems(q, method, workspace) would start them. Its results are
# that call's, bit for bit.
function _ShiftedSystems(systems::_ShiftedSystems, method,
                         workspace::Workspace)::_ShiftedSystems
    _sharesCompression(systems, method) || throw(ArgumentError(
        "the shifted systems were compressed with another coreTolerance"))
    (; q, pairs, onPairs, fixed, normA, scale, dMax, rules, plan) = systems
    # A solve's systems hold a rule without a factorization by MINRES,
    # which counts nothing: refused as from the quadratic.
    rules === nothing || _checkCountable(q, method)
    held = fixed !== nothing ? fixed :
           rules !== nothing ? rules.fixedPackage : nothing
    factorizationError, coreRank =
        held === nothing ? (0.0, -1) :
        (first(held) === nothing ? 0.0 : first(held).backwardError,
         length(last(held).Λhost))
    return _ShiftedSystems(q, method, workspace, pairs, onPairs, fixed, normA,
                           scale, dMax, Ref(factorizationError),
                           Ref(coreRank), rules, plan)
end

# Whether `method` compresses as `systems` did where the compression is shared
# (with a fixed one, at every shift; with rules, the package's).
_sharesCompression(systems::_ShiftedSystems, method)::Bool =
    (systems.fixed === nothing &&
     (systems.rules === nothing || systems.rules.fixedPackage === nothing)) ||
    systems.method.coreTolerance == method.coreTolerance

# Coordinates with |dᵢ − σ| below this stay in the bordered systems (S).
_threshold(systems::_ShiftedSystems)::Real =
    systems.method.smallDiagonal * systems.dMax

# The structure at the shift σ: the factorization (nothing without
# couplings), the compression in its factor basis, and the shift its bordered
# systems take. Where P − σ is factored at every shift, both live in
# `workspace` until the next shift that uses it: the systems' own for the
# shifts that are solved with, a workspace of its own for the counts
# (`_countBelow`), which happen while such a shift is still in use.
function _shifted(systems::_ShiftedSystems, σ,
                  workspace::Workspace = systems.workspace
                  )::Tuple{Union{Nothing, _PointwiseFactor}, _Compressed, Real}
    systems.rules === nothing || return _shiftedRules(systems, σ, workspace)
    systems.fixed === nothing || return (systems.fixed..., σ)
    (; q, method) = systems
    factor = _factorPointwise(q, σ, method.pointwise; pairs = systems.pairs,
                              workspace)
    systems.factorizationError[] = max(systems.factorizationError[],
                                       factor.backwardError)
    compressed = _compress(q, method.coreTolerance, factor, systems.normA,
                           systems.scale, systems.onPairs, workspace;
                           bracket = false, pairs = systems.plan.pairs)
    systems.coreRank[] = length(compressed.Λhost)
    return factor, compressed, zero(σ)
end

# The number of eigenvalues of A below σ.
function _countBelow(systems::_ShiftedSystems, σ)::Int
    systems.rules === nothing || return _ruleCountBelow(systems, σ)
    _, compressed, σᵦ = _shifted(systems, σ,
                                 _subWorkspace(systems.workspace, :count))
    return _inertiaCount(compressed, σᵦ, _threshold(systems),
                         systems.workspace)
end

# The bordered system of `compressed` (from the factorization `factor`) at
# the shift σᵦ, for solving at the shift σ; with rule parts, the coupled
# system (src/rules/coupled.jl).
function _solvingSystem(systems::_ShiftedSystems, factor, compressed, σᵦ,
                        σ)::Union{_BorderedSystem, _CoupledSystem}
    systems.rules === nothing ||
        return _coupledSystem(systems, factor, compressed, σᵦ, σ,
                              systems.workspace)
    return _borderedSystem(compressed, σᵦ, _threshold(systems),
                           systems.workspace)
end

# (A − σ)X = rhs into X (which must not alias rhs) through the bordered
# system of `compressed` at the shift, with the groups' offsets β when
# `offsets` (solve(q)): right-hand sides go into the factor basis by T⁻¹ and
# solutions come back by T⁻ᴴ, both in workspace storage.
function _shiftedSolve!(X, factor, compressed, system, q, rhs, offsets::Bool,
                        workspace::Workspace)::AbstractMatrix
    factor === nothing &&
        return _borderedSolve!(X, compressed, system, rhs, offsets, workspace)
    Z = _transform!(_scratch(workspace, :factorBasisRhs, rhs,
                             _transformEltype(factor, rhs), size(rhs)...),
                    factor, q.pointwise, rhs, :inverse, workspace)
    Zsolution = _scratch(workspace, :factorBasisSolution, Z,
                         _solveEltype(compressed, Z), size(Z)...)
    return _transform!(X, factor, q.pointwise,
                       _borderedSolve!(Zsolution, compressed, system, Z,
                                       offsets, workspace),
                       :inverseAdjoint, workspace)
end

# The element types of a bordered solve and of a shifted solve with the
# right-hand side `rhs`.
_solveEltype(compressed::_Compressed, T::Type)::Type =
    promote_type(T, eltype(compressed.prototype))
_solveEltype(compressed::_Compressed, rhs::AbstractArray)::Type =
    _solveEltype(compressed, eltype(rhs))
_shiftedEltype(factor, compressed, rhs)::Type =
    factor === nothing ? _solveEltype(compressed, rhs) :
    _transformEltype(factor,
                     _solveEltype(compressed, _transformEltype(factor, rhs)))

# The initial bracket of λ_min. Below: Weyl, min dᵢ − max(0, −min Λ)·‖U‖²,
# with Gershgorin for D + Ξ in place of min dᵢ where P is factored at each
# shift. Above: the smallest Rayleigh quotient of a coordinate vector,
# dᵢ + (UΛUᴴ)ᵢᵢ (Ξ has no diagonal), and, where the compression holds at every
# shift, by interlacing the (1 + p₊)-th smallest dᵢ, p₊ the number of
# positive Λᵢ.
function _bracket(systems::_ShiftedSystems)::Tuple{Real, Real}
    q = systems.q
    RealT = real(eltype(q))
    systems.rules === nothing || return _ruleBracket(systems)
    if systems.fixed !== nothing
        compressed = last(systems.fixed)
        (; d, Λhost) = compressed
        lo = minimum(d) -
             max(zero(RealT), -minimum(Λhost)) * _normU²(compressed)
        hi = minimum(d .+ _factorDiagonal(compressed))
        positiveCore = count(>(0), Λhost)
        positiveCore < q.n && (hi = min(hi, _kthSmallest(d, positiveCore + 1)))
        return lo, hi
    end
    raw = _compress(q, systems.method.coreTolerance)
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) : q.D.diag
    lo = minimum(d .- _couplingRadii(q)) -
         max(zero(RealT), -minimum(raw.Λhost; init = zero(RealT))) *
         _normU²(raw)
    hi = minimum(d .+ _factorDiagonal(raw))
    return lo, hi
end

# =============================================================================
# Helpers of the direct eigenvalue method: bisection, inverse iteration
# =============================================================================

# Bisection where every count factors P − σ (components larger than pairs),
# accelerated by Rayleigh quotient iteration (developer notes §6). Each
# factorization serves twice: its count moves the bracket [lo, hi] (count 0
# at lo, at least 1 at hi), and a solve with it, y = (A − σ)⁻¹w, gives the
# next vector w ← y/‖y‖ and the next shift, the Rayleigh quotient
# ρ = σ + Re(yᴴw)/‖y‖² of y. That quotient comes from the structured solve,
# since (A − σ)y = w, rather than from a product with A, which rounds at
# ε‖A‖. ρ is the next shift when it lies inside the bracket, and the
# bisection point otherwise. Once ρ settles, two counts at ρ ∓ δ, 2δ within
# the resolution, close the bracket bisection would end with; if either
# disagrees, the search carries on from the bracket they leave. The
# certificate is bisection's: count 0 below and at least 1 above, within the
# resolution. Returns the bracket, the number of counts and the last vector,
# a start for inverse iteration.
function _acceleratedBisection(systems::_ShiftedSystems, lo, hi,
                               rng)::Tuple{Real, Real, Int, AbstractMatrix}
    (; q, method, workspace) = systems
    T, RealT = eltype(q), real(eltype(q))
    tolerance = RealT(method.tolerance)
    resolution(x...)::Real = tolerance * max(maximum(abs, x), systems.dMax)
    w = _randomBlock(rng, _prototype(q), T, q.n, 1)
    w ./= norm(w)
    ρ = nothing
    counts = 0
    while hi - lo > resolution(lo, hi) && counts < method.maxBisections
        σ = (ρ !== nothing && lo < ρ < hi) ? ρ : _bisectionPoint(lo, hi)
        (σ <= lo || σ >= hi) && break       # no representable point inside
        factor, compressed, σᵦ = _shifted(systems, σ)
        system = _solvingSystem(systems, factor, compressed, σᵦ, σ)
        _inertiaCount(compressed, system) == 0 ? (lo = σ) : (hi = σ)
        counts += 1
        y = try
            next = _otherIterate(workspace, :rayleighIterate, w,
                                 _shiftedEltype(factor, compressed, w))
            _shiftedSolve!(next, factor, compressed, system, q, w, false,
                           workspace)
        catch err
            err isa SingularException || rethrow()
            nothing                          # σ is an eigenvalue to rounding
        end
        # (Scaled: ‖y‖² can underflow or overflow.)
        yNorm = y === nothing ? zero(RealT) : RealT(norm(y))
        if !(isfinite(yNorm) && yNorm > 0)
            ρ = nothing
            continue
        end
        y ./= yNorm
        ρ = σ + real(only(_columnDots(y, w))) / yNorm  # yᴴw/‖y‖², y unit now
        w = y
        δ = RealT(0.45) * resolution(ρ)
        abs(ρ - σ) <= δ || continue
        for σc in (ρ - δ, ρ + δ)             # settled: certify around ρ
            lo < σc < hi || continue
            _countBelow(systems, σc) == 0 ? (lo = σc) : (hi = σc)
            counts += 1
        end
    end
    return lo, hi, counts, w
end

# Of the two workspace arrays that `role` alternates between for the
# iterates of a method, the one that is not `current`: the next iterate is
# solved from the current one into it.
function _otherIterate(workspace::Workspace, role, current,
                       ::Type{T})::AbstractArray{T} where {T}
    first = _scratch(workspace, (role, 1), current, T, size(current)...)
    return first === current ?
           _scratch(workspace, (role, 2), current, T, size(current)...) : first
end

# Move x by step, doubling the step, while `wrong(x)` holds. For a finite A
# the counts change before x overflows, so a non-finite x means non-finite
# data (which `_ShiftedSystems` refuses) or counts that cannot be trusted.
function _widen(x, step, wrong)::Real
    while wrong(x)
        isfinite(x) || throw(ArgumentError(
            "the eigenvalue bracket could not be widened (the shift reached " *
            "$x): are the quadratic's parts finite?"))
        x += step
        step *= 2
    end
    return x
end

# The direct methods' scale ‖A‖ (or the systems holding it), checked: a
# non-finite part of A would make the counts meaningless and the bisection
# endless.
function _checkFinite(normA::Real)::Real
    isfinite(normA) || throw(ArgumentError(
        "A has a non-finite part (normBound(q) = $normA): the direct " *
        "methods need finite D, couplings, cores and directions"))
    return normA
end
_checkFinite(systems::_ShiftedSystems)::_ShiftedSystems =
    (_checkFinite(systems.normA); systems)

# The next point to test in the bracket [lo, hi]: zero first when the bracket
# contains it (the sign of λ_min is what matters most), geometric midpoints
# while the bracket spans more than a factor of two (so eigenvalues of any
# magnitude take a similar number of steps), and arithmetic midpoints after.
function _bisectionPoint(lo, hi)::Real
    lo < 0 < hi && return zero(lo)
    0 < lo && 2lo < hi && return sqrt(lo) * sqrt(hi)
    hi < 0 && 2hi > lo && return -(sqrt(-lo) * sqrt(-hi))
    return (lo + hi) / 2
end

# The k-th smallest entry of a real vector (counting multiplicity), by k
# masked minima: reductions only, so it runs on the device.
function _kthSmallest(d::AbstractVector{RealT}, k::Integer)::RealT where {RealT}
    value = minimum(d)
    while count(<=(value), d) < k
        value = _smallestAbove(d, value)
    end
    return value
end

# The smallest entry of d above `bound` (Inf when there is none), by one
# reduction over the masked entries, which are not formed.
(_smallestAbove(d::AbstractVector{RealT}, bound::RealT)::RealT) where {RealT} =
    minimum(entry -> ifelse(entry > bound, entry, RealT(Inf)), d)

# Inverse iteration with the shift σ just below the bracket, through the
# bordered system of A − σI (so a σ close to some dᵢ is handled like a small
# diagonal entry), from `start` or a random vector. After the first step the
# contamination by other eigenvectors is about (λ − σ)/(λ₂ − σ), which can be
# well above ε for close eigenvalues; each further step multiplies it by the
# same factor. The shift is lowered further if the system is exactly
# singular, from ε‖A‖ once the bracket's own scale is spent. With couplings
# each step solves in the factor basis at the shift,
# w′ = T⁻ᴴ(bordered solve)(T⁻¹w), and the residual is taken on the raw q.
function _inverseIteration(systems::_ShiftedSystems, λ, lo, hi, rng;
                           start = nothing
                           )::Tuple{AbstractVector, Float64, Int}
    (; q, method, workspace) = systems
    T, RealT = eltype(q), real(eltype(q))
    target = RealT(method.tolerance) * max(abs(λ), systems.dMax)
    gap = max(hi - lo, target, floatmin(RealT))
    if start === nothing                     # a random unit start
        start = _randomBlock(rng, _prototype(q), T, q.n, 1)
        start ./= norm(start)
    end
    products = 0
    # Shifts 4ᵏ widths of the bracket below it (k ≤ 20); where d_max, which
    # sets the width, is far below ‖A‖, these can all lie within rounding of
    # a matrix singular to working precision, so the ladder goes on from
    # ε‖A‖, where A − σ is distinguishable from singular (developer notes §6).
    offsets = [gap * RealT(4)^k for k in 0:20]
    append!(offsets, filter(>(last(offsets)),
                            [eps(RealT) * systems.normA * RealT(4)^k
                             for k in 0:10]))
    for offset in offsets
        σ = lo - offset
        factor, compressed, σᵦ = _shifted(systems, σ)
        system = _solvingSystem(systems, factor, compressed, σᵦ, σ)
        w = start
        residual = RealT(Inf)
        try
            for step in 1:max(method.inverseIterations, 1)
                next = _otherIterate(workspace, :inverseIterate, w,
                                     _shiftedEltype(factor, compressed, w))
                w = _shiftedSolve!(next, factor, compressed, system, q, w,
                                   false, workspace)
                w ./= norm(w)
                all(isfinite, w) || throw(SingularException(0))
                Aw = applyA!(_scratch(workspace, :product, w,
                                      promote_type(T, eltype(w)), size(w)...),
                             q, w)
                residual = norm(Aw .= Aw .- λ .* w)          # ‖Aw − λw‖
                products += 1
                residual <= target && break
            end
        catch err
            err isa SingularException || rethrow()
            continue
        end
        # The last iterate: inverse iteration does not get worse, and on
        # graded problems every residual sits at the ε‖A‖ floor of applyA, so
        # residuals cannot rank the iterates. (Copied out of the workspace.)
        return copy(vec(w)), Float64(residual / systems.normA), products
    end
    error("inverse iteration failed: the shifted systems stayed singular")
end

# No factored part: A = D, so λ = min dᵢ with the coordinate vector δᵢ; or,
# with pairs only, A = P = T D_T Tᴴ with T unitary, so λ = min of D_T with
# T⁻ᴴδᵢ.
function _diagonalEigen(q::Quadratic{T}, compressed::_Compressed{RealT},
                        factor = nothing,
                        factorizationError = 0.0)::EigenResult where {T, RealT}
    (; d, normA) = compressed
    λ, i = findmin(d)
    w = _zerosLike(_prototype(q), T, q.n)
    fill!(view(w, i:i), 1)
    if factor !== nothing            # the eigenvector of the pair: T⁻ᴴδᵢ = Qδᵢ
        w = _applyTInverseAdjoint(factor, q, w)
        w ./= norm(w)
    end
    return EigenResult(λ, w, _eigenResidual(q, w, λ, normA), :converged, 0, 1,
                       count(<(0), d), factorizationError, 0, (λ, λ))
end

# No diagonal: A = UΛUᴴ has rank at most p. The columns are first scaled to
# unit size by powers of two, U = ÛN and A = ÛΛ̃Ûᴴ with Λ̃ = NΛN, exactly: a
# column's size goes to its core value, so that a short column with a large
# value counts for what it adds to A, and no square overflows or underflows.
# With the thin decomposition Û = QΓVᴴ (from the Gram matrix ÛᴴÛ = VΓ²Vᴴ, the
# directions with Γ² at most coreTolerance times the largest being dependent,
# and dropped), A = Q(ΓVᴴΛ̃VΓ)Qᴴ, so the nonzero eigenvalues are those of the
# small matrix M = ΓVᴴΛ̃VΓ; if rank(U) < n, zero is an eigenvalue too, with
# eigenvectors orthogonal to the range of U. M's eigenvalues round at ε‖M‖,
# and the bracket says so: λ ∓ 100ε‖M‖ (`_dependenceThreshold`), which a
# small eigenvalue beside a large one of the other sign does not resolve.
# The count of negative eigenvalues does: with no direction dropped the
# columns are independent, and by Sylvester's law A has the inertia of Λ.
function _factoredEigen(q::Quadratic{T}, compressed::_Compressed{RealT},
                        method::DirectEigen,
                        rng)::EigenResult where {T, RealT}
    (; layout, groups, Λhost, normA) = compressed
    p = length(Λhost)
    N = ones(RealT, p)
    for group in groups
        N[group.columns] .= _powerOfTwo.(vec(Array(_columnMaxima(abs,
                                                                group.U))))
    end
    scaled = [(U = group.U ./ _deviceRow(group.U, N[group.columns]),
               support = group.support) for group in groups]
    Λ̃ = N .* Λhost .* N
    γ², V = hermitianEigen(_stackedGram(layout, scaled))
    largest = maximum(γ²)
    keep = largest > 0 ?
           findall(>(RealT(method.coreTolerance) * largest), γ²) : Int[]
    if isempty(keep) || all(iszero, Λ̃)       # A = 0, to the type's range
        w = _zerosLike(_prototype(q), T, q.n)
        fill!(view(w, 1:1), 1)
        return EigenResult(zero(RealT), w, _eigenResidual(q, w, 0, normA),
                           :converged, 0, 1, 0, 0.0, p,
                           (zero(RealT), zero(RealT)))
    end
    γ = sqrt.(γ²[keep])
    Vk = V[:, keep]
    # Q = ÛVΓ⁻¹ = U(N⁻¹VΓ⁻¹), from the columns as stored.
    coefficients = (Vk ./ transpose(γ)) ./ N
    Q = _factorTimes!(similar(compressed.prototype,
                              promote_type(eltype(compressed.prototype),
                                           eltype(coefficients)),
                              q.n, size(coefficients, 2)),
                      compressed, coefficients)
    core = multiply(Vk', Λ̃ .* Vk)
    θ, Y = hermitianEigen(γ .* ((core + core') / 2) .* transpose(γ))
    rounding = _dependenceThreshold(RealT) * RealT(maximum(abs, θ))
    independent = length(keep) == p
    negativeCount = independent ? count(<(0), Λhost) :
                                  count(<(-rounding), θ)
    if length(keep) < q.n && negativeCount == 0
        # A ⪰ 0 with a null space: λ_min = 0, exactly so for independent
        # columns.
        λ = zero(RealT)
        w = _projectOut(_randomBlock(rng, _prototype(q), T, q.n, 1), Q)
        bracket = (independent ? λ : -rounding, λ)
    else
        λ = RealT(first(θ))
        w = multiply(Q, _onDeviceOf(Q, Y[:, 1:1]))
        bracket = (λ - rounding, λ + rounding)
    end
    w = vec(w ./ norm(w))
    return EigenResult(λ, w, _eigenResidual(q, w, λ, normA), :converged, 0, 1,
                       negativeCount, 0.0, p, bracket)
end

# The power of two at or below a positive magnitude; one for zero and for
# values that are not finite.
(_powerOfTwo(x::RealT)::RealT) where {RealT<:Real} =
    x > 0 && isfinite(x) ? ldexp(one(RealT), exponent(x)) : one(RealT)

# =============================================================================
# Helpers of preconditioned Lanczos
# =============================================================================

# The start: an orthonormal block of `blockSize` columns (at most n), the
# warm start when given, filled up with random vectors orthogonal to it,
# rotated to its Ritz vectors by Rayleigh–Ritz (a larger warm start is
# reduced to its lowest `blockSize` Ritz vectors). Returns the Ritz vectors,
# their Ritz values and the number of products taken.
function _startBlock(q::Quadratic{T}, blockSize, warmStart,
                     rng)::Tuple{AbstractMatrix, AbstractVector, Int} where {T}
    proto = _prototype(q)
    target = min(blockSize, q.n)
    X = warmStart === nothing ? _zerosLike(proto, T, q.n, 0) :
        _orthonormalize(_copyAs(T, _asMatrix(warmStart)))
    for attempt in 1:5
        size(X, 2) >= target && break
        X = hcat(X, _orthonormalize(_projectOut(
            _randomBlock(rng, proto, T, q.n, target - size(X, 2)), X)))
    end
    θ, Y = _rayleighRitz(X, applyA(q, X))
    keep = min(target, size(Y, 2))
    return multiply(X, _onDeviceOf(X, Y[:, 1:keep])), θ[1:keep], size(X, 2)
end

# Project the columns of V out of the span of the orthonormal block X
# (twice).
function _projectOut(V, X)::AbstractMatrix
    for pass in 1:2
        V = V .- multiply(X, multiply(X', V))
    end
    return V
end

# The congruence F of a Lanczos run at the shift σ (σRun above): x = F x̃ and
# N = Fᴴ(A − σ)F, with the residual mapped back by (A − σ)x = F⁻ᴴNx̃. Without
# couplings F = M^(−1/2) is a diagonal, `scaling` (nothing for M = I), so
# Fᴴ = F and F⁻ᴴ = F⁻¹. With couplings F = T⁻ᴴ max(|D_T|, floor)^(−1/2) from
# the factorization P − σ = T D_T Tᴴ, `scaling` being that inverse square
# root.
_scaled(::Nothing, X)::AbstractVecOrMat = X
_scaled(s, X)::AbstractVecOrMat = s .* X
_unscaled(::Nothing, X)::AbstractVecOrMat = X
_unscaled(s, X)::AbstractVecOrMat = X ./ s

# x = F x̃, x̃ = F⁻¹x, and F⁻ᴴ.
_fromTilde(F::_Congruence, X̃)::AbstractMatrix =
    F.factor === nothing ? _scaled(F.scaling, X̃) :
    _applyTInverseAdjoint(F.factor, F.q, F.scaling .* X̃)
_toTilde(F::_Congruence, X)::AbstractMatrix =
    F.factor === nothing ? _unscaled(F.scaling, X) :
    _applyTAdjoint(F.factor, F.q, X) ./ F.scaling
_residualMap(F::_Congruence, Ỹ)::AbstractMatrix =
    F.factor === nothing ? _unscaled(F.scaling, Ỹ) :
    _applyT(F.factor, F.q, Ỹ ./ F.scaling)

# ‖F⁻¹‖², which turns a bound on N into one on A − σ (xᴴ(A − σ)x = x̃ᴴNx̃
# with x̃ = F⁻¹x): 1 for M = I, the largest entry of M = scaling⁻² without
# couplings, and with them the norm of F⁻ᴴF⁻¹ = T max(|D_T|, floor) Tᴴ, 1.1
# times a power estimate from `iterations` applications from a start of its
# own (the run's random numbers are not drawn on).
function _congruenceNorm(F::_Congruence, ::Type{RealT};
                         iterations::Integer = 20)::RealT where {RealT}
    F.scaling === nothing && return one(RealT)
    F.factor === nothing && return RealT(inv(minimum(F.scaling))^2)
    v = _randomBlock(Xoshiro(0), _prototype(F.q), eltype(F.q), F.q.n, 1)
    estimate = zero(RealT)
    for iteration in 1:iterations
        v = _residualMap(F, _toTilde(F, v ./ norm(v)))
        estimate = RealT(norm(v))
    end
    return RealT(1.1) * estimate
end

# N X̃ = Fᴴ(A − σ)F X̃ (one product with A per column). The intermediate blocks
# live in the workspace; the result is new, as it joins the basis's image NV.
function _applyN(F::_Congruence, X̃, workspace::Workspace)::AbstractMatrix
    if F.factor === nothing
        X = F.scaling === nothing ? X̃ :
            (_scratch(workspace, :lanczosX, X̃,
                      promote_type(eltype(F.scaling), eltype(X̃)),
                      size(X̃)...) .= F.scaling .* X̃)
    else
        scaled = _scratch(workspace, :lanczosScaled, X̃,
                          promote_type(eltype(F.scaling), eltype(X̃)),
                          size(X̃)...)
        scaled .= F.scaling .* X̃
        X = _transform!(_scratch(workspace, :lanczosX, X̃,
                                 _transformEltype(F.factor, scaled),
                                 size(X̃)...),
                        F.factor, F.q.pointwise, scaled, :inverseAdjoint,
                        workspace)
    end
    AX = applyA!(_scratch(workspace, :lanczosProduct, X,
                          promote_type(eltype(F.q), eltype(X)), size(X)...),
                 F.q, X)
    F.factor === nothing || return _shiftedInFactorBasis(F, AX, X, workspace)
    return F.scaling === nothing ? AX .- F.σ .* X :
           F.scaling .* (AX .- F.σ .* X)
end

# F.scaling .* T⁻¹(AX − σX), the coupled case of `_applyN`.
function _shiftedInFactorBasis(F::_Congruence, AX, X,
                               workspace::Workspace)::AbstractMatrix
    shifted = _scratch(workspace, :lanczosShifted, AX,
                       promote_type(eltype(AX), typeof(F.σ), eltype(X)),
                       size(AX)...)
    shifted .= AX .- F.σ .* X
    Z = _transform!(_scratch(workspace, :lanczosFactorBasis, AX,
                             _transformEltype(F.factor, shifted),
                             size(AX)...),
                    F.factor, F.q.pointwise, shifted, :inverse, workspace)
    return F.scaling .* Z
end

# One run of block Lanczos with full reorthogonalization on the Hermitian
# operator `applyN`, from the block X̃₀: the basis V, its image NV and the
# projected matrix VᴴNV are extended block by block. The run ends when the
# lowest Ritz pair has converged (‖Nx̃ − θx̃‖ ≤ innerTolerance·|θ|, or to the
# rounding level), when the Krylov space is invariant (the next block
# vanishes to the rounding level), or at krylovDimension; with `exhaustive`,
# only the last two end it. Returns the lowest Ritz pair (θ, x̃, Nx̃), the
# lowest blockSize Ritz vectors, the number of products, and the largest
# magnitude of the Ritz values, ‖N‖ on the run's space. V and NV grow in
# workspace buffers, exactly as `hcat` would form them.
function _lanczosRun(applyN, X̃₀, method::PreconditionedLanczos,
                     workspace::Workspace = Workspace(); exhaustive::Bool
                     )::Tuple{Real, AbstractMatrix, AbstractMatrix,
                              AbstractMatrix, Int, Real}
    RealT = real(eltype(X̃₀))
    V = _orthonormalize(X̃₀)
    NV = applyN(V)
    products = size(V, 2)
    projected = Array(multiply(V', NV))
    projected = (projected + projected') / 2
    newest = NV
    while true
        values, G = hermitianEigen(projected)    # Ritz values, coefficients
        θ₁ = values[1]
        # The rounding level, relative to ‖N‖.
        rounding = _dependenceThreshold(RealT) * maximum(abs, values)
        full = size(V, 2) + method.blockSize > method.krylovDimension
        # The lowest Ritz pair and its convergence, which only a run that is
        # not exhaustive reads before it returns: an exhaustive (confirming)
        # run, the longest, forms the pair once, at its return.
        x̃ = Nx̃ = nothing
        converged = false
        if !exhaustive || full
            x̃, Nx̃ = _lowestRitzPair(V, NV, G)
            converged = norm(Nx̃ .- θ₁ .* x̃) <=
                        max(method.innerTolerance * abs(θ₁), rounding)
        end
        # The next block: N times the newest block, orthogonal to the basis;
        # columns that vanish to the rounding level mean an invariant
        # subspace.
        next = nothing
        if !full && (exhaustive || !converged)
            next = _projectOut(newest, V)
            alive = findall(>(rounding), _columnNorms(next))
            next = isempty(alive) ? nothing : _orthonormalize(next[:, alive])
            next !== nothing && size(next, 2) == 0 && (next = nothing)
        end
        if next === nothing
            x̃ === nothing && ((x̃, Nx̃) = _lowestRitzPair(V, NV, G))
            keep = min(method.blockSize, size(G, 2))
            ritzVectors = multiply(V, _onDeviceOf(V, G[:, 1:keep]))
            return θ₁, x̃, Nx̃, ritzVectors, products, maximum(abs, values)
        end
        Nnext = applyN(next)
        products += size(next, 2)
        VᴴNnext = Array(multiply(V', Nnext))
        nextᴴNnext = Array(multiply(next', Nnext))
        projected = [projected VᴴNnext;
                     VᴴNnext' (nextᴴNnext + nextᴴNnext') / 2]
        V = _appendColumns(workspace, :krylovBasis, V, next)
        NV = _appendColumns(workspace, :krylovImage, NV, Nnext)
        newest = Nnext
    end
end

# The lowest Ritz vector x̃ = Vg and its image Nx̃ = NVg, g the first column
# of the Ritz coefficients G.
function _lowestRitzPair(V::AbstractMatrix, NV::AbstractMatrix,
                         G::AbstractMatrix)::Tuple
    g = _onDeviceOf(V, G[:, 1:1])
    return multiply(V, g), multiply(NV, g)
end

# [V next] as `hcat` forms it (the promoted element type, the same values),
# as a view of a workspace buffer that `role` keeps per element type and
# grows by doubling: V is the run's first block, which is copied in, or
# already a view of that buffer. Its columns are contiguous, so products read
# the view as they would the matrix.
function _appendColumns(workspace::Workspace, role, V::AbstractMatrix,
                        next::AbstractMatrix)::AbstractMatrix
    T = promote_type(eltype(V), eltype(next))
    n, k, b = size(V, 1), size(V, 2), size(next, 2)
    key = (role, T, typeof(_storage(next)).name.wrapper)
    buffer = get(workspace.arrays, key, nothing)
    inBuffer = buffer !== nothing && V isa SubArray && parent(V) === buffer
    if buffer === nothing || size(buffer, 1) != n || size(buffer, 2) < k + b
        columns = max(k + b, 2 * (buffer === nothing ? 0 : size(buffer, 2)))
        grown = similar(_storage(next), T, n, columns)
        copyto!(view(grown, :, 1:k), V)
        workspace.arrays[key] = buffer = grown
    elseif !inBuffer
        copyto!(view(buffer, :, 1:k), V)
    end
    copyto!(view(buffer, :, k+1:k+b), next)
    return view(buffer, :, 1:k+b)
end
