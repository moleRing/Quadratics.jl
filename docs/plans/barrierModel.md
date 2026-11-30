# Plan: the barrier model, what is not built yet

The plan "Wall sources as a barrier model" (the group's design discussion of 2026-11-30) is built: its theory is in the developer notes, §1 ("The barrier model: what the sources are"), its design, its decisions, what building it changed and the tests in §10 ("The barrier model"), and its interface in the manual's §6.6.
This file keeps the rest of the plan until each item is built or decided; its decisions then move into the notes and the item leaves this file.

## Experiments (subSetSum-playground's `experiments/`)

The plan's measurements, on the instances of `instances.jl` and the photonic toy, each reporting solves, products, crashes, $K$ along the run, the final certified dual, $\mathbf{R}$ at the stop, and time:

1. `barrierWeights.jl`: energy-proportional weights against the central ones, on the separable model, on L0's negative branch and on level one: outer iterations, crashes, solves.
   The package's tests check the central weights' algebra (equal shares, the majorizer's tangency and slack); the separable toy's alternation under energy-proportional reweighting (gain $-\tfrac{1}{2}$) was checked in NumPy during the discussion and is not in the package's tests.
2. `barrierRank.jl`: $K$ along the run against the cluster dimension $d$, the face count and Pataki's $p$, with and without truncation and packing; solves per outer iteration.
   The tests' Max-Cut run (developer notes §10) is a first instance: the indicators counted the optimal face exactly, and $K$ stayed at 4 where 3 suffice.
3. The photonic toy (developer notes §11) with a barrier model: what packing saves in solves, what `crossPairings!` costs with port rules (they take the polarization of `errors!` until a rule family gives a closed form), $d$ along the run.
4. Persistence: sources kept across representative updates against sources cleared (dolphindes' policy): rebuilds avoided, and the final certified dual.
5. Memory precision: a ComplexF32 memory for a ComplexF64 problem along a whole run (the tests check the invariant $\hat{\mathbf{W}} = \mathbf{E}\mathbf{C}$ to $10^{-6}$ at one point).
6. The costs on a GPU: the model's operations under `gpuCounts.jl` (launches and transfers on JLArrays), and the claim that nothing of size $n$ crosses per step; with CUDA, a pinned host memory for the panels of `consolidateMemory!`.

## Not built

- **The rotation across a representative update.** `observeStep!` needs both slots solved, and a representative update resets every slot, so the test resets there; the plan wanted the rotation across the update reported, since it is informative. It needs the previous fields (or their Ritz vectors) kept on the device across the update: $n\times K$ more storage.
- **The lock-in** in $\mathrm{span}\lbrace\mathbf{x}, \mathbf{Y}\rbrace$ of developer notes §1, which the default loop ends with, belongs to the dual programs.
- **Re-centring inside a pack.** A pack's internal weights are frozen at packing. Its constituents' energies are readable as inner products of the constituent sources with the packed field where the objective's cross pairings are small; is it worth it?

## Open questions (the plan's)

- **Packing's drift** on coupled problems: how often to re-test, and when dissolving (at $p - 1$ field columns) pays.
- **Which pack to freeze** when the constituents fill the memory: the largest (built, the most room at once) or the one whose constituents' complement has the highest Ritz values (the blind spots least likely to matter).
- **Matching for the indicators**: sorted Ritz values (built) or overlaps; and problems without strict complementarity, where the rates differ.
- **The cluster test's resolution**: $\alpha_{\star}$ fixed (built) or normalized by the step's coupling $\eta$.
- **The step policy far from the wall**: the inverse barrier is self-concordant only near the wall (for $r/x$, only for $x\leq\tfrac{8}{9}r$), one reason the inner loop is permissive. The update's coverage test now separates a wall the barrier does not see from an overshoot (developer notes §10, "The alert and the update"), and the tests' Newton loop updates at the last trial past the wall once its line search has ended, since updating at the full step churned. Whether a program should damp its steps near the wall instead (a step-length rule from the barrier's self-concordant region) belongs with the programs.
- **Ranking the memory** by products (Ritz values, built) or by energies (solves); the memory's precision.
- **Persistence across representative updates and folds**: how much it saves against clearing.
- **Rules known by products**: `recentreWalls!` asks for a slot that is not `:violated` and positive Ritz values, which `TwoPathDavidson`'s `:unverified` allows; certification stays separate (`filteredCertificate`).
- **Off-face sources at a fixed tolerance.** On the Max-Cut test the off-face field shrinks as $\sqrt{\omega}$ per reduction and was not yet droppable at $\varepsilon_{\text{feas}} = 10^{-7}$ when the budget stopped: truncation removes it only once its point-error column falls below it. Whether a program should also drop on the indicators ($\varsigma_{k}\to 1$) is a policy question.
