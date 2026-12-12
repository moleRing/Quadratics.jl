# Plan: the direct methods by blocks

Raised in review on 2026-12-11 with the measurements below, and decided the same day: both paths are built, a block path for programs of few large blocks and a grouped path for programs of many small ones, under a block plan, a type made once from a program's structure that says how its blocks split into chunks and how the chunks' results combine into each method's.
Steps 1 to 3 of "First steps" below were built on 2026-12-11 (the plan, its pairs of groups, and the block path for programs without a border, in concurrent tasks); their decisions are in the developer notes (§6, "Block plans"), and this plan keeps what is not built: the grouped path, the border, `:auto` from measured crossovers, and the Lagrangian's use of the block path.
It takes up the candidates of the developer notes' §12 ("Lifting": per-group plans, a sparse factorization of §6's $\mathbf{H}$ with the group columns as variables).

A Lagrangian's blocks are natural to its problem, and the group expects two regimes: photonic design, with few blocks of many coordinates each, and the liftings of subset sum and knapsack, possibly with many small blocks, each with factor groups of its own.
The direct methods scale in the coordinates and not in the factor groups, so today they serve the first regime and not the second.

## Where the methods stand (measured)

subSetSum-playground's `experiments/blockScaling.jl` (results `blockScaling-b9445ae.txt`, on this package's main at 4ac0a59, one thread): quadratics of $G + 1$ blocks, each block with a rank-one factor group of its own, on its block alone or on it and a block $\mathbf{x}$ that every group shares (level two's shape), with and without couplings that pair the blocks; then more coordinates at $G = 100$; then the benchmark's L2mock, level two's shape itself.

| instance | coordinates | $p$ | `solve(q)` | setup of a check | one count | `DirectEigen` |
|---|---|---|---|---|---|---|
| own blocks, $G = 100$ | $10^{4}$ | 101 | 14 ms | 14 ms | 0.3 ms | 30 ms |
| own blocks, $G = 400$ | $4\times 10^{4}$ | 401 | 0.25 s | 0.21 s | 3.9 ms | 0.51 s |
| own blocks, $G = 800$ | $8\times 10^{4}$ | 801 | 1.17 s | 1.05 s | 18 ms | |
| sharing $\mathbf{x}$, paired, $G = 400$ | $4\times 10^{4}$ | 401 | 0.39 s | 0.32 s | 20 ms | 1.55 s |
| sharing $\mathbf{x}$, paired, $G = 800$ | $8\times 10^{4}$ | 801 | 1.49 s | 1.28 s | 0.12 s | |
| sharing $\mathbf{x}$, paired, $G = 100$ | $10^{6}$ | 101 | 0.24 s | 0.17 s | 56 ms | 3.28 s |
| L2mock, $n = 100$ | $10^{4}$ | 101 | 92 ms | 41 ms | 24 ms | 1.09 s |
| L2mock, $n = 200$ | $4\times 10^{4}$ | 201 | 1.58 s | 0.47 s | 0.36 s | 21.5 s |

- **In the coordinates the methods scale**: at $G = 100$ a hundred times the coordinates take 12 times the solve's time ($10^{4}$ to $10^{6}$), as the few-group instances do to $10^{6}$ (developer notes §6). This is the photonic regime.
- **In the groups they do not.** At blocks of 100 every doubling of $G$ takes about four times the setup, whether the groups share rows or not: groups on blocks of their own, whose bordered system is block diagonal, set up in 1.05 s at $G = 800$.
- **Where the groups share a block, the counts grow with them too**: a count forms the cores' weighted Gram over the shared rows pair by pair and factors the dense bordered system, 0.12 s at $G = 800$ against 2.0 ms at $G = 100$ (blocks of 100), and 56 ms at $G = 100$ with $10^{4}$ coordinates in each block; `DirectEigen` takes 31 to 43 counts.
- **Level two's shape is dense in its groups**: L2mock's `DirectEigen` takes 54 ms, 1.09 s and 21.5 s at $n = 50$, 100 and 200, for $n(n + 1)$ coordinates, about 20 times per doubling of $n$.
- The table is from a second run, with the machine to itself; a first run, which shared it with a test run, was up to 1.8 times slower in places.

## Where the cost is

The direct methods of §6 treat the factor groups as one stacked $\mathbf{U}$ with $p = \sum_{g}r_{g}$ columns:

- **Loops over every pair of groups.** `_stackedGram` (in `_compress`, for the norm and the parallel columns) checks every pair's supports for shared rows, $G^{2}/2$ checks; the assembly of the compressed Gram `gram₊` slices and multiplies a block for every pair of kept groups, $G^{2}$ of them, zero or not (in the profile of `InertiaCount` at $G = 400$, sharing $\mathbf{x}$ and paired, 63% of the time in `_compress`, 42% in `gram₊` alone); `_weightedGram` checks every pair again at every count, with a product over the shared rows for each pair that shares any (28% there, three quarters of it in `_weightedGram`).
- **A dense bordered system.** $\mathbf{B}$ over the small set $S$ and the cores is assembled dense, of order $\lvert S\rvert + p$, and factored twice per count (LU for its solves, Bunch–Kaufman for its inertia): $O((\lvert S\rvert + p)^{3})$, block diagonal or not.
- **Dense eigendecompositions for the norm**: of the $p\times p$ Gram in `_compress` and in `_factorNorms`, and of `gram₊` for the bracket, $O(p^{3})$ each (`docs/plans/experiments.md`, items 4 and 5).

## The block path by hand (measured)

subSetSum-playground's `experiments/blockTasks.jl` (`results/blockTasks-b9445ae.txt`, the same main, four threads on four cores, the machine otherwise idle): the instances with groups on blocks of their own, whose every block with its group is a chunk and which have no border, solved and checked chunk by chunk as quadratics of their own, made beforehand from the whole program's parts as a plan would hold them.

| $G$, blocks of | whole: solve | chunks: solve | in tasks | whole: `DirectEigen` | chunks: `DirectEigen` | in tasks |
|---|---|---|---|---|---|---|
| 100, 100 | 13.8 ms | 2.5 ms | 1.2 ms | 30 ms | 12 ms | 3.8 ms |
| 400, 100 | 0.23 s | 10.1 ms | 3.8 ms | 0.55 s | 50 ms | 20 ms |
| 800, 100 | 1.02 s | 20.2 ms | 9.5 ms | 2.46 s | 0.12 s | 41 ms |
| 1600, 100 | 4.64 s | 38.7 ms | 13.8 ms | 11.7 s | 0.21 s | 87 ms |
| 400, 10 | 0.25 s | 14.2 ms | 4.0 ms | 0.48 s | 49 ms | 17 ms |
| 100, 1000 | 16.8 ms | 3.8 ms | 1.7 ms | 92 ms | 19 ms | 6.0 ms |
| 25, $10^{4}$ | 8.8 ms | 4.1 ms | 1.8 ms | 96 ms | 32 ms | 8.6 ms |
| 7, $10^{5}$ | 33 ms | 18.5 ms | 9.1 ms | 0.19 s | 0.12 s | 38 ms |

- **The chunks give the whole program's results**: the solutions agree exactly on seven of the eight instances and to $1.6\times 10^{-16}$ on the eighth, the counts exactly, and $\lambda_{\min}$ to $2.1\times 10^{-16}$ of `normBound`.
- **One after another they take time linear in the chunks**, against the whole program's quadratic growth: 1.8 to 120 times faster for the solve and 1.6 to 55 times for `DirectEigen`, the least with the fewest and largest chunks (8 of $10^{5}$ coordinates).
- **A call costs 25 to 40 µs however small its chunk**: 35 µs at 10 coordinates, 25 µs at 100, 38 µs at 1000, then 0.16 ms at $10^{4}$ and 2.3 ms at $10^{5}$. Below a few thousand coordinates a chunk's call is mostly this overhead, which the grouped path's one factorization for every chunk removes.
- **In tasks** (the chunks in 4 or 16 runs of about equal length, each run a task with a workspace of its own; the table gives the better of the two) they gain a further 2.0 to 3.7 times on four threads. Neither split is best everywhere: 16 runs were up to 1.8 times faster than 4, and up to 1.8 times slower.
- Every time is the best of two runs after one; the whole programs' times agree with `blockScaling-b9445ae.txt` within 15% (one thread there, four here, where the whole programs run on one).

## The block plan

- **What it is.** Like `SumPlan` (how a Lagrangian's terms sum) and `PointwiseStructure` (how the couplings factor: their components, the chunks that run on threads, the elimination order and the fronts), a `BlockPlan` is worked out once on the host from structure alone, the blocks, the groups' supports, the couplings' patterns and the rules' blocks and ports, never from values or multipliers. It is one level above `PointwiseStructure`: its nodes are groups and blocks where that one's are coordinates.
- **The sharing graph, the chunks and the border.** Two groups meet in $\mathbf{H}$ only through rows they share: blocks of both supports, or blocks that a pointwise component (`_groupClosure`) or a rule's ports join to both. The border is set aside first: groups that span many blocks (a knapsack's capacity, an objective over every item) and blocks that many groups share (level two's $\mathbf{x}$). The chunks are the connected components of what remains.
- **A path for each chunk**: the block path or the grouped path below, or the whole program as one chunk (today's code, which stays the right choice where $p$ is small). The data hold a path per chunk, so that a program with both kinds of blocks, a few large and many small, needs no other design.
- **How results combine**, written once for every path: a count is the sum of the chunks' counts and the border's term (the inertia of a block-diagonal matrix is the sum of its blocks', and Haynsworth's additivity adds the border's, as §6 counts today); a solve is a block substitution through the border's Schur complement, refined against the whole quadratic; the norm bound is the largest of the chunks' plus the border's; `DirectEigen` bisects on the assembled counts, and without a border runs on each chunk alone, $\lambda_{\min}$ being the smallest of theirs; every certificate is still computed against the whole quadratic (each solve's residual against $\mathbf{A} - \sigma$), so that a wrong decomposition shows in the certificates instead of hiding in them.
- **What each method can do on the plan** is decided when the plan is made: counts need every chunk to count, so a chunk with a rule that provides no factorization makes the counts unavailable, and `DirectEigen` and `InertiaCount` are refused there once, from the plan (the refusal that `_checkCountable` makes on two routes today, after one of them missed it).
- **Where it lives.** A Lagrangian makes one at construction from its evaluation slots' structure (they share one: the `SumPlan`'s groups, one per distinct support) and every slot, multiplier point and shift uses it, the solve and the check alike, each chunk's factorization kept in the slot's setup for both; a bare quadratic makes one per call or takes one. It stays valid at every multiplier point: a multiplier at zero leaves a group's columns out of the compression, which can only split a chunk further, so the plan is then coarser than it could be and still right. A change of structure (a family added, wall sources given rank if the verlan question of §1 leads there) needs a new plan, or a border with room for them.
- **Who chooses.** `blockPlan(L; path = :auto)`, as `sumPlan` makes a `SumPlan`: `path` is `:auto`, `:whole`, `:blocks`, `:grouped` or one per chunk, and `:auto` decides by a cost model measured with `blockScaling.jl`. A plan the caller makes is used as given, never replaced, and the methods stay what they are: `DirectSolve`, `DirectEigen` and the others say what is computed and to which tolerances, the plan how the structure splits.
- **The iterative methods** can use it later: each chunk's factorization as a block preconditioner, and an iterative method on what remains (the elimination into a rule's parameter of §11, with MINRES on the rule block, is a plan of this kind with the rule block for its border, built by hand).

## The two paths

- **The block path**, for few large chunks. Each chunk is a quadratic of its own (its blocks, couplings, groups and rules), and the methods run on it as today: its pointwise factorization, compression, small set and dense bordered system, refinement. The chunks run concurrently on Julia's threads. The border's Schur complement, of order $r_{b}$ for $r_{b}$ border columns, is formed from each chunk's solves with the border's columns, $r_{b}$ more right-hand sides in the chunk's solve. Its cost is the sum of today's costs of the chunks, with the border's right-hand sides, and $O(r_{b}^{3})$ for the border, with no loop over pairs of groups in different chunks. For the photonic regime this is today's code with concurrency and a border.
- **The grouped path**, for many small chunks. One sparse $\mathbf{H}$ over every chunk's coordinates and cores: the coordinates of $\bar{S}$ are eliminated through the diagonal as now, and the sparse $\mathbf{B}$ over $(S, \text{cores})$ is factored by the multifrontal $\mathbf{L}\mathbf{B}\mathbf{L}^{\dagger}$ of §5 (its ordering, threshold pivoting with delayed pivots, every $2\times 2$ pivot diagonalized). Its inertia is exact by Sylvester's law, so Haynsworth's count stands unchanged, and one factorization serves the count and the solves (`docs/plans/experiments.md`, item 1, for the dense case). The chunks are subtrees of its elimination tree and the border its root front: $O(\sum_{c}(\lvert S_{c}\rvert + p_{c})^{3})$ for the chunks and $O(r_{b}^{3})$ at the root, linear in their number, the Gram's blocks formed on the graph's edges only.
- **The border's order.** The border is eliminated last (an arrowhead) where it is smaller than what it touches, and first where it is larger (today's choice for a shared block, whose coordinates leave through the diagonal): eliminating a shared block first turns the cores that share it into a clique of order $p$, and eliminating those cores first turns the block into a clique of its own order. Level two's shape stays dense either way, every group meeting $\mathbf{x}$ and $n_{x}\approx p$: there the plan removes the loops' constants, which the profile puts at most of the time, and not the order.

What stays: the factor basis of the couplings (§5), the compression per group, the remainder of the offsets, the refinement, and the equilibration by powers of two, which the stress campaigns tuned for the dense $\mathbf{B}$ (§6, "The equilibration scales the core on its own") and which must be tested again on the sparse one.

## Concurrent tasks

Raised in review on 2026-12-11: the composition is where the plan can run its chunks at once, since they are independent up to the border, each chunk's factorization, counts and solves (with the border's right-hand sides) a task, and the assembly the join.
Julia's tasks pay once the work they run is long enough, and on a GPU they keep the device busy without coordination by hand: CUDA.jl gives each task a stream of its own, so one chunk's kernels run while another waits on a transfer or factors its bordered system on the host.

- **Granularity.** A task pays above some work, which the plan would estimate from each chunk's structure (coordinates, ranks, components) and reach by grouping small chunks into runs of about equal work, as the pointwise part groups its components into chunks of at least `_CHUNK_VARIABLES` variables (§9, "Threads"). By hand, runs of 0.15 ms of work and more gained 2 to 3.7 times on four threads (above); a task per chunk of 25 µs was not tried.
- **Results independent of the tasks.** Each chunk's arithmetic is the same in any task and the reductions run in chunk order after the join, so results depend neither on the tasks nor on the number of threads, as for the pointwise chunks (§9): the counts are integers, and the border's Schur complement is summed in chunk order.
- **Levels.** The pointwise part runs its chunks on threads, a Lagrangian's evaluation slots can run in tasks of their own (§10), and faer's products are sequential (`Par::Seq`). Which level takes the threads is the plan's choice, inside few large chunks or across many small ones, and Julia's scheduler takes nested tasks.
- **On a GPU** (not measured: no device here), a chunk's operations are launches and transfers, about 5 µs and 10 to 20 µs each against a microsecond for a pass over $10^{4}$ entries (§9, "The GPU's cost model"), so small chunks are bound by latency, which tasks overlap. Batching the chunks of one shape into single launches is the other way, made less urgent by the tasks.

**To measure** (the todo of 2026-12-11): the work per task above which a task pays, against the chunk's coordinates, ranks and components, at 1, 2 and 4 threads and on a larger machine; a task per chunk against runs, and the runs' number; the allocations per call (Julia's collector stops every task) and the call's 25 µs; the border's join; the levels' interplay; and on CUDA the streams' overlap. From these come the cost model and the thresholds of `:auto`.

## First steps

1. The plan with one chunk, today's code through the plan's interface: a pure refactor, bit for bit under the harness. **Built** (2026-12-11).
2. The pairs of groups from the plan's graph: its edges replace the $G^{2}$ checks of supports, and `gram₊` is assembled from its nonzero blocks only (the others are exact zeros), still bit for bit; with groups on blocks of their own the setup falls from $O(G^{2})$ to $O(G)$ before anything else changes. **Built** (2026-12-11), bit for bit.
3. Programs without a border, by the block path, with tasks: counts add, and $\lambda_{\min}$ is the smallest of the chunks' (tried by hand above). Results may move within rounding (each chunk has its own small set and equilibration; by hand one solution moved, by $1.6\times 10^{-16}$, and some $\lambda_{\min}$, by $2.1\times 10^{-16}$ of `normBound` or less), recorded in §9. **Built** (2026-12-11): every chunk with the whole quadratic's scales, so that its small set and windows are the whole's, and `DirectEigen` bisecting only the chunks whose brackets can hold $\lambda_{\min}$ (developer notes §6, "Block plans").
4. The grouped path, then the border, then `:auto` from the crossovers measured.
5. The Lagrangian (added 2026-12-11): a plan made once at construction and held, and the block path for its evaluation slots, whose Hessian and checks read the setup's bordered system through the energy split (`_energySplit!`, `_splitSolve!`), which would sum over the chunks; until then the slots take `:whole`, with the pairs of step 2.

Alongside: the checks of level two's shape that `docs/plans/review.md` lists ("Level two's shape": the labels scanned at every operation, the block indices built by a quadratic fold).

## Experiments

- `blockScaling.jl` again, to $G = 10^{4}$, each path against `blockScaling-b9445ae.txt`, and `blockTasks.jl` with a border.
- The stress campaigns (`test/test_stress.jl`) with many groups on many blocks, which `stressQuadratic` must learn to make, against the dense homogeneous matrix: certificates to rounding, and the counts near the wall against the whole program's.
- A block-structured Lagrangian in a dual loop, which nothing has run yet (subSetSum-playground's dual solve is on one block, and the instances above are quadratics): a lifting of subset sum or knapsack with a block and a family per item, at the sizes where today's path takes seconds per check.
- The crossovers between the whole program, the block path and the grouped path, in the number and size of the chunks and the border's order, for `:auto`.

## Risks

- **A chunk nearly singular at a shift.** The block path forms the border's Schur complement from the chunk's solves, which lose accuracy near the chunk's eigenvalues, where the grouped path's pivoting delays the pivot instead. To be tested near the wall, with a fallback: such a chunk joins the border, or goes by the grouped path.
- **The equilibration** was tuned on the dense $\mathbf{B}$ (§6) and must hold on the sparse one.
- **Rounding.** A split program moves within rounding; either the whole program stays the default below a size, keeping small problems bit for bit, or the moves are recorded (§9).
- **Devices.** The plan is host metadata with index vectors on the device, as `PointwiseStructure` is; many small chunks of one shape could later be factored in batches on a device.
