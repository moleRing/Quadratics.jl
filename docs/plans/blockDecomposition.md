# Plan: the direct methods by blocks

Raised in review on 2026-12-11 and decided the same day: a block path for programs of few large blocks and a grouped path for programs of many small ones, under a block plan, a type made once from a program's structure that says how its blocks split into chunks and how the chunks' results combine into each method's.
Steps 1 to 3 were built on 2026-12-11 (the plan, its pairs of groups, and the block path for programs without a border, in concurrent tasks); their decisions are in the developer notes (§6, "Block plans") and their measurements in §9's record, and this plan keeps what is not built: the grouped path, the border, `:auto` from measured crossovers, and the Lagrangian's use of the block path.
It takes up the candidates of the developer notes' §12 ("Lifting": per-group plans, a sparse factorization of §6's $\mathbf{H}$ with the group columns as variables).

A Lagrangian's blocks are natural to its problem, and the group expects two regimes: photonic design, with few blocks of many coordinates each, and the liftings of subset sum and knapsack, possibly with many small blocks, each with factor groups of its own.
Steps 1 to 3 made the direct methods scale in the factor groups too where the groups fall into chunks without a border; where they share a block (level two's $\mathbf{x}$) nothing changed, and many small chunks each pay a call of 25 to 40 µs, which the grouped path would not.

## Where the cost is

The direct methods of §6 treat the factor groups as one stacked $\mathbf{U}$ with $p = \sum_{g}r_{g}$ columns:

- **A dense bordered system.** $\mathbf{B}$ over the small set $S$ and the cores is assembled dense, of order $\lvert S\rvert + p$, and factored twice per count (LU for its solves, Bunch–Kaufman for its inertia): $O((\lvert S\rvert + p)^{3})$, block diagonal or not.
- **Dense eigenvalues for the norm** (without the eigenvectors since 2026-12-12): of the $p\times p$ Gram in `_compress` and in `_factorNorms`, and of `gram₊` for the bracket, $O(p^{3})$ each (developer notes §2, "The norm bound", and §10, "The Gram matrix of a wide factor", which a slot keeps across its setups since 2026-12-13).

## What the plan still lacks

- **The border.** The chunks are the connected components of the sharing graph, where two groups meet in $\mathbf{H}$ only through rows they share (built). What is not built is setting a border aside first: groups that span many blocks (a knapsack's capacity, an objective over every item) and blocks that many groups share (level two's $\mathbf{x}$), which today join everything they touch into one chunk.
- **How results combine across a border**: a count adds the border's term to the chunks' counts (Haynsworth's additivity, as §6 counts today); a solve is a block substitution through the border's Schur complement, refined against the whole quadratic; the norm bound adds the border's to the largest of the chunks'; `DirectEigen` bisects on the assembled counts. Every certificate is still computed against the whole quadratic (each solve's residual against $\mathbf{A} - \sigma$), so that a wrong decomposition shows in the certificates instead of hiding in them.
- **Where it lives.** A Lagrangian makes one at construction from its evaluation slots' structure (they share one: the `SumPlan`'s groups, one per distinct support) and every slot, multiplier point and shift uses it, the solve and the check alike, each chunk's factorization kept in the slot's setup for both; a bare quadratic makes one per call or takes one. It stays valid at every multiplier point: a multiplier at zero leaves a group's columns out of the compression, which can only split a chunk further, so the plan is then coarser than it could be and still right. A change of structure (a family added, wall sources given rank if the verlan question of §1 leads there) needs a new plan, or a border with room for them.
- **Who chooses.** `blockPlan(L; path = :auto)`, as `sumPlan` makes a `SumPlan`: `path` is `:auto`, `:whole`, `:blocks`, `:grouped` or one per chunk, and `:auto` decides by a cost model measured with `blockScaling.jl` (today `:auto` takes the chunks wherever there are several and no rule parts). A plan the caller makes is used as given, never replaced, and the methods stay what they are: `DirectSolve`, `DirectEigen` and the others say what is computed and to which tolerances, the plan how the structure splits.
- **The iterative methods** can use it later: each chunk's factorization as a block preconditioner, and an iterative method on what remains (the elimination into a rule's parameter of §11, with MINRES on the rule block, is a plan of this kind with the rule block for its border, built by hand).

## The two paths

- **The block path's border.** The block path is built for programs without a border: each chunk a quadratic of its own, in concurrent tasks. With a border, the border's Schur complement, of order $r_{b}$ for $r_{b}$ border columns, is formed from each chunk's solves with the border's columns, $r_{b}$ more right-hand sides in the chunk's solve: the sum of the chunks' costs with the border's right-hand sides, and $O(r_{b}^{3})$ for the border, with no loop over pairs of groups in different chunks. For the photonic regime this is the built path with a border.
- **The grouped path**, for many small chunks. One sparse $\mathbf{H}$ over every chunk's coordinates and cores: the coordinates of $\bar{S}$ are eliminated through the diagonal as now, and the sparse $\mathbf{B}$ over $(S, \text{cores})$ is factored by the multifrontal $\mathbf{L}\mathbf{B}\mathbf{L}^{\dagger}$ of §5 (its ordering, threshold pivoting with delayed pivots, every $2\times 2$ pivot diagonalized). Its inertia is exact by Sylvester's law, so Haynsworth's count stands unchanged, and one factorization serves the count and the solves (measured in the dense case on 2026-12-13 and not taken there: Bunch–Kaufman's solves lose the accuracy that LU's keep where $S$ has tiny diagonal entries, developer notes §6, "One factorization for the count and the solves"). The chunks are subtrees of its elimination tree and the border its root front: $O(\sum_{c}(\lvert S_{c}\rvert + p_{c})^{3})$ for the chunks and $O(r_{b}^{3})$ at the root, linear in their number, the Gram's blocks formed on the graph's edges only.
- **The border's order.** The border is eliminated last (an arrowhead) where it is smaller than what it touches, and first where it is larger (today's choice for a shared block, whose coordinates leave through the diagonal): eliminating a shared block first turns the cores that share it into a clique of order $p$, and eliminating those cores first turns the block into a clique of its own order. Level two's shape stays dense either way, every group meeting $\mathbf{x}$ and $n_{x}\approx p$: there the plan removes the loops' constants, which the profile puts at most of the time, and not the order.

What stays: the factor basis of the couplings (§5), the compression per group, the remainder of the offsets, the refinement, and the equilibration by powers of two, which the stress campaigns tuned for the dense $\mathbf{B}$ (§6, "The equilibration scales the core on its own") and which must be tested again on the sparse one.

## Concurrent tasks

Built for the block path (step 3, with results independent of the tasks); what remains is where a task pays, for `:auto`.
Julia's tasks pay once the work they run is long enough, and on a GPU they keep the device busy without coordination by hand: CUDA.jl gives each task a stream of its own, so one chunk's kernels run while another waits on a transfer or factors its bordered system on the host.

- **Granularity.** A task pays above some work, which the plan would estimate from each chunk's structure (coordinates, ranks, components) and reach by grouping small chunks into runs of about equal work, as the pointwise part groups its components into chunks of at least `_CHUNK_VARIABLES` variables (§9, "Threads"). By hand, runs of 0.15 ms of work and more gained 2 to 3.7 times on four threads (measured by hand before step 3); a task per chunk of 25 µs was not tried.
- **Levels.** The pointwise part runs its chunks on threads, a Lagrangian's evaluation slots can run in tasks of their own (§10), and faer's products are sequential (`Par::Seq`). Which level takes the threads is the plan's choice, inside few large chunks or across many small ones, and Julia's scheduler takes nested tasks.
- **On a GPU** (not measured: no device here), a chunk's operations are launches and transfers, about 5 µs and 10 to 20 µs each against a microsecond for a pass over $10^{4}$ entries (§9, "The GPU's cost model"), so small chunks are bound by latency, which tasks overlap. Batching the chunks of one shape into single launches is the other way, made less urgent by the tasks.

**To measure** (the todo of 2026-12-11): the work per task above which a task pays, against the chunk's coordinates, ranks and components, at 1, 2 and 4 threads and on a larger machine; a task per chunk against runs, and the runs' number; the allocations per call (Julia's collector stops every task) and the call's 25 µs; the border's join; the levels' interplay; and on CUDA the streams' overlap. From these come the cost model and the thresholds of `:auto`.

## Steps

Steps 1 to 3 (the plan with one chunk, the pairs of groups from its graph, and programs without a border by the block path, with tasks) were built on 2026-12-11 (developer notes §6, "Block plans").

4. The grouped path, then the border, then `:auto` from the crossovers measured.
5. The Lagrangian (added 2026-12-11): a plan made once at construction and held, and the block path for its evaluation slots, whose Hessian and checks read the setup's bordered system through the energy split (`_energySplit!`, `_splitSolve!`), which would sum over the chunks; until then the slots take `:whole`, with the pairs of step 2.

Alongside: the checks of level two's shape that `docs/plans/review.md` lists ("Level two's shape": the labels scanned at every operation, the block indices built by a quadratic fold).

## Experiments

- `blockScaling.jl` again, to $G = 10^{4}$, each path against `blockScaling-b9445ae.txt`, and `blockTasks.jl` with a border.
- A block-structured Lagrangian in a dual loop, which nothing has run yet (subSetSum-playground's dual solve is on one block, and the instances above are quadratics): a lifting of subset sum or knapsack with a block and a family per item, at the sizes where today's path takes seconds per check.
- The crossovers between the whole program, the block path and the grouped path, in the number and size of the chunks and the border's order, for `:auto`.

## Risks

- **A chunk nearly singular at a shift.** The block path forms the border's Schur complement from the chunk's solves, which lose accuracy near the chunk's eigenvalues, where the grouped path's pivoting delays the pivot instead. To be tested near the wall, with a fallback: such a chunk joins the border, or goes by the grouped path.
- **The equilibration** was tuned on the dense $\mathbf{B}$ (§6) and must hold on the sparse one.
- **Rounding.** A split program moves within rounding; either the whole program stays the default below a size, keeping small problems bit for bit, or the moves are recorded (§9).
- **Devices.** The plan is host metadata with index vectors on the device, as `PointwiseStructure` is; many small chunks of one shape could later be factored in batches on a device.
