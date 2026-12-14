# Plan: the direct methods by blocks

Raised in review on 2026-12-11 and decided the same day: the direct methods by a block plan, a type made once from a program's structure that says how its blocks split into chunks and how the chunks' results combine into each method's.
Its steps are built: the plan, its pairs of groups and the block path in concurrent tasks (steps 1 to 3, 2026-12-11), a Lagrangian's plan held by its evaluation slots (step 5, 2026-12-13), and the border, the grouped path and `:auto` from the crossovers measured (step 4, 2026-12-13).
Their decisions are in the developer notes (§6, "Block plans", "The border", "Many small chunks", "Who decides the path"; §10, "The slot keeps its setup", "By the Lagrangian's block plan") and their measurements in §9's records ("Block plans", "A Lagrangian's slots on the block path", "The border, the grouped path and `:auto`").
What remains are measurements, and a use by the iterative methods.

## To measure

- **A block-structured Lagrangian in a dual loop with a border** (a knapsack's capacity across the items). Its slots take the border, tested against the whole path (`test_lagrangian.jl`); it has not run in a dual loop, as step 5's slots did without one (§9, "A Lagrangian's slots on the block path").
- **Tasks on a larger machine and on a GPU.** The work above which a task pays (`_RUN_WORK`, by hand on four threads) and the cost model of `:auto` (one thread) were measured here. On a larger machine, the runs' number against the threads; on CUDA, how far the streams overlap many small chunks (each task queues its kernels on a stream of its own, §6, "Block plans"), and whether batching the chunks of one shape into single launches pays, as the bound by latency suggests (a launch of about 5 µs and a transfer of 10 to 20 µs against a microsecond for a pass over $10^{4}$ entries, §9, "The GPU's cost model"); `blockTasks.jl` with a border.

## Later

- **The iterative methods** can use a plan: each chunk's factorization as a block preconditioner, and an iterative method on what remains (the elimination into a rule's parameter of §11, with MINRES on the rule block, is a plan of this kind with the rule block for its border, built by hand).
