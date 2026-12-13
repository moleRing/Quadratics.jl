# Plan: the barrier model, what is not built yet

The plan "Wall sources as a barrier model" (the group's design discussion of 2026-11-30) is built: its theory is in the developer notes, §1 ("The barrier model: what the sources are"), its design, its decisions, what building it changed and the tests in §10 ("The barrier model"), and its interface in the manual's §6.6.
This file keeps the rest of the plan until each item is built or decided; its decisions then move into the notes and the item leaves this file.

## Experiments (subSetSum-playground's `experiments/`)

The plan's measurements, on the instances of `instances.jl` and the photonic toy, each reporting solves, products, crashes, $K$ along the run, the final certified dual, $\mathbf{R}$ at the stop, and time:

6. The costs on a GPU, with CUDA (the JLArrays counts are in the developer notes, §10, "Host and device": nothing of size $n$ crosses at a step or a settle).
   A pinned host memory for the panels of `consolidateMemory!` and `refreshWalls!`, which move $n\times$ `panelColumns` each way per panel: at $n = 10^{6}$ and $10^{7}$, time a consolidation's and a refresh's panels with the memory pinned (`CUDA.pin`) and pageable, against the products they carry ($n_{E} - K$ and $n_{E} + K$), and the transfers' share of the operation; pinning pays where that share is large.

## Open questions (the plan's)

- **Packing's drift** on coupled problems: how often to re-test, and when dissolving (at $p - 1$ field columns) pays.
  Measured on 2026-12-12 (developer notes §10, "The number of sources $K$ along a run"): with packing at every settle no pack formed on any coupled instance, the budgets refusing every pair, so there was no drift to measure; on the separable model the constituents' energies stayed within 3.5 times of one another.
- **Which pack to freeze** when the constituents fill the memory: the largest (built, the most room at once) or the one whose constituents' complement has the highest Ritz values (the blind spots least likely to matter). No run of 2026-12-12 filled the memory with constituents.
- **Matching for the indicators**: sorted Ritz values (built) or overlaps; and problems without strict complementarity, where the rates differ.
  Measured on 2026-12-12: the count by sorted values equalled the dense optimum's face in 18 of 28 runs and never exceeded it; it fell short where $K$ did, and in four runs where $K$ reached the face (by one or two), which overlaps might count: not measured.
- **The cluster test's resolution**: $\alpha_{\star}$ fixed (built) or normalized by the step's coupling $\eta$.
  Measured on 2026-12-12 at $\alpha_{\star} = 15^{\circ}$: $d\geq 2$ at about half of the first accepted steps of a stage and at most a tenth of the others, and $d \gt K$ at 0 to 13% of the steps; $\eta$ was not formed.
- **Ranking the memory** by products (Ritz values, built) or by energies (solves). (The memory's precision: a ComplexF32 memory left whole runs of the photonic toy as ComplexF64 did, developer notes §10, "Host and device".)
