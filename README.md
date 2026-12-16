# Quadratics

Quadratics with diagonal, low-rank, pointwise and rule parts, their solves
and definiteness checks with certificates, and the Lagrangians of
quadratically constrained programs (QCQPs), assembled, solved and checked at
several multiplier points at once, with an optional barrier model that keeps
their wall sources accurate and of low rank: the building blocks of precise
QCQP dual solvers.

```julia
import Quadratics as Quad
q = Quad.Quadratic(3; b = [1.0, 2.0, 3.0], D = [1.0, 2.0, 4.0])
Quad.solve(q)                              # the maximizer, with its certificates

objective = Quad.Quadratic(3; lowRank = Quad.LowRank([3.0, 5.0, 7.0], -8.0))
binary = Quad.DiagonalFamily(zeros(3), fill(0.5, 3), ones(3); label = :equality)
L = Quad.Lagrangian(objective, binary; multipliers = [1.0])
Quad.assemble!(L, 1); Quad.solve!(L, 1); Quad.definiteCheck!(L, 1)
Quad.certificates(L, 1)                    # the certified D(λ), R, λᵀe, ‖e‖∞, …
```

The manual (`docs/manual.md`) describes the interface, and the developer notes
(`docs/developer-notes.md`) the design and the measurements behind it. The
package grew out of the
[subSetSum-playground](https://github.com/verlan-inverse-design/subSetSum-playground)
repository, where subset sum is the model problem and where the package's
harnesses and experiments (bit-identity, benchmarks, the photonic toy) live,
in `experiments/`, on this repository as a dependency; it holds nothing
specific to subset sum.

## Installing

```julia
using Pkg
Pkg.add(url = "https://github.com/verlan-inverse-design/Quadratics.jl")
```

That is all, with or without Rust. Where Rust is installed, adding the
package also builds the faer bridge (below), and the package runs its CPU
linear algebra on [faer](https://github.com/sarah-quinones/faer-rs); without
Rust it builds nothing and runs the same operations on LAPACK, through
Julia's own LinearAlgebra, with results that agree to rounding (developer
notes §8). `Quad.cpuBackend()` says which is in use. To install without faer
where Rust is installed, set `QUADRATICS_BUILD_FAER=false` when adding or
building the package:

```julia
ENV["QUADRATICS_BUILD_FAER"] = "false"     # or in the shell, before julia
Pkg.add(url = "https://github.com/verlan-inverse-design/Quadratics.jl")
```

## Building faer

The package calls faer through a small Rust library in `rust/` (the faer
bridge), which the package's build (`Pkg.build()`, run by `Pkg.add`) compiles
where it finds Rust's `cargo`. Without `cargo` the build compiles nothing and
says so in its log, and the package selects LAPACK when it loads; faer is the
default wherever its library is built. Either way, the backend can be chosen:
`Quad.setCPUBackend!(Quad.LapackBackend())`, or `QUADRATICS_CPU_BACKEND=lapack`
(or `faer`) before loading the package (developer notes §8). To get faer after
installing without it:

**1. Install Rust.** Skip this if `cargo --version` already works. On macOS and
Linux:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Accept the defaults, then open a new terminal so that `cargo` is on your PATH.
On Windows, use the installer from https://rustup.rs, which also sets up the
Visual Studio build tools it needs. On macOS, Rust needs Apple's linker; if the
build complains about `cc` or a linker, run `xcode-select --install`. faer
needs a recent compiler, so update an existing installation with:

```bash
rustup update
```

**2. Build.** In a project that depends on Quadratics,
`using Pkg; Pkg.build("Quadratics")`; in a checkout of this repository, from
its root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.build()'
```

The first build downloads and compiles faer, which takes about a minute. It
produces `rust/target/release/libfaer_bridge.so` (`.dylib` on macOS,
`faer_bridge.dll` on Windows); later builds take seconds. Restart Julia
afterwards: the backend is chosen when the package loads.

**3. Check it works.**

```bash
julia --project=. -e 'import Quadratics as Quad; println(Quad.cpuBackend()); println(Quad.multiply(rand(3, 3), rand(3)))'
```

The first line should print `Quadratics.FaerBackend()`.

**Troubleshooting.**

- *`cpuBackend()` is still `LapackBackend()`*: the build did not find
  `cargo`, usually because Julia or your editor was started before Rust was
  installed, or from an app that does not read your shell profile. Restart
  the terminal or editor and build again; in Julia, `Sys.which("cargo")` shows
  whether it is found. The build's messages go to the log whose path
  `Pkg.build` prints; `Pkg.build("Quadratics"; verbose = true)` shows them
  instead, and with `QUADRATICS_BUILD_FAER=true` the build fails without
  `cargo` rather than skipping faer.
- *"The faer library is not built"*: faer was selected without its library
  (`QUADRATICS_CPU_BACKEND=faer`, `setCPUBackend!` or a `FaerBackend()`
  argument). Build it, or select LAPACK.
- *After pulling changes to `rust/`*: rerun `Pkg.build()`. Nothing rebuilds the
  library automatically. Restart Julia after rebuilding: a session that has
  called into faer keeps the library it loaded.

## Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

runs the default tier: every operation on plain arrays in Float64 and on
JLArrays (a CPU-hosted GPU array, with scalar indexing disabled) in
ComplexF64, against dense, closed-form and high-precision references; the
linear algebra routines in every element type; each operation once in
Double64 and BigFloat; and every example of the manual. It takes about an
hour with two threads, mostly compilation.
`QUADRATICS_EXTENDED=true` runs the extended tier (every battery in every
element type on plain arrays, and in Float64 and ComplexF64 on JLArrays,
with the full precision grids), which CI runs nightly. Where the Julia
package server is unreachable, `JULIA_PKG_SERVER=""` makes Pkg use the git
registry instead.

The test files run alone too, each after the helpers they share
(`test/helpers.jl`): name them as arguments,

```bash
julia --project=. -e 'using Pkg; Pkg.test(test_args = ["test_solve.jl"])'
```

or, from an environment with the test dependencies,
`julia --project=path/to/it test/runtests.jl test_solve.jl test_rules.jl`.

On a machine with an NVIDIA GPU, `QUADRATICS_CUDA=true` adds CuArrays to the
test backends: every battery that loops over them runs there too, in Float64
and ComplexF64 (and Float32 in the extended tier); testsets written for
JLArrays alone stay on JLArrays. CUDA.jl is not a test
dependency (CI has no GPU), so these runs go through an environment that has
CUDA.jl, JLArrays, Adapt and Test besides this checkout of Quadratics
(`Pkg.develop(path = …)`), rather than through `Pkg.test()`:

```bash
QUADRATICS_CUDA=true julia --project=path/to/that/environment \
    --check-bounds=yes --threads=2 test/runtests.jl
```

## Layout

- `src/`: the module `Quadratics` (`src/Quadratics.jl`), which exports nothing
  and declares its interface `public`, so names are qualified or imported
  explicitly (generic verbs such as `solve` clash with other packages):

  ```julia
  import Quadratics as Quad
  Quad.solve(q)

  using Quadratics: Quadratic, solve        # or bring in what you use
  ```

  `types.jl` holds every struct and abstract type. `quadratic.jl` holds the
  quadratic's constructors, its evaluations and the operator A; its variable
  splits into blocks (`blocks.jl`), smaller quadratics are placed into larger
  ones by weighted sums (`placement.jl`), and `pointwise.jl` factors the
  pointwise part D + Ξ at the shifts the solvers need. `solve/` holds the
  solves and definiteness checks, direct and iterative, `blockPlan.jl` the
  chunks of blocks the direct methods split their work into,
  `splitCertificate.jl` the split certificate of λ_min, `certificate.jl` the
  filtered certificate from products alone, `workspace.jl` the storage they
  reuse, and `linalg/` the linear algebra pipelines behind one interface: faer
  or LAPACK for CPU arrays of machine floats, the vendor libraries for GPU
  arrays, and plain Julia for everything else, in particular the high-precision
  tiers Double64 and BigFloat (`arrays.jl` holds the array helpers they share,
  `device.jl` the copies between host and device). `rules/` holds the rule
  parts: operators known only through their own code, such as Green functions,
  with their interface, solvers and conformance kit. `qcqp/` holds the
  Lagrangian: constraint families (`families.jl`), the type and its shared state
  (`lagrangian.jl`), the operations on an evaluation slot (`evalSlots.jl`), the
  wall sources' recombination (`walls.jl`) and the barrier model
  (`barrierModel.jl`).
- `test/`: the tests, one file per source file or theme, and the helpers
  they share (`helpers.jl`).
- `docs/`: the manual, the developer notes, `supportingMaterial.tex` (the proofs
  that the definiteness checks rest on: Sylvester's law of inertia, Haynsworth's
  inertia additivity), `checkManual.jl` (prints each value the manual's comments
  quote, for checking them by eye), `checkMath.jl` (lists the inline math GitHub
  would not typeset as written) and `plans/plan.md` (the work planned and not
  built, here and in subSetSum-playground).
- `rust/` and `deps/build.jl`: the faer bridge, a C-ABI library around faer,
  and its build.

## Threads

The sparse factorization of the pointwise part and its maps, and the chunks of a
block plan, run on Julia's threads (start Julia with `-t N`), with the same
results for any number of threads. Several computations can run at once in Julia
tasks, each with its own `Workspace`; set BLAS to one thread then
(`BLAS.set_num_threads(1)`).
