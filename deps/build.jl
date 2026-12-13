# Builds the faer bridge in rust/ into rust/target/release: the library of
# faer, the default CPU backend where it is built (developer notes §8).
# Pkg.build() runs this script, which needs Rust's cargo (https://rustup.rs)
# to build. Without cargo it builds nothing, and says so: the package then
# runs its CPU linear algebra on LAPACK, through Julia's LinearAlgebra.
# QUADRATICS_BUILD_FAER chooses: unset, build where cargo is found; `false`,
# build nothing even then (the install without Rust); `true`, build, and fail
# without cargo (CI's faer jobs, and development work, which needs faer).
rustDirectory = normpath(joinpath(@__DIR__, "..", "rust"))
library = joinpath(rustDirectory, "target", "release",
                   (Sys.iswindows() ? "" : "lib") * "faer_bridge." *
                   Base.Libc.Libdl.dlext)
setting = lowercase(get(ENV, "QUADRATICS_BUILD_FAER", ""))
setting in ("", "true", "false") || error(
    "QUADRATICS_BUILD_FAER must be \"true\" or \"false\"; got \"$setting\"")
cargo = Sys.which("cargo")
if setting == "false" || (setting == "" && cargo === nothing)
    build = "`using Pkg; Pkg.build(\"Quadratics\")`"
    reason, remedy = setting == "false" ?
        ("QUADRATICS_BUILD_FAER=false", "run $build without it") :
        ("Rust's cargo was not found",
         "install Rust (https://rustup.rs), run $build")
    use = isfile(library) ?
        "A library built before remains, and faer stays the default while " *
        "it does: $library" :
        "Quadratics will run its CPU linear algebra on LAPACK, through " *
        "Julia's LinearAlgebra."
    @info """Quadratics: faer is not built ($reason).
             $use
             For faer, $remedy and restart Julia; \
             `Quadratics.cpuBackend()` says which backend is in use."""
else
    cargo === nothing && error(
        "QUADRATICS_BUILD_FAER=true, but cargo was not found. Install Rust " *
        "(https://rustup.rs) to build the faer bridge.")
    manifest = joinpath(rustDirectory, "Cargo.toml")
    run(`$cargo build --release --manifest-path $manifest`)
end
