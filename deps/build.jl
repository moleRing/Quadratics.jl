# Builds the faer bridge in rust/ into rust/target/release. Pkg.build() runs this
# script; it needs Rust's cargo (https://rustup.rs).
rustDirectory = normpath(joinpath(@__DIR__, "..", "rust"))
cargo = Sys.which("cargo")
cargo === nothing && error("cargo was not found. Install Rust (https://rustup.rs) to build the faer bridge.")
run(`$cargo build --release --manifest-path $(joinpath(rustDirectory, "Cargo.toml"))`)
