# Jian (简律) v0.1.0

An AI-first programming language prototype (Phase 0 MVP) designed for zero-ambiguity authoring, compile-time contract/effect/typestate enforcement, structured machine-readable JSON diagnostics, and zero-dependency Rust code generation.

## Core Pillars (Implemented in Phase 0)

1. **Explicit Capability / Effect System (`uses [...]`)**: Every function must explicitly list its side-effect capabilities (`uses []` for pure functions). Transitive or direct effect leaks fail with `E_EFFECT_VIOLATION`.
2. **First-Class Typestate State Machines (`state machine`)**: Each state carries only its own valid fields. Accessing a field belonging to another state fails (`E_SM_UNKNOWN_FIELD`), and every non-terminal state must exhaustively handle or explicitly `deny` every event (`E_SM_NON_EXHAUSTIVE`).
3. **Unit & Refinement Types**: Distinct financial units (`Price`, `Qty`, `Bps<min..=max>`) prevent accidental unit mixing (`E_TYPE_MISMATCH`) and statically check literal/sub-range bounds (`E_RANGE_VIOLATION`).
4. **Executable Contracts (`requires` / `ensures`)**: Checked for purity and boolean typing at compile time, and emitted as runtime assertions in generated Rust.
5. **Structured JSON Diagnostics & Clean Rust Backend**: Emits `#![forbid(unsafe_code)]` Rust code with capability traits, zero-cost newtypes, and exhaustive `step()` transitions.

## Quick Start

```powershell
# Run end-to-end tests (including compiling generated Rust with real rustc & executing it)
cargo test

# Type/effect/typestate check with machine-readable JSON diagnostics
cargo run -- check --format json examples/futures_order.jian
cargo run -- check --format json examples/bad_cases/typestate_bug.jian

# Compile to Rust source
cargo run -- compile examples/futures_order.jian -o futures_order.rs
```
