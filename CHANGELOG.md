# Changelog

## v1.6.0

### Solver

- Fixed Adams startup, prediction, correction and error estimates. Coupled fields now share error control, so the same tolerances can produce a different time grid.
- Preserved accepted history across rejected steps and restarts. Fixed step limits and mixed-precision time grids.
- New columns use only derivatives from the lower time triangle.
- Added `quadrature=:split` for continuous kernels with a derivative cusp. `:smooth` remains the default.
- Added the `solver` keyword for custom integration methods.
- Stabilized Volterra weights on uneven grids. A Björck–Pereyra solve replaces SpecialMatrices.
- Reduced history copying and single-thread overhead. Removed RecursiveArrayTools.

### Green functions and examples

- Added element and range writes for `Symmetrical` and `SkewHermitian`. Custom symmetries can opt in with `KadanoffBaym.ElementwiseSymmetry` and `mirror_indices`.
- Fixed `g[i,t] = v` and broadcasting for `OnePoint`. In-place broadcasts now update each mirrored pair once.
- Fixed copying and resizing for packed storage and unassigned matrix blocks.
- Fixed Langreth convolutions for noncommuting matrices. Corrected Wigner sampling on odd grids, frequency spacing and `Float32` output.
- Corrected Hartree signs and time-dependent interactions in the Hubbard examples. The T-matrix example now solves endpoint equations by LU factorization.

### Callback compatibility

`out[a] = value` copies into the field's storage, preserving its axes and element type. Use `out[a] .= value` to write in place. Keep reusable buffers local to each thread.

## v1.5.1 (2026-11-12)

- Fixed the doubled increment in the first Adams corrector. The first step now uses the trapezoidal rule, which can change later results (#35).

## v1.5.0 (2026-06-18)

- Raised the minimum Julia version from 1.10 to 1.12. This required a minor release and superseded the unregistered v1.4.1 tag.
- Fixed a crash with matrix-valued Green functions on RecursiveArrayTools v3.
- Expanded the test suite from 27 to 32 tests, covering the fermionic dimer, Ornstein–Uhlenbeck process, geometric Brownian motion and Bose–Einstein condensate.
- Added citation lists and documentation, version and license badges.

## v1.4.0 (2026-03-29)

- Raised the minimum Julia version to 1.10. Added support for RecursiveArrayTools v3 alongside v2.38, AbstractFFTs v1 and SpecialMatrices v3.
- Updated GitHub Actions to v4 and Documenter.jl to v1, fixed the docs workflow and switched to weekly CI on Julia 1.10 and stable across Linux, macOS and Windows.
- Used exact rational `gamma_star` coefficients, parameterized `TimeOrderedGreenFunction` and made `skew_hermitify!` type-generic.

## v1.3.2 (2024-03-17)

- Fixed documentation typos.

## v1.3.1 (2024-03-10)

- Fixed `SkewHermitian` assignment by taking the adjoint of the full matrix.

## v1.3.0 (2023-12-13)

- Computed Volterra weights using Vandermonde matrices and fixed a v1.2.x performance regression.
- Added a one-time Bose–Einstein condensate example and removed OrdinaryDiffEq.jl.

## v1.2.1 (2023-10-22)

- Fixed bugs and improved stability.

## v1.2.0 (2023-10-15)

- Added coupled one-time and two-time evolution and Langreth convolutions.
- Removed internal dependencies.

## v1.0.1 (2022-06-08)

- Improved documentation and test compliance. Removed EllipsisNotation.jl.

## v1.0.0 (2022-06-02)

- Released the adaptive Adams–Bashforth–Moulton solver described in the [paper](https://doi.org/10.21468/SciPostPhysCore.5.2.030).
- Added `GreenFunction` with `Symmetrical` and `SkewHermitian` indexing, `kbsolve!` and `wigner_transform`.
- Included tight-binding, Fermi–Hubbard, bosonic dimer, condensate and stochastic examples.
