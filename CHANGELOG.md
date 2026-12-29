# Changelog

## v2.0.0 (unreleased)

> Solutions agree with v1.5.1 within the tolerances but are given at other times.

### Compatibility
- `fv!` is only called for `t1 >= t2`. At `t1 == t2`, it must be the limit from `t1 > t2`
- The rhs functions are also called with slightly different weights. They must not update
  other functions (use `callback`) nor divide by the weights
- The elements of `out` are initially zero and must keep their shape
- The solver scales error estimates component by component. Noise in the kernels
  should be smaller than the tolerances
- At the same tolerances, solutions are more accurate and usually need more time-steps. For the
  accuracy of v1.5.1 with about as many time-steps, use tolerances that are 10 times larger or more
- `callback` is also called at the initial time, where the weights are zero
- Sums with the weights across a cusp or a jump at the diagonal, e.g. of a retarded function, now lead to
  very small time-steps, since the solver sees their error. Use `integrate` for them
- Removed the keyword `kmax_vie`. The Volterra integrals have the same order as the time-step
- Changed the defaults of `γ` (`9 // 10` -> `5 // 8`) and `qmax` (`5` -> `2`)
- The time-grid `ts` and the returned `t` are `AbstractVector`s. Use `collect(t)` if you need a `Vector`
- Operations that do not preserve the symmetry, e.g. `im * g` for `SkewHermitian`,
  return an ordinary array
- Removed the unexported `SkewHermitianArray`

### Bug fixes
- Fixed the orders and the error estimates of the Adams method, which now include 1-point
  functions
- Fixed the interpolants of new time columns, which used `fv!` at `t1 < t2`
- Fixed the Volterra weights after a restart, which used the trapezoidal rule
- `g[i, t] = v` on a `OnePoint` `GreenFunction` no longer throws a method
  ambiguity error between the generic two-time `setindex!` and the `OnePoint`
  one. Added a test that the package has no method ambiguities (#38)
- Fixed `copy`, `resize!`, sums, broadcasts and the display of `GreenFunction`s
- Fixed `conv` for functions that do not commute
- Fixed `wigner_transform` at the largest relative times for an odd number of points
- Fixed the sign of the Hartree term and the time-dependent interaction in the
  Fermi-Hubbard examples
- Fixed the response identity of the stochastic processes, which is a limit (#41)

### Solver
- Rewrote the Adams method, which integrates all functions as a single vector
- The error of the Volterra integrals also controls the time-steps
- The Volterra weights are also stable if the time-steps change a lot
- Added `integrate` for the integrals of the right-hand sides, also if they have a cusp or a jump at
  the diagonal
- After a sudden jump in time, e.g. a quench, the solver starts again at the lowest order and does not
  interpolate across the jump
- The returned `t` also contains the weights, with which a calculation can be continued
- If the time-steps become too small, `kbsolve!` warns and returns the solution until then
- Added the keyword `retire` and `CompressedGreenFunction` for long evolutions

### Green functions
- Elements, views and broadcasts can be assigned, e.g. `g[k, l, i, j] = a` or
  `g[i, 1:i] .*= 2`, and also change the symmetric part (#39)
- Added the symmetry `Retarded` for functions that are zero at `t < t'` (#39)
- `@views g[i, j]` does not copy the data. The Fermi-Hubbard examples use it (#42)

### Other
- `wigner_transform` interpolates if `ts` is not equidistant, also to other times `Ts`
- `conv` also accepts the weights returned by `kbsolve!`
- Removed the dependencies on `RecursiveArrayTools.jl` and `SpecialMatrices.jl`
- The example pages of the documentation are generated from the notebooks, which now contain their figures

## v1.5.1 (2026-11-12)

### Bug fixes
- Fixed the corrector in the first Adams step, which added the increment twice
  (`u1 = u0 + h (f0 + f1)` instead of the trapezoidal `u1 = u0 + h/2 (f0 + f1)`).
  Solutions now differ slightly from v1.5.0, because the error in the first step
  propagated to later times (#35)

## v1.5.0 (2026-06-18)

> Released as a minor version (not a patch) because the minimum Julia was raised
> from 1.10 to 1.12, which narrows the supported Julia range. Julia's AutoMerge
> forbids narrowing the supported Julia versions in a patch release, so the
> never-registered `v1.4.1` tag is superseded by this `v1.5.0` release.

### Bug fixes
- Fixed crash with matrix-valued GreenFunctions (e.g. `GreenFunction(zeros(ComplexF64, 2, 2, 1, 1), SkewHermitian)`) on RecursiveArrayTools v3: `VectorOfArray[i, :]` now returns collapsed arrays, so `extend!` accesses `.u` directly to preserve element types

### Tests
- Added fermionic dimer test (2-site tight-binding with exact matrix exponential solution)
- Added Ornstein-Uhlenbeck (Brownian motion) test with closed-form analytical solution
- Added geometric Brownian motion test with coupled nonlinear dynamics
- Added Bose-Einstein condensate test with mixed OnePoint/SkewHermitian evolution
- Test count increased from 27 to 32

### Other
- Minimum Julia raised to 1.12
- Added list of 21 papers citing the SciPost publication to README and docs
- Added stable docs, version, and license badges to README

## v1.4.0 (2026-03-29)

### Infrastructure
- Updated GitHub Actions to v4 (`checkout`, `cache`, `codecov`, `setup-julia`)
- Julia test matrix now covers 1.10 (LTS) and latest stable across Ubuntu, macOS, Windows
- CI schedule changed from daily to weekly
- Minimum Julia raised to 1.10
- Upgraded Documenter.jl from 0.27 to 1.x
- Fixed documentation workflow (was pinned to Julia 1.7)

### Compatibility
- **RecursiveArrayTools v3 support**: widened compat to `"2.38, 3"` with targeted fixes for API changes
- Widened AbstractFFTs compat to `"1"`, SpecialMatrices to `"3"`

### Code quality
- Replaced floating-point `gamma_star` constants (indices 10-16) with exact rationals
- Added type parameter to `TimeOrderedGreenFunction{T}` for type stability
- Fixed type-generic `skew_hermitify!` (`0.0` -> `zero(eltype(x))`)
- Removed commented-out code, fixed typos

## v1.3.2 (2024-03-17)

- Fixed typos in documentation

## v1.3.1 (2024-03-10)

- Fixed symmetry enforcement: `gf[:,:,t1,t2] = a` now correctly applies the SkewHermitian adjoint operation on the full matrix, not element-wise

## v1.3.0 (2023-12-13)

- Integral-free calculation of the Volterra weights via Vandermonde matrices
- New BEC example for one-point functions
- Performance regression fix from v1.2.x
- Removed dependency on `OrdinaryDiffEq.jl`

## v1.2.1 (2023-10-22)

- Bug fixes and stability improvements

## v1.2.0 (2023-10-15)

- Added support for stepping 1-time functions alongside 2-time functions
- Added Langreth's rules (`TimeOrderedGreenFunction`, `conv`, `greater`, `lesser`, `retarded`, `advanced`)
- Removed some internal dependencies

## v1.0.1 (2022-06-08)

- Improved documentation
- Removed dependency on `EllipsisNotation.jl`
- Test compliance fixes

## v1.0.0 (2022-06-02)

- Initial release accompanying the [paper](https://doi.org/10.21468/SciPostPhysCore.5.2.030)
- Adaptive variable-order Adams-Bashforth-Moulton solver for Kadanoff-Baym equations
- `GreenFunction` type with symmetry-aware indexing (`Symmetrical`, `SkewHermitian`)
- `kbsolve!` integrator
- `wigner_transform` for time-frequency analysis
- Examples: tight-binding, Fermi-Hubbard (2nd Born, T-matrix), bosonic dimer, BEC, stochastic processes
