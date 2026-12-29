# Welcome!

`KadanoffBaym.jl` is the first fully *adaptive* solver for Kadanoff-Baym equations written in Julia.

!!! tip
	To learn more about the solver and Kadanoff-Baym equations, have a look into our [accompanying paper](https://doi.org/10.21468/SciPostPhysCore.5.2.030). Please cite it if you use `KadanoffBaym.jl` in your research.

## Installation

To install, use Julia's built-in package manager

```julia
julia> ] add KadanoffBaym
```

## Scalability

For now, `KadanoffBaym.jl` is restricted to run on a single machine, for which the maximum number of threads available will be used. You can set this number by running Julia with the `thread` [flag](https://docs.julialang.org/en/v1/manual/multi-threading/#man-multithreading)

```
julia -t auto
```

!!! tip
	Most of the time is spent in the integrals of `fv!`, where global variables should be `const`. For small matrices, use [`SMatrix`](https://github.com/JuliaArrays/StaticArrays.jl) blocks, e.g. `GreenFunction(fill(SMatrix{2,2}(-1.0im * I), 1, 1), SkewHermitian)`, and for larger ones `mul!` with `@views G[i, t2]` and the weights `w1` and `w2`.

## Examples

The Kadanoff-Baym equations of a level that is coupled to a bath with the self-energies ``\Sigma^\lessgtr``

```math
\mathrm{i}\partial_t G^\lessgtr(t, t') = \int_{t_0}^{t} \mathrm{d}s \left[\Sigma^>(t, s) - \Sigma^<(t, s)\right] G^\lessgtr(s, t') + \int_{t_0}^{t'} \mathrm{d}s\, \Sigma^\lessgtr(t, s) \left[G^<(s, t') - G^>(s, t')\right]
```

are solved by

```julia
using KadanoffBaym

ΣL(t, s) = 0.5im * exp(-(t - s)^2)
ΣG(t, s) = -0.5im * exp(-(t - s)^2)

# The initial Green functions of an empty level. Both arguments are times
const GL = GreenFunction(zeros(ComplexF64, 1, 1), SkewHermitian)
const GG = GreenFunction(fill(-1.0im, 1, 1), SkewHermitian)

# Right-hand side at the indices t1 >= t2 of the times ts
function fv!(out, ts, w1, w2, t1, t2)
    ∫dt1(G) = integrate(s -> (ΣG(ts[t1], ts[s]) - ΣL(ts[t1], ts[s])) * G[s, t2], ts, 1:t1)
    ∫dt2(Σ) = integrate(s -> Σ(ts[t1], ts[s]) * (GL[s, t2] - GG[s, t2]), ts, 1:t2)

    out[1] = -im * (∫dt1(GL) + ∫dt2(ΣL))
    out[2] = -im * (∫dt1(GG) + ∫dt2(ΣG))
end

# Right-hand side on the diagonal, for the derivative of G(t, t)
function fd!(out, ts, w1, w2, t1, t2)
    fv!(out, ts, w1, w2, t1, t1)
    out[1] -= out[1]'
    out[2] -= out[2]'
end

sol = kbsolve!(fv!, fd!, [GL, GG], (0.0, 5.0))
```

Afterwards, `GL[i, j]` is the solution at the times `sol.t[i]` and `sol.t[j]`.

The examples section of this documentation contains the systems studied in [our paper](https://doi.org/10.21468/SciPostPhysCore.5.2.030). If you are interested in _quantum_ dynamics, we recommend you start with the [tight-binding model](examples/TightBindingModel.md). More advanced users can jump directly to [Fermi-Hubbard model part I](examples/FermiHubbard2B.md) about the _second Born approximation_. [Part II](examples/FermiHubbardTM.md) shows how to solve the more involved ``T``-matrix approximation. 

!!! note
	`KadanoffBaym.jl` can also be used to simulate _stochastic processes_. An introduction to this topic is given [here](examples/StochasticProcesses.md).

All examples are notebooks of our [examples folder](https://github.com/NonequilibriumDynamics/KadanoffBaym.jl/tree/master/examples). The packages that they need are installed by

```
julia --project=examples -e "using Pkg; Pkg.instantiate()"
```

## Library

`KadanoffBaym.jl` was designed to be lean and simple and hence only exports a handful of functions, namely [`GreenFunction`](@ref) (together with three possible time symmetries, `Symmetrical`, `SkewHermitian` and `Retarded`), the integrator [`kbsolve!`](@ref) and [`integrate`](@ref) for the integrals in its right-hand sides. Besides these, [`wigner_transform`](@ref) can be used to analyze data in a Wigner(-Ville) transformed basis and [`TimeOrderedGreenFunction`](@ref) to quickly compute the Keldysh components (`greater`, `lesser`, `retarded` and `advanced`) of time [`conv`](@ref)olutions via the Langreth rules.

!!! note
	You need to import an FFT library -- e.g., `FFTW` -- to use `wigner_transform`.


### Index

```@index
```

### Solver

```@docs
kbsolve!
integrate
```

#### Time-stepping

All functions are integrated at once with a predictor-corrector Adams method. In every time-step, the estimated error of each component is smaller than `atol + rtol * abs(u)`, but the errors of many time-steps can add up. Since new time columns do not have enough points yet, the right-hand side ``f_v`` is interpolated in both times

```math
G(t_{n+1}, t') - G(t_n, t') = \int_{t_n}^{t_{n+1}} \mathrm{d}t\, P(t, t'), \qquad P(t_i, t_j) = f_v(t_i, t_j), \qquad n + 1 - p < j \leq i \leq n + 1
```

with a polynomial ``P`` of total degree ``p-1``. For columns with ``p`` points, this is the usual Adams method. After a failed time-step, e.g. at a quench, the solver starts again at the lowest order, without the previous points.

#### Volterra integrals

[`integrate`](@ref) interpolates the integrand with polynomials of the same degree ``p-1``, for which it only needs its values at the times `ts`. The integrals up to `t1` and `t2` are the sums `sum(i -> w1[i] * F(i), 1:t1)` and `sum(i -> w2[i] * F(i), 1:t2)`. Use these weights directly to avoid allocations or to solve implicit equations, as for the [``T``-matrix](examples/FermiHubbardTM.md).

The integrands of the Kadanoff-Baym equations are usually smooth at the diagonal. If they have a cusp, as ``e^{-|t - t'|}``, or a jump, as [`Retarded`](@ref) functions, pass the index `t2` to `integrate` as well. Otherwise, the integrals are inaccurate and the time-steps become very small.

Since the Adams method does not see the error of these integrals, the solver also calls the right-hand sides with slightly different weights. Other functions, such as self-energies, must therefore be updated in `callback`, where the error of integrals is not estimated.

To continue a calculation, keep the functions and use the previous times `sol.t`, which also contain the weights, as `t0`. The kernels must be smooth at the last one, i.e. a quench must be calculated in a single run

```julia
v = GreenFunction([1.0], OnePoint)
f1!(out, ts, w, i) = (out[1] = -sum(w[j] * v[j] for j in eachindex(w)))
opts = (; v0=[v], f1!, atol=1e-8, rtol=1e-6)
sol = kbsolve!(nothing, nothing, GreenFunction[], (0.0, 5.0); opts...)
sol = kbsolve!(nothing, nothing, GreenFunction[], (sol.t, 10.0); opts...)
```

!!! warning
	Set `dtmax` to less than the duration of the shortest pulse, which could be missed otherwise. If the kernels are less accurate than the tolerances, e.g. due to noise, the time-steps become very small.

#### Long evolutions

If an evolution is much longer than the memory of the kernels, many time columns ``G(t, t')`` can be reconstructed from a few of them. With the keyword `retire`, the solver can integrate only the independent columns and the newest ones. The solver fits these combinations using recent field values and checks a rotating sample of columns. If the check fails, it retries with all columns. Use [`CompressedGreenFunction`](@ref) to save memory as well.

```julia
G = CompressedGreenFunction(GreenFunction(fill(-1.0im, 1, 1), SkewHermitian))

function fv!(out, ts, w1, w2, t1, t2)
    out[1] = -im * G[t1, t2]
end

function fd!(out, ts, w1, w2, t1, t2)
    out[1] = 0
end

sol = kbsolve!(fv!, fd!, [G], (0.0, 50.0); retire=0.01)
```

!!! warning
	The solver checks if the combinations are still valid, e.g. after a quench or in an echo, but can miss changes that only affect very few columns. Compare with `retire=0` for a short evolution, in particular if the kernels depend explicitly on ``t'``.

```@docs
CompressedGreenFunction
```

### Green Functions

```@docs
GreenFunction
Symmetrical
SkewHermitian
Retarded
OnePoint
```

### Wigner Transformation

```@docs
wigner_transform
```

### Langreth's rules

```@docs
TimeOrderedGreenFunction
```

```@docs
conv
greater
lesser
retarded
advanced
```
