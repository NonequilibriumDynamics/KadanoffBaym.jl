# KadanoffBaym.jl

Solve the Kadanoff–Baym equations on an adaptive time grid in Julia.
The [method paper](https://doi.org/10.21468/SciPostPhysCore.5.2.030) describes the algorithm.

## Installation

In Julia 1.12 or later, press `]` to enter package mode and run

```
add KadanoffBaym
```

## Scalability

The solver parallelizes time columns on a single machine.
Start Julia with [`julia -t auto`](https://docs.julialang.org/en/v1/manual/multi-threading/#man-multithreading)
to use multiple threads.

## Examples

Start with the [tight-binding model](@ref TightBinding) or the
[Ornstein–Uhlenbeck process](@ref OUProcess). For interacting systems,
compare the [second Born](@ref FHM_I) and [T-matrix](@ref FHM_II)
approximations. The [example notebooks](https://github.com/NonequilibriumDynamics/KadanoffBaym.jl/tree/master/examples)
include plots.

## Library

Store fields in [`GreenFunction`](@ref) and evolve them with [`kbsolve!`](@ref).
Use [`wigner_transform`](@ref) for time–frequency analysis and [`conv`](@ref)
for Langreth convolutions.

### Index

```@index
```

### Solver

```@docs
kbsolve!
```

#### Memory quadrature

- `:smooth` (default) assumes the kernel is smooth across each interpolation stencil.
- `:split` interpolates separately on either side of `ts[j]`. Use it when
  the kernel is continuous there but its derivative jumps. A jump in the
  kernel itself requires separate one-sided values.

```julia
sol = kbsolve!(fv!, fd!, [G], (t0, tmax); quadrature=:split)
```

`:split` leaves the Adams order limit unchanged. Set `kmax_vie=1` for the
composite trapezoidal rule. Higher degrees need enough samples on each side.
The rule drops clustered points if the sum of absolute weights exceeds
256 times the interval length.

`sol.w[i]` stores the unsplit weights for `sol.t[1:i]`. Accepted weights
stay fixed, so `sol.w[2]` always uses the trapezoidal rule. With `:split`,
callbacks receive `w1` with a local correction near `ts[j]`.

Check convergence by refining `dtmax` and any supplied history. Smaller
future steps cannot repair past quadrature errors. Compare runtime at the
same measured accuracy, especially for smooth kernels where `:split` can cost more.

#### Time evolution

Let ``D(t)=G(t,t)``. With ``F_v``, ``F_d`` and ``F_1`` supplied by `fv!`, `fd!`
and `f1!`, the equations on the lower time triangle are

```math
\begin{aligned}
D'(t) &= F_d[G,v](t), \\
v'(t) &= F_1[G,v](t), \\
G(t,s) &= D(s) + \int_s^t F_v[G,v](r,s)\,dr, \qquad t\ge s.
\end{aligned}
```

Each step advances the fixed columns, the moving diagonal and any one-time fields

```math
Y_n(t)=\bigl(G(t,t_0),\ldots,G(t,t_n),D(t),v(t)\bigr).
```

The newest column starts at ``D(t_n)`` but uses the vertical derivative
``F_v(t_n,t_n)``. The diagonal uses ``F_d(t_n)``. The solver reconstructs
vertical derivative history from the lower triangle because exchanging
times also exchanges the derivative direction.

The default Adams method predicts, evaluates the derivatives, applies one
Adams–Moulton correction and evaluates again
([Hairer, Nørsett and Wanner, Chapters II–III](https://doi.org/10.1007/978-3-540-78862-1)).
It measures local error ``e`` with the norm

```math
\max_{a,j}\left(\frac{1}{m_a}\sum_{\alpha=1}^{m_a}
\left|\frac{e_{a,j,\alpha}}
{\mathrm{atol}+\mathrm{rtol}\max(|u^{\mathrm{prev}}_{a,j,\alpha}|,
                               |u^{\mathrm{next}}_{a,j,\alpha}|)}\right|^2\right)^{1/2}.
```

This takes the root mean square over the ``m_a`` components of each field
value, then the maximum over fields ``a`` and columns ``j``. Adding inactive
fields cannot dilute the error. The same norm guides order and initial
step selection.

#### Other integration methods

Pass `solver=my_solver` to [`kbsolve!`](@ref). Implement
`my_solver(problem, u, times; dtini, kwargs...)` and return
`(; step!, advance!, dt, w)`. The time loop calls `step!` for each trial and
`advance!` to start a new column. `dt` is the initial step size and `w` holds
the memory weights.

Each stage needs its own history and quadrature. If both time arguments
lie inside the trial step, supply the corresponding part of the trial triangle.

```@docs
KadanoffBaym.KBProblem
KadanoffBaym.timeloop!
```

### Green Functions

```@docs
GreenFunction
Symmetrical
SkewHermitian
OnePoint
```

#### Custom symmetries

For whole blocks, define `S <: KadanoffBaym.AbstractSymmetry` and let
`KadanoffBaym.symmetry(::Type{S})` return the map from `G[t,s]` to `G[s,t]`.
For individual entries, subtype `KadanoffBaym.ElementwiseSymmetry`.

```@docs
KadanoffBaym.ElementwiseSymmetry
KadanoffBaym.mirror_indices
```

### Wigner Transformation

```@docs
wigner_transform
```

### Langreth's rules

```@docs
TimeOrderedGreenFunction
conv
greater
lesser
retarded
advanced
```

## Citation

If you use KadanoffBaym.jl in your research, please cite the [method paper](https://doi.org/10.21468/SciPostPhysCore.5.2.030).

```
@Article{10.21468/SciPostPhysCore.5.2.030,
	title={{Adaptive Numerical Solution of Kadanoff-Baym Equations}},
	author={Francisco Meirinhos and Michael Kajan and Johann Kroha and Tim Bode},
	journal={SciPost Phys. Core},
	volume={5},
	issue={2},
	pages={30},
	year={2022},
	publisher={SciPost},
	doi={10.21468/SciPostPhysCore.5.2.030},
	url={https://scipost.org/10.21468/SciPostPhysCore.5.2.030},
}
```

[Papers citing KadanoffBaym.jl](@ref "Papers citing KadanoffBaym.jl")
