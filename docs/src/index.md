# Welcome!

`KadanoffBaym.jl` is the first fully *adaptive* solver for Kadanoff-Baym equations written in Julia.

!!! tip
	To learn more about the solver and Kadanoff-Baym equations, have a look into our [accompanying paper](https://doi.org/10.21468/SciPostPhysCore.5.2.030).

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

## Examples

To learn how to work with `KadanoffBaym.jl`, there are two options:

- The [examples folder](https://github.com/NonequilibriumDynamics/KadanoffBaym.jl/tree/master/examples) of our repository, which contains notebooks for all of the systems studied in [our paper](https://doi.org/10.21468/SciPostPhysCore.5.2.030).

- The examples section of this documentation. If you are interested in _quantum_ dynamics, we recommend you start with the [tight-binding model](@ref TightBinding). More advanced users can jump directly to [Fermi-Hubbard model part I](@ref FHM_I) about the _second Born approximation_. [Part II](@ref FHM_II) shows how to solve the more involved ``T``-matrix approximation. 

!!! note
	`KadanoffBaym.jl` can also be used to simulate _stochastic processes_. An introduction to this topic is given [here](@ref StochasticProcesses).

## Library

`KadanoffBaym.jl` was designed to be lean and simple and hence only exports a handful of functions, namely [`GreenFunction`](@ref) (together with two possible time symmetries, `Symmetrical` and `SkewHermitian`) and the integrator [`kbsolve!`](@ref). Besides these, [`wigner_transform`](@ref) can be used to analyze data in a Wigner(-Ville) transformed basis and [`TimeOrderedGreenFunction`](@ref) to quickly compute the Keldysh components (`greater`, `lesser`, `retarded` and `advanced`) of time [`conv`](@ref)olutions via the Langreth rules.

!!! note
	You need to import an FFT library -- e.g., `FFTW` -- to use `wigner_transform`.


### Index

```@index
```

### Solver

```@docs
kbsolve!
```

#### Other integration methods

`kbsolve!` constructs the equations and initial boundary, then initializes
`solver(problem, u, times; dtini, kwargs...)`. The default is `KadanoffBaym.vcabm!`.
The method returns the named tuple `(; step!, advance!, dt, w)`: a trial operation,
an operation to initialize newly added columns, the initial step, and memory
weights. Each method supplies its trial history and quadrature explicitly.

`kbsolve!` calls `timeloop!` to select endpoints, retry rejected steps, manage field
storage, choose the next step size, and stop integration. The method reports
`(accepted, error, power)` for each trial; the loop applies `γ`, `qmin`, and `qmax`.
For a fixed-step method, set `qmin=qmax=1`; it can report `nothing` for error and
power. On return, `(t=times, w=weights)` and the fields contain only accepted times.

```@docs
KadanoffBaym.KBProblem
KadanoffBaym.timeloop!
```

The memory discretization is part of the numerical method. An ODE tableau alone
does not specify it: intermediate stages need history values and quadrature at
their own times. Rules sampling two new stage times also need the corresponding
triangular part of the trial history.

#### Time evolution

Write ``D(t)=G(t,t)`` for the diagonal and ``F_v[G,v](t,s)`` for the
vertical right-hand side, including its memory integrals. The lower triangle obeys

```math
\begin{aligned}
D'(t) &= F_d[G,v](t), \\
v'(t) &= F_1[G,v](t), \\
G(t,s) &= D(s) + \int_s^t F_v[G,v](r,s)\,dr, \qquad t\ge s.
\end{aligned}
```

On a step starting at ``t_n``, the variables to advance are

```math
Y_n(t)=\bigl(G(t,t_0),\ldots,G(t,t_n),D(t),v(t)\bigr).
```

The newest fixed column and moving diagonal start at the same value, but have
different derivatives: ``F_v(t_n,t_n)`` and ``F_d(t_n)``. Both are therefore
needed in the integrator state. Symmetry supplies the upper-triangle values,
but reflecting a value changes the derivative direction. For example,
``\partial_1G(t,s)=-\partial_2G(s,t)^\dagger`` for skew-Hermitian time symmetry.
Vertical derivative history is reconstructed using only the lower triangle.
The state stores fixed columns, the moving diagonal, and one-time fields as
separate groups. Each accepted endpoint supplies a new fixed column, initialized
from the diagonal value and its vertical derivative. A rejected trial keeps the
existing columns and accepted history.
Each right-hand-side evaluation stores the complete candidate boundary and
updates auxiliary quantities before computing derivatives, including at startup.

The default solver uses a PECE Adams method: predict, evaluate the right-hand side,
apply one Adams–Moulton correction, and evaluate again. It does not iterate the
implicit equation to convergence. For a local defect ``e_{a,j,\alpha}`` in
field ``a``, time column ``j``, and internal component ``\alpha``, the error norm is

```math
\max_{a,j}\left(\frac{1}{m_a}\sum_{\alpha=1}^{m_a}
\left|\frac{e_{a,j,\alpha}}
{\mathrm{atol}+\mathrm{rtol}\max(|u^{\mathrm{prev}}_{a,j,\alpha}|,
                               |u^{\mathrm{next}}_{a,j,\alpha}|)}\right|^2\right)^{1/2}.
```

Here ``m_a`` is the number of internal components of one field value. Thus adding
time columns or inactive fields does not dilute a localized defect. This norm
also controls order selection and automatic initial-step selection.

#### Memory quadrature

Adams integrates the right-hand side in evolution time; memory quadrature
integrates the kernels in their internal time argument. These rules need not
coincide, but both contribute to the solution error.

The default `quadrature=:smooth` integrates polynomial interpolants of the
sampled memory kernels. It assumes smoothness across each stencil; strongly
graded grids can still produce poorly conditioned weights. The weights for an
accepted time prefix remain fixed. In particular, the prefix containing just
two times always uses a trapezoid, regardless of the later Adams order.

Quadrature samples need not lie inside the integration interval if the actual
integrand has a smooth continuation there. Time-ordering factors and diagonal
cusps can prevent this continuation; Green-function symmetry alone does not
justify it. The default Adams method uses only samples from each stored prefix.

For a continuous kernel with a derivative cusp at its second time argument, use

```julia
sol = kbsolve!(fv!, fd!, [G], (t0, tmax); quadrature=:split)
```

A jump in the kernel value requires separate one-sided endpoint values and
is outside the scope of this rule.

`atol` and `rtol` control the Adams local error estimate, not accumulated solution
error or memory-quadrature error. Check convergence by refining `dtmax` and any
supplied initial history. Smaller future steps cannot repair unresolved past
integrals.

The split rule interpolates on each side of the cusp to degree at most
`kmax_vie` without capping the Adams order. Set `kmax_vie=1` for the
composite trapezoidal rule. At higher degrees the solver removes clustered
samples when the absolute sum of the weights exceeds 256 times the interval
length. This limits amplification of sample errors. The quadrature truncation
error still depends on the kernel and the retained stencil. Short branches
necessarily start at lower degree.

The split weights combine the accepted left-prefix integral with an independent
right-branch integral. Only the local correction near the split is cached;
weights are exposed as temporary `AbstractVector`s. Rejected endpoint trials
recompute all affected corrections, and supplied histories rebuild the same
grid-based rule. `sol.w` contains this rule's unsplit prefix weights.

This option greatly reduces work on the tested cusp-containing Volterra problem,
but can require more steps on smooth memory problems. The default remains
`:smooth`. Compare achieved error and runtime for the relevant kernel, and
check convergence under grid refinement rather than treating equal tolerances
as equal solution accuracy.

### Green Functions

```@docs
GreenFunction
Symmetrical
SkewHermitian
OnePoint
```

#### Custom symmetries

For whole blocks, define a subtype `S` of `KadanoffBaym.AbstractSymmetry`.
`KadanoffBaym.symmetry(::Type{S})` must return the function that maps
`G[t,s]` to `G[s,t]`. For individual entries, subtype `ElementwiseSymmetry`.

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
```

```@docs
conv
greater
lesser
retarded
advanced
```

## Citation

If you use `KadanoffBaym.jl` in your research, please cite our [paper](https://scipost.org/SciPostPhysCore.5.2.030):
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

A list of papers citing this work can be found [here](@ref "Papers citing KadanoffBaym.jl").
