# [Stochastic Processes](@id StochasticProcesses)

Compute the two-time covariance directly from its equations of motion.
For background, see [Section 4.2 of the method paper](https://doi.org/10.21468/SciPostPhysCore.5.2.030)
and the [derivation for stochastic processes](https://doi.org/10.1088/1751-8121/ac73c6).

## [Ornstein-Uhlenbeck Process](@id OUProcess)

The Ornstein–Uhlenbeck process obeys

```math
\begin{align*}
    \mathrm{d} x(t) = -\theta x(t)\mathrm{d} t + \sqrt{D}\mathrm{d} W(t)
\end{align*}
```

where ``W(t)`` is one-dimensional Brownian motion and ``\theta>0``.
The Onsager–Machlup path integral is

```math
\begin{align*}
    \int\mathcal{D}x\exp{\left\{-\frac{1}{2D}\int\mathrm{d}t\, \left(\partial_t{x}(t) +\theta x(t)\right)^2\right\}}
\end{align*}
```

A Hubbard–Stratonovich transformation gives the Martin–Siggia–Rose action

```math
\begin{align*}
    S[x, \hat{x}] =   \int\mathrm{d}t\,\left[  \mathrm{i}\hat{x}(t)(\partial_t{x}(t) + \theta x(t)) + D \hat{x}^2(t)/2 \right]
\end{align*}
```

We use the Itô convention. The response field can also be written as
``\tilde{\hat x}=i\hat x`` and integrated along the imaginary axis.
The retarded response ``G^R`` and covariance ``F`` are

```math
\begin{align*}
    G^R(t, t') &= \langle{x(t)\hat{x}(t')}\rangle, \\
	F(t, t') &= \langle{x(t)x(t')}\rangle - \langle{x(t)}\rangle \langle{x(t')}\rangle.
\end{align*}
```

The advanced and retarded responses satisfy

```math
\begin{align*}
	\delta(t - t') &= -\mathrm{i}\partial_t G^A(t, t') + \mathrm{i}\theta G^A(t, t'), \\    
	\delta(t - t') &= \phantom{-}\mathrm{i}\partial_t G^R(t, t') + \mathrm{i}\theta G^R(t, t'),
\end{align*}
```

with solutions

```math
\begin{align*}
	G^A(t, t') = G^A(t - t') = -\mathrm{i}\Theta(t' - t)\mathrm{e}^{-\theta{(t' - t)}}, \\
	G^R(t, t') = G^R(t - t') = -\mathrm{i}\Theta(t - t')\mathrm{e}^{-\theta{(t - t')}}.
\end{align*}
```

The covariance satisfies

```math
\begin{align*}
    \partial_t F(t, t')    & =  -\theta F(t, t') + \mathrm{i} DG^A(t, t'),  \\
    \partial_{t'} F(t, t') & =  -\theta F(t, t') + \mathrm{i} DG^R(t, t'),   
\end{align*}
```

In Wigner coordinates ``T=(t+t')/2`` and ``\tau=t-t'``, these equations become

```math
\begin{align*}
    \partial_{T} F(T, \tau)_W    & =  -2\theta F(T, \tau)_W + \mathrm{i} D\left( G^A(T, \tau)_W + G^R(T, \tau)_W \right),  \\
    \partial_{\tau} F(T, \tau)_W & =  \frac{\mathrm{i} D}{2} \left( G^A(T, \tau)_W - G^R(T, \tau)_W \right). 
\end{align*}
```

Evolve ``F`` at fixed ``t'`` for ``t>t'`` and along the diagonal for ``\tau=0``.
Symmetry determines the other half of the grid.

```math
\begin{align*}
    \partial_t F(t, t')    & =  -\theta F(t, t') + \mathrm{i} DG^A(t, t'), \\
    \partial_{T} F(T, 0)_W & =  -2\theta F(T, 0)_W + D,    
\end{align*}
```

Here ``G^A(t,t')=0`` for ``t>t'`` and ``G^A(T,0)_W+G^R(T,0)_W=-i``
on the diagonal. The exact covariance is

```math
\begin{align*}
    \mathcal{F}(t, t') &= \mathcal{F}(0, 0)\mathrm{e}^{-\theta(t + t')} - \frac{D}{2\theta} \left( \mathrm{e}^{-\theta(t + t')} - \mathrm{e}^{-\theta |t - t'|} \right)\\
	&= \left( \mathcal{F}(0, 0) - \frac{D}{2\theta} \right)\mathrm{e}^{-\theta(t + t')} + \frac{\mathrm{i} D}{2\theta}\left( G^A(t, t') + G^R(t, t') \right).
\end{align*}
```

## Time evolution

After `using KadanoffBaym`, initialize the covariance with [`Symmetrical`](@ref).

```julia
# Final time
tmax = 4.0

# Drift
θ = 1.

# Diffusion strength (in units of θ)
D = 8.0

# Initial condition
N₀ = 1.0
F = GreenFunction(N₀ * ones(1, 1), Symmetrical)
```

[`kbsolve!`](@ref) calls `fv!` only for ``t_1\ge t_2``. At equal times,
use the limit from ``t_1>t_2``.

```julia
# Right-hand side for the "vertical" evolution
function fv!(out, _, _, _, t1, t2)
    out[1] = -θ * F[t1, t2]
end
```

The diagonal derivative includes the diffusion term `D`.

```julia
# Right-hand side for the "diagonal" evolution
function fd!(out, _, _, _, t1, t2)
    out[1] = -θ * 2F[t1, t2] + D
end
```

```julia
# Call the solver
sol = kbsolve!(fv!, fd!, [F], (0.0, tmax); atol=1e-8, rtol=1e-6)
```

The [notebook](https://github.com/NonequilibriumDynamics/KadanoffBaym.jl/blob/master/examples/brownian-motion.ipynb) compares the numerical and exact solutions.
