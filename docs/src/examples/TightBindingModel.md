# [Tight-Binding Model](@id TightBinding)

An electron hops between neighboring sites with amplitude ``J``. The Hamiltonian is

```math

\begin{align*}
	\hat{H} &= \sum_{i=1}^L \varepsilon_i \hat{c}_i^{\dagger} \hat{c}_i^{\phantom{\dagger}} + J \sum_{\langle i, j\rangle}\left(\hat{c}_i^{\dagger} \hat{c}_j^{\phantom{\dagger}} + \hat{c}_j^{\dagger} \hat{c}_i^{\phantom{\dagger}}\right),
\end{align*}

```

Here ``\hat{c}_i^\dagger`` creates a fermion at site ``i`` and ``\hat{c}_i``
annihilates one. The lesser and greater Green functions are

```math
\begin{align*}
	\left[\boldsymbol{G}^<(t, t')\right]_{ij} &= G^<_{ij}(t, t') = \phantom{-} i\left\langle{\hat{c}_j^{{\dagger}}(t')\hat{c}_i^{\phantom{\dagger}}(t)}\right\rangle, \\
	\left[\boldsymbol{G}^>(t, t')\right]_{ij} &= G^>_{ij}(t, t') = -i\left\langle{\hat{c}_i^{\phantom{\dagger}}(t)\hat{c}_j^{{\dagger}}(t')}\right\rangle.
\end{align*}
```

The first equation advances ``t`` at fixed ``t'``. The second advances both
times along the diagonal ``t=t'``.

```math
\begin{align*}
	\partial_t \boldsymbol{G}^{\lessgtr}(t, t') &= -i\boldsymbol{H} \boldsymbol{G}^{\lessgtr}(t, t') \\
	\partial_T \boldsymbol{G}^{\lessgtr}(T, 0)_W &= -i[\boldsymbol{H},\boldsymbol{G}^{\lessgtr}(T, 0)_W],
\end{align*}
```

where the brackets denote a commutator and the single-particle Hamiltonian is

```math
\begin{align*}
	\boldsymbol{H} &= 
	\begin{pmatrix}
		\varepsilon_1 & J      &        &   \\
		J             & \ddots & \ddots &   \\
		              & \ddots & \ddots & J \\
		              &        & J & \varepsilon_L 
	\end{pmatrix}.
\end{align*}
```

In Wigner coordinates, ``T=(t+t')/2`` and ``\partial_T=\partial_t+\partial_{t'}``.

## Initial conditions

```julia
using KadanoffBaym, LinearAlgebra
```

Each [`GreenFunction`](@ref) stores one site matrix per pair of times.

```julia
# Lattice size
L = 10

# Allocate the initial lesser and greater Green functions (time arguments at the end)
GL = GreenFunction(zeros(ComplexF64, L, L, 1, 1), SkewHermitian)
GG = GreenFunction(zeros(ComplexF64, L, L, 1, 1), SkewHermitian)
```

Place one electron on the first site.

```julia
# Initial occupation
N_0 = 1.0
GL[1, 1] = zeros(ComplexF64, L, L)
GL[1, 1, 1, 1] = 1.0im

# Greater function follows from lesser by anti-commutation
GG[1, 1] = -im * I(L) + GL[1, 1]
```

`GL[1, 1]` selects the whole initial matrix, equivalent to `GL[:, :, 1, 1]`.

Use evenly spaced site energies and hopping ``J=-1``.

```julia
# Spacing of energy levels
ε = 5e-2

# Hamiltonian with on-site energies and nearest-neighbour hopping
H = SymTridiagonal([ε * (i-1) for i in 1:L], -ones(L))
```

## Time evolution

`fv!` differentiates with respect to the first time, holding the second fixed.

```julia
# Right-hand side for the "vertical" evolution
function fv!(out, times, h1, h2, t1, t2)
    out[1] = -im * H * GL[t1, t2]
    out[2] = -im * H * GG[t1, t2]
end
```

At equal times, `fd!` subtracts the adjoint of the vertical derivative
to obtain the diagonal derivative.

```julia
# Right-hand side for the "diagonal" evolution
function fd!(out, times, h1, h2, t1, t2)
  fv!(out, times, h1, h2, t1, t2)
  out[1] -= adjoint(out[1])
  out[2] -= adjoint(out[2])
end
```

There are no memory integrals here, so both callbacks ignore the
quadrature weights `h1` and `h2` supplied by [`kbsolve!`](@ref).

```julia
# Call the solver
@time sol = kbsolve!(fv!, fd!, [GL, GG], (0.0, 20.0); atol=1e-8, rtol=1e-6)
```

The site occupations at `sol.t[t]` are `imag(diag(GL[t, t]))`.

![Site occupations over time on a ten-site chain](../assets/TightBinding.png)
