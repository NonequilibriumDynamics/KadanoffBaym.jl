# [Bose-Einstein Condensate](@id BEC)

Dephasing transfers particles out of the condensate. We track the condensate
amplitude ``\varphi(t)`` and the equal-time Keldysh function ``G^K(t,t)``.
[Chapter 3](https://bonndoc.ulb.uni-bonn.de/xmlui/handle/20.500.11811/8961)
derives their equations of motion.

The Lindblad master equation is

```math
\begin{align}
    \begin{split}
    	\dot{\hat{\rho}} &= -i\omega_0[a^\dagger a, \hat{\rho}] +\frac{\lambda}{2}\left\{ 2a\hat{\rho} a^{\dagger} - \left( a^{\dagger}a\hat{\rho} + \hat{\rho} a^{\dagger}a \right)\right\} + \frac{\gamma}{2}\left\{ 2a^{\dagger}\hat{\rho} a - \left( aa^{\dagger}\hat{\rho} + \hat{\rho} aa^{\dagger} \right)\right\} \\
        &+ D\left\{ 2a^{\dagger}a\hat{\rho} a^{\dagger}a - \left( a^{\dagger}aa^{\dagger}a\hat{\rho} + \hat{\rho} a^{\dagger}aa^{\dagger}a \right)\right\},    
    \end{split}
\end{align}
```

Here ``\lambda``, ``\gamma`` and ``D`` are the loss, gain and dephasing rates.
The equations of motion are

```math
\begin{align}
    \begin{split}
    \dot{\varphi}(t) &=  -i\omega_0\varphi(t) -\frac{1}{2}{(\lambda - \gamma + {2} D)}\varphi(t), \\
    \dot{G}^K(t, t) &= -{(\lambda - \gamma)}G^K(t, t) - i{\left(\lambda + \gamma + {2} D |\varphi(t)|^2\right)}.
    \end{split}
\end{align}
```

Write ``\varphi(t)=\sqrt{2N(t)}e^{i\theta(t)}`` and ``G^K(t,t)=-i(2\delta N(t)+1)``.
The condensate and non-condensate occupations, ``N`` and ``\delta N``, obey

```math
\begin{align}
    \begin{split}
    \dot{N} &=  {(\gamma - \lambda -{2} D)}N, \\
    \delta \dot{N} &=  \gamma{(\delta N + 1)} - \lambda\delta N + {2}DN.
    \end{split}
\end{align}
```

## Initial conditions

Set both loss and gain to zero to isolate dephasing. Use [`OnePoint`](@ref)
for the condensate amplitude.

```julia
using KadanoffBaym, LinearAlgebra

# parameters
ω₀ = 1.0
λ = 0.0
γ = 0.0
D = 1.0 

# initial occupations
N = 1.0
δN = 0.0

# One-time function for the condensate
φ = GreenFunction(zeros(ComplexF64, 1), OnePoint)

# Allocate the initial Green functions (time arguments at the end)
GK = GreenFunction(zeros(ComplexF64, 1, 1), SkewHermitian)

# Initial conditions
GK[1, 1] = -im * (2δN + 1)
φ[1] = sqrt(2N)
```

## Time evolution

Only the diagonal of `GK` enters the equations, so `fv!` returns a zero
derivative. `fd!` advances `GK[t,t]` and `f1!` advances `φ[t]`.

```julia
# we leave the vertical equation empty since we can solve for GK in equal-time only
function fv!(out, ts, h1, h2, t, t′)
    out[1] = zero(out[1])
end

# diagonal equation for GK
function fd!(out, ts, h1, h2, t, _)
    out[1] = -(λ - γ) * GK[t, t] - im * (λ + γ + 2D * abs2(φ[t]))
end

# one-time equation for condensate amplitude
function f1!(out, ts, h1, t)
    out[1] = -im * ω₀ * φ[t] - (1/2) * (λ - γ + 2D) * φ[t]
end
```

Pass the one-time field and its derivative through `v0` and `f1!`.

```julia
sol = kbsolve!(fv!, fd!, [GK,], (0.0, 1.0); atol=1e-6, rtol=1e-4, v0 = [φ,], f1! =f1!)
```

See the [notebook](https://github.com/NonequilibriumDynamics/KadanoffBaym.jl/blob/master/examples/bose-einstein-condensate.ipynb) for occupation plots.
