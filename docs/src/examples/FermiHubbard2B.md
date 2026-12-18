# [Fermi-Hubbard Model I](@id FHM_I)

In the Fermi–Hubbard model, electrons hop between neighboring sites with
amplitude ``J``. Electrons of opposite spin on the same site interact with
strength ``U``. The Hamiltonian is

```math
\begin{align*}
	\hat{H} &= - J \sum_{\langle{i,\,j}\rangle}\sum_\sigma \hat{c}^{\dagger}_{i,\sigma} \hat{c}^{\phantom{\dagger}}_{i+1,\sigma} + U\sum_{i=1}^L  \hat{c}^{\dagger}_{i,\uparrow} \hat{c}^{\phantom{\dagger}}_{i,\uparrow}   \hat{c}^{\dagger}_{i,\downarrow} \hat{c}^{\phantom{\dagger}}_{i,\downarrow}, 
\end{align*}
```

The operators ``\hat c^\dagger_{i,\sigma}`` and ``\hat c_{i,\sigma}`` create
and annihilate electrons of spin ``\sigma=\uparrow,\downarrow``. We assume
the Green functions are diagonal in spin and write

```math
\begin{align*}
	\left[\boldsymbol{G}_\sigma^<(t, t')\right]_{ij} &= G^<_{ij, \sigma}(t, t') = \phantom{-} \mathrm{i}\left\langle{\hat{c}_{j, \sigma}^{{\dagger}}(t')\hat{c}_{i, \sigma}^{\phantom{\dagger}}(t)}\right\rangle, \\
	\left[\boldsymbol{G}_\sigma^>(t, t')\right]_{ij} &= G^>_{ij, \sigma}(t, t') = -\mathrm{i}\left\langle{\hat{c}_{i, \sigma}^{\phantom{\dagger}}(t)\hat{c}_{j, \sigma}^{{\dagger}}(t')}\right\rangle.
\end{align*}
```

At fixed ``t'``, the equations of motion are

```math
\begin{align*}
        (\mathrm{i}\partial_t - \boldsymbol{h} - \boldsymbol{\Sigma}^{\mathrm{HF}}_\sigma(t)) \boldsymbol{G}_\sigma^\lessgtr(t, t') &= \int_{t_0}^{t}\mathrm{d}{s}  \left[\boldsymbol{\Sigma}_\sigma^>(t, s) - \boldsymbol{\Sigma}_\sigma^<(t, s) \right] \boldsymbol{G}_\sigma^\lessgtr(s, t') + \int_{t_0}^{t'}\mathrm{d}{s}  \boldsymbol{\Sigma}_\sigma^\lessgtr(t, s) \left[\boldsymbol{G}_\sigma^<(s, t') - \boldsymbol{G}_\sigma^>(s, t') \right],
\end{align*}
```

Here ``\boldsymbol h`` is the hopping matrix. The instantaneous Hartree–Fock term is

```math
\begin{align*}
    \Sigma^{\mathrm{HF}}_{\uparrow,\,ij}(t) = -\mathrm{i}U(t)\delta_{ij} G^<_{\downarrow,ii}(t, t),\\
    \Sigma^{\mathrm{HF}}_{\downarrow,\,ij}(t) = -\mathrm{i}U(t)\delta_{ij} G^<_{\uparrow,ii}(t, t).
\end{align*}    
```

The second Born approximation adds the following terms of order ``U^2``.

```math
\begin{align*}
    \Sigma^\lessgtr_{ij, \uparrow}  (t, t') = U(t)U(t') G^\lessgtr_{ij, \uparrow}(t, t') G^\lessgtr_{ij, \downarrow}(t, t') G^\gtrless_{ji, \downarrow}(t', t),\\
    \Sigma^\lessgtr_{ij, \downarrow}(t, t') = U(t)U(t') G^\lessgtr_{ij, \downarrow}(t, t') G^\lessgtr_{ij, \uparrow}(t, t') G^\gtrless_{ji, \uparrow}(t', t).
\end{align*}
```

## Initial conditions

```julia
using KadanoffBaym, LinearAlgebra, BlockArrays
```

Use the eight-site cube in [Fig. 8](https://doi.org/10.21468/SciPostPhysCore.5.2.030).
Allocate lesser (`GL`) and greater (`GG`) Green functions for each spin
(`_u` and `_d`).

```julia
# Lattice size
L = 8

# Allocate the initial Green functions (time arguments at the end)
GL_u = GreenFunction(zeros(ComplexF64, L, L, 1, 1), SkewHermitian)
GG_u = GreenFunction(zeros(ComplexF64, L, L, 1, 1), SkewHermitian)
GL_d = GreenFunction(zeros(ComplexF64, L, L, 1, 1), SkewHermitian)
GG_d = GreenFunction(zeros(ComplexF64, L, L, 1, 1), SkewHermitian)
```

Start with a Gaussian state with occupation 0.1 per spin on the four lower
sites and zero on the upper sites.

```julia
# Initial conditions
N_u = zeros(L)
N_d = zeros(L)

N_u[1:4] = 0.1 .* [1, 1, 1, 1]
N_d[1:4] = 0.1 .* [1, 1, 1, 1]

N_u[5:8] = 0.0 .* [1, 1, 1, 1]
N_d[5:8] = 0.0 .* [1, 1, 1, 1]

GL_u[1, 1] = 1.0im * diagm(N_u)
GG_u[1, 1] = -1.0im * (I - diagm(N_u))
GL_d[1, 1] = 1.0im * diagm(N_d)
GG_d[1, 1] = -1.0im * (I - diagm(N_d))
```

`GL_u[1, 1]` selects the entire initial spin-up matrix. Group the four
Green functions with their self-energies.

```julia
Base.@kwdef struct FermiHubbardData2B{T}
    GL_u::T
    GG_u::T
    GL_d::T
    GG_d::T

    ΣL_u::T = zero(GL_u)
    ΣG_u::T = zero(GG_u)
    ΣL_d::T = zero(GL_d)
    ΣG_d::T = zero(GG_d)
end

data = FermiHubbardData2B(GL_u=GL_u, GG_u=GG_u, GL_d=GL_d, GG_d=GG_d)
```

The model stores the hopping matrix and the interaction strength.

```julia
Base.@kwdef struct FermiHubbardModel{T,M}
    # interaction strength
    U::T

    # 8-site 3D cubic lattice
    h::M = begin
        h = BlockArray{ComplexF64}(undef_blocks, [4, 4], [4, 4])
        diag_block = [0 -1 0 -1; -1 0 -1 0; 0 -1 0 -1; -1 0 -1 0]
        setblock!(h, diag_block, 1, 1)
        setblock!(h, diag_block, 2, 2)
        setblock!(h, Diagonal(-1 .* ones(4)), 1, 2)
        setblock!(h, Diagonal(-1 .* ones(4)), 2, 1)

        h |> Array
    end

    H_u::M = h
    H_d::M = h
end

# Relatively small interaction parameter
const U₀ = 0.25
model = FermiHubbardModel(U = t -> U₀)
```

To simulate a quench, replace `t -> U₀` with a time-dependent interaction.

## Self-energies and memory integrals

The `second_Born!` callback updates the self-energies at each pair of times.
It ignores the quadrature weights because these expressions have no time integrals.

```julia
# Callback function for the self-energies
@views function second_Born!(model, data, times, _, _, t, t′)
    # Unpack data and model
    (; GL_u, GG_u, GL_d, GG_d, ΣL_u, ΣG_u, ΣL_d, ΣG_d) = data
    (; U) = model
        
    # Resize self-energies when Green functions are resized    
    if (n = size(GL_u, 3)) > size(ΣL_u, 3)
        resize!(ΣL_u, n)
        resize!(ΣG_u, n)
        resize!(ΣL_d, n)
        resize!(ΣG_d, n)        
    end
    
    U_tt′ = U(times[t]) * U(times[t′])
    
    # Define the self-energies
    ΣL_u[t, t′] .= U_tt′ .* GL_u[t, t′] .* GL_d[t, t′] .* transpose(GG_d[t′, t])
    ΣL_d[t, t′] .= U_tt′ .* GL_u[t, t′] .* GL_d[t, t′] .* transpose(GG_u[t′, t])
    
    ΣG_u[t, t′] .= U_tt′ .* GG_u[t, t′] .* GG_d[t, t′] .* transpose(GL_d[t′, t])
    ΣG_d[t, t′] .= U_tt′ .* GG_u[t, t′] .* GG_d[t, t′] .* transpose(GL_u[t′, t])
end
```

The equations of motion contain two memory integrals with different upper
limits. `integrate1` sums to `t` with weights `h1` and `integrate2` sums to `t′`
with `h2`. Both use `mul!` to accumulate weighted matrix products.

```julia
# Auxiliary integrator for the first type of integral
@views function integrate1(hs::AbstractVector, t1, t2, A::GreenFunction, B::GreenFunction, C::GreenFunction; tmax=t1)
    retval = zero(A[t1, t1])
    tmp = similar(retval)

    @inbounds for k in 1:tmax
        tmp .= A[t1, k] .- B[t1, k]
        LinearAlgebra.mul!(retval, tmp, C[k, t2], hs[k], 1.0)
    end
    return retval
end

# Auxiliary integrator for the second type of integral
@views function integrate2(hs::AbstractVector, t1, t2, A::GreenFunction, B::GreenFunction, C::GreenFunction; tmax=t2)
    retval = zero(A[t1, t1])
    tmp = similar(retval)

    @inbounds for k in 1:tmax
        tmp .= B[k, t2] .- C[k, t2]
        LinearAlgebra.mul!(retval, A[t1, k], tmp, hs[k], 1.0)
    end
    return retval
end
```

## Time evolution

`fv!` combines the hopping, Hartree–Fock term and memory integrals for each spin.

```julia
# Right-hand side for the "vertical" evolution
@views function fv!(model, data, out, times, h1, h2, t, t′)
    # Unpack data and model
    (; GL_u, GG_u, GL_d, GG_d, ΣL_u, ΣG_u, ΣL_d, ΣG_d) = data
    (; H_u, H_d, U) = model

    # Real-time collision integrals
    ∫dt1(A, B, C) = integrate1(h1, t, t′, A, B, C)
    ∫dt2(A, B, C) = integrate2(h2, t, t′, A, B, C)
    
    U_t = U(times[t])
    
    # Hartree-Fock self-energies
    ΣHF_u = -im * U_t * Diagonal(GL_d[t, t])
    ΣHF_d = -im * U_t * Diagonal(GL_u[t, t])
    
    # Equations of motion
    out[1] .= -1.0im .* ((H_u + ΣHF_u) * GL_u[t, t′] .+
            ∫dt1(ΣG_u, ΣL_u, GL_u) .+ ∫dt2(ΣL_u, GL_u, GG_u)
        )

    out[2] .= -1.0im .* ((H_u + ΣHF_u) * GG_u[t, t′] .+
            ∫dt1(ΣG_u, ΣL_u, GG_u) .+ ∫dt2(ΣG_u, GL_u, GG_u)
        )

    out[3] .= -1.0im .* ((H_d + ΣHF_d) * GL_d[t, t′] .+
            ∫dt1(ΣG_d, ΣL_d, GL_d) .+ ∫dt2(ΣL_d, GL_d, GG_d)
        )

    out[4] .= -1.0im .* ((H_d + ΣHF_d) * GG_d[t, t′] .+
            ∫dt1(ΣG_d, ΣL_d, GG_d) .+ ∫dt2(ΣG_d, GL_d, GG_d)
        )  
    
    return out
end
```

As in the [tight-binding model](@ref TightBinding), subtract the adjoint
of the vertical derivative at equal times to get the diagonal derivative.

```julia
# Right-hand side for the "diagonal" evolution
function fd!(model, data, out, times, h1, h2, t, t′)
    fv!(model, data, out, times, h1, h2, t, t)
    out .-= adjoint.(out)
end
```

Pass `second_Born!` to [`kbsolve!`](@ref) through `callback`.

```julia
# final time
tmax = 4

# tolerances
atol = 1e-8
rtol = 1e-6

# Call the solver
sol = kbsolve!(
    (x...) -> fv!(model, data, x...),
    (x...) -> fd!(model, data, x...),
    [data.GL_u, data.GG_u, data.GL_d, data.GG_d],
    (0.0, tmax);
    callback = (x...) -> second_Born!(model, data, x...),
    atol = atol,
    rtol = rtol,
    stop = x -> (println("t: $(x[end])"); flush(stdout); false)
)
```

The [published results](https://doi.org/10.21468/SciPostPhysCore.5.2.030)
for `tmax=32` predate the Hartree-sign correction.

See the [second Born notebook](https://github.com/NonequilibriumDynamics/KadanoffBaym.jl/blob/master/examples/fermi-hubbard-2B.ipynb)
or continue to the [T-matrix approximation](@ref FHM_II).
