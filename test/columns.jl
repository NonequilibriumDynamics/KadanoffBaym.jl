# Two levels with a second Born self-energy
function interacting(; U, T=15.0, compressed=false, kw...)
  h, ν = [0.0 1.0; 1.0 0.5], Diagonal([0.9, 0.2])
  field(x) = GreenFunction(reshape(ComplexF64.(Matrix(x)), 2, 2, 1, 1), SkewHermitian)
  L, G = field(im * ν), field(-im * (I - ν))
  if compressed
    L, G = CompressedGreenFunction(L), CompressedGreenFunction(G)
  end
  Σ = [zeros(ComplexF64, 2, 2, 1) for _ in 1:2]
  calls = Threads.Atomic{Int}(0)

  function callback(ts, w1, w2, i, j)
    if size(Σ[1], 3) < i
      Σ .= [zeros(ComplexF64, 2, 2, 2i) for _ in 1:2]
    end
    u = U(ts[i]) * U(ts[j])
    Σ[1][:, :, j] .= u .* L[i, j] .^ 2 .* transpose(G[j, i])
    Σ[2][:, :, j] .= u .* G[i, j] .^ 2 .* transpose(L[j, i])
  end

  integral(S, w, A) = reshape(S .* reshape(w, 1, 1, :), 2, :) * reshape(permutedims(A, (1, 3, 2)), :, 2)
  function fv!(out, ts, w1, w2, i, j)
    Threads.atomic_add!(calls, 1)
    A, B = @views L[1:i, j], G[1:i, j]
    ΣL, ΣG = @views Σ[1][:, :, 1:i], Σ[2][:, :, 1:i]
    hf, retarded, advanced = h - im * U(ts[i]) * Diagonal(L[i, i]), ΣG - ΣL, (A - B)[:, :, 1:j]
    out[1] = -im * (hf * A[:, :, i] + integral(retarded, w1, A) + integral(ΣL[:, :, 1:j], w2, advanced))
    out[2] = -im * (hf * B[:, :, i] + integral(retarded, w1, B) + integral(ΣG[:, :, 1:j], w2, advanced))
  end
  function fd!(out, ts, w1, w2, i, j)
    fv!(out, ts, w1, w2, i, i)
    out[1] -= adjoint(out[1])
    out[2] -= adjoint(out[2])
  end

  ts = kbsolve!(fv!, fd!, [L, G], (0.0, T); callback, atol=1e-8, rtol=1e-6, kw...).t
  return (; ts, G=(L, G), calls=calls[])
end

# G(T,T) and G(T,0) of both functions
final((; ts, G)) = [g[length(ts), j] for g in G, j in (length(ts), 1)]

@testset "Interacting dimer" begin
  solve(; kw...) = interacting(; U=t -> 3.0, T=10.0, kw...)
  direct, retired, compressed = solve(), solve(retire=0.01), solve(retire=0.01, compressed=true)
  @test final(retired) ≈ final(direct) atol=1e-7
  @test abs(length(retired.ts) - length(direct.ts)) <= 2
  @test retired.calls < 0.35 * direct.calls
  @test compressed.ts ≈ retired.ts atol=1e-4
  @test all(isapprox(GreenFunction(a), b; atol=1e-4) for (a, b) in zip(compressed.G, retired.G))
  @test Base.summarysize(compressed.G[1]) < sizeof(retired.G[1].data) / 2
end

@testset "Interaction switch" begin
  U(t) = 1 - (tanh(5(t - 3)) - tanh(5(t - 9))) / 2
  direct, retired = interacting(; U), interacting(; U, retire=0.01)
  @test final(retired) ≈ final(direct) atol=1e-6
  @test length(retired.ts) < 1.05 * length(direct.ts)
end

@testset "CompressedGreenFunction" begin
  # Columns are retired at the last time-step
  ε = [0.3, 1.1]
  for g in (fill(-1.0im, 2, 1, 1), fill(SMatrix{2,2}(-1.0im * I), 1, 1), fill(Matrix(-1.0im * I, 2, 2), 1, 1)), n in (26, 52)
    solve!(G, t0, n) = kbsolve!((out, ts, w1, w2, i, j) -> (out[1] = -im .* ε .* G[i, j]), Returns(nothing), [G],
                                (t0, 100.0); retire=0.01, dtmax=0.2, stop=ts -> length(ts) == n).t
    C = CompressedGreenFunction(GreenFunction(copy(g), SkewHermitian))
    ts = solve!(C, 0.0, n)
    G = GreenFunction(C)
    @test !isempty(C.retired)
    @test size(C) == size(G)
    @test all(isapprox(G[i, j], -im .* cis.(-ε .* (ts[i] - ts[j])) .* (first(G.data) isa AbstractMatrix ? I(2) : 1); atol=1e-4) for i in 1:n, j in 1:n)
    @test all(@views(C[i, j]) ≈ C[i, j] ≈ G[i, j] for i in 1:n, j in 1:n)
    @test all(C[1:n, j] ≈ G[1:n, j] for j in 1:n)
    @test_throws ErrorException C[n]
    @test_throws BoundsError C[n + 1, 1]
    @test_throws ErrorException C[n - 1, 1] = G[n - 1, 1]
    @test_throws ErrorException C[n, 1] .= G[n, 1]

    # Changes of the last time and restarts
    for m in (n, n - 5)
      A, B = resize!(deepcopy(C), m), resize!(copy(G), m)
      for H in (A, B)
        foreach(j -> H[m, j] = (1 + j / m) * G[m, j], 1:(m - 1))
      end
      @test GreenFunction(A).data ≈ B.data
      foreach(H -> solve!(H, ts[1:m], n + 30), (A, B))
      @test GreenFunction(A).data ≈ B.data
    end
  end
end

@testset "Tolerances of the columns" begin
  # The columns only change by the error of the combinations
  l = 0:15
  G = GreenFunction(reshape(complex(inv.(4.0 .^ l)), :, 1, 1), Retarded)
  fd!(out, ts, w1, w2, i, j) = (out[1] = @. im * l * cis(l * ts[i]) / 4.0^l)
  ts = kbsolve!(Returns(nothing), fd!, [G], (0.0, 20.0); atol=1e-6, rtol=0, retire=0.1).t
  @test 0 < maximum(abs(G[i, length(ts), j] - G[i, j, j]) for i in eachindex(l), j in eachindex(ts)) < 1e-7

  # Damped, undamped and empty levels
  G = GreenFunction(ComplexF64[1; 1; 0;;;], Retarded)
  fv!(out, ts, w1, w2, i, j) = (out[1] = -[1, im, 1] .* G[i, j])
  ts = kbsolve!(fv!, Returns(nothing), [G], (0.0, 20.0); atol=0, rtol=1e-6, retire=0.01).t
  @test all(isapprox(G[1, i, j], exp(ts[j] - ts[i]); rtol=1e-5) for i in eachindex(ts) for j in 1:i)
  @test all(isapprox(G[2, i, j], cis(ts[j] - ts[i]); rtol=1e-5) for i in eachindex(ts) for j in 1:i)
  @test iszero(G[3, :, :])
end

@testset "Long memory" begin
  # Level coupled to 2p+1 modes, whose memory does not decay
  for (p, spacing, g, share) in ((1, 1.0, 0.4, 0.4), (2, 0.5, 0.15, 0.6), (5, 0.5, 0.05, 0.75))
    H = diagm([0.0; spacing * (-p:p)])
    H[1, 2:end] .= H[2:end, 1] .= g
    (; values, vectors) = eigen(Symmetric(H))
    exact(t) = sum(abs2.(vectors[1, :]) .* cos.(values .* t))
    K(t) = g^2 * sum(cos, spacing * t * (-p:p))
    G, calls = GreenFunction(ones(1, 1), Retarded), Threads.Atomic{Int}(0)
    function fv!(out, ts, w1, w2, i, j)
      Threads.atomic_add!(calls, 1)
      out[1] = -integrate((k, l) -> K(ts[i] - ts[k]) * G[k, l], ts, j:i, j)
    end
    ts = kbsolve!(fv!, Returns(nothing), [G], (0.0, 45.0); atol=1e-8, rtol=1e-6, retire=0.01).t
    @test calls[] < share * length(ts)^2
    @test maximum(abs(G[i, j] - exact(ts[i] - ts[j])) for i in eachindex(ts) for j in 1:i) < 3e-6
  end
end

@testset "Delayed response" begin
  # G(t,s) = 1 - A(t) B(s) with a pulse B at s₀ and a response A at t₀
  function response(wrap, T, t₀, τ, s₀, σ; kw...)
    A′(t) = exp(-((t - t₀) / τ)^2) / (τ * sqrt(π))
    B(s) = exp(-((s - s₀) / σ)^2)
    B′(s) = -2(s - s₀) / σ^2 * B(s)
    G = wrap(GreenFunction(ones(1, 1), Symmetrical))
    # G is one until the response
    integral(ts, w, i, j) = sum(w[k] * B′(ts[k]) * G[k, j] for k in eachindex(w))
    fv!(out, ts, w1, w2, i, j) = (out[1] = A′(ts[i]) * (integral(ts, w1, i, j) - integral(ts, w2, i, j)))
    ts = kbsolve!(fv!, Returns(nothing), [G], (0.0, T); dtini=1, dtmax=1, kw...).t
    return maximum(abs(G[length(ts), j] - 1 + B(s)) for (j, s) in pairs(ts) if s < t₀ - 4τ)
  end
  # Long and right after the columns are retired
  for (case, accuracy) in (((400.0, 340, 8, 100, 6), 1e-5), ((400.0, 340, 8, 180, 6), 1e-5), ((400.0, 340, 8, 260, 6), 1e-5), ((60.0, 32, 1.5, 7, 4), 1e-2))
    direct = response(identity, case...)
    @test direct < accuracy
    @test response(identity, case...; retire=0.01) < 2direct
    @test response(CompressedGreenFunction, case...; retire=0.01) < 2direct
  end
end

@testset "Real & complex functions" begin
  R = CompressedGreenFunction(GreenFunction(tril(ones(3, 3)), Retarded))
  R[2, 3] = 5
  @test [R[t, s] for t in 1:3, s in 1:3] == tril(ones(3, 3))

  V = resize!(CompressedGreenFunction(GreenFunction(fill(SVector(1, 2), 1, 1), Symmetrical)), 2)
  V[2, 1] = SVector(3, 4)
  KadanoffBaym.retire!(V, 2, [1, 2], [], zeros(0, 2))
  @test V[1, 2] === SVector(3, 4)

  A = CompressedGreenFunction(GreenFunction(ones(Float32, 1, 1), Symmetrical))
  B = GreenFunction(fill(-1f0im, 1, 1), SkewHermitian)
  Z = GreenFunction(zeros(Float32, 1, 1), Symmetrical)
  calls, kmax = Threads.Atomic{Int}(0), 4
  function fv!(out, ts, w1, w2, i, j)
    Threads.atomic_add!(calls, 1)
    out[1], out[2] = -A[i, j], -B[i, j] / 2
  end
  fd!(out, ts, w1, w2, i, j) = (out[1] = -2A[i, i])
  ts = kbsolve!(fv!, fd!, [A, B, Z], (0f0, 8f0); atol=1e-6, rtol=1e-5, kmax, dtmax=0.02, retire=0.01).t
  @test all(isapprox(A[i, j], exp(-ts[i] - ts[j]); atol=1e-4) for i in eachindex(ts), j in eachindex(ts))
  @test all(isapprox(B[i, j], -im * exp(-abs(ts[i] - ts[j]) / 2); atol=1e-4) for i in eachindex(ts), j in eachindex(ts))
  @test iszero(Z)
  # One independent column and two windows
  @test calls[] < 3 * (1 + 2 * (kmax + 1)) * length(ts)
end
