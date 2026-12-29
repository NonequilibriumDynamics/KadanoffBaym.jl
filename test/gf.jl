N = 10

@testset "2D GF" begin
  # Test 2d getindex setindex!
  data = zeros(ComplexF64, N, N)

  lgf = GreenFunction(copy(data), SkewHermitian)
  ggf = GreenFunction(copy(data), SkewHermitian)

  v = 30 + 30im
  lgf[2, N] = v
  ggf[N, 2] = v

  @test lgf.data[N, 2] == -adjoint(v)
  @test ggf.data[2, N] == -adjoint(v)

  @test lgf[2, N] == -adjoint(lgf.data[N, 2])
  @test ggf.data[2, N] == -adjoint(ggf[N, 2])
end

@testset "4D GF" begin
  # Test 4d getindex setindex!
  data = zeros(ComplexF64, N, N, N, N)

  lgf = GreenFunction(copy(data), SkewHermitian)
  ggf = GreenFunction(copy(data), SkewHermitian)

  v = rand(ComplexF64, N, N)
  lgf[2, N] = v
  ggf[N, 2] = v

  @test lgf.data[:, :, N, 2] == -adjoint(v)
  @test ggf.data[:, :, 2, N] == -adjoint(v)

  @test lgf[2, N] == -adjoint(lgf.data[:, :, N, 2])
  @test ggf.data[:, :, 2, N] == -adjoint(ggf[N, 2])
end

@testset "Base functions & setindex!" begin
  # Test AbstractArray-like behaviour
  data = rand(ComplexF64, N, N, N, N)
  gf = GreenFunction(copy(data), SkewHermitian)

  @test (-gf).data == (-data)
  @test (conj(gf)).data == conj(data)
  @test (real(gf)).data == real(data)
  @test (imag(gf)).data == imag(data)
end

@testset "setindex!" begin
  data = zeros(ComplexF64, N, N, N, N)
  gf = GreenFunction(copy(data), SkewHermitian)

  b = rand(ComplexF64, N, N)

  gf[1, 2] = b
  data[:, :, 1, 2] = b
  data[:, :, 2, 1] = -adjoint(b)
  @test gf.data == data

  for i in 1:N, j in 1:i
    data[:, :, i, j] = b
    if j != i
      data[:, :, j, i] = -adjoint(b)
    end
  end
  
  for i in 1:N, j in 1:i
    gf[i, j] = b
  end

  @test gf.data == data
end

@testset "OnePoint setindex!" begin
  # g[i, t] = v on a vector-valued one-point function: the last index is the time,
  # and no symmetry is applied
  g = GreenFunction(zeros(ComplexF64, N, N), OnePoint)
  v = 1.0 + 2.0im
  g[2, N] = v
  @test g.data[2, N] == v
  @test g.data[N, 2] == 0
  @test g[2, N] == v

  # Writing a whole time slice still works
  b = rand(ComplexF64, N)
  g[N] = b
  @test g.data[:, N] == b
end

@testset "Time-indexed views preserve symmetry and dispatch to mul!" begin
  G = GreenFunction(zeros(ComplexF64, 16, 16, 3, 3), SkewHermitian)
  M = randn(ComplexF64, 16, 16)
  G[3, 1] = M

  v = @views G[3, 1]
  @test v isa SubArray{ComplexF64, 2, typeof(G)}
  @test v == M
  @test view(G, 3, 1) == M
  @test view(G, CartesianIndex(3, 1)) == M
  @test view(G, 3, 1:2) == G.data[:, :, 3, 1:2]
  @test (@views G[1, 2, 3, 1]) === G.data[1, 2, 3, 1]
  @test_throws ErrorException view(G, 1)

  # Mutating a time-indexed view still mirrors its partner.
  v .*= 2
  @test G[3, 1] == 2M
  @test G[1, 3] == -adjoint(2M)
  v[1, 2] = 5 + 7im
  @test G[2, 1, 1, 3] == -conj(5 + 7im)

  # Self-aliasing broadcast through views snapshots before mutating.
  before = copy(G.data)
  @views G[1, 2] .= G[2, 1]
  @test G[1, 2] == before[:, :, 2, 1]
  @test G[2, 1] == -adjoint(before[:, :, 2, 1])

  # 2D two-time and 1D/3D OnePoint views vs scalars.
  G2 = GreenFunction(ComplexF64[-im 1+2im; -1+2im -3im], SkewHermitian)
  @test (@views G2[2, 1]) === G2.data[2, 1]
  P3 = GreenFunction(reshape(ComplexF64.(1:12), 2, 2, 3), OnePoint)
  @test (@views P3[2]) isa SubArray{ComplexF64, 2, typeof(P3)}
  @test (@views P3[2]) == P3.data[:, :, 2]
  @test (@views P3[1, 2, 3]) === P3.data[1, 2, 3]
  P1 = GreenFunction(ComplexF64[1, 2, 3], OnePoint)
  @test (@views P1[2]) === P1.data[2]

  # Read-only mul! matches dense products and avoids allocating; destination views still mirror.
  A = randn(ComplexF64, 16, 16)
  C1 = zeros(ComplexF64, 16, 16)
  C2 = zeros(ComplexF64, 16, 16)
  C3 = zeros(ComplexF64, 16, 16)
  @views mul!(C1, adjoint(A), G[3, 1], 2.0, 1.0)
  @test C1 ≈ 2.0 * adjoint(A) * G[3, 1]
  @views mul!(C2, adjoint(G[3, 1]), A, -2.0, 1.0)
  @test C2 ≈ -2.0 * adjoint(G[3, 1]) * A
  @views mul!(C3, G[3, 1], transpose(G[1, 3]), 1.5, 0.0)
  @test C3 ≈ 1.5 * G[3, 1] * transpose(G[1, 3])

  mul_step!(out, X, gf) = @views mul!(out, adjoint(X), gf[3, 1], 2.0, 1.0)
  mul_step!(C1, A, G)
  @test (@allocated mul_step!(C1, A, G)) < sizeof(M)

  @views mul!(G[3, 1], A, M)
  @test G[3, 1] ≈ A * M
  @test G[1, 3] ≈ -adjoint(A * M)
end

@testset "No method ambiguities" begin
  @test isempty(Test.detect_ambiguities(KadanoffBaym))
end

@testset "getindex & views" begin
  data = reshape(ComplexF64.(1:36), 2, 2, 3, 3)
  G = GreenFunction(data, SkewHermitian)
  for (I, J) in (((3, 2), (:, :, 3, 2)), ((3, 1:2), (:, :, 3, 1:2)), ((:, 2), (:, :, :, 2)), ((2, 3, 1), (:, 2, 3, 1)),
                 ((CartesianIndex(3, 2),), (:, :, 3, 2)), ((1, :, 3, 1:2), (1, :, 3, 1:2)))
    @test G[I...] == view(G, I...) == @views(G[I...]) == data[J...]
  end
  @test G[1, 2, 3, 1] === @views(G[1, 2, 3, 1]) === data[1, 2, 3, 1]
  @test_throws ErrorException G[1]
  @test_throws ErrorException G[1, 2, 3, 1, 1]
  @test_throws BoundsError G[4, 1]
  @test_throws BoundsError view(G, 4, 1)

  v = GreenFunction(data[:, :, :, 1], OnePoint)
  @test v[2] == view(v, 2) == data[:, :, 2, 1]
  @test v[1, 2] == data[:, 1, 2, 1]

  for H in (G, v, GreenFunction([1.0, 2.0], OnePoint))
    @test Array(H) == H.data
    @test sin.(H) == sin.(H.data)
    @test norm(H) ≈ norm(H.data)
    @test repr("text/plain", H) isa String
  end
end

@testset "Symmetry of assignments" begin
  A = rand(ComplexF64, 2, 2, 3, 3)
  times = [(t, s) for t in 1:3 for s in 1:t]
  elements = [I for I in CartesianIndices(A) if (I[3], I[1]) >= (I[4], I[2])]

  for U in (Symmetrical, SkewHermitian)
    symmetry = KadanoffBaym.symmetry(U)

    G = GreenFunction(zero(A), U)
    G .= A
    @test all(G[t, s] == A[:, :, t, s] for (t, s) in times)
    @test all(G[s, t] == symmetry(G[t, s]) for (t, s) in times if t > s)

    # Different ways to do the same
    foreach(t -> G[t, t] += symmetry(G[t, t]), 1:3)
    for double! in (H -> H .*= 2,
                    H -> H .= H .+ G.data,
                    H -> foreach(I -> H[I] *= 2, elements),
                    H -> foreach(t -> H[t, 1:t] .*= 2, 1:3),
                    H -> foreach(t -> H[1:t, t] = 2H[1:t, t], 1:3),
                    H -> foreach(((t, s),) -> H[t, s] *= 2, times),
                    H -> foreach(((t, s),) -> H[s, t] .*= 2, times),
                    H -> foreach(((t, s),) -> mul!(view(H, t, s), [2 0; 0 2], G[t, s]), times),
                    H -> foreach(((t, s),) -> foreach(i -> view(H, t, s)[i] *= 2, 1:4), times))
      H = copy(G)
      double!(H)
      @test H.data == 2G.data
    end

    # Overlapping rhs
    for f in (identity, transpose, adjoint, x -> view(x, 2:-1:1, :), x -> reshape(x, 2, 2)'), (t, s) in ((3, 1), (1, 3))
      H, x = copy(G), copy(f(G[t, s]))
      H[3, 1] .= f(view(H, t, s))
      @test H[3, 1] == x
      @test H[1, 3] == symmetry(x)
    end
  end

  G = GreenFunction(zeros(3, 3), SkewHermitian)
  G[1, 2] = UInt8(1)   # -UInt8(1) == 255
  @test G[2, 1] == -1

  # Views with both parts
  G = GreenFunction(zeros(4, 4), Symmetrical)
  v, X = view(G, 1:3, 1:3), rand(3, 3)
  v[1, 2] = 5
  @test G[2, 1] == 5
  mul!(v, X, X)
  @test tril(v) ≈ tril(X * X)
  @test issymmetric(G)

  # Blocks of matrices
  M = A[:, :, 1, 1]
  G = GreenFunction([zero(M) for _ in 1:2, _ in 1:2], SkewHermitian)
  G[2, 1] = M
  @test G[2, 1] === M
  @test G[1, 2] == -M'
  G[2:2, 1] .= Ref(2M)
  @test G[1, 2] == -2M'
  @test_throws DimensionMismatch G[2, 1] .= M
end

struct TestReversal <: KadanoffBaym.AbstractSymmetry end
KadanoffBaym.symmetry(::Type{TestReversal}) = x -> reverse(x; dims=1)

@testset "Custom symmetry" begin
  G = GreenFunction(zeros(2, 2, 3, 3), TestReversal)
  G[1, 2, 3, 1] = 7
  @test G[1, 3] == [0 0; 0 7]
  G[1, 2, 2, 2] = 5   # Not at equal times
  @test G[2, 2] == [0 5; 0 0]
  @test 2G isa Array
end

@testset "Retarded" begin
  A = rand(2, 3, 3, 3)
  B = [(t >= s) * A[i, j, t, s] for i in 1:2, j in 1:3, t in 1:3, s in 1:3]
  for assign! in (G -> G .= A,
                  G -> foreach(I -> G[I] = A[I], CartesianIndices(A)),
                  G -> foreach(t -> foreach(s -> G[t, s] = A[:, :, t, s], 1:t), 1:3), # As the solver
                  G -> foreach(t -> G[t, :] = A[:, :, t, :], 3:-1:1),
                  G -> foreach(t -> G[:, t] .= A[:, :, :, t], 1:3),
                  G -> foreach(t -> foreach(s -> copyto!(view(G, t, s), A[:, :, t, s]), 1:3), 1:3))
    G = GreenFunction(rand(2, 3, 3, 3), Retarded)
    assign!(G)
    @test G.data == B
    @test (2G).data == 2B
  end
  @test fill!(GreenFunction(ones(3, 3), Retarded), 2).data == tril(fill(2, 3, 3))
end

@testset "Shape of the data" begin
  G = GreenFunction(zeros(ComplexF32, 2, 2, 3, 3), SkewHermitian)
  G[2, 1] = [1.1 2.2im 3.3 4.4]
  @test G[2, 1] == ComplexF32[1.1 3.3; 2.2im 4.4]
  @test G[1, 2] == -G[2, 1]'
  for shape in ((1, 1), (4, 1), (2, 3))
    @test_throws DimensionMismatch G[1, 2] = ones(shape)
  end

  @test_throws AssertionError GreenFunction(zeros(2, 3), Symmetrical)
  @test_throws AssertionError GreenFunction(zeros(2, 3), Retarded)
  @test_throws AssertionError GreenFunction(zeros(3), SkewHermitian)
  @test_throws AssertionError GreenFunction(zeros(2, 3, 2, 2), SkewHermitian)
  @test_throws AssertionError GreenFunction(zeros(2, 2, 2, 3, 3), Symmetrical)
end

@testset "Arithmetic" begin
  for U in (Symmetrical, SkewHermitian, Retarded), f in (imag, real, conj, x -> 2x, x -> x * 2, x -> x / 2, x -> 2 \ x)
    G = GreenFunction(zeros(ComplexF64, 2, 2, 2, 2), U)
    G .= rand(ComplexF64, 2, 2, 2, 2)
    H = f(G)
    @test H.data == f(G.data)
    H[2, 1] = H[2, 1]
    @test H.data == f(G.data)
  end

  G = GreenFunction(zeros(ComplexF64, 2, 2, 2, 2), SkewHermitian)
  G .= rand(ComplexF64, 2, 2, 2, 2)
  # Not skew-Hermitian anymore
  for f in (x -> im * x, x -> x * im, x -> x / im, x -> im \ x)
    @test f(G) isa Array
    @test f(G) == f(G.data)
    @test f(GreenFunction(G.data, Symmetrical)) isa GreenFunction
  end

  for f in (transpose, adjoint)
    H = GreenFunction(rand(ComplexF64, 3, 3), SkewHermitian)
    @test collect(f(H)) == collect(f(H.data))
    @test_throws ErrorException f(G)
  end
end

@testset "Products" begin
  G, φ = GreenFunction(rand(ComplexF64, 4, 4, 2, 2), SkewHermitian), GreenFunction(rand(4, 3), OnePoint)
  M, v = G[2, 1], view(G, 2, 1)
  for X in (Hermitian(rand(4, 4)), Diagonal(rand(4)), UpperTriangular(rand(4, 4)), rand(SMatrix{4,4}), rand(4, 4)'), f in (identity, adjoint)
    @test X * f(v) ≈ Matrix(X) * f(M)
    @test f(v) * X ≈ f(M) * Matrix(X)
  end
  @test v * φ[2] ≈ v * view(φ, 2) ≈ M * φ[2]
  @test φ * [1, 2, 3] ≈ φ.data * [1, 2, 3]
end

@testset "resize!" begin
  for (data, U) in ((rand(3, 3), Symmetrical), (rand(2, 2, 3, 3), Symmetrical), (rand(3), OnePoint), (rand(2, 3), OnePoint))
    G = GreenFunction(data, U)
    H = resize!(copy(G), 5)
    @test last(size(H)) == 5
    @test resize!(H, 3).data == data
    @test resize!(G, 3).data === data
  end

  # Undefined blocks
  G = GreenFunction([zeros(2, 2)], OnePoint)
  resize!(resize!(G, 4), 6)
  @test !isassigned(G.data, 2)
end

@testset "Allocations" begin
  G, C = GreenFunction(rand(ComplexF64, 16, 16, 3, 3), SkewHermitian), rand(ComplexF64, 16, 16)
  write!(C, G) = (G[2, 1] = C)
  scale!(C, G) = (G .*= 2)
  product!(C, G, f=identity, g=identity) = @views mul!(C, f(G[3, 1]), g(G[1, 3]), 2, 1)
  overlap!(C, G) = @views (G[3, 1] .= G[3, 1]'; G[2, 1] = G[3, 1]')
  for (f!, copies) in ((write!, 0), (scale!, 0), (product!, 0), (overlap!, 2))
    f!(C, G)
    @test (@allocated f!(C, G)) < (copies + 1) * sizeof(C)
  end
  for f in (identity, adjoint, transpose), g in (identity, adjoint, transpose)
    @test product!(copy(C), G, f, g) ≈ C + 2f(G[3, 1]) * g(G[1, 3])
  end
end
