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

@testset "Arithmetic preserves the resulting symmetry" begin
  G = GreenFunction(ComplexF64[-im 1+2im; -1+2im -3im], SkewHermitian)
  for H in (imag(G), real(G), conj(G), 2G, G * 2, G / 2, 2 \ G)
    before = copy(H.data)
    H[1, 2] = H[1, 2]
    @test H.data == before
  end
  @test imag(G)[2, 1] == transpose(imag(G)[1, 2])

  for a in (1 + 2im, 2 + 0im)
    for (H, expected) in ((a * G, a * G.data), (G * a, G.data * a),
                          (G / a, G.data / a), (a \ G, a \ G.data))
      @test H isa Matrix
      @test H == expected
    end
  end

  G = GreenFunction(zeros(ComplexF64, 2, 2, 2, 2), SkewHermitian)
  G[1, 2] = [1+2im 3+4im; 5+6im 7+8im]
  H = imag(G)
  before = copy(H.data)
  H[1, 2] = H[1, 2]
  @test H.data == before
  @test H[2, 1] == transpose(H[1, 2])

  for U in (Symmetrical, OnePoint)
    G = GreenFunction(ones(ComplexF64, 2, 2), U)
    @test (im * G).data == im * G.data
  end
end

struct ConjugateTestSymmetry <: KadanoffBaym.AbstractSymmetry end
KadanoffBaym.symmetry(::Type{ConjugateTestSymmetry}) = conj

@testset "Custom involutions do not imply arithmetic closure" begin
  G = GreenFunction(ComplexF64[1 1+2im; 1-2im 2], ConjugateTestSymmetry)
  for f in (imag, x -> im * x, x -> x / im)
    H = f(G)
    @test H isa Matrix
    @test H == f(G.data)
  end
end

@testset "Whole-container transpose follows Base array semantics" begin
  scalar = GreenFunction(ComplexF64[-im 1+2im; -1+2im -3im], SkewHermitian)
  blocks = GreenFunction([v * ones(2, 2) for v in scalar.data], SkewHermitian)
  single = GreenFunction(reshape(ComplexF64.(1:6), 2, 3), OnePoint)
  for G in (scalar, blocks, single), f in (transpose, adjoint)
    H = f(G)
    @test !(H isa KadanoffBaym.AbstractGreenFunction)
    @test collect(H) == collect(f(G.data))
  end
  G = GreenFunction(zeros(ComplexF64, 2, 2, 2, 2), SkewHermitian)
  @test_throws ErrorException transpose(G)
  @test_throws ErrorException adjoint(G)
end

@testset "Copy and dense resize" begin
  for dims in ((3, 3), (2, 2, 3, 3))
    data = reshape(ComplexF64.(1:prod(dims)), dims)
    G = GreenFunction(copy(data), SkewHermitian)
    H = copy(G)
    @test typeof(H) == typeof(G)
    @test H.data == G.data
    @test H.data !== G.data

    resize!(H, 5)
    @test size(H) == (dims[1:end-2]..., 5, 5)
    @test H.data[ntuple(_ -> Colon(), length(dims)-2)..., 1:3, 1:3] == data
    resize!(H, 2)
    @test H.data == data[ntuple(_ -> Colon(), length(dims)-2)..., 1:2, 1:2]
    @test G.data == data
  end

  for dims in ((3,), (2, 3))
    data = reshape(collect(1:prod(dims)), dims)
    G = GreenFunction(copy(data), OnePoint)
    H = copy(G)
    @test H.data == data
    @test H.data !== G.data
    resize!(H, 5)
    @test size(H) == (dims[1:end-1]..., 5)
    @test H.data[ntuple(_ -> Colon(), length(dims)-1)..., 1:3] == data
    resize!(H, 2)
    @test H.data == data[ntuple(_ -> Colon(), length(dims)-1)..., 1:2]
  end
end

@testset "Resize preserves unassigned blocks" begin
  v = [1.0 2.0; 2.0 3.0]
  for (data, U) in (([v], OnePoint), (fill(v, 1, 1), Symmetrical))
    G = GreenFunction(data, U)
    resize!(G, 4)
    resize!(G, 6)
    resize!(G, 2)
    @test G.data[1] === v
    @test !isassigned(G.data, 2)
  end
end

@testset "Packed resize preserves existing time rows" begin
  for v in (1.0im, ComplexF64[im 0; 0 2im])
    G = KadanoffBaym.SkewHermitianArray(v)
    resize!(G, 2)
    G[2, 1] = 3v
    G[2, 2] = 2v
    rows = copy(G.data)
    resize!(G, 4)
    @test size(G) == (4, 4)
    @test length.(G.data) == 1:4
    @test all(G.data[i] === rows[i] for i in eachindex(rows))
    @test G[1, 1] == v
    @test G[2, 1] == 3v
    @test G[1, 2] == -adjoint(3v)
    @test G[2, 2] == 2v
    @test setindex!(G, im * v, 2, 4) === G
    @test G[4, 2] == -adjoint(im * v)
    resize!(G, 1)
    resize!(G, 3)
    @test G[1, 1] == v
    G[3, 1] = 4v
    @test G[1, 3] == -adjoint(4v)
  end
end

@testset "Packed storage is a matrix of values" begin
  for v in (1.0im, ComplexF64[im 0; 0 2im], sparse(ComplexF64[im 0; 0 2im]))
    G = KadanoffBaym.SkewHermitianArray(v)
    resize!(G, 2)
    G[2, 1] = 3v
    G[2, 2] = 2v
    expected = [G[i, j] for i in 1:2, j in 1:2]
    @test size(G) == (2, 2)
    @test eltype(G) == typeof(v)
    @test all(x -> x isa eltype(G), G)
    @test G[CartesianIndex(2, 1)] == 3v
    @test G[2] == 3v
    @test Array(G) == expected
    @test norm(G) == norm(expected)
    @test collect(adjoint(G)) == -expected
  end
end

@testset "Resizing to the existing shape preserves storage" begin
  for data in (zeros(ComplexF64, 3, 3), zeros(ComplexF64, 2, 2, 3, 3),
               [zeros(ComplexF64, 2, 2) for _ in 1:3, _ in 1:3])
    G = GreenFunction(data, SkewHermitian)
    @test resize!(G, 3) === G
    @test G.data === data
  end
  for data in (zeros(3), zeros(2, 3), [zeros(2, 2) for _ in 1:3])
    G = GreenFunction(data, OnePoint)
    @test resize!(G, 3) === G
    @test G.data === data
  end
  for v in (1.0im, ComplexF64[im 0; 0 2im])
    G = KadanoffBaym.SkewHermitianArray(v)
    resize!(G, 3)
    data = G.data
    rows = copy(data)
    @test resize!(G, 3) === G
    @test G.data === data
    @test all(G.data[i] === rows[i] for i in eachindex(rows))
    @test G[1, 1] === v
  end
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

@testset "Mixed indices preserve time-coordinate indexing" begin
  data = reshape(collect(1:36), 3, 3, 2, 2)
  G = GreenFunction(data, SkewHermitian)
  @test G[:, 1, 1] == data[:, :, 1, 1]
  @test G[1, :, 1] == data[:, 1, :, 1]
  @test G[:, 1] == data[:, :, :, 1]
  @test G[1, Int32(1)] == data[:, :, 1, 1]
  @test G[1:2, 1] == data[:, :, 1:2, 1]
  @test G[:, :, 1, 1] == data[:, :, 1, 1]
  @test G[CartesianIndex(2, 1)] == G[2, 1]
  @test G[1, CartesianIndex(2, 1)] == data[:, 1, 2, 1]
  @test G[CartesianIndex(1, 2), 2, 1] == data[1, 2, 2, 1]
  G[CartesianIndex(2, 1)] = ones(Int, 3, 3)
  @test G[2, 1] == ones(Int, 3, 3)
  @test G[1, 2] == -adjoint(G[2, 1])

  data = reshape(collect(1:12), 2, 2, 3)
  G = GreenFunction(copy(data), OnePoint)
  @test G[:, 2] == data[:, :, 2]
  @test G[1, Int32(2)] == data[:, 1, 2]
  G[:, 2] = fill(7, 2, 2)
  @test G[2] == fill(7, 2, 2)
  G[1, Int32(3)] = [8, 9]
  @test G.data[:, 1, 3] == [8, 9]
end

@testset "Cartesian reads obey the AbstractArray interface" begin
  for (data, U) in (([1.0 2; 2 3], Symmetrical),
                    (ComplexF64[-im 1+2im; -1+2im -3im], SkewHermitian),
                    (reshape(ComplexF64.(1:36), 2, 2, 3, 3), SkewHermitian),
                    ([1.0, 2, 3], OnePoint),
                    (reshape(collect(1.0:12.0), 2, 2, 3), OnePoint))
    G = GreenFunction(data, U)
    @test [G[I] for I in CartesianIndices(G)] == data
    @test Array(G) == data
    @test sin.(G) == sin.(data)
    @test norm(G) ≈ norm(data)
  end
  G = GreenFunction(zeros(2, 2, 3, 3), SkewHermitian)
  @test_throws ErrorException G[1]
  @test size(G[3, 2]) == (2, 2)
  J = GreenFunction(zeros(2, 2, 3), OnePoint)
  @test size(J[3]) == (2, 2)
end

@testset "Views retain their underlying array axes" begin
  I = Base.IdentityUnitRange(2:3)
  for (data, U) in ((view(reshape(collect(1:16), 4, 4), I, I), Symmetrical),
                    (view(reshape(collect(1:256), 4, 4, 4, 4), I, I, I, I), SkewHermitian),
                    (view(collect(1:4), I), OnePoint))
    G = GreenFunction(data, U)
    @test axes(G) == axes(data)
    @test collect(G) == collect(data)
  end
  # Equal lengths alone do not guarantee that exchanging the indices is valid.
  @test_throws AssertionError GreenFunction(view(zeros(3, 3), I, 1:2), Symmetrical)
end

@testset "Matrix assignments preserve values and ownership" begin
  data = reshape(complex.(1:16, 16:-1:1), 2, 2, 2, 2)
  for (i, j) in ((1, 2), (2, 1), (1, 1))
    G = GreenFunction(copy(data), SkewHermitian)
    v = copy(data[:, :, i, j])
    G[1, 2] = view(G.data, :, :, i, j)
    @test G[1, 2] == v
    @test G[2, 1] == -adjoint(v)
  end

  G = GreenFunction(zeros(ComplexF64, 2, 2, 2, 2), SkewHermitian)
  v = ComplexF64[1+2im 3+4im; 5+6im 7+8im]
  G[1, 2] = v
  v[1, 1] = 0
  @test G[1, 2][1, 1] == 1+2im
  @test G[2, 1] == -adjoint(G[1, 2])

  G = GreenFunction([zeros(ComplexF64, 2, 2) for _ in 1:2, _ in 1:2], SkewHermitian)
  G[1, 2] = v
  @test G[1, 2] === v
  @test G[2, 1] == -adjoint(v)
end

@testset "Matrix assignments retain Julia's shape checks" begin
  for shape in ((1, 1), (4, 1), (2, 3))
    G = GreenFunction(zeros(ComplexF64, 2, 2, 3, 3), SkewHermitian)
    @test_throws DimensionMismatch setindex!(G, ones(ComplexF64, shape), 1, 2)
    @test iszero(G.data)
  end
  G = GreenFunction(zeros(ComplexF64, 2, 2, 3, 3), SkewHermitian)
  v = reshape(ComplexF64.(1:4), 1, 4)
  G[1, 1] = v
  @test G[1, 1] == reshape(vec(v), 2, 2)
  @test_throws BoundsError setindex!(G, ones(2, 2), 1, 4)
  rectangular = GreenFunction(zeros(2, 3, 2, 2), SkewHermitian)
  @test_throws DimensionMismatch setindex!(rectangular, ones(2, 3), 1, 2)
  @test iszero(rectangular.data)
end

@testset "Block writes avoid a temporary matrix" begin
  writeblock!(G, X) = (G[2, 1] = X)
  X = randn(ComplexF64, 32, 32)
  for U in (Symmetrical, SkewHermitian)
    G = GreenFunction(zeros(ComplexF64, 32, 32, 2, 2), U)
    writeblock!(G, X)
    @test (@allocated writeblock!(G, X)) < sizeof(X)
    @test G[1, 2] == KadanoffBaym.symmetry(U)(X)
  end
end

@testset "Mirroring uses the stored block shape and precision" begin
  values = complex.([1.1, 2.2, 3.3, 4.4], [0.2, 0.4, 0.6, 0.8])
  for U in (Symmetrical, SkewHermitian), T in (ComplexF32, ComplexF64),
      v in (values, reshape(values, 1, 4)), (i, j) in ((1, 2), (2, 1))
    G = GreenFunction(zeros(T, 2, 2, 2, 2), U)
    G[i, j] = v
    expected = reshape(T.(values), 2, 2)
    @test G[i, j] == expected
    @test G[j, i] == KadanoffBaym.symmetry(U)(expected)
  end
end

@testset "Transformed views preserve the assigned symmetry" begin
  data = reshape(complex.(1:16, 16:-1:1), 2, 2, 2, 2)
  for U in (Symmetrical, SkewHermitian), source in ((1, 2), (2, 1)), transform in (transpose, adjoint, x -> view(x, 2:-1:1, :))
    G = GreenFunction(copy(data), U)
    v = transform(view(G.data, :, :, source...))
    expected = copy(v)
    G[1, 2] = v
    @test G[1, 2] == expected
    @test G[2, 1] == KadanoffBaym.symmetry(U)(expected)
  end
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

struct TestResponse <: KadanoffBaym.ElementwiseSymmetry end
KadanoffBaym.symmetry(::Type{TestResponse}) = zero
KadanoffBaym.mirror_indices(::Type{TestResponse}, I::Tuple) = I

struct MissingMirror <: KadanoffBaym.ElementwiseSymmetry end
KadanoffBaym.symmetry(::Type{MissingMirror}) = identity

struct InvalidMirror <: KadanoffBaym.ElementwiseSymmetry end
KadanoffBaym.symmetry(::Type{InvalidMirror}) = identity
KadanoffBaym.mirror_indices(::Type{InvalidMirror}, I::Tuple) = (I[1] + 1,)

@testset "Element writes agree with time blocks" begin
  M = ComplexF64[1+2im 3-4im; 5+6im 7-8im]
  for U in (Symmetrical, SkewHermitian), (t, s) in ((3, 1), (1, 3))
    G = GreenFunction(zeros(ComplexF32, 2, 2, 3, 3), U)
    H = copy(G)
    H[t, s] = M
    for j in 1:2, i in 1:2
      @test setindex!(G, M[i, j], i, j, t, s) === G
    end
    @test G.data == H.data

    G[1, 2, t, t] = 2 + 3im
    @test G[2, 1, t, t] == (U === Symmetrical ? 2 + 3im : -2 + 3im)
    G[CartesianIndex(1, 1, t, t)] = 4im
    @test G[1, 1, t, t] == 4im

    V = GreenFunction(zeros(ComplexF32, 2, 3, 3), U)
    V[2, t, s] = 2 + 3im
    @test V[2, s, t] == (U === Symmetrical ? 2 + 3im : -2 + 3im)
    @test iszero(V[1, :, :])
  end

  # Negating the input before conversion would wrap to UInt8(255).
  G = GreenFunction(zeros(3, 3), SkewHermitian)
  G[1, 2] = UInt8(1)
  @test G[2, 1] == -1.0
  G = GreenFunction(zeros(2, 2, 3, 3), SkewHermitian)
  G[1, 2, 3, 1] = UInt8(1)
  @test G[2, 1, 1, 3] == -1.0
end

@testset "Range writes and in-place updates" begin
  R = GreenFunction(ones(2, 2, 3, 3), TestResponse)
  values = reshape(1:12, 2, 2, 3)
  R[:, :, 3, 1:3] .= values
  @test R[:, :, 3, 1:3] == values
  @test iszero(R[:, :, 1:2, 3])
  @test R[3, 3] == values[:, :, 3]
  R[1, 2, 2, 2] = 4
  @test R[2, 1, 2, 2] == 1
  R[3, 1:3] .*= 2
  @test R[3, 1:3] == 2values
  @test iszero(R[1:2, 3])

  for U in (Symmetrical, SkewHermitian)
    G = GreenFunction(zeros(ComplexF64, 2, 2, 3, 3), U)
    G[3, 1:2] .= values[:, :, 1:2]
    @test G[:, :, 3, 1:2] == values[:, :, 1:2]
    @test G[1, 3] == KadanoffBaym.symmetry(U)(values[:, :, 1])
    @test G[2, 3] == KadanoffBaym.symmetry(U)(values[:, :, 2])
    before = copy(G.data)
    G[:, :, 3, 1:2] .= view(G, :, :, 1:2, 3)
    @test G[:, :, 3, 1:2] == before[:, :, 1:2, 3]
    @test G[:, :, 1:2, 3] == before[:, :, 3, 1:2]
    G[1, 2, 3, 3] = 1+2im
    before = copy(G.data)
    G .*= 2
    @test G.data == 2before
    block = view(G, :, :, 3, 3)
    block .*= 2
    @test G[3, 3] == 4before[:, :, 3, 3]
    before = copy(G.data)
    G .= 2 .* G.data
    @test G.data == 2before
  end
end

@testset "Scalar fills use the same time triangle as array broadcasts" begin
  R = GreenFunction(zeros(3, 3), TestResponse)
  R .= 2
  @test R.data == tril(fill(2, 3, 3))
  before = copy(R.data)
  R .= fill(2, 3, 3)
  @test R.data == before
  @test fill!(R, 3) === R
  @test R.data == tril(fill(3, 3, 3))
end

@testset "Broadcast scaling preserves one-time and two-time values" begin
  for dims in ((3,), (2, 3), (2, 2, 3))
    G = GreenFunction(reshape(collect(1.0:prod(dims)), dims), OnePoint)
    before = copy(G.data)
    G .*= 2
    @test G.data == 2before
    G .= G .* 2
    @test G.data == 4before
  end
  P = GreenFunction(ones(2, 3), OnePoint)
  P[2] .*= 2
  @test P.data == [1 2 1; 1 2 1]
  P[1:2] .*= 3
  @test P.data == [3 6 1; 3 6 1]
  P .= view(P.data, :, 3:-1:1)
  @test P.data == [1 6 3; 1 6 3]

  for U in (Symmetrical, SkewHermitian, TestResponse)
    G = GreenFunction(zeros(ComplexF64, 2, 2, 3, 3), U)
    G[1, 2, 3, 1] = 7
    G[1, 2, 2, 2] = 1+2im
    before = copy(G.data)
    scaled = G .* 2
    @test scaled isa Array
    @test scaled == 2before
    @test G.data == before
    H = copy(G)
    H .= G .* 2
    @test H.data == scaled
    G .*= 2
    @test G.data == scaled
    G .= G .* 2
    @test G.data == 4before
    G[3, 1] .*= 2
    @test G[3, 1] == 8before[:, :, 3, 1]
    @test G[1, 3] == 8before[:, :, 1, 3]
    @test G[2, 2] == 4before[:, :, 2, 2]
  end
end

@testset "Whole-field broadcasts visit each mirrored pair once" begin
  G = GreenFunction(zeros(ComplexF64, 2, 2, 32, 32), SkewHermitian)
  G[1, 2, 1, 1] = 2 + 3im
  G[1, 2, 32, 32] = 4 - 5im
  G[2, 1, 32, 1] = 6 + 7im
  before = copy(G.data)
  scale!(g) = (g .*= 2)
  scale!(G) # Compile before measuring.
  @test (@allocated scale!(G)) < sizeof(G.data)
  @test G.data == 4before

  # A reversed view reads pairs that earlier writes may already have changed.
  before = copy(G.data)
  G .= G .+ 2 .* view(G.data, :, :, 32:-1:1, 32:-1:1)
  @test G.data == before + 2reverse(before, dims=(3, 4))
end

@testset "Invalid element mirrors fail before mutation" begin
  G = GreenFunction(zeros(2, 2, 3, 3), MissingMirror)
  @test_throws MethodError (G[1, 2, 3, 1] = 7)
  @test iszero(G.data)
  G = GreenFunction(zeros(2, 3, 3), InvalidMirror)
  @test_throws BoundsError (@inbounds G[2, 3, 1] = 7)
  @test iszero(G.data)
  G = GreenFunction(zeros(2, 3, 3, 3), Symmetrical)
  @test_throws DimensionMismatch (G[1, 3, 3, 1] = 7)
  @test iszero(G.data)
  G = GreenFunction(zeros(2, 2, 2, 3, 3), SkewHermitian)
  @test_throws MethodError (G[1, 2, 1, 3, 1] = 7)
  @test iszero(G.data)
  G = GreenFunction(zeros(2, 2, 3, 3), ConjugateTestSymmetry)
  @test_throws Base.CanonicalIndexError (G[1, 2, 3, 1] = 7)
  @test iszero(G.data)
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
