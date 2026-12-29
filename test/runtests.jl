using JSON
using KadanoffBaym
using LinearAlgebra
using StaticArrays
using Test

rational(xs) = Rational{BigInt}.(xs)

@testset verbose=true "KadanoffBaym.jl" begin
  @testset "GreenFunction" begin
    include("gf.jl")
  end

  @testset "Solver" begin
    include("vie.jl")
    include("vcabm.jl")
    include("kb.jl")
    include("columns.jl")
  end

  @testset "Langreth" begin
    include("langreth.jl")
  end

  @testset "Examples" begin
    include("examples.jl")
  end

  @testset "Wigner" begin
    include("wigner.jl")
  end
end
