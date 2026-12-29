# The code cells of a notebook
code_cells(name) = [join(cell["source"]) for cell in JSON.parsefile(joinpath(pkgdir(KadanoffBaym), "examples/$name.ipynb"))["cells"]
                    if cell["cell_type"] == "code"]

# Runs code cells in a new module
function run_cells(cells)
  m = Module()
  foreach(code -> include_string(m, code), cells)
  return m
end

@testset "Notebooks" begin
  for name in ("tight-binding-model", "bosonic-dimer", "bosonic-mixture", "bose-einstein-condensate", "brownian-motion", "geometric-brownian-motion")
    @test run_cells(filter(!contains(r"plot|heatmap"i), code_cells(name))) isa Module
  end
end

# The functions of the Fermi-Hubbard notebooks. Part II repeats some of part I
const hubbard_cells = filter(contains(r"^using KadanoffBaym, LinearAlgebra$|function (second_Born!|T_matrix!|fv!|fd!|integrate1)\("),
                             union(code_cells("fermi-hubbard-2B"), code_cells("fermi-hubbard-TM")))
const HubbardExamples = run_cells(hubbard_cells)
@test length(hubbard_cells) == 6

# Green functions and self-energies for the occupations `n_u` and `n_d`
function hubbard(n_u, n_d, Nt=1)
  field(x) = GreenFunction(repeat(ComplexF64.(x), 1, 1, Nt, Nt), SkewHermitian)
  GL_u, GG_u, GL_d, GG_d = field(im * n_u), field(im * (n_u - I)), field(im * n_d), field(im * (n_d - I))
  names = (:ΣL_u, :ΣG_u, :ΣL_d, :ΣG_d, :TL, :TG, :ΦL, :ΦG)
  return (; GL_u, GG_u, GL_d, GG_d, NamedTuple{names}(ntuple(i -> zero(GL_u), 8))...)
end

function solve_hubbard(data, model, self_energy!, tmax; kw...)
  return kbsolve!((x...) -> HubbardExamples.fv!(model, data, x...), (x...) -> HubbardExamples.fd!(model, data, x...),
                  [data.GL_u, data.GG_u, data.GL_d, data.GG_d], (0.0, tmax);
                  callback=(x...) -> self_energy!(model, data, x...), kw...).t
end

@testset "Hubbard collision integrals" begin
  model = (; U=t -> 0.0, H_u=zeros(2, 2), H_d=zeros(2, 2))
  data, out = hubbard([0.2 0.1im; -0.1im 0.4], [0.5 0.3; 0.3 0.1], 4), [zeros(ComplexF64, 2, 2) for _ in 1:4]
  (; GL_u, GG_u, GL_d, GG_d, ΣL_u, ΣG_u, ΣL_d, ΣG_d) = data
  foreach((Σ, A) -> Σ .= A, (ΣL_u, ΣG_u, ΣL_d, ΣG_d), ([1 im; 0 2], [0 1; 2 0], [1 2; 3 im], [2 0; 1 1]))
  ts = KadanoffBaym.TimeGrid([0.0, 0.3, 0.5, 0.9], 2)
  h1, h2 = ts.w[4], ts.w[3]
  HubbardExamples.fv!(model, data, out, ts, h1, h2, 4, 3)
  for (dG, G, Σ, GL, GG, ΣL, ΣG) in ((out[1], GL_u, ΣL_u, GL_u, GG_u, ΣL_u, ΣG_u), (out[2], GG_u, ΣG_u, GL_u, GG_u, ΣL_u, ΣG_u),
                                     (out[3], GL_d, ΣL_d, GL_d, GG_d, ΣL_d, ΣG_d), (out[4], GG_d, ΣG_d, GL_d, GG_d, ΣL_d, ΣG_d))
    @test im * dG ≈ sum(h1[k] * (ΣG[4, k] - ΣL[4, k]) * G[k, 3] for k in 1:4) + sum(h2[k] * Σ[4, k] * (GL[k, 3] - GG[k, 3]) for k in 1:3)
    @test im * dG ≈ HubbardExamples.integrate1(h1, 4, 3, ΣG, ΣL, G) + HubbardExamples.integrate2(h2, 4, 3, Σ, GL, GG)
  end
end

@testset "Hubbard atomic limit" begin
  # Only the phase U n_d remains
  model = (; U=t -> 0.5 + t^2, H_u=zeros(1, 1), H_d=zeros(1, 1))
  phase(t) = 0.5t + t^3 / 3
  data = hubbard(fill(0.3, 1, 1), ones(1, 1))
  ts = solve_hubbard(data, model, HubbardExamples.second_Born!, 0.4; atol=1e-9, rtol=1e-9)
  @test data.GL_u[1, 1, :, :] ≈ [0.3im * cis(phase(s) - phase(t)) for t in ts, s in ts]
  @test data.GG_u[1, 1, :, :] ≈ [-0.7im * cis(phase(s) - phase(t)) for t in ts, s in ts]
  @test iszero(data.GG_d)
end

@testset "Hartree-Fock self-energy" begin
  model = (; U=t -> 0.5 + t^2, H_u=zeros(1, 1), H_d=zeros(1, 1))
  data, out = hubbard(fill(0.2, 1, 1), fill(0.8, 1, 1), 2), [zeros(ComplexF64, 1, 1) for _ in 1:4]
  HubbardExamples.fv!(model, data, out, KadanoffBaym.TimeGrid([0.0, 0.7], 1), nothing, nothing, 2, 1)
  @test out ≈ [-im * model.U(0.7) * n * G[2, 1] for (n, G) in ((0.8, data.GL_u), (0.8, data.GG_u), (0.2, data.GL_d), (0.2, data.GG_d))]
end

@testset "Second Born self-energy" begin
  p, q, U = 0.2, 0.8, t -> 0.5 + t^2
  data = hubbard(fill(p, 1, 1), fill(q, 1, 1), 2)
  HubbardExamples.second_Born!((; U), data, [0.0, 0.7], nothing, nothing, 2, 1)
  UU = U(0.0) * U(0.7)
  @test only(data.ΣL_u[2, 1]) ≈ im * UU * p * q * (1 - q)
  @test only(data.ΣL_d[2, 1]) ≈ im * UU * q * p * (1 - p)
  @test only(data.ΣG_u[2, 1]) ≈ -im * UU * (1 - p) * (1 - q) * q
  @test only(data.ΣG_d[2, 1]) ≈ -im * UU * (1 - q) * (1 - p) * p
end

@testset "T-matrix" begin
  ts = [0.0, 0.03, 0.08, 0.15]
  ws = KadanoffBaym.TimeGrid(ts, 1).w
  H_u, H_d = [0.2 0.3+0.1im; 0.3-0.1im -0.1], [-0.1 0.2-0.2im; 0.2+0.2im 0.4]
  for U in (t -> 0.4 + t, t -> 400.0)
    data = hubbard([0.2 0.08; 0.08 0.65], [0.55 -0.1; -0.1 0.3], 4)
    (; GL_u, GG_u, GL_d, GG_d, TL, TG, ΦL, ΦG) = data
    for (G, H) in ((GL_u, H_u), (GG_u, H_u), (GL_d, H_d), (GG_d, H_d)), i in 1:4, j in 1:i
      G[i, j] = exp(-im * H * ts[i]) * G[i, j] * exp(im * H * ts[j])
    end
    for i in 1:4, j in 1:i
      HubbardExamples.T_matrix!((; U), data, ts[1:i], ws[i], ws[j], i, j)
    end
    for i in 1:4, j in 1:i, (T, Φ) in ((TL, ΦL), (TG, ΦG))
      @test T[i, j] ≈ Φ[i, j] - sum(ws[i][k] * U(ts[k]) * (ΦG[i, k] - ΦL[i, k]) * T[k, j] for k in 1:i) -
                                sum(ws[j][k] * U(ts[k]) * Φ[i, k] * (TL[k, j] - TG[k, j]) for k in 1:j)
    end
  end
end

@testset "Particle number" begin
  model = (; U=t -> 3.0, H_u=[0 -1; -1 0], H_d=[0 -1; -1 0])
  n_u, n_d = Diagonal([0.9, 0.2]), Diagonal([0.3, 0.7])
  for (self_energy!, atol) in ((HubbardExamples.second_Born!, 1e-12), (HubbardExamples.T_matrix!, 1e-5))
    steps = map((0, 0.01)) do retire
      data = hubbard(n_u, n_d)
      ts = solve_hubbard(data, model, self_energy!, 5.0; atol=1e-6, rtol=1e-4, retire)
      for (G, n) in ((data.GL_u, n_u), (data.GL_d, n_d))
        @test all(isapprox(tr(G[i, i]), im * tr(n); atol) for i in eachindex(ts))
        @test norm(G[length(ts), length(ts)] - im * n) > 0.1
      end
      length(ts)
    end
    @test allequal(steps)
  end
end
