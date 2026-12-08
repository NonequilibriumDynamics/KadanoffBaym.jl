abstract type AbstractTimeOrderedGreenFunction end

"""
    TimeOrderedGreenFunction(L, G)

Pair lesser (`L`) and greater (`G`) components on one time grid.
Entries may be scalars or matrices with no assumed time-exchange symmetry.
"""
struct TimeOrderedGreenFunction{T} <: AbstractTimeOrderedGreenFunction
  L::T   # Lesser
  G::T   # Greater
end

Base.:*(a::Number, g::TimeOrderedGreenFunction) = TimeOrderedGreenFunction(a * lesser(g), a * greater(g))
Base.:+(g1::TimeOrderedGreenFunction, g2::TimeOrderedGreenFunction) = TimeOrderedGreenFunction(lesser(g1) + lesser(g2), greater(g1) + greater(g2))

"""
    conv(L, R, ws::UpperTriangular)

Compute the Langreth convolution
``C^{\\lessgtr}=L^R*R^{\\lessgtr}+L^{\\lessgtr}*R^A``
on a shared grid. `ws[k,i]` weights sample `k` in the integral up to time `i`.
Matrix products follow the order shown.
"""
function conv(L::AbstractTimeOrderedGreenFunction, R::AbstractTimeOrderedGreenFunction, ws::UpperTriangular)
  Lᴿ, Rᴬ = retarded(L), advanced(R)
  # Structured array operations require scalar zero/one units, absent for matrix blocks.
  Lᴿ = eltype(Lᴿ) <: AbstractMatrix ? Matrix(Lᴿ) : Lᴿ
  Rᴬ = eltype(Rᴬ) <: AbstractMatrix ? Matrix(Rᴬ) : Rᴬ
  Lᴿ = Lᴿ .* transpose(ws)
  Rᴬ = ws .* Rᴬ
  return TimeOrderedGreenFunction(
    Lᴿ * lesser(R) + lesser(L) * Rᴬ,
    Lᴿ * greater(R) + greater(L) * Rᴬ,
  )
end

"""
    greater(g)

Return the greater component ``G^>(t,t')``.
"""
greater(g::TimeOrderedGreenFunction) = g.G

"""
    lesser(g)

Return the lesser component ``G^<(t,t')``.
"""
lesser(g::TimeOrderedGreenFunction) = g.L

"""
    advanced(g)

Return the upper triangle of ``G^< - G^>``, including the diagonal.
"""
advanced(g::TimeOrderedGreenFunction) = UpperTriangular(lesser(g) - greater(g))

"""
    retarded(g)

Return the lower triangle of ``G^> - G^<``, including the diagonal.
"""
retarded(g::TimeOrderedGreenFunction) = LowerTriangular(greater(g) - lesser(g))
