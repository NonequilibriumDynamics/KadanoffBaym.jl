abstract type AbstractTimeOrderedGreenFunction end

"""
    TimeOrderedGreenFunction(L::AbstractMatrix, G::AbstractMatrix)

The lesser (`L`) and greater (`G`) components on a common time grid.
Entries may be scalars or matrices; no time-exchange symmetry is assumed.
"""
struct TimeOrderedGreenFunction{T} <: AbstractTimeOrderedGreenFunction
  L::T   # Lesser
  G::T   # Greater
end

Base.:*(a::Number, g::TimeOrderedGreenFunction) = TimeOrderedGreenFunction(a * lesser(g), a * greater(g))
Base.:+(g1::TimeOrderedGreenFunction, g2::TimeOrderedGreenFunction) = TimeOrderedGreenFunction(lesser(g1) + lesser(g2), greater(g1) + greater(g2))

"""
    conv(L::AbstractTimeOrderedGreenFunction, R::AbstractTimeOrderedGreenFunction, ws::UpperTriangular)

Return the time convolution ``C=L*R`` using the Langreth rules,
``C^{\\lessgtr}=L^R*R^{\\lessgtr}+L^{\\lessgtr}*R^A``.

`ws[k,i]` is the weight at sample `k` for integration from the initial time
through time `i`. Both functions use this grid; matrix-valued entries retain
the multiplication order shown above.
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
    greater(g::AbstractTimeOrderedGreenFunction)

Extract the *greater* Keldysh component ``G^>(t,t')``.
"""
greater(g::TimeOrderedGreenFunction) = g.G

"""
    lesser(g::AbstractTimeOrderedGreenFunction)

Extract the *lesser* Keldysh component ``G^<(t,t')``.
"""
lesser(g::TimeOrderedGreenFunction) = g.L

"""
    advanced(g::AbstractTimeOrderedGreenFunction)

Return the advanced component ``G^A(t,t') = \\theta(t'-t)(G^< - G^>)`` with the diagonal included.
"""
advanced(g::TimeOrderedGreenFunction) = UpperTriangular(lesser(g) - greater(g))

"""
    retarded(g::AbstractTimeOrderedGreenFunction)

Return the retarded component ``G^R(t,t') = \\theta(t-t')(G^> - G^<)`` with the diagonal included.
"""
retarded(g::TimeOrderedGreenFunction) = LowerTriangular(greater(g) - lesser(g))
