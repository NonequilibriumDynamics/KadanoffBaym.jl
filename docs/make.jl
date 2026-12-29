using Base64, Documenter, JSON, KadanoffBaym

# The examples are notebooks
const examples = ["tight-binding-model" => "TightBindingModel",
                  "fermi-hubbard-2B" => "FermiHubbard2B",
                  "fermi-hubbard-TM" => "FermiHubbardTM",
                  "fermionic-dimer" => "FermionicDimer",
                  "bosonic-dimer" => "OpenBoseDimer",
                  "bosonic-mixture" => "BosonicMixture",
                  "bose-einstein-condensate" => "BoseEinsteinCondensate",
                  "brownian-motion" => "StochasticProcesses",
                  "geometric-brownian-motion" => "GeometricBrownianMotion"]

# Writes the page of a notebook with its stored figures
function write_page((notebook, page))
    dir = mkpath(joinpath(@__DIR__, "src/examples"))
    links = ["($notebook.ipynb)" => "($page.md)" for (notebook, page) in examples]

    open(joinpath(dir, "$page.md"), "w") do io
        for (i, cell) in enumerate(JSON.parsefile(joinpath(@__DIR__, "../examples/$notebook.ipynb"))["cells"])
            text = join(cell["source"])
            if cell["cell_type"] == "code"
                println(io, "```julia\n", text, "\n```\n")
                for output in cell["outputs"]
                    if haskey(get(output, "data", Dict()), "image/png")
                        write(joinpath(dir, "$page-$i.png"), base64decode(output["data"]["image/png"]))
                        println(io, "![$page]($page-$i.png)\n")
                    end
                end
            else
                # Documenter has another syntax for equations, notes and links
                text = replace(text, r"^\$\$$(.*?)^\$\$$"ms => s"```math\1```", r"`(GreenFunction|kbsolve!|integrate)`" => s"[`\1`](@ref)",
                               "> **Note:** " => "!!! note\n    ", "> **Tip:** " => "!!! tip\n    ", "../docs/src/" => "../", links...)
                println(io, text, "\n")
            end
        end
    end
    return "examples/$page.md"
end

makedocs(
    modules = [KadanoffBaym],
    sitename = "KadanoffBaym.jl",
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
    ),
    pages = [
                "Overview" => "index.md",
                "Examples" => write_page.(examples),
                "Papers citing KadanoffBaym.jl" => "citing.md"
            ],
    warnonly = true,
    )

deploydocs(
    repo = "github.com/NonequilibriumDynamics/KadanoffBaym.jl.git",
    devbranch = "master",
)
