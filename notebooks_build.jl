cd(@__DIR__)

import Pkg

Pkg.activate(joinpath(@__DIR__, "pluto-deployment-environment"))
Pkg.instantiate()

import PlutoPages

const ROOT = @__DIR__
const INPUT_DIR = joinpath(ROOT, "notebooks")
const OUTPUT_DIR = joinpath(ROOT, "_site")
const CACHE_DIR = joinpath(ROOT, "_cache")

isdir(OUTPUT_DIR) && rm(OUTPUT_DIR; recursive=true, force=true)
mkpath(OUTPUT_DIR)
mkpath(CACHE_DIR)

PlutoPages.generate(;
    input_dir=INPUT_DIR,
    output_dir=OUTPUT_DIR,
    cache_dir=CACHE_DIR,
    html_report_path=joinpath(ROOT, "notebooks_generation_report.html"),
)

println("Notebook site generated in ", OUTPUT_DIR)
