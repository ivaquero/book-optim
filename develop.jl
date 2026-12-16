cd(@__DIR__)

@assert VERSION >= v"1.10.0"

import Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()
import PlutoPages

PlutoPages.develop(@__DIR__)
