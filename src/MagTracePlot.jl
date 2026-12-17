module MagTracePlot

# Plotting functions, kept separate from MagTrace so that scripts which only
# trace do not have to load Makie.

using DelimitedFiles
using NCDatasets
using CairoMakie
using GLMakie

include("plot.jl")

export plot_poincare_vmec, plot_particle_trajectory

end # module
