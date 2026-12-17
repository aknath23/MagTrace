include(joinpath(@__DIR__, "..", "..", "src", "MagTracePlot.jl"))
using .MagTracePlot

cd(@__DIR__)

plot_poincare_vmec(
    "LHD",              # plot_file  — reads LHD.1.plot, LHD.2.plot, ...
    "wout_LHD.nc";       # wout_file  — VMEC equilibrium

    panels        = nothing,   # nothing = show every plane NSLICES generated
    vmec_surfaces = nothing,   # nothing = auto-detect from LHD.flxqnt
    theta_spokes  = 0,
    theta_pts     = 360,

    save_file     = "LHD_poincare.png",
    show          = true,      # opens an interactive GLMakie window
)
