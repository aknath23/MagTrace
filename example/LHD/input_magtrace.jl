using MagTrace

cd(@__DIR__)

PLOT_FILE = "LHD"   # output basename — must match plot_file in input_poincare.jl

# Remove stale .plot files from a previous run (e.g. a different NSLICES)
# so old planes never linger and get picked up by downstream plotting.
for f in readdir(".")
    if occursin(Regex("^" * PLOT_FILE * raw"\.\d+\.plot$"), f)
        rm(f)
    end
end

run_magtrace(
    "mgrid_LHD.nc", [12000.0, 12000.0, 12000.0, -19600.0, -3280.0, 12250.0];   # MAG_FILE, EXTCUR [A]
    BADJUST   = 1.0,

    RAX0      = 3.6,
    ZAX0      = 0.0,

    MR        = 100,
    NSTEP     = 128,
    MCIRC     = 100,
    DRFLX     = 0.01,
    PSTART    = 0.0,
    LUPDOWN   = true,
    NSLICES   = 4,

    PLOT_FILE = PLOT_FILE,
)
