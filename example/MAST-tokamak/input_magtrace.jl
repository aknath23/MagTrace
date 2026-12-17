# Field lines of a MAST equilibrium (FreeGS), field file written by
# make_mgrid_freegs.py.

using MagTrace

cd(@__DIR__)

run_magtrace(
    "mgrid_freegs.nc", [1.0];
    BADJUST = 1.0,

    RAX0 = 0.945457,
    ZAX0 = 0.0,

    MR      = 50,
    NSTEP   = 360,
    MCIRC   = 200,
    DRFLX   = 0.01,
    PSTART  = 0.0,
    LUPDOWN = true,
    NSLICES = 1,

    PLOT_FILE = "mast",
)
