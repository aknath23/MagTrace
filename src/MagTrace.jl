module MagTrace

# Vacuum magnetic field-line tracer: axis search, Poincare maps and
# flux-surface quantities from a MAKEGRID mgrid file.

using Printf
using Base.Threads
using NCDatasets
using OffsetArrays

const PI  = pi
const PI2 = 2 * pi

include("tracer2D.jl")

export run_magtrace, cal_flxqnt, MagField, read_mgrid_nc, find_axis, trace2d

end # module
