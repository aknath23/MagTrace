module MakeMgrid

# Vacuum field of filamentary coils on a cylindrical grid, written in the
# MAKEGRID mgrid netCDF format read by `MagTrace.read_mgrid_nc`.
#
# The field of each straight segment uses the closed-form expression of
# Hanson & Hirshman, Phys. Plasmas 9, 4410 (2002).

using Printf
using NCDatasets

export CoilGroup, read_coils_file, biotsavart_field, group_reference_current, make_mgrid

const MU0 = 4.0e-7 * pi   # exact (pre-2019 SI), matches MAKEGRID's convention

# ══════════════════════════════════════════════════════════════════════
# 1.  Coils-file parsing (standard MAKEGRID-family filament format)
# ══════════════════════════════════════════════════════════════════════

"""One filament: `xyz` is `(npoints, 3)`, `current[k]` is the current
[A] flowing in the segment from point `k` to point `k+1`
(`length(current) == npoints - 1`)."""
struct Filament
    xyz::Matrix{Float64}
    current::Vector{Float64}
end

"""A named group of filaments sharing one external-current channel
(MAKEGRID's `coil_group` / mgrid's per-group `br_XXX` etc.)."""
struct CoilGroup
    name::String
    filaments::Vector{Filament}
end

"""
    read_coils_file(filename) -> (nfp, groups::Vector{CoilGroup})

Parse a standard filamentary coils file:
```
periods NFP
begin filament
mirror NIL
 x y z current
 x y z current
 ...
 x y z 0.0  group_index  group_name
 x y z current
 ...
end
```
Each filament is terminated by a row with more than 4 tokens (closing
point, current ≈ 0, then the integer group index and optional group
name it belongs to). Multiple filaments may share a group index.
"""
function read_coils_file(filename::AbstractString)
    lines = readlines(filename)
    li = 1

    m = match(r"periods\s+(\d+)"i, lines[li])
    m === nothing && error("expected 'periods N' on the first line of $filename")
    nfp = parse(Int, m.captures[1])
    li += 1

    while li <= length(lines) && !startswith(lowercase(strip(lines[li])), "begin")
        li += 1
    end
    li += 1   # skip "begin filament"
    li += 1   # skip "mirror ..."

    group_names  = Dict{Int,String}()
    group_fils   = Dict{Int,Vector{Filament}}()

    pts = Vector{NTuple{3,Float64}}()
    cur = Float64[]

    while li <= length(lines)
        line = strip(lines[li])
        li += 1
        isempty(line) && continue
        lowercase(line) == "end" && break

        tok = split(line)
        x, y, z, I = parse.(Float64, tok[1:4])

        if length(tok) >= 5
            # Terminator row: closes the current filament into this group.
            push!(pts, (x, y, z))
            gidx = parse(Int, tok[5])
            gname = length(tok) >= 6 ? tok[6] : "GROUP_$(gidx)"
            haskey(group_names, gidx) || (group_names[gidx] = gname)

            xyz = Matrix{Float64}(undef, length(pts), 3)
            for (k, p) in enumerate(pts)
                xyz[k, 1], xyz[k, 2], xyz[k, 3] = p
            end
            fil = Filament(xyz, cur)
            push!(get!(group_fils, gidx, Filament[]), fil)

            pts = Vector{NTuple{3,Float64}}()
            cur = Float64[]
        else
            push!(pts, (x, y, z))
            push!(cur, I)
        end
    end

    gidxs = sort(collect(keys(group_fils)))
    groups = [CoilGroup(group_names[g], group_fils[g]) for g in gidxs]
    return nfp, groups
end

# ══════════════════════════════════════════════════════════════════════
# 2.  Biot-Savart field of a filament group (Hanson & Hirshman 2002)
# ══════════════════════════════════════════════════════════════════════

"""Field [T] of one straight current segment A->B (current `I` [A]) at
observation point `P`, all in Cartesian meters. Closed-form finite-
segment Biot-Savart law (Hanson & Hirshman 2002)."""
@inline function _segment_field(A::NTuple{3,Float64}, B::NTuple{3,Float64}, I::Float64,
                                 P::NTuple{3,Float64})
    r1 = (P[1]-A[1], P[2]-A[2], P[3]-A[3])
    r2 = (P[1]-B[1], P[2]-B[2], P[3]-B[3])
    n1 = sqrt(r1[1]^2 + r1[2]^2 + r1[3]^2)
    n2 = sqrt(r2[1]^2 + r2[2]^2 + r2[3]^2)
    (n1 < 1e-12 || n2 < 1e-12) && return (0.0, 0.0, 0.0)   # observation point on a coil node

    cx = r1[2]*r2[3] - r1[3]*r2[2]
    cy = r1[3]*r2[1] - r1[1]*r2[3]
    cz = r1[1]*r2[2] - r1[2]*r2[1]
    c2 = cx^2 + cy^2 + cz^2
    c2 < 1e-24 && return (0.0, 0.0, 0.0)   # P on the (infinite) line through A,B

    dl_dot = (r1[1]-r2[1])*(r1[1]/n1 - r2[1]/n2) +
             (r1[2]-r2[2])*(r1[2]/n1 - r2[2]/n2) +
             (r1[3]-r2[3])*(r1[3]/n1 - r2[3]/n2)

    fac = (MU0 * I) / (4.0*pi) * dl_dot / c2
    return (fac*cx, fac*cy, fac*cz)
end

"""Field [T] of an entire coil group (sum over all filaments/segments)
at observation point `P` (Cartesian meters)."""
function biotsavart_field(group::CoilGroup, P::NTuple{3,Float64})
    bx = by = bz = 0.0
    for fil in group.filaments
        n = length(fil.current)
        for k in 1:n
            A = (fil.xyz[k,1],   fil.xyz[k,2],   fil.xyz[k,3])
            B = (fil.xyz[k+1,1], fil.xyz[k+1,2], fil.xyz[k+1,3])
            sx, sy, sz = _segment_field(A, B, fil.current[k], P)
            bx += sx; by += sy; bz += sz
        end
    end
    return bx, by, bz
end

"""Reference current [A] for a coil group: the largest-magnitude
per-segment current among all its filaments. MAKEGRID-format mgrid
files store each group's field normalized by this value (its own
`raw_coil_cur`), so that `EXTCUR[group]` at read time is the group's
*actual* desired current in amps, independent of whatever current
happened to be listed in the coils file."""
function group_reference_current(group::CoilGroup)
    Iref = 0.0
    for fil in group.filaments, I in fil.current
        Iref = max(Iref, abs(I))
    end
    Iref == 0.0 && error("coil group '$(group.name)' has all-zero segment currents")
    return Iref
end

# ══════════════════════════════════════════════════════════════════════
# 3.  Grid evaluation + mgrid netCDF output
# ══════════════════════════════════════════════════════════════════════

"""
    make_mgrid(coils_file, out_file; rmin, rmax, zmin, zmax, nr, nz, nph)

Read `coils_file`, evaluate each coil group's vacuum field (per
ampere of its reference current) on a cylindrical `(nr, nz, nph)` grid spanning one field
period, and write it as a MAKEGRID-format mgrid netCDF file readable
directly by `MagTrace.read_mgrid_nc`. `nfp` is taken from the coils
file's own `periods` line.

Returns `(nfp, group_names)`.
"""
function make_mgrid(coils_file::AbstractString, out_file::AbstractString;
                     rmin::Real, rmax::Real, zmin::Real, zmax::Real,
                     nr::Int, nz::Int, nph::Int)
    nfp, groups = read_coils_file(coils_file)
    nextcur = length(groups)
    nextcur == 0 && error("no coil groups found in $coils_file")

    Rg = range(rmin, rmax, length=nr)
    Zg = range(zmin, zmax, length=nz)
    pi2m = 2*pi/nfp
    PHIg = range(0.0, pi2m, length=nph+1)[1:end-1]

    println("\n  MakeMgrid  —  computing vacuum field from $(nextcur) coil group(s)\n")
    @printf("  nfp=%d  nr=%d  nz=%d  nph=%d\n", nfp, nr, nz, nph)
    @printf("  rmin=%.4f  rmax=%.4f  zmin=%.4f  zmax=%.4f\n\n", rmin, rmax, zmin, zmax)

    ds = NCDataset(out_file, "c")
    defDim(ds, "rad", nr); defDim(ds, "zee", nz); defDim(ds, "phi", nph)
    defDim(ds, "external_coil_groups", nextcur)
    defDim(ds, "dim_00001", 1)

    defVar(ds, "ir", Int32(nr), ())
    defVar(ds, "jz", Int32(nz), ())
    defVar(ds, "kp", Int32(nph), ())
    defVar(ds, "nfp", Int32(nfp), ())
    defVar(ds, "nextcur", Int32(nextcur), ())
    defVar(ds, "rmin", Float64(rmin), ())
    defVar(ds, "rmax", Float64(rmax), ())
    defVar(ds, "zmin", Float64(zmin), ())
    defVar(ds, "zmax", Float64(zmax), ())
    defVar(ds, "mgrid_mode", "S")
    defVar(ds, "coil_group", [g.name for g in groups], ("external_coil_groups",))

    raw_coil_cur = [group_reference_current(g) for g in groups]
    defVar(ds, "raw_coil_cur", raw_coil_cur, ("external_coil_groups",))

    for (ig, group) in enumerate(groups)
        @printf("  [%d/%d] %-20s ", ig, nextcur, group.name)
        flush(stdout)
        t0 = time()

        Iref = raw_coil_cur[ig]
        BR = Array{Float64}(undef, nr, nz, nph)
        BP = Array{Float64}(undef, nr, nz, nph)
        BZ = Array{Float64}(undef, nr, nz, nph)

        Threads.@threads for ip in 1:nph
            phi = PHIg[ip]
            cphi, sphi = cos(phi), sin(phi)
            for iz in 1:nz, ir in 1:nr
                R = Rg[ir]; Z = Zg[iz]
                P = (R*cphi, R*sphi, Z)
                bx, by, bz = biotsavart_field(group, P)
                # Normalize by the group's reference current so the
                # stored field is "per 1 A" -- see group_reference_
                # current's docstring. EXTCUR at read time is then the
                # group's actual desired current in amps.
                BR[ir, iz, ip] =  (bx*cphi + by*sphi) / Iref
                BP[ir, iz, ip] = (-bx*sphi + by*cphi) / Iref
                BZ[ir, iz, ip] =  bz / Iref
            end
        end

        vn = lpad(ig, 3, '0')
        v = defVar(ds, "br_$vn", BR, ("rad", "zee", "phi")); v.attrib["units"] = "T"
        v = defVar(ds, "bp_$vn", BP, ("rad", "zee", "phi")); v.attrib["units"] = "T"
        v = defVar(ds, "bz_$vn", BZ, ("rad", "zee", "phi")); v.attrib["units"] = "T"

        @printf("(%.1f s)\n", time() - t0)
    end

    close(ds)
    println("\n  mgrid file saved -> ", out_file)
    return nfp, [g.name for g in groups]
end

end # module
