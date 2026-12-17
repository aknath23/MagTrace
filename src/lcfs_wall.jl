
# Loss boundary built from the VMEC last closed flux surface (optionally
# scaled). The LCFS is evaluated from the wout Fourier coefficients at fixed
# toroidal cuts, interpolated in phi, and tested with a winding-number
# point-in-polygon test, as in OFIT3D (vessel_mod.f90).

struct LCFSWall
    mtor::Int
    nu::Int
    nv::Int
    dtor::Float64
    rr::Matrix{Float64}   # (nu, nv+1); column nv+1 is a wraparound copy of column 1
    zz::Matrix{Float64}
end

"""
    LCFSWall(wout_file; scale=1.2, ntheta=129, ncuts=64)

Build a (optionally scaled) VMEC-LCFS wall from a `wout_*.nc` file, for use
as `trace_particles_batch`'s `wall` keyword argument.

`scale` scales the LCFS about each toroidal cut's own (R,Z) centroid --
1.0 is the last closed flux surface itself; 1.2 (the default) adds a 20% margin,
e.g. to approximate a first wall sitting just outside the LCFS.

`ntheta`/`ncuts` set the poloidal/toroidal resolution of the precomputed
wall.
"""
function LCFSWall(wout_file::AbstractString; scale::Real=1.2, ntheta::Int=129, ncuts::Int=64)
    ds   = NCDataset(wout_file, "r")
    nfp  = Int(ds["nfp"][])
    xm   = Float64.(ds["xm"][:])
    xn   = Float64.(ds["xn"][:])
    rmnc = Float64.(ds["rmnc"][:, :])   # (mn_mode, radius) -- NCDatasets.jl's on-disk axis order
    zmns = Float64.(ds["zmns"][:, :])
    close(ds)

    ns        = size(rmnc, 2)
    rmnc_lcfs = rmnc[:, ns]
    zmns_lcfs = zmns[:, ns]

    theta = range(0.0, 2pi, length=ntheta)
    pi2m  = 2pi / nfp
    dtor  = pi2m / ncuts

    rr = zeros(ntheta, ncuts + 1)
    zz = zeros(ntheta, ncuts + 1)

    Rcut = zeros(ntheta)
    Zcut = zeros(ntheta)
    for k in 1:ncuts
        phi = dtor * (k - 1)
        for (it, th) in enumerate(theta)
            ang     = xm .* th .- xn .* phi
            Rcut[it] = sum(rmnc_lcfs .* cos.(ang))
            Zcut[it] = sum(zmns_lcfs .* sin.(ang))
        end
        R0 = sum(Rcut) / ntheta
        Z0 = sum(Zcut) / ntheta
        @. rr[:, k] = R0 + scale * (Rcut - R0)
        @. zz[:, k] = Z0 + scale * (Zcut - Z0)
    end
    rr[:, ncuts + 1] = rr[:, 1]
    zz[:, ncuts + 1] = zz[:, 1]

    return LCFSWall(nfp, ntheta, ncuts, dtor, rr, zz)
end

"""
    is_outside_lcfs(wall::LCFSWall, R, Z, phi) -> Bool

Winding-number point-in-polygon test against `wall`'s poloidal
cross-section at toroidal angle `phi`, mirroring OFIT3D's
`vessel_mod.f90::vessel` (cross-section interpolation) and
`vessel_mod.f90::check_vessel` (winding-number test) exactly, but inlined
into one allocation-free pass since this runs in `trace_particles_batch`'s
per-step, per-thread hot loop.
"""
@inline function is_outside_lcfs(wall::LCFSWall, R::Float64, Z::Float64, phi::Float64)
    pi2m  = 2pi / wall.mtor
    phi1  = mod(phi, pi2m)
    k     = clamp(floor(Int, phi1 / wall.dtor), 0, wall.nv - 1)
    phi0  = wall.dtor * k
    alpha = (phi1 - phi0) / wall.dtor

    @inline function pt(i::Int)
        r = wall.rr[i, k+1] + alpha * (wall.rr[i, k+2] - wall.rr[i, k+1])
        z = wall.zz[i, k+1] + alpha * (wall.zz[i, k+2] - wall.zz[i, k+1])
        return r, z
    end

    r1, z1 = pt(1)
    theta0 = atan(z1 - Z, r1 - R)
    theta0 < 0.0 && (theta0 += 2pi)

    theta_sum = 0.0
    for i in 2:wall.nu
        ri, zi = pt(i)
        theta1 = atan(zi - Z, ri - R)
        theta1 < 0.0 && (theta1 += 2pi)
        dtheta = theta1 - theta0
        dtheta > pi && (dtheta -= 2pi)
        dtheta < -pi && (dtheta += 2pi)
        theta_sum += dtheta
        theta0 = theta1
    end

    winding = theta_sum / (2pi)
    winding += (winding >= 0.0 ? 1.0 : -1.0) * 1e-6
    return trunc(Int, winding) == 0
end
