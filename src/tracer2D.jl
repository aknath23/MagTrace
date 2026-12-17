
# ══════════════════════════════════════════════════════════════════════════
# 1.  Read MAKEGRID mgrid netCDF
# ══════════════════════════════════════════════════════════════════════════

"""Permutation that reorders a variable's actual on-disk axis order into
`target` (e.g. `("phi","zee","rad")`). Files written by Fortran codes
(MAKEGRID, VMEC) can have their axes reported in either storage order
depending on the netCDF binding — rather than assume one, we read each
variable's `dimnames` and permute to the order this code expects."""
function _dim_permutation(actual::NTuple{N,String}, target::NTuple{N,String}) where {N}
    return ntuple(i -> findfirst(==(target[i]), actual), N)
end

function read_mgrid_nc(filename::AbstractString, extcur::AbstractVector{<:Real}, badjust::Real=1.0)
    ds = NCDataset(filename, "r")

    nr      = Int(ds["ir"][])
    nz      = Int(ds["jz"][])
    nph     = Int(ds["kp"][])
    mtor    = Int(ds["nfp"][])
    nextcur = Int(ds["nextcur"][])
    rmin    = Float64(ds["rmin"][])
    rmax    = Float64(ds["rmax"][])
    zmin    = Float64(ds["zmin"][])
    zmax    = Float64(ds["zmax"][])

    cj = zeros(Float64, nextcur)
    for i in 1:min(length(extcur), nextcur)
        cj[i] = Float64(extcur[i])
    end

    BR = zeros(Float64, nph, nz, nr)
    BP = zeros(Float64, nph, nz, nr)
    BZ = zeros(Float64, nph, nz, nr)

    perm = _dim_permutation(NCDatasets.dimnames(ds["br_001"]), ("phi", "zee", "rad"))

    println("\n  Reading coil data\n")
    @printf("  %5s  %15s\n", "coil", "c_I [A]")
    println("  ", "─"^24)
    for n in 1:nextcur
        vn  = lpad(n, 3, '0')
        fac = cj[n] * badjust
        BR .+= fac .* permutedims(Float64.(ds["br_$vn"][:, :, :]), perm)
        BP .+= fac .* permutedims(Float64.(ds["bp_$vn"][:, :, :]), perm)
        BZ .+= fac .* permutedims(Float64.(ds["bz_$vn"][:, :, :]), perm)
        @printf("  %5d  %15.6E\n", n, cj[n])
        flush(stdout)
    end

    close(ds)
    println("\n  mtor=$mtor  nr=$nr  nz=$nz  nph=$nph")
    @printf("  rmin=%.4f  rmax=%.4f  zmin=%.4f  zmax=%.4f\n\n", rmin, rmax, zmin, zmax)
    return nr, nz, nph, mtor, rmin, rmax, zmin, zmax, BR, BP, BZ
end

# ══════════════════════════════════════════════════════════════════════════
# 2.  MagField — regular cylindrical-grid B field + trilinear interpolation
# ══════════════════════════════════════════════════════════════════════════

struct MagField
    mtor::Int
    rmin::Float64; rmax::Float64
    zmin::Float64; zmax::Float64
    pi2m::Float64

    BR::Array{Float64,3}
    BP::Array{Float64,3}
    BZ::Array{Float64,3}
    BB::Array{Float64,3}

    nr::Int; nz::Int; nph1::Int

    dr::Float64; dz::Float64; dp::Float64
    dr_i::Float64; dz_i::Float64; dp_i::Float64
end

function MagField(nr, nz, nph, mtor, rmin, rmax, zmin, zmax, BR, BP, BZ; bmax::Float64=5.0)
    pi2m = PI2 / mtor

    br = permutedims(BR, (3, 2, 1))   # (nph,nz,nr) -> (nr,nz,nph)
    bp = permutedims(BP, (3, 2, 1))
    bz = permutedims(BZ, (3, 2, 1))
    bb = sqrt.(br .^ 2 .+ bp .^ 2 .+ bz .^ 2)

    scale = ifelse.(bb .> bmax, bmax ./ (bb .+ 1e-30), 1.0)
    br .*= scale; bp .*= scale; bz .*= scale
    bb  = ifelse.(bb .> bmax, bmax, bb)

    ghost(B) = cat(B, B[:, :, 1:1]; dims=3)   # append periodic ghost plane at phi=pi2m

    BRg = ghost(br); BPg = ghost(bp); BZg = ghost(bz); BBg = ghost(bb)
    nr_, nz_, nph1 = size(BRg)

    dr = (rmax - rmin) / (nr_ - 1)
    dz = (zmax - zmin) / (nz_ - 1)
    dp = pi2m / nph

    return MagField(mtor, rmin, rmax, zmin, zmax, pi2m,
                     BRg, BPg, BZg, BBg,
                     nr_, nz_, nph1,
                     dr, dz, dp, 1 / dr, 1 / dz, 1 / dp)
end

@inline function continuous_idx(field::MagField, R::Float64, Z::Float64, PHI::Float64)
    phi_f = mod(PHI, field.pi2m)
    ir = clamp((R - field.rmin) * field.dr_i, 0.0, field.nr - 2 - 1e-9)
    iz = clamp((Z - field.zmin) * field.dz_i, 0.0, field.nz - 2 - 1e-9)
    ip = clamp(phi_f * field.dp_i, 0.0, field.nph1 - 2 - 1e-9)
    return ir, iz, ip
end

@inline function trilin(B::Array{Float64,3}, ir::Float64, iz::Float64, ip::Float64)
    i0 = floor(Int, ir); fr = ir - i0
    j0 = floor(Int, iz); fz = iz - j0
    k0 = floor(Int, ip); fp = ip - k0
    _fr = 1.0 - fr; _fz = 1.0 - fz; _fp = 1.0 - fp
    i1 = i0 + 1; j1 = j0 + 1; k1 = k0 + 1
    @inbounds return (
        B[i1,   j1,   k1  ] * _fr * _fz * _fp +
        B[i1,   j1,   k1+1] * _fr * _fz *  fp +
        B[i1,   j1+1, k1  ] * _fr *  fz * _fp +
        B[i1,   j1+1, k1+1] * _fr *  fz *  fp +
        B[i1+1, j1,   k1  ] *  fr * _fz * _fp +
        B[i1+1, j1,   k1+1] *  fr * _fz *  fp +
        B[i1+1, j1+1, k1  ] *  fr *  fz * _fp +
        B[i1+1, j1+1, k1+1] *  fr *  fz *  fp)
end

function bval_batch(field::MagField, R::AbstractVector{<:Real}, Z::AbstractVector{<:Real}, PHI::AbstractVector{<:Real})
    n = length(R)
    br = Vector{Float64}(undef, n); bp = similar(br); bz = similar(br)
    for i in 1:n
        ir, iz, ip = continuous_idx(field, Float64(R[i]), Float64(Z[i]), Float64(PHI[i]))
        br[i] = trilin(field.BR, ir, iz, ip)
        bp[i] = trilin(field.BP, ir, iz, ip)
        bz[i] = trilin(field.BZ, ir, iz, ip)
    end
    return br, bp, bz
end

"""Scalar B-field evaluation. Returns (BR, BP, BZ, |B|)."""
function bval(field::MagField, r::Real, z::Real, phi::Real)
    ir, iz, ip = continuous_idx(field, Float64(r), Float64(z), Float64(phi))
    br = trilin(field.BR, ir, iz, ip)
    bp = trilin(field.BP, ir, iz, ip)
    bz = trilin(field.BZ, ir, iz, ip)
    bb = trilin(field.BB, ir, iz, ip)
    return br, bp, bz, bb
end

# ══════════════════════════════════════════════════════════════════════════
# 3.  RK4 stepper + batched tracing (parallelized over field lines with threads)
# ══════════════════════════════════════════════════════════════════════════

# dR/dphi = R*BR/BP,  dZ/dphi = R*BZ/BP
@inline function rhs(field::MagField, R::Float64, Z::Float64, phi::Float64)
    ir, iz, ip = continuous_idx(field, R, Z, phi)
    br = trilin(field.BR, ir, iz, ip)
    bp = trilin(field.BP, ir, iz, ip)
    bz = trilin(field.BZ, ir, iz, ip)
    if abs(bp) > 1e-30
        return R * br / bp, R * bz / bp
    else
        return 0.0, 0.0
    end
end

@inline function rk4_step(field::MagField, R::Float64, Z::Float64, phi::Float64, h::Float64)
    k1r, k1z = rhs(field, R,             Z,             phi)
    k2r, k2z = rhs(field, R + h/2*k1r,  Z + h/2*k1z,  phi + h/2)
    k3r, k3z = rhs(field, R + h/2*k2r,  Z + h/2*k2z,  phi + h/2)
    k4r, k4z = rhs(field, R + h*k3r,    Z + h*k3z,     phi + h)
    Rn = R + (h/6) * (k1r + 2k2r + 2k3r + k4r)
    Zn = Z + (h/6) * (k1z + 2k2z + 2k3z + k4z)
    return Rn, Zn
end

"""
    trace_batch(R0, Z0, phi0, h, lnx, field; store_traj=false)

Integrate `length(R0)` field lines simultaneously (RK4, fixed step `h`,
`lnx` steps), one field line per thread.

Returns `(R, Z, counts)`. With `store_traj=true`, `R`/`Z` are OffsetArrays
of shape `(n, 0:lnx)` (column 0 = start); otherwise plain `Vector{Float64}`
final positions. `counts[j]` is the number of valid steps for line `j`
(== lnx if it never left the domain).
"""
function trace_batch(R0::AbstractVector{<:Real}, Z0::AbstractVector{<:Real},
                      phi0::Real, h::Real, lnx::Int, field::MagField;
                      store_traj::Bool=false)
    n = length(R0)
    h_ = Float64(h); phi0_ = Float64(phi0)
    counts = fill(lnx, n)

    if store_traj
        R = OffsetArray(zeros(Float64, n, lnx + 1), 1:n, 0:lnx)
        Z = OffsetArray(zeros(Float64, n, lnx + 1), 1:n, 0:lnx)
        Threads.@threads for j in 1:n
            r = Float64(R0[j]); z = Float64(Z0[j])
            R[j, 0] = r; Z[j, 0] = z
            for i in 1:lnx
                phi = phi0_ + h_ * (i - 1)
                rn, zn = rk4_step(field, r, z, phi, h_)
                if rn < field.rmin || rn > field.rmax || zn < field.zmin || zn > field.zmax
                    counts[j] = i
                    for k in i:lnx
                        R[j, k] = r; Z[j, k] = z   # freeze at last valid position
                    end
                    break
                end
                r, z = rn, zn
                R[j, i] = r; Z[j, i] = z
            end
        end
        return R, Z, counts
    else
        Rf = Float64.(collect(R0)); Zf = Float64.(collect(Z0))
        Threads.@threads for j in 1:n
            r = Rf[j]; z = Zf[j]
            for i in 1:lnx
                phi = phi0_ + h_ * (i - 1)
                rn, zn = rk4_step(field, r, z, phi, h_)
                if rn < field.rmin || rn > field.rmax || zn < field.zmin || zn > field.zmax
                    counts[j] = i
                    break
                end
                r, z = rn, zn
            end
            Rf[j] = r; Zf[j] = z
        end
        return Rf, Zf, counts
    end
end

# ══════════════════════════════════════════════════════════════════════════
# 4.  Magnetic axis search
# ══════════════════════════════════════════════════════════════════════════

function find_axis(r0::Real, z0::Real, phi0::Real, field::MagField; lstep::Int=360, mcirc::Int=100)
    println("  ", "─"^64)
    println("           SUBROUTINE mgaxis")
    println("  ", "─"^64)
    @printf("\n  lstep=%d  mcirc=%d  lnx=%d\n", lstep, mcirc, lstep * mcirc)
    @printf("  h = %.6f rad\n\n", PI2 / lstep)
    println("  searching magnetic axis\n")
    @printf("  %3s   %12s   %12s\n", "m", "R [m]", "Z [m]")

    h   = PI2 / lstep
    lnx = lstep * mcirc

    raxis, zaxis = Float64(r0), Float64(z0)

    for m in 1:100
        @printf("  %3d   %.6E   %.6E\n", m, raxis, zaxis)
        flush(stdout)

        R_all, Z_all, cnts = trace_batch([raxis], [zaxis], phi0, h, lnx, field; store_traj=true)
        cnt = cnts[1]
        if cnt < lnx
            println("  WARNING: axis trace left domain — check rax0/zax0")
            break
        end

        idxs  = 0:lstep:(lnx - 1)
        r_new = (raxis + sum(R_all[1, i] for i in idxs)) / (mcirc + 1)
        z_new = (zaxis + sum(Z_all[1, i] for i in idxs)) / (mcirc + 1)
        eps   = hypot(r_new - raxis, z_new - zaxis)
        raxis, zaxis = r_new, z_new

        if eps < 1.0e-6
            @printf("\n  magnetic axis searching is convergenced  (iter %d)\n\n", m)
            break
        end
    end

    br, bp, bz, bb = bval(field, raxis, zaxis, phi0)
    @printf("  R=%.4f  Z=%.6f  |B|=%.4f  Bp=%.4f\n\n", raxis, zaxis, bb, bp)

    h_p  = field.pi2m / lstep * field.mtor
    lnx1 = lstep ÷ field.mtor
    R1, Z1, _ = trace_batch([raxis], [zaxis], phi0, h_p, lnx1, field; store_traj=true)

    @printf("  %4s  %10s  %8s  %8s  %8s  %8s\n", "k", "phi[deg]", "R[m]", "Z[m]", "|B|[T]", "Bp[T]")
    println("  ", "─"^60)
    for k in 0:7
        idx_k = k * (lnx1 ÷ 8)
        phi_k = phi0 + h_p * idx_k
        _, bp_k, _, bb_k = bval(field, R1[1, idx_k], Z1[1, idx_k], phi_k)
        @printf("  %4d  %10.2f  %8.4f  %8.4f  %8.4f  %8.4f\n",
                k + 1, mod(rad2deg(phi_k), 360.0), R1[1, idx_k], Z1[1, idx_k], bb_k, bp_k)
    end
    println()

    return raxis, zaxis
end

# ══════════════════════════════════════════════════════════════════════════
# 5.  Poincaré crossing detection
# ══════════════════════════════════════════════════════════════════════════

"""Scan one trajectory for Poincaré crossings, writing matches to `out_files[l]`.

`R_traj`/`Z_traj` are plain 1-based vectors where index `i` holds the
position after `i-1` integration steps (`R_traj[1]` = starting point)."""
function find_crossings!(out_files, R_traj::Vector{Float64}, Z_traj::Vector{Float64},
                          phi0::Float64, h::Float64, cnt::Int,
                          pcros::Vector{Float64}, pi2m::Float64,
                          lnx::Int, nstep::Int, mtor::Int)
    cnt < 2 && return
    Lc = cnt / (mtor * nstep)

    phi_all = [mod(phi0 + h * (i - 1), pi2m) for i in 1:cnt]
    R_arr = R_traj[1:cnt]
    Z_arr = Z_traj[1:cnt]

    p0 = phi_all[1:end-1]; p1 = phi_all[2:end]
    R0 = R_arr[1:end-1];   R1 = R_arr[2:end]
    Z0 = Z_arr[1:end-1];   Z1 = Z_arr[2:end]

    p0s = copy(p0); p1s = copy(p1)
    wrap = abs.(p1 .- p0) .> 0.5 * pi2m
    mask_a = wrap .& (p1 .< p0)
    mask_b = wrap .& (p1 .>= p0)
    p0s[mask_a] .-= pi2m
    p1s[mask_b] .-= pi2m

    for (l, pc) in enumerate(pcros)
        w0 = pc .- p0s
        w1 = pc .- p1s
        mask = (w0 .* w1) .< 0.0
        any(mask) || continue
        frac = (pc .- p0s[mask]) ./ (p1s[mask] .- p0s[mask])
        rq = R0[mask] .+ (R1[mask] .- R0[mask]) .* frac
        zq = Z0[mask] .+ (Z1[mask] .- Z0[mask]) .* frac
        io = out_files[l]
        for (r, z) in zip(rq, zq)
            @printf(io, "%.7E,%.7E,%.7E,\n", r, z, Lc)
        end
    end
end

# ══════════════════════════════════════════════════════════════════════════
# 6.  Small numerics helpers used only by cal_flxqnt
# ══════════════════════════════════════════════════════════════════════════

"""1-D linear interpolation (sorted `xp`,
clamped extrapolation) — used for the theta-grid surface reconstruction."""
function linear_interp(xq::AbstractVector{Float64}, xp::Vector{Float64}, fp::Vector{Float64})
    yq = similar(xq)
    n = length(xp)
    for (i, x) in enumerate(xq)
        if x <= xp[1]
            yq[i] = fp[1]
        elseif x >= xp[end]
            yq[i] = fp[end]
        else
            k = clamp(searchsortedlast(xp, x), 1, n - 1)
            x0, x1 = xp[k], xp[k+1]
            y0, y1 = fp[k], fp[k+1]
            yq[i] = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        end
    end
    return yq
end

# (nstep, ntheta1) <-> flat, theta-fastest
flatten_nt(M::AbstractMatrix) = vec(permutedims(M, (2, 1)))
unflatten_nt(v::AbstractVector, nstep::Int, ntheta1::Int) = permutedims(reshape(v, ntheta1, nstep), (2, 1))

# ══════════════════════════════════════════════════════════════════════════
# 7.  Flux surface quantities
# ══════════════════════════════════════════════════════════════════════════

"""
    cal_flxqnt(raxis_val, zaxis_val, field, R_fwd, Z_fwd, counts_fwd,
               starts_r, starts_z, mr, nstep, mcirc; pstart=0.0)

Compute 11 flux surface quantities from stored forward trajectories.
`R_fwd`/`Z_fwd` are the `(mr+1, 0:lnx)` OffsetArrays from
`trace_batch(..., store_traj=true)`; row 1 = axis (`js=0`).
"""
function cal_flxqnt(raxis_val::Real, zaxis_val::Real, field::MagField,
                     R_fwd, Z_fwd, counts_fwd::Vector{Int},
                     starts_r, starts_z, mr::Int, nstep::Int, mcirc::Int; pstart::Real=0.0)
    h      = field.pi2m / nstep
    ntheta = field.mtor * mcirc
    lnx    = nstep * ntheta
    phi0   = field.pi2m * pstart

    iout = Int.(counts_fwd .< lnx)

    axisr = [R_fwd[1, i] for i in 1:lnx]
    axisz = [Z_fwd[1, i] for i in 1:lnx]

    rav1   = zeros(mr + 1); rav2  = zeros(mr + 1)
    ss     = zeros(mr + 1); phit  = zeros(mr + 1)
    psip   = zeros(mr + 1); iota1 = zeros(mr + 1)
    iota2  = zeros(mr + 1); vp    = zeros(mr + 1)
    volume = zeros(mr + 1); lc    = zeros(mr + 1)

    ntheta1 = 361
    thetai  = collect(range(0.0, PI2, length=ntheta1))

    rsurfi = zeros(mr, nstep, ntheta1)
    zsurfi = zeros(mr, nstep, ntheta1)

    println("  ", "─"^64)
    println("           SUBROUTINE cal_flxqnt")
    println("  ", "─"^64)
    @printf("\n  nstep=%d  ntheta=%d  ntheta1=%d\n", nstep, ntheta, ntheta1)
    @printf("  h=%.4E\n\n", h)
    println("  Computing path integrals (vp, lc, iota, rav2) ...")

    for js in 1:mr+1
        cnt     = counts_fwd[js]
        escaped = cnt < lnx
        cnt_use = (escaped && cnt > 1) ? cnt - 1 : cnt

        R_j   = [R_fwd[js, i] for i in 1:cnt_use]
        Z_j   = [Z_fwd[js, i] for i in 1:cnt_use]
        phi_j = [phi0 + h * i for i in 1:cnt_use]

        BR_j, BP_j, BZ_j = bval_batch(field, R_j, Z_j, phi_j)
        B_j   = sqrt.(BR_j .^ 2 .+ BP_j .^ 2 .+ BZ_j .^ 2)
        absBP = max.(abs.(BP_j), 1e-6)
        dl    = B_j .* R_j .* abs(h) ./ absBP

        vp_sum = sum(dl ./ B_j)
        lc[js] = sum(dl)
        vp[js] = vp_sum / mcirc

        js == 1 && continue

        Ra    = axisr[1:cnt_use]
        Za    = axisz[1:cnt_use]
        r_rel = R_j .- Ra
        z_rel = Z_j .- Za

        if vp_sum > 0
            rav2[js] = sum(sqrt.(r_rel .^ 2 .+ z_rel .^ 2) .* dl ./ B_j) / vp_sum
        end

        theta_k = atan.(z_rel, r_rel)
        d_th    = diff(theta_k)
        d_th  .-= PI2 .* trunc.(d_th ./ PI2 .+ sign.(d_th) .* 0.5)
        th_cum  = cumsum(d_th)
        m_turns = Int.(trunc.(th_cum ./ PI2))
        prev    = vcat(0, m_turns[1:end-1])
        changes = findall((m_turns .!= 0) .& (m_turns .!= prev))
        if !isempty(changes)
            j_last = changes[end]
            iota1[js] = PI2 * m_turns[j_last] / (h * (j_last + 1))
        end

        BR_a, BP_a, BZ_a = bval_batch(field, Ra, Za, phi_j)
        absBP_j  = max.(abs.(BP_j), 1e-6)
        absBP_a  = max.(abs.(BP_a), 1e-6)
        dRdphi_j = R_j .* BR_j ./ absBP_j;  dZdphi_j = R_j .* BZ_j ./ absBP_j
        dRdphi_a = Ra  .* BR_a ./ absBP_a;  dZdphi_a = Ra  .* BZ_a ./ absBP_a
        r2z2     = max.(r_rel .^ 2 .+ z_rel .^ 2, 1e-12)
        d_th2    = (r_rel ./ r2z2) .* (dZdphi_j .- dZdphi_a) .-
                   (z_rel ./ r2z2) .* (dRdphi_j .- dRdphi_a)
        iota2[js] = sum(d_th2[2:end]) * h / (h * cnt_use)

        if iout[js] == 0
            n_confined     = count(==(0), iout[1:js])
            total_confined = count(==(0), iout)
            println("  Reconstructing surface js=$(js-1)  ($n_confined of $total_confined confined) ...")
            flush(stdout)
            for n in 0:nstep-1
                idxs0  = n .+ (0:ntheta-1) .* nstep
                valid1 = idxs0[idxs0 .< cnt] .+ 1
                Rs = R_j[valid1];  Zs = Z_j[valid1]
                Ra_n = axisr[n+1]; Za_n = axisz[n+1]
                rho_k = sqrt.((Rs .- Ra_n) .^ 2 .+ (Zs .- Za_n) .^ 2)
                th_k  = mod.(atan.(Zs .- Za_n, Rs .- Ra_n), PI2)
                srt   = sortperm(th_k)
                th_s  = th_k[srt]; rho_s = rho_k[srt]
                th_ext  = vcat(th_s .- PI2, th_s, th_s .+ PI2)
                rho_ext = vcat(rho_s, rho_s, rho_s)
                ri = linear_interp(thetai, th_ext, rho_ext)
                ri[end] = ri[1]
                rsurfi[js-1, n+1, :] .= ri .* cos.(thetai) .+ Ra_n
                zsurfi[js-1, n+1, :] .= ri .* sin.(thetai) .+ Za_n
            end
        end
    end

    println("  Computing Bphi at surface points ...")
    phi_planes = [phi0 + h * i for i in 1:nstep]
    _, BP_axis_planes, _ = bval_batch(field, axisr[1:nstep], axisz[1:nstep], phi_planes)

    BP_surf = zeros(mr, nstep, ntheta1)
    for js in 2:mr+1
        if iout[js] == 0
            R_flat   = flatten_nt(@view rsurfi[js-1, :, :])
            Z_flat   = flatten_nt(@view zsurfi[js-1, :, :])
            phi_flat = repeat(phi_planes, inner=ntheta1)
            _, BP_f, _ = bval_batch(field, R_flat, Z_flat, phi_flat)
            BP_surf[js-1, :, :] .= unflatten_nt(BP_f, nstep, ntheta1)
        end
    end

    x1 = reshape(axisr[1:nstep], nstep, 1)
    y1 = reshape(axisz[1:nstep], nstep, 1)
    b1 = reshape(BP_axis_planes, nstep, 1)

    if iout[2] == 0
        x2 = rsurfi[1, :, 1:end-1];  y2 = zsurfi[1, :, 1:end-1]
        x3 = rsurfi[1, :, 2:end];    y3 = zsurfi[1, :, 2:end]
        ds = 0.5 .* ((x2 .- x1) .* (y3 .- y1) .- (x3 .- x1) .* (y2 .- y1))
        b2 = BP_surf[1, :, 1:end-1]; b3 = BP_surf[1, :, 2:end]
        ss[2]   = sum(ds) / nstep
        phit[2] = sum(ds .* (b1 .+ b2 .+ b3) ./ 3.0) / nstep
    end

    for js in 3:mr+1
        if iout[js] == 0
            x1s = rsurfi[js-2, :, 1:end-1]; y1s = zsurfi[js-2, :, 1:end-1]
            x2s = rsurfi[js-1, :, 1:end-1]; y2s = zsurfi[js-1, :, 1:end-1]
            x3s = rsurfi[js-1, :, 2:end];   y3s = zsurfi[js-1, :, 2:end]
            x4s = rsurfi[js-2, :, 2:end];   y4s = zsurfi[js-2, :, 2:end]
            ds  = 0.5 .* ((x2s .- x1s) .* (y3s .- y1s) .- (x3s .- x1s) .* (y2s .- y1s)
                          .+ (x3s .- x1s) .* (y4s .- y1s) .- (x4s .- x1s) .* (y3s .- y1s))
            b1s = BP_surf[js-2, :, 1:end-1]; b2s = BP_surf[js-1, :, 1:end-1]
            b3s = BP_surf[js-1, :, 2:end];   b4s = BP_surf[js-2, :, 2:end]
            ss[js]   = ss[js-1]   + sum(ds) / nstep
            phit[js] = phit[js-1] + sum(ds .* (b1s .+ b2s .+ b3s .+ b4s) .* 0.25) / nstep
        end
    end

    rav1 = sqrt.(abs.(ss) ./ pi)

    if mr >= 3
        iota1[1] = 3*iota1[2] - 3*iota1[3] + iota1[4]
        iota2[1] = 3*iota2[2] - 3*iota2[3] + iota2[4]
        vp[1]    = 3*vp[2]    - 3*vp[3]    + vp[4]
        lc[1]    = 3*lc[2]    - 3*lc[3]    + lc[4]
    end

    for js in 3:mr+1
        if iout[js] == 0 && iout[js-1] == 0
            psip[js] = psip[js-1] + 0.5 * (iota1[js-1] + iota1[js]) * (phit[js] - phit[js-1])
        end
    end
    for js in 3:mr
        if iout[js] == 0
            psip[js] = (psip[js+1] + psip[js]) / 2
        end
    end
    psip[1] = 0.0
    if mr >= 3
        psip[mr+1] = 3*psip[mr] - 3*psip[mr-1] + psip[mr-2]
    end

    for js in 3:mr+1
        if iout[js] == 0 && iout[js-1] == 0
            volume[js] = volume[js-1] + 0.5 * (vp[js-1] + vp[js]) * abs(phit[js] - phit[js-1])
        end
    end
    for js in 3:mr
        if iout[js] == 0
            volume[js] = (volume[js+1] + volume[js]) / 2
        end
    end
    volume[1] = 0.0
    if mr >= 3
        volume[mr+1] = 3*volume[mr] - 3*volume[mr-1] + volume[mr-2]
    end

    for js in 2:mr+1
        if iout[js] == 1
            psip[js] = 0.0; volume[js] = 0.0
        end
    end

    well = (vp[1] .- vp) ./ vp[1]

    println("\n  flux surface quantities\n")
    h1 = "   mr  iout     <s>        <r>(1)       <r>(2)         Phi          Psi       iota(1)      iota(2)         Vp         Volume        well          Lc"
    h2 = "                         (from <s>)   (int:rdl/B)  (from <s>)   (int:iota1)  (dth/dphi)   (Rbp/rbt)    (int:dl/B)    (int:Vp)    (1-vp/vp0)    (int:dl)"
    println(h1)
    println(h2)
    rows = String[]
    for pyjs in 0:mr
        j = pyjs + 1
        row = @sprintf("  %4d  %4d  %12.5E  %12.5E  %12.5E  %12.5E  %12.5E  %12.5E  %12.5E  %12.5E  %12.5E  %12.5E  %12.5E",
                       pyjs, iout[j], ss[j], rav1[j], rav2[j], phit[j], psip[j],
                       iota1[j], iota2[j], vp[j], volume[j], well[j], lc[j])
        println(row)
        push!(rows, row)
    end

    return (ss=ss, rav1=rav1, rav2=rav2, phit=phit, psip=psip,
            iota1=iota1, iota2=iota2, vp=vp, volume=volume,
            well=well, lc=lc, iout=iout, header=(h1, h2), rows=rows)
end

# ══════════════════════════════════════════════════════════════════════════
# 8.  2D Poincaré tracing
# ══════════════════════════════════════════════════════════════════════════

regex_escape(s::AbstractString) = replace(s, r"([.^$|()\[\]{}*+?\\])" => s"\\\1")

function cleanup_stale_planes(plot_file_name::AbstractString, nslices::Int)
    dir  = dirname(plot_file_name)
    dir  = isempty(dir) ? "." : dir
    base = basename(plot_file_name)
    pat  = Regex("^" * regex_escape(base) * raw"\.(\d+)\.plot$")
    for fn in readdir(dir)
        m = match(pat, fn)
        if m !== nothing && parse(Int, m.captures[1]) > nslices
            rm(joinpath(dir, fn))
        end
    end
end

"""
    trace2d(raxis, zaxis, field, plot_file_name; mr=40, nstep=128, mcirc=100, ...)

Trace mr+1 field lines in 2D Poincaré mode. Writes `plot_file_name.1.plot`
… `.nslices.plot`. Returns `(R_all, Z_all, counts, starts_r, starts_z)`.
"""
function trace2d(raxis::Real, zaxis::Real, field::MagField, plot_file_name::AbstractString;
                  mr::Int=40, nstep::Int=128, mcirc::Int=100,
                  drflx::Real=0.003, dzflx::Real=0.0,
                  rstart=nothing, zstart=nothing,
                  pstart::Real=0.0, lupdown::Bool=true, nslices::Int=8)
    println("  ", "─"^64)
    println("           SUBROUTINE trace2d")
    println("  ", "─"^64)

    pi2m = field.pi2m
    h    = pi2m / nstep
    lnx  = nstep * field.mtor * mcirc
    phi0 = pi2m * pstart

    rstart_ = rstart === nothing ? raxis + drflx : Float64(rstart)
    zstart_ = zstart === nothing ? zaxis          : Float64(zstart)

    starts_r = zeros(mr + 1); starts_z = zeros(mr + 1)
    starts_r[1] = raxis; starts_z[1] = zaxis
    for js in 2:mr+1
        starts_r[js] = rstart_ + drflx * (js - 2)
        starts_z[js] = zstart_ + dzflx * (js - 2)
    end

    @printf("\n  STEP0: CALCULATION OF STARTING POINTS\n\n")
    @printf("  Rstart=%.4f  Rout=%.4f  Zstart=%.4f  Zout=%.4f\n",
            starts_r[2], starts_r[mr+1], starts_z[2], starts_z[mr+1])
    @printf("  drflx=%.4f  dzflx=%.4f\n", drflx, dzflx)
    @printf("  mr=%d  nstep=%d  mcirc=%d  lnx=%d\n\n", mr, nstep, mcirc, lnx)

    cleanup_stale_planes(plot_file_name, nslices)

    pcros     = [l * pi2m / nslices for l in 0:nslices-1]
    out_files = [open("$(plot_file_name).$(l).plot", "w") for l in 1:nslices]

    println("  STEP1: FIELD LINE TRACING FROM STARTING POINTS\n")
    @printf("  %4s  %5s  %8s  %8s  %8s\n", "js", "iout", "icount", "rstart", "zstart")

    println("\n  [+phi direction]")
    flush(stdout)
    R_all, Z_all, counts = trace_batch(starts_r, starts_z, phi0, +h, lnx, field; store_traj=true)
    for pyjs in 0:mr
        j = pyjs + 1
        cnt = counts[j]
        ioutv = cnt >= lnx ? 0 : 1
        @printf("  %4d  %5d  %8d  %8.4f  %8.4f\n", pyjs, ioutv, cnt, starts_r[j], starts_z[j])
        flush(stdout)
        Rvec = collect(R_all[j, 0:lnx]); Zvec = collect(Z_all[j, 0:lnx])
        find_crossings!(out_files, Rvec, Zvec, phi0, +h, cnt, pcros, pi2m, lnx, nstep, field.mtor)
    end

    if lupdown
        println("\n  [-phi direction]")
        flush(stdout)
        R_bk, Z_bk, counts_bk = trace_batch(starts_r, starts_z, phi0, -h, lnx, field; store_traj=true)
        for pyjs in 0:mr
            j = pyjs + 1
            cnt = counts_bk[j]
            ioutv = cnt >= lnx ? 0 : 1
            @printf("  %4d  %5d  %8d\n", pyjs, ioutv, cnt)
            flush(stdout)
            Rvec = collect(R_bk[j, 0:lnx]); Zvec = collect(Z_bk[j, 0:lnx])
            find_crossings!(out_files, Rvec, Zvec, phi0, -h, cnt, pcros, pi2m, lnx, nstep, field.mtor)
        end
    end

    for f in out_files
        close(f)
    end

    println("\n  WRITING POINCARÉ MAPS OF FIELD LINES\n")
    for l in 1:nslices
        @printf("  %3d  phi=%.2f deg  →  %s.%d.plot\n", l, rad2deg(pcros[l]), plot_file_name, l)
    end
    println()

    return R_all, Z_all, counts, starts_r, starts_z
end

# ══════════════════════════════════════════════════════════════════════════
# 9.  Entry point
# ══════════════════════════════════════════════════════════════════════════

"""
    run_magtrace(MAG_FILE, EXTCUR; BADJUST=1.0, RAX0=1.0, ZAX0=0.0,
                 MR=40, NSTEP=128, MCIRC=100, DRFLX=0.003,
                 PSTART=0.0, LUPDOWN=true, PLOT_FILE="run", NSLICES=8)

Main entry point — runs the whole chain: read field → axis search → 2D
trace → flux quantities → write `PLOT_FILE.flxqnt`.
"""
function run_magtrace(MAG_FILE::AbstractString, EXTCUR::AbstractVector{<:Real};
                       BADJUST::Real=1.0, RAX0::Real=1.0, ZAX0::Real=0.0,
                       MR::Int=40, NSTEP::Int=128, MCIRC::Int=100, DRFLX::Real=0.003,
                       PSTART::Real=0.0, LUPDOWN::Bool=true, PLOT_FILE::AbstractString="run",
                       NSLICES::Int=8)
    t0 = time()
    println("\n  MagTrace  —  MAGNETIC FIELD LINE TRACER  [Julia]\n")
    println("  Julia threads: ", Threads.nthreads())
    println()
    flush(stdout)

    ta = time()
    nr, nz, nph, mtor, rmin, rmax, zmin, zmax, BR, BP, BZ = read_mgrid_nc(MAG_FILE, EXTCUR, BADJUST)
    field = MagField(nr, nz, nph, mtor, rmin, rmax, zmin, zmax, BR, BP, BZ)
    @printf("  Field built in %.1f s  (pi2m = %.4f rad)\n\n", time() - ta, field.pi2m)
    flush(stdout)

    phi0 = field.pi2m * PSTART

    tb = time()
    raxis, zaxis = find_axis(RAX0, ZAX0, phi0, field)
    @printf("  [axis search: %.1f s]\n\n", time() - tb)
    flush(stdout)

    tc = time()
    R_fwd, Z_fwd, counts_fwd, starts_r, starts_z = trace2d(
        raxis, zaxis, field, PLOT_FILE;
        mr=MR, nstep=NSTEP, mcirc=MCIRC,
        drflx=DRFLX, pstart=PSTART, lupdown=LUPDOWN, nslices=NSLICES)
    @printf("  [field line tracing: %.1f s]\n\n", time() - tc)
    flush(stdout)

    td = time()
    result = cal_flxqnt(raxis, zaxis, field, R_fwd, Z_fwd, counts_fwd,
                        starts_r, starts_z, MR, NSTEP, MCIRC; pstart=PSTART)
    @printf("\n  [flux quantities: %.1f s]\n", time() - td)
    flush(stdout)

    flxqnt_file = "$(PLOT_FILE).flxqnt"
    open(flxqnt_file, "w") do fq
        println(fq, result.header[1])
        println(fq, result.header[2])
        for row in result.rows
            println(fq, row)
        end
    end
    println("  Flux quantities saved → $flxqnt_file")

    elapsed = time() - t0
    @printf("\n  Wall time: %.0f s  (%.1f min)\n\n", elapsed, elapsed / 60)
end
