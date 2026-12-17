module EffRipple

# Effective ripple eps_eff^(3/2) of a vacuum magnetic field.
#
# References:
#   [NKKH99] Nemov, Kasilov, Kernbichler, Heyn, Phys. Plasmas 6, 4622 (1999)
#   [N88]    Nemov, Nucl. Fusion 28, 1727 (1988)

using Printf
using Base.Threads
using OffsetArrays
using StaticArrays
using ForwardDiff
using MagTrace: read_mgrid_nc

include("numerics.jl")

export RippleField, ripple_trace_batch, find_ripple_axis, field_grad_at_points,
       trace_ripple_lines, eff_ripple_profile, eff_ripple_run

const PI2 = 2.0 * pi

# ══════════════════════════════════════════════════════════════════════
# 1.  RippleField — Akima-interpolated field + RK6 field-line tracer
# ══════════════════════════════════════════════════════════════════════

"""
    RippleField(nr, nz, nph, mtor, rmin, rmax, zmin, zmax, BR, BP, BZ; bmax=5.0)

Akima-interpolated field representation for ripple evaluation, built
from the raw `(nph, nz, nr)`-layout arrays `read_mgrid_nc` returns.
`bmax` clips extreme (near-coil-singularity) field magnitudes exactly
like `MagField`'s own `bmax` clip (same default, same mechanism) --
see `eff_ripple_run`'s own `BMAX` docstring for why this must exceed
the true on-axis/peak field for the configuration being evaluated.
"""
struct RippleField
    mtor::Int
    rmin::Float64; rmax::Float64
    zmin::Float64; zmax::Float64
    pi2m::Float64
    dr_i::Float64; dz_i::Float64; dp_i::Float64
    nr::Int; nz::Int; nph::Int
    akima_BR::AkimaField
    akima_BP::AkimaField
    akima_BZ::AkimaField
end

function RippleField(nr, nz, nph, mtor, rmin, rmax, zmin, zmax, BR, BP, BZ; bmax::Float64=5.0)
    pi2m = PI2 / mtor

    br = permutedims(BR, (3, 2, 1))   # (nph,nz,nr) -> (nr,nz,nph)
    bp = permutedims(BP, (3, 2, 1))
    bz = permutedims(BZ, (3, 2, 1))
    bb = sqrt.(br .^ 2 .+ bp .^ 2 .+ bz .^ 2)

    scale = ifelse.(bb .> bmax, bmax ./ (bb .+ 1e-30), 1.0)
    br .*= scale; bp .*= scale; bz .*= scale

    dr = (rmax - rmin) / (nr - 1)
    dz = (zmax - zmin) / (nz - 1)
    dp = pi2m / nph

    spacings = (dr, dz, dp)
    akima_BR = prepare_akima(br, spacings; periodic_axes=(3,))
    akima_BP = prepare_akima(bp, spacings; periodic_axes=(3,))
    akima_BZ = prepare_akima(bz, spacings; periodic_axes=(3,))

    return RippleField(mtor, rmin, rmax, zmin, zmax, pi2m,
                        1/dr, 1/dz, 1/dp, nr, nz, nph,
                        akima_BR, akima_BP, akima_BZ)
end

@inline function continuous_idx(field::RippleField, R::Float64, Z::Float64, phi::Float64)
    phi_f = mod(phi, field.pi2m)
    ir = clamp((R - field.rmin) * field.dr_i, 0.0, field.nr - 2 - 1e-9)
    iz = clamp((Z - field.zmin) * field.dz_i, 0.0, field.nz - 2 - 1e-9)
    ip = clamp(phi_f * field.dp_i, 0.0, field.nph - 2 - 1e-9)
    return ir, iz, ip
end

"""Scalar B-field evaluation. Returns (BR, BP, BZ, |B|)."""
function bval(field::RippleField, r::Real, z::Real, phi::Real)
    ir, iz, ip = continuous_idx(field, Float64(r), Float64(z), Float64(phi))
    br, _, _, _ = akima_val_grad(field.akima_BR, ir, iz, ip, field.dr_i, field.dz_i, field.dp_i)
    bp, _, _, _ = akima_val_grad(field.akima_BP, ir, iz, ip, field.dr_i, field.dz_i, field.dp_i)
    bz, _, _, _ = akima_val_grad(field.akima_BZ, ir, iz, ip, field.dr_i, field.dz_i, field.dp_i)
    return br, bp, bz, sqrt(br^2 + bp^2 + bz^2)
end

"""dR/dphi = R*BR/BP, dZ/dphi = R*BZ/BP."""
@inline function ripple_rhs(field::RippleField, R::Float64, Z::Float64, phi::Float64)
    ir, iz, ip = continuous_idx(field, R, Z, phi)
    br, _, _, _ = akima_val_grad(field.akima_BR, ir, iz, ip, field.dr_i, field.dz_i, field.dp_i)
    bp, _, _, _ = akima_val_grad(field.akima_BP, ir, iz, ip, field.dr_i, field.dz_i, field.dp_i)
    bz, _, _, _ = akima_val_grad(field.akima_BZ, ir, iz, ip, field.dr_i, field.dz_i, field.dp_i)
    if abs(bp) > 1e-30
        return R * br / bp, R * bz / bp
    else
        return 0.0, 0.0
    end
end

"""
    ripple_trace_batch(R0, Z0, phi0, h, lnx, field; store_traj=false)

RK6 (Runge-Kutta-Huta) + Akima field-line tracer, one thread per line.
Same interface and semantics as `MagTrace.trace_batch`. Returns `(R, Z, counts)`.
"""
function ripple_trace_batch(R0::AbstractVector{<:Real}, Z0::AbstractVector{<:Real},
                             phi0::Real, h::Real, lnx::Int, field::RippleField;
                             store_traj::Bool=false)
    n = length(R0)
    h_ = Float64(h); phi0_ = Float64(phi0)
    counts = fill(lnx, n)

    if store_traj
        R = OffsetArray(zeros(Float64, n, lnx + 1), 1:n, 0:lnx)
        Z = OffsetArray(zeros(Float64, n, lnx + 1), 1:n, 0:lnx)

        Threads.@threads for j in 1:n
            r = Float64(R0[j]); z = Float64(Z0[j]); phi = phi0_
            R[j, 0] = r; Z[j, 0] = z

            for i in 1:lnx
                rhs = (RR, PP, ZZ, VV) -> begin
                    dR, dZ = ripple_rhs(field, RR, ZZ, PP)
                    return dR, 1.0, dZ, 0.0
                end
                rn, phin, zn, _ = rk6_step(rhs, h_, r, phi, z, 0.0)
                if rn < field.rmin || rn > field.rmax || zn < field.zmin || zn > field.zmax
                    counts[j] = i
                    for k in i:lnx
                        R[j, k] = r; Z[j, k] = z
                    end
                    break
                end
                r, phi, z = rn, phin, zn
                R[j, i] = r; Z[j, i] = z
            end
        end
        return R, Z, counts
    else
        Rf = Float64.(collect(R0)); Zf = Float64.(collect(Z0))

        Threads.@threads for j in 1:n
            r = Rf[j]; z = Zf[j]; phi = phi0_
            for i in 1:lnx
                rhs = (RR, PP, ZZ, VV) -> begin
                    dR, dZ = ripple_rhs(field, RR, ZZ, PP)
                    return dR, 1.0, dZ, 0.0
                end
                rn, phin, zn, _ = rk6_step(rhs, h_, r, phi, z, 0.0)
                if rn < field.rmin || rn > field.rmax || zn < field.zmin || zn > field.zmax
                    counts[j] = i
                    break
                end
                r, phi, z = rn, phin, zn
            end
            Rf[j] = r; Zf[j] = z
        end
        return Rf, Zf, counts
    end
end

"""
    find_ripple_axis(r0, z0, phi0, field; lstep=360, mcirc=100)

Magnetic axis via iterative centroid averaging -- same algorithm as
`MagTrace.find_axis`, applied to a `RippleField`.
"""
function find_ripple_axis(r0::Real, z0::Real, phi0::Real, field::RippleField;
                           lstep::Int=360, mcirc::Int=100)
    println("  ", "─"^64)
    println("           SUBROUTINE mgaxis (eff_ripple, standalone)")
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

        R_all, Z_all, cnts = ripple_trace_batch([raxis], [zaxis], phi0, h, lnx, field; store_traj=true)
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
    R1, Z1, _ = ripple_trace_batch([raxis], [zaxis], phi0, h_p, lnx1, field; store_traj=true)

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

# ══════════════════════════════════════════════════════════════════════
# 2.  Batched field value + grad(|B|) at arbitrary points (evaluation, not ODE)
# ══════════════════════════════════════════════════════════════════════

"""
    field_grad_at_points(field, R, Z, PHI)

Batched B and grad(|B|) (physical (R,phi,Z) components) at arbitrary
points, via the closed-form Akima gradient. A plain evaluation pass
over an already-traced trajectory. Returns `(BR, BP, BZ, |B|, dB_dR, (1/R)dB_dphi, dB_dZ)`.
"""
function field_grad_at_points(field::RippleField, R::AbstractVector{<:Real},
                               Z::AbstractVector{<:Real}, PHI::AbstractVector{<:Real})
    n = length(R)
    BRv = Vector{Float64}(undef, n); BPv = similar(BRv); BZv = similar(BRv); BBv = similar(BRv)
    gRv = similar(BRv); gPhiv = similar(BRv); gZv = similar(BRv)

    Threads.@threads for i in 1:n
        Ri = Float64(R[i])
        ir, iz, ip = continuous_idx(field, Ri, Float64(Z[i]), Float64(PHI[i]))
        br, dbr_dR, dbr_dp, dbr_dZ = akima_val_grad(field.akima_BR, ir, iz, ip, field.dr_i, field.dz_i, field.dp_i)
        bp, dbp_dR, dbp_dp, dbp_dZ = akima_val_grad(field.akima_BP, ir, iz, ip, field.dr_i, field.dz_i, field.dp_i)
        bz, dbz_dR, dbz_dp, dbz_dZ = akima_val_grad(field.akima_BZ, ir, iz, ip, field.dr_i, field.dz_i, field.dp_i)
        bb = sqrt(br^2 + bp^2 + bz^2)

        dB_dR = (br*dbr_dR + bp*dbp_dR + bz*dbz_dR) / bb
        dB_dp = (br*dbr_dp + bp*dbp_dp + bz*dbz_dp) / bb
        dB_dZ = (br*dbr_dZ + bp*dbp_dZ + bz*dbz_dZ) / bb

        BRv[i] = br; BPv[i] = bp; BZv[i] = bz; BBv[i] = bb
        gRv[i] = dB_dR; gPhiv[i] = dB_dp / Ri; gZv[i] = dB_dZ
    end
    return BRv, BPv, BZv, BBv, gRv, gPhiv, gZv
end

# ══════════════════════════════════════════════════════════════════════
# 3.  Two-line tracer: grad(psi) via line-line displacement, not an ODE
# ══════════════════════════════════════════════════════════════════════

"""Shared post-processing for `trace_ripple_lines`: given the nominal
and Z-offset-partner trajectories (and matching phi values), build
N(s) = L(s) x B(s) [N88 Eq. 8], |grad psi| = |N| and the geodesic
curvature |grad psi|*kappa_G [NKKH99 Eq. 40]."""
function _ripple_path_from_RZ(field::RippleField, R_nom::AbstractMatrix{Float64}, Z_nom::AbstractMatrix{Float64},
                               R_off::AbstractMatrix{Float64}, Z_off::AbstractMatrix{Float64},
                               phi_path::AbstractMatrix{Float64})
    n, m = size(R_nom)
    br, bp, bz, bb, gR, gPhi, gZ = field_grad_at_points(field, vec(R_nom), vec(Z_nom), vec(phi_path))

    dR = vec(R_off) .- vec(R_nom)
    dZ = vec(Z_off) .- vec(Z_nom)

    N_R   = @. -dZ * bp
    N_phi = @. dZ * br - dR * bz
    N_Z   = @. dR * bp

    gradpsi_mag = @. sqrt(N_R^2 + N_phi^2 + N_Z^2)

    crossR   = @. bp*gZ   - bz*gPhi
    crossPhi = @. bz*gR   - br*gZ
    crossZ   = @. br*gPhi - bp*gR
    gK = @. (crossR*N_R + crossPhi*N_phi + crossZ*N_Z) / bb^2

    reshape_ = x -> reshape(x, n, m)
    return R_nom, reshape_(bb), reshape_(bp), reshape_(gradpsi_mag), reshape_(gK)
end

"""
    trace_ripple_lines(field, r0_arr, z0_arr, phi0, h, lnx;
                        eps_z=1e-5, renorm_period=:transit, growth_threshold=10.0)

For each flux surface `(r0_arr[j], z0_arr[j])`, trace the nominal field
line together with a poloidally-offset partner started at
`(r0_arr[j], z0_arr[j] + eps_z)`, using `ripple_trace_batch`. The
separation of the two lines gives grad(psi) without integrating a
separate ODE. Every `renorm_period` steps the partner is moved back to
its initial separation if that has changed by more than a factor
`growth_threshold`.

`renorm_period` accepts an `Int`, `:transit` (one full toroidal
transit, `round(field.pi2m/h)*field.mtor` steps -- the default), or
`nothing` (disables renormalization).

Returns `(R, |B|, Bphi, |grad psi|, |grad psi|*kappa_G)`, each
`(n, lnx)`, ready for the bounce integrals.
"""
function trace_ripple_lines(field::RippleField, r0_arr::AbstractVector{<:Real}, z0_arr::AbstractVector{<:Real},
                             phi0::Real, h::Real, lnx::Int;
                             eps_z::Real=1.0e-5,
                             renorm_period::Union{Int,Symbol,Nothing}=:transit,
                             growth_threshold::Real=10.0)
    r0_arr = Float64.(r0_arr); z0_arr = Float64.(z0_arr)
    n = length(r0_arr)
    eps_z = Float64(eps_z)

    if renorm_period === :transit
        nstep_local   = max(1, round(Int, field.pi2m / abs(h)))
        renorm_period = nstep_local * field.mtor
    end

    if renorm_period === nothing || renorm_period >= lnx
        R0_all = vcat(r0_arr, r0_arr)
        Z0_all = vcat(z0_arr, z0_arr .+ eps_z)
        R_all, Z_all, _ = ripple_trace_batch(R0_all, Z0_all, phi0, h, lnx, field; store_traj=true)

        R_nom = [R_all[j, i] for j in 1:n, i in 1:lnx]
        R_off = [R_all[j+n, i] for j in 1:n, i in 1:lnx]
        Z_nom = [Z_all[j, i] for j in 1:n, i in 1:lnx]
        Z_off = [Z_all[j+n, i] for j in 1:n, i in 1:lnx]
        phi_path = [phi0 + h*i for j in 1:n, i in 1:lnx]
        return _ripple_path_from_RZ(field, R_nom, Z_nom, R_off, Z_off, phi_path)
    end

    R_nom_chunks = Matrix{Float64}[]; Z_nom_chunks = Matrix{Float64}[]
    R_off_chunks = Matrix{Float64}[]; Z_off_chunks = Matrix{Float64}[]
    R_cur, Z_cur = copy(r0_arr), copy(z0_arr)
    R_off_cur = copy(r0_arr)
    Z_off_cur = z0_arr .+ eps_z
    steps_done = 0

    while steps_done < lnx
        chunk = min(renorm_period, lnx - steps_done)
        R0_all = vcat(R_cur, R_off_cur)
        Z0_all = vcat(Z_cur, Z_off_cur)
        # Same literal phi0 every chunk (see docstring).
        R_all, Z_all, _ = ripple_trace_batch(R0_all, Z0_all, phi0, h, chunk, field; store_traj=true)

        R_nom_c = [R_all[j, i]   for j in 1:n, i in 1:chunk]
        R_off_c = [R_all[j+n, i] for j in 1:n, i in 1:chunk]
        Z_nom_c = [Z_all[j, i]   for j in 1:n, i in 1:chunk]
        Z_off_c = [Z_all[j+n, i] for j in 1:n, i in 1:chunk]
        push!(R_nom_chunks, R_nom_c); push!(Z_nom_chunks, Z_nom_c)
        push!(R_off_chunks, R_off_c); push!(Z_off_chunks, Z_off_c)

        R_cur = R_nom_c[:, end]; Z_cur = Z_nom_c[:, end]
        dR = R_off_c[:, end] .- R_cur
        dZ = Z_off_c[:, end] .- Z_cur
        dmag = sqrt.(dR.^2 .+ dZ.^2)

        ratio = dmag ./ eps_z
        rescale_needed = (ratio .> growth_threshold) .| (ratio .< 1.0/growth_threshold)
        scale = ifelse.(rescale_needed .& (dmag .> 0), eps_z ./ ifelse.(dmag .> 0, dmag, 1.0), 1.0)
        R_off_cur = R_cur .+ dR .* scale
        Z_off_cur = Z_cur .+ dZ .* scale

        steps_done += chunk
    end

    R_nom = hcat(R_nom_chunks...); Z_nom = hcat(Z_nom_chunks...)
    R_off = hcat(R_off_chunks...); Z_off = hcat(Z_off_chunks...)

    phi_chunk_template = [phi0 + h*i for i in 1:renorm_period]
    n_full = length(R_nom_chunks) - 1
    phi_path_1d = vcat((phi_chunk_template for _ in 1:n_full)...,
                        phi_chunk_template[1:size(R_nom_chunks[end], 2)])
    phi_path = repeat(reshape(phi_path_1d, 1, :), n, 1)

    return _ripple_path_from_RZ(field, R_nom, Z_nom, R_off, Z_off, phi_path)
end

# ══════════════════════════════════════════════════════════════════════
# 4.  Bounce integrals Hhat_j, Ihat_j  and  b'-grid well sum
# ══════════════════════════════════════════════════════════════════════

"""Linear-interpolated arc length where B crosses threshold Bc."""
@inline function _crossing_s(B_a::Float64, B_b::Float64, s_a::Float64, s_b::Float64, Bc::Float64)
    t = (Bc - B_a) / (B_b - B_a)
    return s_a + t * (s_b - s_a)
end

"""
Hhat_j, Ihat_j for one trapped-particle well `[s_left, s_right]`
[NKKH99 Eqs. 30-31], via direct trapezoidal integration over the raw
traced samples within the well (indices `i0..i1`, 1-based inclusive),
padded with exact zeros at the analytic turning points `s_left,
s_right`. Using the raw samples keeps wide, multiply-trapped wells
resolved.
"""
function _well_integrals(s_left::Float64, s_right::Float64, s_arr::Vector{Float64}, B_arr::Vector{Float64},
                          gK_arr::Vector{Float64}, Bc::Float64, B0::Float64, bprime::Float64,
                          i0::Int, i1::Int, n_quad::Int)
    idx = i0:i1
    s_i = s_arr[idx]; B_i = B_arr[idx]; gK_i = gK_arr[idx]

    if length(idx) < n_quad && length(idx) > 1
        s_use  = collect(range(s_left, s_right, length=n_quad))
        B_use  = _interp(s_use, s_i, B_i)
        gK_use = _interp(s_use, s_i, gK_i)
    else
        s_use, B_use, gK_use = s_i, B_i, gK_i
    end

    arg = max.(Bc .- B_use, 0.0)
    integrand_I = @. (1.0/B_use) * sqrt(arg/Bc)
    integrand_H = @. (1.0/(bprime*B_use)) * sqrt(arg/B0) * (4.0*B0/B_use - 1.0/bprime) * gK_use

    s_pad = vcat(s_left, s_use, s_right)
    I_pad = vcat(0.0, integrand_I, 0.0)
    H_pad = vcat(0.0, integrand_H, 0.0)

    return _trapz(H_pad, s_pad), _trapz(I_pad, s_pad)
end

"""1D linear interpolation, `xp` assumed monotonically increasing."""
function _interp(x::Vector{Float64}, xp::Vector{Float64}, fp::Vector{Float64})
    out = similar(x)
    for (k, xv) in enumerate(x)
        if xv <= xp[1]
            out[k] = fp[1]
        elseif xv >= xp[end]
            out[k] = fp[end]
        else
            j = searchsortedlast(xp, xv)
            j = clamp(j, 1, length(xp)-1)
            t = (xv - xp[j]) / (xp[j+1] - xp[j])
            out[k] = fp[j] + t*(fp[j+1] - fp[j])
        end
    end
    return out
end

"""Trapezoidal rule."""
function _trapz(y::Vector{Float64}, x::Vector{Float64})
    s = 0.0
    for i in 1:length(x)-1
        s += 0.5*(y[i]+y[i+1])*(x[i+1]-x[i])
    end
    return s
end

"""
Sum_j Hhat_j^2 / Ihat_j over all wells at threshold `Bc = bprime*B0`
[NKKH99 Eq. 29]. Contiguous runs of `B(s) < Bc` are found directly --
automatically merges adjacent ripple wells into a single "multiply
trapped" well whenever the connecting local maximum also drops below
Bc, per NKKH99 Sec. II A.
"""
function _b_node_contrib(bprime::Float64, s_arr::Vector{Float64}, B_arr::Vector{Float64},
                          gK_arr::Vector{Float64}, B0::Float64, n_quad::Int)
    Bc = bprime * B0
    mask = B_arr .< Bc
    any(mask) || return 0.0

    idx = findall(mask)
    breaks = findall(diff(idx) .> 1)
    starts = vcat(idx[1], idx[breaks .+ 1])
    ends   = vcat(idx[breaks], idx[end])

    N = length(B_arr)
    total = 0.0
    for (i0, i1) in zip(starts, ends)
        (i0 == 1 || i1 == N) && continue   # truncation artifact at the trace boundary
        s_left  = _crossing_s(B_arr[i0-1], B_arr[i0],   s_arr[i0-1], s_arr[i0],   Bc)
        s_right = _crossing_s(B_arr[i1],   B_arr[i1+1], s_arr[i1],   s_arr[i1+1], Bc)
        Hj, Ij = _well_integrals(s_left, s_right, s_arr, B_arr, gK_arr, Bc, B0, bprime, i0, i1, n_quad)
        Ij > 0 && (total += Hj^2 / Ij)
    end
    return total
end

# ══════════════════════════════════════════════════════════════════════
# 5.  Public entry points
# ══════════════════════════════════════════════════════════════════════

"""
    eff_ripple_profile(field, raxis, zaxis, r0_arr, z0_arr, phi0=0.0;
                        nstep=128, nperiods=100, nb=100, n_quad=24,
                        R0=nothing, eps_z=1e-5)

Nemov epsilon_eff^(3/2) [NKKH99 Eq. 29] for a batch of flux surfaces,
each identified by its starting point `(r0_arr[j], z0_arr[j])` at
toroidal angle `phi0`, tracing one field line per surface (plus its
poloidally-offset partner, see `trace_ripple_lines`) over `nperiods`
field periods.

`R0`: major radius used in the `(pi*R0^2)/(8*sqrt(2))` prefactor
("the big radius of the geometrical axis", NKKH99). Defaults to `raxis`.
"""
function eff_ripple_profile(field::RippleField, raxis::Real, zaxis::Real,
                             r0_arr::AbstractVector{<:Real}, z0_arr::AbstractVector{<:Real},
                             phi0::Real=0.0; nstep::Int=128, nperiods::Int=100,
                             nb::Int=100, n_quad::Int=24, R0=nothing, eps_z::Real=1.0e-5)
    h   = field.pi2m / nstep
    lnx = nstep * field.mtor * nperiods
    R0_ = R0 === nothing ? Float64(raxis) : Float64(R0)

    R_t, B_t, Bp_t, gradpsi_t, gK_t = trace_ripple_lines(field, r0_arr, z0_arr, phi0, h, lnx; eps_z=eps_z)

    _, _, _, B0_ref = bval(field, raxis, zaxis, phi0)

    r0_arr = Float64.(r0_arr); z0_arr = Float64.(z0_arr)
    n = length(r0_arr)
    eps_eff32 = zeros(n)

    for j in 1:n
        Bj = @view B_t[j, :]; Bpj = @view Bp_t[j, :]
        Rj = @view R_t[j, :]; gradpsij = @view gradpsi_t[j, :]; gKj = @view gK_t[j, :]

        dl = @. Bj * Rj * abs(h) / max(abs(Bpj), 1e-6)
        s  = vcat(0.0, cumsum(dl)[1:end-1])

        I1 = sum(dl ./ Bj)
        I2 = sum(dl ./ Bj .* gradpsij)

        Bmin_abs, Bmax_abs = extrema(Bj)
        bgrid = collect(range(Bmin_abs/B0_ref, Bmax_abs/B0_ref, length=nb))
        integrand_b = [_b_node_contrib(b, s, collect(Bj), collect(gKj), B0_ref, n_quad) for b in bgrid]
        b_integral = _trapz(integrand_b, bgrid)

        eps_eff32[j] = (pi * R0_^2) / (8.0*sqrt(2.0)) * I1 / I2^2 * b_integral
    end

    return eps_eff32
end

"""
    eff_ripple_run(mag_file, extcur; badjust=1.0, rax0=1.0, zax0=0.0,
                    mr=40, drflx=0.003, pstart=0.0, nstep=128, nperiods=100,
                    nb=100, nquad=24, out_file="eff_ripple.dat", bmax=10.0)

Standalone pipeline: read the mgrid field, find the magnetic axis, and
compute the epsilon_eff^(3/2) radial profile. Fully self-contained.

`bmax`: `RippleField`'s `|B|` clipping cap [T] (default 10.0). Field-line
*shape* is insensitive to this clip (it rescales all three components
by the same factor), but eps_eff depends on the absolute `|B|`
variation along the line, so `bmax` must exceed the true on-axis/peak
field for the configuration being evaluated, or ripple silently comes
out wrong (e.g. LHD's real on-axis field is ~5.94 T, above even this
10.0 T default -- use `bmax=20.0` or similar there).

Output columns: js, r0 [m], eps_eff^(3/2).
"""
function eff_ripple_run(mag_file::AbstractString, extcur::AbstractVector{<:Real};
                         badjust::Real=1.0, rax0::Real=1.0, zax0::Real=0.0,
                         mr::Int=40, drflx::Real=0.003, pstart::Real=0.0,
                         nstep::Int=128, nperiods::Int=100, nb::Int=100, nquad::Int=24,
                         out_file::AbstractString="eff_ripple.dat", bmax::Real=10.0)
    t0 = time()
    println("\n  MagTrace  —  EFFECTIVE RIPPLE  (Nemov eps_eff^3/2)\n")

    nr, nz, nph, mtor, rmin, rmax, zmin, zmax, BR, BP, BZ = read_mgrid_nc(mag_file, extcur, badjust)
    field = RippleField(nr, nz, nph, mtor, rmin, rmax, zmin, zmax, BR, BP, BZ; bmax=Float64(bmax))

    phi0 = field.pi2m * pstart
    raxis, zaxis = find_ripple_axis(rax0, zax0, phi0, field)

    r0_arr = raxis .+ drflx .* (1:mr)
    z0_arr = fill(zaxis, mr)

    tb = time()
    eps_eff32 = eff_ripple_profile(field, raxis, zaxis, r0_arr, z0_arr, phi0;
                                    nstep=nstep, nperiods=nperiods, nb=nb, n_quad=nquad)
    @printf("  [ripple evaluation: %.1f s]\n\n", time() - tb)

    @printf("  %4s  %10s  %14s\n", "js", "r0 [m]", "eff_eff^3/2")
    println("  ", "─"^34)
    open(out_file, "w") do f
        @printf(f, "%4s  %12s  %14s\n", "js", "r0[m]", "eps_eff^3/2")
        for j in 1:mr
            @printf("  %4d  %10.5f  %14.6E\n", j, r0_arr[j], eps_eff32[j])
            @printf(f, "%4d  %12.5E  %14.6E\n", j, r0_arr[j], eps_eff32[j])
        end
    end
    println("\n  Effective ripple profile saved -> ", out_file)

    elapsed = time() - t0
    @printf("\n  Wall time: %.0f s  (%.1f min)\n\n", elapsed, elapsed/60)
    return r0_arr, eps_eff32
end

end # module
