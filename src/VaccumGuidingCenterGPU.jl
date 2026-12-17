module VaccumGuidingCenterGPU

# CUDA version of the guiding-center tracer for large ensembles.
#
# EXPERIMENTAL: this module has not been tested. Compare its results with the
# CPU version (VaccumGuidingCenter.trace_particles_batch) before using them.
# It needs CUDA.jl, which is not among the package dependencies.
#
# Only final states are returned, and particles are lost only when they leave
# the mgrid box (no LCFS wall).

using CUDA
using ForwardDiff

include("VaccumGuidingCenter.jl")
using .VaccumGuidingCenter

export GCFieldGPU, trace_particles_batch_gpu, trace_particles_gpu

# ══════════════════════════════════════════════════════════════════════
# 1. GCFieldGPU — GPU-resident Akima field data
# ══════════════════════════════════════════════════════════════════════

"""
    GCFieldGPU(gc::VaccumGuidingCenter.GCField)

Uploads an already-built CPU `GCField`'s Akima nodal-slope arrays (12
arrays: value + 3 slope grids, for each of BR/BP/BZ) to the GPU as
`CuArray`s, plus the grid metadata needed by `continuous_idx`. Build the
CPU `GCField` first (`VaccumGuidingCenter.GCField(field)`), then wrap it with this constructor.
"""
struct GCFieldGPU
    mtor::Int
    rmin::Float64; rmax::Float64
    zmin::Float64; zmax::Float64
    pi2m::Float64
    dr_i::Float64; dz_i::Float64; dp_i::Float64
    nr::Int; nz::Int; nph1::Int

    BR_B::CuArray{Float64,3}; BR_TR::CuArray{Float64,3}; BR_TZ::CuArray{Float64,3}; BR_TP::CuArray{Float64,3}
    BP_B::CuArray{Float64,3}; BP_TR::CuArray{Float64,3}; BP_TZ::CuArray{Float64,3}; BP_TP::CuArray{Float64,3}
    BZ_B::CuArray{Float64,3}; BZ_TR::CuArray{Float64,3}; BZ_TZ::CuArray{Float64,3}; BZ_TP::CuArray{Float64,3}
end

function GCFieldGPU(gc::VaccumGuidingCenter.GCField)
    upload(a::VaccumGuidingCenter.AkimaField) =
        (CuArray(a.B), CuArray(a.TR), CuArray(a.TZ), CuArray(a.TP))

    BR_B, BR_TR, BR_TZ, BR_TP = upload(gc.akima_BR)
    BP_B, BP_TR, BP_TZ, BP_TP = upload(gc.akima_BP)
    BZ_B, BZ_TR, BZ_TZ, BZ_TP = upload(gc.akima_BZ)

    return GCFieldGPU(gc.mtor, gc.rmin, gc.rmax, gc.zmin, gc.zmax, gc.pi2m,
                       gc.dr_i, gc.dz_i, gc.dp_i, gc.nr, gc.nz, gc.nph1,
                       BR_B, BR_TR, BR_TZ, BR_TP,
                       BP_B, BP_TR, BP_TZ, BP_TP,
                       BZ_B, BZ_TR, BZ_TZ, BZ_TP)
end

# ══════════════════════════════════════════════════════════════════════
# 2. Device-side Akima value+gradient -- flat-CuArray form of
#    VaccumGuidingCenter's numerics.jl `akima_val_grad`
# ══════════════════════════════════════════════════════════════════════

"""Continuous fractional grid indices -- device-side transcription of
`VaccumGuidingCenter.continuous_idx` (that version takes a `GCField`,
which isn't a GPU-kernel-safe argument type, hence the duplication)."""
@inline function continuous_idx_gpu(R::Float64, Z::Float64, phi::Float64,
                                     rmin::Float64, zmin::Float64, pi2m::Float64,
                                     dr_i::Float64, dz_i::Float64, dp_i::Float64,
                                     nr::Int, nz::Int, nph1::Int)
    phi_f = mod(phi, pi2m)
    ir = clamp((R - rmin) * dr_i, 0.0, nr - 2 - 1e-9)
    iz = clamp((Z - zmin) * dz_i, 0.0, nz - 2 - 1e-9)
    ip = clamp(phi_f * dp_i, 0.0, nph1 - 2 - 1e-9)
    return ir, iz, ip
end

"""Equivalent of the `value(x)` closure inside
`VaccumGuidingCenter.numerics.akima_val_grad` -- same nested
Hermite-collapse-then-linear-blend composition, de-closured into a plain
function of scalar arguments so it can be called with either plain
`Float64` (for the value) or `ForwardDiff.Dual` (for value+gradient in
one pass) corner data. Keep in sync with that closure if the Akima
math ever changes."""
@inline function akima_value_generic(fr_, fz_, fp_,
        B000, B001, B010, B011, B100, B101, B110, B111,
        TR000, TR001, TR010, TR011, TR100, TR101, TR110, TR111,
        TZ000, TZ001, TZ010, TZ011, TZ100, TZ101, TZ110, TZ111,
        TP000, TP001, TP010, TP011, TP100, TP101, TP110, TP111,
        dr::Float64, dz::Float64, dp::Float64)
    Bc00 = VaccumGuidingCenter.hermite(B000, B001, TP000, TP001, fp_, dp)
    Bc01 = VaccumGuidingCenter.hermite(B010, B011, TP010, TP011, fp_, dp)
    Bc10 = VaccumGuidingCenter.hermite(B100, B101, TP100, TP101, fp_, dp)
    Bc11 = VaccumGuidingCenter.hermite(B110, B111, TP110, TP111, fp_, dp)

    TRc00 = (1.0 - fp_)*TR000 + fp_*TR001
    TRc01 = (1.0 - fp_)*TR010 + fp_*TR011
    TRc10 = (1.0 - fp_)*TR100 + fp_*TR101
    TRc11 = (1.0 - fp_)*TR110 + fp_*TR111

    TZc00 = (1.0 - fp_)*TZ000 + fp_*TZ001
    TZc01 = (1.0 - fp_)*TZ010 + fp_*TZ011
    TZc10 = (1.0 - fp_)*TZ100 + fp_*TZ101
    TZc11 = (1.0 - fp_)*TZ110 + fp_*TZ111

    Br0 = VaccumGuidingCenter.hermite(Bc00, Bc01, TZc00, TZc01, fz_, dz)
    Br1 = VaccumGuidingCenter.hermite(Bc10, Bc11, TZc10, TZc11, fz_, dz)

    TRr0 = (1.0 - fz_)*TRc00 + fz_*TRc01
    TRr1 = (1.0 - fz_)*TRc10 + fz_*TRc11

    return VaccumGuidingCenter.hermite(Br0, Br1, TRr0, TRr1, fr_, dr)
end

"""Device-side value+gradient for one field component. `B,TR,TZ,TP` are
`CuDeviceArray`s (automatically converted from the `CuArray`s in
`GCFieldGPU` when this is called from inside a `@cuda` kernel). Returns
`(val, dval_dR, dval_dphi, dval_dZ)`, same convention as
`VaccumGuidingCenter.numerics.akima_val_grad`."""
@inline function akima_val_grad_gpu(B, TR, TZ, TP,
                                     ir::Float64, iz::Float64, ip::Float64,
                                     dr_i::Float64, dz_i::Float64, dp_i::Float64)
    nph = size(B, 3)

    i0 = floor(Int, ir); fr = ir - i0
    j0 = floor(Int, iz); fz = iz - j0
    k0 = floor(Int, ip); fp = ip - k0
    i1 = i0 + 1; j1 = j0 + 1
    k1 = mod(k0 + 1, nph)

    I0 = i0 + 1; I1 = i1 + 1; J0 = j0 + 1; J1 = j1 + 1; K0 = k0 + 1; K1 = k1 + 1

    @inbounds begin
        B000=B[I0,J0,K0]; B001=B[I0,J0,K1]; B010=B[I0,J1,K0]; B011=B[I0,J1,K1]
        B100=B[I1,J0,K0]; B101=B[I1,J0,K1]; B110=B[I1,J1,K0]; B111=B[I1,J1,K1]

        TR000=TR[I0,J0,K0]; TR001=TR[I0,J0,K1]; TR010=TR[I0,J1,K0]; TR011=TR[I0,J1,K1]
        TR100=TR[I1,J0,K0]; TR101=TR[I1,J0,K1]; TR110=TR[I1,J1,K0]; TR111=TR[I1,J1,K1]

        TZ000=TZ[I0,J0,K0]; TZ001=TZ[I0,J0,K1]; TZ010=TZ[I0,J1,K0]; TZ011=TZ[I0,J1,K1]
        TZ100=TZ[I1,J0,K0]; TZ101=TZ[I1,J0,K1]; TZ110=TZ[I1,J1,K0]; TZ111=TZ[I1,J1,K1]

        TP000=TP[I0,J0,K0]; TP001=TP[I0,J0,K1]; TP010=TP[I0,J1,K0]; TP011=TP[I0,J1,K1]
        TP100=TP[I1,J0,K0]; TP101=TP[I1,J0,K1]; TP110=TP[I1,J1,K0]; TP111=TP[I1,J1,K1]
    end

    dr = 1.0 / dr_i
    dz = 1.0 / dz_i
    dp = 1.0 / dp_i

    # Manually-seeded Duals (3 fixed partials: d/dfr, d/dfz, d/dfp) --
    # allocation-free, GPU-safe stand-in for `ForwardDiff.gradient`.
    frd = ForwardDiff.Dual(fr, 1.0, 0.0, 0.0)
    fzd = ForwardDiff.Dual(fz, 0.0, 1.0, 0.0)
    fpd = ForwardDiff.Dual(fp, 0.0, 0.0, 1.0)

    vald = akima_value_generic(frd, fzd, fpd,
        B000,B001,B010,B011,B100,B101,B110,B111,
        TR000,TR001,TR010,TR011,TR100,TR101,TR110,TR111,
        TZ000,TZ001,TZ010,TZ011,TZ100,TZ101,TZ110,TZ111,
        TP000,TP001,TP010,TP011,TP100,TP101,TP110,TP111,
        dr, dz, dp)

    val = ForwardDiff.value(vald)
    g   = ForwardDiff.partials(vald)   # (dval_dfr, dval_dfz, dval_dfp)

    return val, g[1]*dr_i, g[3]*dp_i, g[2]*dz_i
end

# ══════════════════════════════════════════════════════════════════════
# 3. Device-side field_value / gc_rhs -- flat-CuArray transcription of
#    VaccumGuidingCenter's `field_value` / `gc_rhs`
# ══════════════════════════════════════════════════════════════════════

@inline function field_value_gpu(BR_B,BR_TR,BR_TZ,BR_TP, BP_B,BP_TR,BP_TZ,BP_TP, BZ_B,BZ_TR,BZ_TZ,BZ_TP,
                                  R::Float64, Z::Float64, phi::Float64,
                                  rmin::Float64, zmin::Float64, pi2m::Float64,
                                  dr_i::Float64, dz_i::Float64, dp_i::Float64,
                                  nr::Int, nz::Int, nph1::Int)
    ir, iz, ip = continuous_idx_gpu(R, Z, phi, rmin, zmin, pi2m, dr_i, dz_i, dp_i, nr, nz, nph1)
    br, _, _, _ = akima_val_grad_gpu(BR_B, BR_TR, BR_TZ, BR_TP, ir, iz, ip, dr_i, dz_i, dp_i)
    bp, _, _, _ = akima_val_grad_gpu(BP_B, BP_TR, BP_TZ, BP_TP, ir, iz, ip, dr_i, dz_i, dp_i)
    bz, _, _, _ = akima_val_grad_gpu(BZ_B, BZ_TR, BZ_TZ, BZ_TP, ir, iz, ip, dr_i, dz_i, dp_i)
    return sqrt(br^2 + bp^2 + bz^2)
end

"""Device-side guiding-center RHS -- identical math to
`VaccumGuidingCenter.gc_rhs`, just threaded through flat CuArray
arguments instead of a `GCField` struct."""
@inline function gc_rhs_gpu(BR_B,BR_TR,BR_TZ,BR_TP, BP_B,BP_TR,BP_TZ,BP_TP, BZ_B,BZ_TR,BZ_TZ,BZ_TP,
                             R::Float64, phi::Float64, Z::Float64, vpar::Float64,
                             m::Float64, q::Float64, mu::Float64,
                             rmin::Float64, zmin::Float64, pi2m::Float64,
                             dr_i::Float64, dz_i::Float64, dp_i::Float64,
                             nr::Int, nz::Int, nph1::Int)
    ir, iz, ip = continuous_idx_gpu(R, Z, phi, rmin, zmin, pi2m, dr_i, dz_i, dp_i, nr, nz, nph1)
    br, dbr_dR, dbr_dp, dbr_dZ = akima_val_grad_gpu(BR_B, BR_TR, BR_TZ, BR_TP, ir, iz, ip, dr_i, dz_i, dp_i)
    bp, dbp_dR, dbp_dp, dbp_dZ = akima_val_grad_gpu(BP_B, BP_TR, BP_TZ, BP_TP, ir, iz, ip, dr_i, dz_i, dp_i)
    bz, dbz_dR, dbz_dp, dbz_dZ = akima_val_grad_gpu(BZ_B, BZ_TR, BZ_TZ, BZ_TP, ir, iz, ip, dr_i, dz_i, dp_i)

    modB = sqrt(br^2 + bp^2 + bz^2)
    bhat_R = br / modB
    bhat_P = bp / modB
    bhat_Z = bz / modB

    dB_dR = (br*dbr_dR + bp*dbp_dR + bz*dbz_dR) / modB
    dB_dp = (br*dbr_dp + bp*dbp_dp + bz*dbz_dp) / modB
    dB_dZ = (br*dbr_dZ + bp*dbp_dZ + bz*dbz_dZ) / modB
    gB_R, gB_P, gB_Z = dB_dR, dB_dp / R, dB_dZ

    vperp2 = 2.0 * mu * modB / m

    cross_R = bhat_P*gB_Z - bhat_Z*gB_P
    cross_P = bhat_Z*gB_R - bhat_R*gB_Z
    cross_Z = bhat_R*gB_P - bhat_P*gB_R

    coeff = (m / (q * modB^2)) * (vpar^2 + 0.5*vperp2)

    dRdt  = vpar*bhat_R + coeff*cross_R
    v_phi = vpar*bhat_P + coeff*cross_P
    dZdt  = vpar*bhat_Z + coeff*cross_Z
    dphidt = v_phi / R

    dot_b_gradB = bhat_R*gB_R + bhat_P*gB_P + bhat_Z*gB_Z
    dvpardt = -(mu / m) * dot_b_gradB

    return dRdt, dphidt, dZdt, dvpardt
end

# ══════════════════════════════════════════════════════════════════════
# 4. GPU kernel -- fixed-iteration loop + `alive` mask
# ══════════════════════════════════════════════════════════════════════

function trace_kernel!(
        BR_B,BR_TR,BR_TZ,BR_TP, BP_B,BP_TR,BP_TZ,BP_TP, BZ_B,BZ_TR,BZ_TZ,BZ_TP,
        rmin::Float64, rmax::Float64, zmin::Float64, zmax::Float64, pi2m::Float64,
        dr_i::Float64, dz_i::Float64, dp_i::Float64, nr::Int, nz::Int, nph1::Int,
        R, Phi, Z, Vpar, M, Q, Mu, counts, trapped,
        dt::Float64, nsteps::Int32, renorm_period::Int32)

    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    n = length(R)
    if j > n
        return nothing
    end

    @inbounds begin
        r = R[j]; p = Phi[j]; z = Z[j]; v = Vpar[j]
        mj = M[j]; qj = Q[j]; muj = Mu[j]
    end

    B0 = field_value_gpu(BR_B,BR_TR,BR_TZ,BR_TP, BP_B,BP_TR,BP_TZ,BP_TP, BZ_B,BZ_TR,BZ_TZ,BZ_TP,
                          r, z, p, rmin, zmin, pi2m, dr_i, dz_i, dp_i, nr, nz, nph1)
    E0 = 0.5*mj*v^2 + muj*B0
    v0sign = v
    trap = false
    alive = true
    cnt = nsteps

    for i in Int32(1):nsteps
        if alive
            rhs = (RR, PP, ZZ, VV) -> gc_rhs_gpu(
                BR_B,BR_TR,BR_TZ,BR_TP, BP_B,BP_TR,BP_TZ,BP_TP, BZ_B,BZ_TR,BZ_TZ,BZ_TP,
                RR, PP, ZZ, VV, mj, qj, muj,
                rmin, zmin, pi2m, dr_i, dz_i, dp_i, nr, nz, nph1)
            rn, pn, zn, vn = VaccumGuidingCenter.rk6_step(rhs, dt, r, p, z, v)

            if rn < rmin || rn > rmax || zn < zmin || zn > zmax
                alive = false
                cnt = i   # matches trace_particles_batch's `counts[j] = i` on exit
            else
                r, p, z, v = rn, pn, zn, vn
                if v * v0sign < 0.0
                    trap = true
                end
                if renorm_period > Int32(0) && (i % renorm_period == 0)
                    Bcur = field_value_gpu(BR_B,BR_TR,BR_TZ,BR_TP, BP_B,BP_TR,BP_TZ,BP_TP, BZ_B,BZ_TR,BZ_TZ,BZ_TP,
                                            r, z, p, rmin, zmin, pi2m, dr_i, dz_i, dp_i, nr, nz, nph1)
                    margin = E0 - muj*Bcur
                    if margin > 0.0
                        v = sign(v) * sqrt(2.0*margin/mj)
                    end
                end
            end
        end
    end

    @inbounds begin
        R[j] = r; Phi[j] = p; Z[j] = z; Vpar[j] = v
        counts[j] = cnt
        trapped[j] = trap
    end
    return nothing
end

# ══════════════════════════════════════════════════════════════════════
# 5. Host-side wrappers -- mirror VaccumGuidingCenter's
#    trace_particles_batch / trace_particles signatures
# ══════════════════════════════════════════════════════════════════════

"""
    trace_particles_batch_gpu(R0, phi0, Z0, vpar0, m, q, mu, dt, nsteps, gcgpu::GCFieldGPU;
                               renorm_period=nothing, threads_per_block=256)

GPU (CUDA) equivalent of `VaccumGuidingCenter.trace_particles_batch` with
`store_traj=false` -- final states only. One GPU
thread per particle. Returns `(R, phi, Z, vpar, counts, trapped)` as
plain `Vector`s (downloaded from the GPU), the same shapes/types as the
CPU function's `store_traj=false` path, so `classify_particles` /
`report_classification` work unchanged on the result.

No `wall`/LCFS support -- box-exit only.
"""
function trace_particles_batch_gpu(R0::AbstractVector{<:Real}, phi0::AbstractVector{<:Real},
                                    Z0::AbstractVector{<:Real}, vpar0::AbstractVector{<:Real},
                                    m::AbstractVector{<:Real}, q::AbstractVector{<:Real},
                                    mu::AbstractVector{<:Real}, dt::Real, nsteps::Int, gcgpu::GCFieldGPU;
                                    renorm_period::Union{Int,Nothing}=nothing,
                                    threads_per_block::Int=256)
    n = length(R0)

    R    = CuArray(Float64.(collect(R0)))
    Phi  = CuArray(Float64.(collect(phi0)))
    Z    = CuArray(Float64.(collect(Z0)))
    Vpar = CuArray(Float64.(collect(vpar0)))
    M    = CuArray(Float64.(collect(m)))
    Q    = CuArray(Float64.(collect(q)))
    Mu   = CuArray(Float64.(collect(mu)))
    counts  = CuArray(fill(Int32(nsteps), n))
    trapped = CuArray(zeros(Bool, n))

    rp = renorm_period === nothing ? Int32(0) : Int32(renorm_period)
    blocks = cld(n, threads_per_block)

    @cuda threads=threads_per_block blocks=blocks trace_kernel!(
        gcgpu.BR_B, gcgpu.BR_TR, gcgpu.BR_TZ, gcgpu.BR_TP,
        gcgpu.BP_B, gcgpu.BP_TR, gcgpu.BP_TZ, gcgpu.BP_TP,
        gcgpu.BZ_B, gcgpu.BZ_TR, gcgpu.BZ_TZ, gcgpu.BZ_TP,
        gcgpu.rmin, gcgpu.rmax, gcgpu.zmin, gcgpu.zmax, gcgpu.pi2m,
        gcgpu.dr_i, gcgpu.dz_i, gcgpu.dp_i, gcgpu.nr, gcgpu.nz, gcgpu.nph1,
        R, Phi, Z, Vpar, M, Q, Mu, counts, trapped,
        Float64(dt), Int32(nsteps), rp)

    return Array(R), Array(Phi), Array(Z), Array(Vpar), Array(counts), Array(trapped)
end

"""
    trace_particles_gpu(R0, phi0, Z0, xi0, E, field, gcgpu::GCFieldGPU, dt, nsteps;
                         species="proton", m=nothing, q=nothing,
                         renorm_period=nothing, verbose=true)

GPU equivalent of `VaccumGuidingCenter.trace_particles`: combines the
existing CPU `init_particles` (cheap, small arrays, trilinear `|B|` for
mu -- no need to run this part on GPU) with `trace_particles_batch_gpu`.
"""
function trace_particles_gpu(R0, phi0, Z0, xi0, E, field, gcgpu::GCFieldGPU, dt, nsteps;
                              species::AbstractString="proton", m=nothing, q=nothing,
                              renorm_period::Union{Int,Nothing}=nothing,
                              verbose::Bool=true)
    R0v, phi0v, Z0v, vpar0, m_kg, q_C, mu = VaccumGuidingCenter.init_particles(
        R0, phi0, Z0, xi0, E, field; species=species, m=m, q=q)
    R, phi, Z, vpar, counts, trapped = trace_particles_batch_gpu(
        R0v, phi0v, Z0v, vpar0, m_kg, q_C, mu, dt, nsteps, gcgpu; renorm_period=renorm_period)
    verbose && VaccumGuidingCenter.report_classification(counts, nsteps, trapped)
    return R, phi, Z, vpar, counts, trapped
end

end # module
