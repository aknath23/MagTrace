module VaccumGuidingCenter

# Guiding-center particle tracing in a vacuum field, with an 8-stage RK6
# (Runge-Kutta-Huta) stepper and Akima field interpolation (numerics.jl).
#
# The state of each particle is (R, phi, Z, v_par). The magnetic moment
# mu = m*v_perp^2/(2B) is computed from the initial condition and held fixed:
#
#   dX/dt     = v_par*b_hat + (m/(qB^2))(v_par^2 + v_perp^2/2)(b_hat x grad B)
#   dv_par/dt = -(mu/m)(b_hat . grad B)
#   v_perp^2  = 2*mu*B/m
#
# These equations assume curl B = 0, so they hold for vacuum fields only.
#
# (R, phi, Z, v_par) are not canonical variables, so the energy drifts slowly
# over long traces and the drift does not vanish as dt -> 0. `renorm_period`
# limits it by resetting v_par to the initial energy at regular intervals; it
# does not correct the orbit itself.

using Printf
using Base.Threads
using StaticArrays
using ForwardDiff
using OffsetArrays
using NCDatasets
using MagTrace: MagField, bval_batch

include("numerics.jl")
include("lcfs_wall.jl")

export GCField, trace_particles_batch, init_particles, trace_particles,
       classify_particles, report_classification, SPECIES,
       LCFSWall, is_outside_lcfs

const ELEMENTARY_CHARGE = 1.602176634e-19    # C, exact (2019 SI redefinition)
const PROTON_MASS       = 1.67262192369e-27  # kg, CODATA 2018
const JOULE_PER_EV      = ELEMENTARY_CHARGE

# Mass [proton masses] / charge [elementary charges] for common species, so
# callers can pass e.g. species="alpha" instead of looking up m,q by hand.
const SPECIES = Dict(
    "proton"   => (m=1.0, q=1.0),
    "deuteron" => (m=2.0, q=1.0),
    "triton"   => (m=3.0, q=1.0),
    "alpha"    => (m=4.0, q=2.0),
)

"""m/q, if given explicitly, always win; otherwise look up `species`."""
function resolve_species(species::AbstractString, m, q)
    if m !== nothing && q !== nothing
        return m, q
    end
    haskey(SPECIES, species) || error(
        "Unknown species $(repr(species)); choose from $(collect(keys(SPECIES))) " *
        "or pass m and q explicitly.")
    entry = SPECIES[species]
    return (m === nothing ? entry.m : m), (q === nothing ? entry.q : q)
end

# ══════════════════════════════════════════════════════════════════════════
# 1.  GCField — Akima-interpolated field for guiding-center integration
# ══════════════════════════════════════════════════════════════════════════

"""
    GCField(field::MagField)

Builds the Akima nodal-slope state (once) for BR/BP/BZ from an existing
`MagField`'s raw ghost-padded arrays, for use by `trace_particles_batch`.
Note: `init_particles` computes the initial mu with the trilinear
interpolation of `MagField`; the integration itself uses this Akima field.
"""
struct GCField
    mtor::Int
    rmin::Float64; rmax::Float64
    zmin::Float64; zmax::Float64
    pi2m::Float64
    dr_i::Float64; dz_i::Float64; dp_i::Float64
    nr::Int; nz::Int; nph1::Int
    akima_BR::AkimaField
    akima_BP::AkimaField
    akima_BZ::AkimaField
end

function GCField(field::MagField)
    nph = field.nph1 - 1   # drop the ghost plane; Akima builds its own periodic wrap
    spacings = (1.0/field.dr_i, 1.0/field.dz_i, 1.0/field.dp_i)
    aBR = prepare_akima(field.BR[:, :, 1:nph], spacings; periodic_axes=(3,))
    aBP = prepare_akima(field.BP[:, :, 1:nph], spacings; periodic_axes=(3,))
    aBZ = prepare_akima(field.BZ[:, :, 1:nph], spacings; periodic_axes=(3,))
    return GCField(field.mtor, field.rmin, field.rmax, field.zmin, field.zmax, field.pi2m,
                    field.dr_i, field.dz_i, field.dp_i, field.nr, field.nz, field.nph1,
                    aBR, aBP, aBZ)
end

@inline function continuous_idx(gc::GCField, R::Float64, Z::Float64, phi::Float64)
    phi_f = mod(phi, gc.pi2m)
    ir = clamp((R - gc.rmin) * gc.dr_i, 0.0, gc.nr - 2 - 1e-9)
    iz = clamp((Z - gc.zmin) * gc.dz_i, 0.0, gc.nz - 2 - 1e-9)
    ip = clamp(phi_f * gc.dp_i, 0.0, gc.nph1 - 2 - 1e-9)
    return ir, iz, ip
end

"""|B| only (gradients discarded) -- used for the initial-energy and
renormalization checks, not the per-step RHS."""
@inline function field_value(gc::GCField, R::Float64, phi::Float64, Z::Float64)
    ir, iz, ip = continuous_idx(gc, R, Z, phi)
    br, _, _, _ = akima_val_grad(gc.akima_BR, ir, iz, ip, gc.dr_i, gc.dz_i, gc.dp_i)
    bp, _, _, _ = akima_val_grad(gc.akima_BP, ir, iz, ip, gc.dr_i, gc.dz_i, gc.dp_i)
    bz, _, _, _ = akima_val_grad(gc.akima_BZ, ir, iz, ip, gc.dr_i, gc.dz_i, gc.dp_i)
    return sqrt(br^2 + bp^2 + bz^2)
end

"""Guiding-center ODE RHS: dR/dt, dphi/dt, dZ/dt, dv_par/dt."""
@inline function gc_rhs(gc::GCField, R::Float64, phi::Float64, Z::Float64, vpar::Float64,
                         m::Float64, q::Float64, mu::Float64)
    ir, iz, ip = continuous_idx(gc, R, Z, phi)
    br, dbr_dR, dbr_dp, dbr_dZ = akima_val_grad(gc.akima_BR, ir, iz, ip, gc.dr_i, gc.dz_i, gc.dp_i)
    bp, dbp_dR, dbp_dp, dbp_dZ = akima_val_grad(gc.akima_BP, ir, iz, ip, gc.dr_i, gc.dz_i, gc.dp_i)
    bz, dbz_dR, dbz_dp, dbz_dZ = akima_val_grad(gc.akima_BZ, ir, iz, ip, gc.dr_i, gc.dz_i, gc.dp_i)

    modB = sqrt(br^2 + bp^2 + bz^2)
    bhat_R = br / modB
    bhat_P = bp / modB
    bhat_Z = bz / modB

    # grad(|B|), physical (R,phi,Z) components -- chain rule from B.dB/dx
    dB_dR = (br*dbr_dR + bp*dbp_dR + bz*dbz_dR) / modB
    dB_dp = (br*dbr_dp + bp*dbp_dp + bz*dbz_dp) / modB
    dB_dZ = (br*dbr_dZ + bp*dbp_dZ + bz*dbz_dZ) / modB
    gB_R, gB_P, gB_Z = dB_dR, dB_dp / R, dB_dZ

    vperp2 = 2.0 * mu * modB / m

    # b_hat x grad(B), treating (R,phi,Z) as a right-handed Cartesian-like basis
    cross_R = bhat_P*gB_Z - bhat_Z*gB_P
    cross_P = bhat_Z*gB_R - bhat_R*gB_Z
    cross_Z = bhat_R*gB_P - bhat_P*gB_R

    coeff = (m / (q * modB^2)) * (vpar^2 + 0.5*vperp2)

    dRdt  = vpar*bhat_R + coeff*cross_R
    v_phi = vpar*bhat_P + coeff*cross_P   # physical velocity, R*dphi/dt
    dZdt  = vpar*bhat_Z + coeff*cross_Z
    dphidt = v_phi / R

    dot_b_gradB = bhat_R*gB_R + bhat_P*gB_P + bhat_Z*gB_Z
    dvpardt = -(mu / m) * dot_b_gradB

    return dRdt, dphidt, dZdt, dvpardt
end

# ══════════════════════════════════════════════════════════════════════════
# 2.  trace_particles_batch — low-level entry point
# ══════════════════════════════════════════════════════════════════════════

"""
    trace_particles_batch(R0, phi0, Z0, vpar0, m, q, mu, dt, nsteps, gc;
                           store_traj=true, renorm_period=nothing)

Integrate `length(R0)` guiding centers simultaneously (RK6 + Akima), one
particle per thread.

`m, q, mu` are per-particle arrays: mass [kg], charge [C], and magnetic
moment m*v_perp^2/(2B) [J/T] -- held fixed for the whole trace (mu
conservation is the guiding-center approximation).

`renorm_period`, if given, snaps v_parallel back onto the exact-energy
shell (computed from each particle's own initial state) at its current
position every `renorm_period` steps -- bounds the secular energy drift
described at the top of this file without correcting orbit-shape
truncation error. `nothing` (default) disables it. If a checkpoint lands
with the local mu*B already exceeding the particle's conserved energy
(possible within one step of a genuine mirror point), the correction is
skipped for that checkpoint rather than forcing v_parallel to exactly
0 -- clamping there would inject a hard, unphysical discontinuity right
at the most sensitive point of a marginally-trapped orbit.

`wall`, if given (an `LCFSWall`), adds a VMEC-LCFS-based (optionally
scaled) loss check alongside the box-exit test below -- a particle is
lost if it leaves the vacuum mgrid box OR crosses `wall`. `nothing`
(default) uses the box-exit test alone.

Returns `(R, phi, Z, vpar, counts, trapped)`. With `store_traj=true`,
`R/phi/Z/vpar` are OffsetArrays of shape `(n, 0:nsteps)`; otherwise plain
`Vector{Float64}` final states. `counts[j]` is the valid step count for
particle `j` (== nsteps if never lost). `trapped[j]` is true iff
v_parallel ever flipped sign relative to its initial value while the
particle was still confined (a mirror/bounce event), matching OFIT3D's
`y(4)*vpar0 < 0` test.
"""
function trace_particles_batch(R0::AbstractVector{<:Real}, phi0::AbstractVector{<:Real},
                                Z0::AbstractVector{<:Real}, vpar0::AbstractVector{<:Real},
                                m::AbstractVector{<:Real}, q::AbstractVector{<:Real},
                                mu::AbstractVector{<:Real}, dt::Real, nsteps::Int, gc::GCField;
                                store_traj::Bool=true, renorm_period::Union{Int,Nothing}=nothing,
                                wall::Union{LCFSWall,Nothing}=nothing)
    n = length(R0)
    dt_ = Float64(dt)
    counts = fill(nsteps, n)
    trapped = falses(n)

    if store_traj
        R  = OffsetArray(zeros(Float64, n, nsteps + 1), 1:n, 0:nsteps)
        Ph = OffsetArray(zeros(Float64, n, nsteps + 1), 1:n, 0:nsteps)
        Z  = OffsetArray(zeros(Float64, n, nsteps + 1), 1:n, 0:nsteps)
        V  = OffsetArray(zeros(Float64, n, nsteps + 1), 1:n, 0:nsteps)

        Threads.@threads for j in 1:n
            r = Float64(R0[j]); p = Float64(phi0[j]); z = Float64(Z0[j]); v = Float64(vpar0[j])
            mj = Float64(m[j]); qj = Float64(q[j]); muj = Float64(mu[j])
            R[j, 0] = r; Ph[j, 0] = p; Z[j, 0] = z; V[j, 0] = v

            E0 = 0.5*mj*v^2 + muj*field_value(gc, r, p, z)
            v0sign = v
            trap = false

            for i in 1:nsteps
                rhs = (RR, PP, ZZ, VV) -> gc_rhs(gc, RR, PP, ZZ, VV, mj, qj, muj)
                rn, pn, zn, vn = rk6_step(rhs, dt_, r, p, z, v)
                box_exit = rn < gc.rmin || rn > gc.rmax || zn < gc.zmin || zn > gc.zmax
                wall_exit = wall !== nothing && is_outside_lcfs(wall, rn, zn, pn)
                if box_exit || wall_exit
                    counts[j] = i
                    for k in i:nsteps
                        R[j, k] = r; Ph[j, k] = p; Z[j, k] = z; V[j, k] = v   # freeze at last valid position
                    end
                    break
                end
                r, p, z, v = rn, pn, zn, vn
                (v * v0sign < 0.0) && (trap = true)
                if renorm_period !== nothing && (i % renorm_period == 0)
                    B = field_value(gc, r, p, z)
                    margin = E0 - muj*B
                    if margin > 0.0
                        v = sign(v) * sqrt(2.0*margin/mj)
                    end
                end
                R[j, i] = r; Ph[j, i] = p; Z[j, i] = z; V[j, i] = v
            end
            trapped[j] = trap
        end
        return R, Ph, Z, V, counts, trapped
    else
        Rf = Float64.(collect(R0)); Pf = Float64.(collect(phi0))
        Zf = Float64.(collect(Z0)); Vf = Float64.(collect(vpar0))

        Threads.@threads for j in 1:n
            r = Rf[j]; p = Pf[j]; z = Zf[j]; v = Vf[j]
            mj = Float64(m[j]); qj = Float64(q[j]); muj = Float64(mu[j])

            E0 = 0.5*mj*v^2 + muj*field_value(gc, r, p, z)
            v0sign = v
            trap = false

            for i in 1:nsteps
                rhs = (RR, PP, ZZ, VV) -> gc_rhs(gc, RR, PP, ZZ, VV, mj, qj, muj)
                rn, pn, zn, vn = rk6_step(rhs, dt_, r, p, z, v)
                box_exit = rn < gc.rmin || rn > gc.rmax || zn < gc.zmin || zn > gc.zmax
                wall_exit = wall !== nothing && is_outside_lcfs(wall, rn, zn, pn)
                if box_exit || wall_exit
                    counts[j] = i
                    break
                end
                r, p, z, v = rn, pn, zn, vn
                (v * v0sign < 0.0) && (trap = true)
                if renorm_period !== nothing && (i % renorm_period == 0)
                    B = field_value(gc, r, p, z)
                    margin = E0 - muj*B
                    if margin > 0.0
                        v = sign(v) * sqrt(2.0*margin/mj)
                    end
                end
            end
            Rf[j] = r; Pf[j] = p; Zf[j] = z; Vf[j] = v
            trapped[j] = trap
        end
        return Rf, Pf, Zf, Vf, counts, trapped
    end
end

# ══════════════════════════════════════════════════════════════════════════
# 3.  init_particles — convenience layer: physical inputs → tracer state
# ══════════════════════════════════════════════════════════════════════════

_broadcast_len(x) = x isa AbstractVector ? length(x) : 1
_to_vec(x, n::Int) = x isa AbstractVector ? Float64.(x) : fill(Float64(x), n)

"""
    init_particles(R0, phi0, Z0, xi0, E, field; species="proton", m=nothing, q=nothing)

Convert physically meaningful particle parameters into the state
`trace_particles_batch` needs.

`R0, phi0, Z0` : initial guiding-center position [m, rad, m]
`xi0`          : initial pitch, xi0 = vpar/v, in [-1,1]
`E`            : initial kinetic energy [eV]
`field`        : `MagField` -- used to evaluate |B| at the starting
                 points (via its trilinear `bval_batch`) for mu.
`species`      : key into `SPECIES` ("proton","deuteron","triton","alpha")
                 giving default m,q; ignored if both `m` and `q` given.
`m`, `q`       : particle mass [proton masses] / charge [elementary
                 charges], overriding `species` if given.

All of `R0,phi0,Z0,xi0,E,m,q` may be scalars or vectors (broadcast to a
common length).

Returns `(R0, phi0, Z0, vpar0, m_kg, q_C, mu)`, ready to pass directly to
`trace_particles_batch`.
"""
function init_particles(R0, phi0, Z0, xi0, E, field::MagField;
                         species::AbstractString="proton", m=nothing, q=nothing)
    mval, qval = resolve_species(species, m, q)
    n = maximum(_broadcast_len.((R0, phi0, Z0, xi0, E, mval, qval)))

    R0v   = _to_vec(R0, n);   phi0v = _to_vec(phi0, n)
    Z0v   = _to_vec(Z0, n);   xi0v  = _to_vec(xi0, n)
    Ev    = _to_vec(E, n);    mv    = _to_vec(mval, n)
    qv    = _to_vec(qval, n)

    m_kg = mv .* PROTON_MASS
    q_C  = qv .* ELEMENTARY_CHARGE
    v0   = sqrt.(2.0 .* Ev .* JOULE_PER_EV ./ m_kg)
    vpar0 = xi0v .* v0
    vperp0_sq = v0 .^ 2 .- vpar0 .^ 2

    br0, bp0, bz0 = bval_batch(field, R0v, Z0v, phi0v)
    B0 = sqrt.(br0 .^ 2 .+ bp0 .^ 2 .+ bz0 .^ 2)
    mu = m_kg .* vperp0_sq ./ (2.0 .* B0)

    return R0v, phi0v, Z0v, vpar0, m_kg, q_C, mu
end

# ══════════════════════════════════════════════════════════════════════════
# 4.  trace_particles — one-call convenience entry point
# ══════════════════════════════════════════════════════════════════════════

"""
    trace_particles(R0, phi0, Z0, xi0, E, field, gc, dt, nsteps;
                     species="proton", m=nothing, q=nothing, store_traj=true,
                     renorm_period=nothing, verbose=true)

Trace guiding centers given physical initial conditions: combines
`init_particles` (energy/pitch → vpar0, mass/charge/mu, using `field`'s
trilinear `bval_batch`) and `trace_particles_batch` (RK6+Akima
integration, using `gc`). See both for parameter details.

`verbose`: if true (default), print each particle's confinement
classification after the trace completes (see `report_classification`).

Returns `(R, phi, Z, vpar, counts, trapped)` — see `trace_particles_batch`.
"""
function trace_particles(R0, phi0, Z0, xi0, E, field::MagField, gc::GCField, dt, nsteps;
                          species::AbstractString="proton", m=nothing, q=nothing,
                          store_traj::Bool=true, renorm_period::Union{Int,Nothing}=nothing,
                          wall::Union{LCFSWall,Nothing}=nothing,
                          verbose::Bool=true)
    R0v, phi0v, Z0v, vpar0, m_kg, q_C, mu = init_particles(
        R0, phi0, Z0, xi0, E, field; species=species, m=m, q=q)
    R, phi, Z, vpar, counts, trapped = trace_particles_batch(
        R0v, phi0v, Z0v, vpar0, m_kg, q_C, mu, dt, nsteps, gc;
        store_traj=store_traj, renorm_period=renorm_period, wall=wall)
    verbose && report_classification(counts, nsteps, trapped)
    return R, phi, Z, vpar, counts, trapped
end

const CLASSIFICATION_LABELS = Dict(
    (false, false) => "untrapped unloss",
    (true,  false) => "trapped unloss",
    (false, true)  => "untrapped loss",
    (true,  true)  => "trapped loss",
)

"""
    classify_particles(counts, nsteps, trapped)

Classify each particle into OFIT3D's four confinement categories. A
particle is "lost" iff `counts[k] < nsteps` (it exited the domain before
completing the full requested trace). Returns a `Vector{String}`.
"""
function classify_particles(counts::AbstractVector{<:Integer}, nsteps::Integer, trapped::AbstractVector{Bool})
    lost = counts .< nsteps
    return [CLASSIFICATION_LABELS[(Bool(t), Bool(l))] for (t, l) in zip(trapped, lost)]
end

"""
    report_classification(counts, nsteps, trapped; names=nothing)

Print each particle's confinement classification and, for more than one
particle, an ensemble summary of confined vs. prompt-loss vs.
trapped-loss counts (matching OFIT3D's multi-particle printout). Returns
the same labels as `classify_particles`.
"""
function report_classification(counts::AbstractVector{<:Integer}, nsteps::Integer,
                                trapped::AbstractVector{Bool}; names=nothing)
    labels = classify_particles(counts, nsteps, trapped)
    n = length(labels)
    names_ = names === nothing ? ["particle $(k-1)" for k in 1:n] : names

    println("\n  Particle classification")
    println("  ", "─"^50)
    for k in 1:n
        @printf("  %14s: %7d/%d steps  ->  %s\n", names_[k], counts[k], nsteps, labels[k])
    end

    if n > 1
        n_untrapped_unloss = count(==("untrapped unloss"), labels)
        n_trapped_unloss   = count(==("trapped unloss"),   labels)
        n_untrapped_loss   = count(==("untrapped loss"),   labels)
        n_trapped_loss     = count(==("trapped loss"),     labels)
        println("\n  Ensemble summary")
        println("  ", "─"^50)
        @printf("  Confined, passing (untrapped unloss) : %d/%d\n", n_untrapped_unloss, n)
        @printf("  Confined, trapped (trapped unloss)   : %d/%d\n", n_trapped_unloss, n)
        @printf("  Prompt loss       (untrapped loss)   : %d/%d\n", n_untrapped_loss, n)
        @printf("  Trapped loss      (trapped loss)     : %d/%d\n", n_trapped_loss, n)
        @printf("  Total lost                           : %d/%d\n", n_untrapped_loss + n_trapped_loss, n)
    end
    println()
    return labels
end

end # module
