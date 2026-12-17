
# ══════════════════════════════════════════════════════════════════════
# 1. RK6 — 8-stage, 6th-order Runge-Kutta-Huta (Sarafyan 1972)
# ══════════════════════════════════════════════════════════════════════

"""
    rk6_step(rhs, dt, R, phi, Z, vpar)

One fixed-step RK6 (Runge-Kutta-Huta) step for the 4-state guiding-center
ODE. `rhs(R,phi,Z,vpar) -> (dR,dphi,dZ,dvpar)`.

The coefficients c01..c27 are those of OFIT3D's rkg6.f90.
"""
@inline function rk6_step(rhs, dt::Float64, R0::Float64, P0::Float64, Z0::Float64, V0::Float64)
    c01 = dt * (1.0 / 9.0)
    c02 = dt * 0.04166666666666667
    c03 = dt * 0.125
    c04 = dt * (1.0 / 6.0)
    c05 = dt * 0.5
    c06 = dt * 0.6666666666666667
    c08 = dt * 0.375
    c09 = dt * 1.333333333333333
    c10 = dt * 3.333333333333333
    c11 = dt * 7.0
    c12 = dt * 9.666666666666667
    c13 = dt * 15.33333333333333
    c14 = dt * 0.6111111111111111
    c15 = dt * 1.166666666666667
    c16 = dt * 1.375
    c18 = dt * 0.4390243902439024
    c19 = dt * 0.8780487804878049
    c20 = dt * 1.304878048780488
    c21 = dt * 2.097560975609756
    c22 = dt * 2.963414634146341
    c23 = dt * 4.317073170731707
    c24 = dt * 0.03214285714285714
    c25 = dt * 0.04880952380952381
    c26 = dt * 0.2571428571428571
    c27 = dt * 0.3238095238095238

    k1R, k1P, k1Z, k1V = rhs(R0, P0, Z0, V0)

    k2R, k2P, k2Z, k2V = rhs(R0 + c01*k1R, P0 + c01*k1P, Z0 + c01*k1Z, V0 + c01*k1V)

    k3R, k3P, k3Z, k3V = rhs(R0 + c02*k1R + c03*k2R, P0 + c02*k1P + c03*k2P,
                              Z0 + c02*k1Z + c03*k2Z, V0 + c02*k1V + c03*k2V)

    k4R, k4P, k4Z, k4V = rhs(R0 + c04*k1R - c05*k2R + c06*k3R, P0 + c04*k1P - c05*k2P + c06*k3P,
                              Z0 + c04*k1Z - c05*k2Z + c06*k3Z, V0 + c04*k1V - c05*k2V + c06*k3V)

    k5R, k5P, k5Z, k5V = rhs(R0 + c03*k1R + c08*k4R, P0 + c03*k1P + c08*k4P,
                              Z0 + c03*k1Z + c08*k4Z, V0 + c03*k1V + c08*k4V)

    k6R, k6P, k6Z, k6V = rhs(R0 - c09*k1R - c11*k2R + c13*k3R - c12*k4R + c10*k5R,
                              P0 - c09*k1P - c11*k2P + c13*k3P - c12*k4P + c10*k5P,
                              Z0 - c09*k1Z - c11*k2Z + c13*k3Z - c12*k4Z + c10*k5Z,
                              V0 - c09*k1V - c11*k2V + c13*k3V - c12*k4V + c10*k5V)

    k7R, k7P, k7Z, k7V = rhs(R0 - c01*k1R + c16*k2R - c15*k3R + c03*k6R + c14*k5R,
                              P0 - c01*k1P + c16*k2P - c15*k3P + c03*k6P + c14*k5P,
                              Z0 - c01*k1Z + c16*k2Z - c15*k3Z + c03*k6Z + c14*k5Z,
                              V0 - c01*k1V + c16*k2V - c15*k3V + c03*k6V + c14*k5V)

    k8R, k8P, k8Z, k8V = rhs(R0 + c20*k1R - c22*k2R + c23*k4R - c21*k5R - c18*k6R + c19*k7R,
                              P0 + c20*k1P - c22*k2P + c23*k4P - c21*k5P - c18*k6P + c19*k7P,
                              Z0 + c20*k1Z - c22*k2Z + c23*k4Z - c21*k5Z - c18*k6Z + c19*k7Z,
                              V0 + c20*k1V - c22*k2V + c23*k4V - c21*k5V - c18*k6V + c19*k7V)

    Rn = R0 + c25*k1R + c26*k3R + c24*k4R + c24*k6R + c26*k7R + c27*k5R + c25*k8R
    Pn = P0 + c25*k1P + c26*k3P + c24*k4P + c24*k6P + c26*k7P + c27*k5P + c25*k8P
    Zn = Z0 + c25*k1Z + c26*k3Z + c24*k4Z + c24*k6Z + c26*k7Z + c27*k5Z + c25*k8Z
    Vn = V0 + c25*k1V + c26*k3V + c24*k4V + c24*k6V + c26*k7V + c27*k5V + c25*k8V

    return Rn, Pn, Zn, Vn
end

# ══════════════════════════════════════════════════════════════════════
# 2. Akima nodal-slope preprocessing (once per field component)
# ══════════════════════════════════════════════════════════════════════

"""Ghost-pad a (target-axis-first) 3D array by 2 points on each side of
axis 1: periodic wraparound, or linear extrapolation of the end secant."""
function pad_front_axis(Bf::Array{Float64,3}, periodic::Bool)
    if periodic
        left  = Bf[end-1:end, :, :]
        right = Bf[1:2, :, :]
    else
        b0    = Bf[1:1, :, :];     b1    = Bf[2:2, :, :]
        bend  = Bf[end:end, :, :]; bendm1 = Bf[end-1:end-1, :, :]
        l1 = 2.0 .* b0 .- b1
        l2 = 2.0 .* l1 .- b0
        r1 = 2.0 .* bend .- bendm1
        r2 = 2.0 .* r1 .- bend
        left  = vcat(l2, l1)
        right = vcat(r1, r2)
    end
    return vcat(left, Bf, right)
end

"""Nodal Akima slope along `axis` (physical units, e.g. T/m or T/rad),
same shape as B. Classic 1970 weighted-secant formula:
    t_i = (|m_{i+1}-m_i|*m_{i-1} + |m_{i-1}-m_{i-2}|*m_i)
          / (|m_{i+1}-m_i| + |m_{i-1}-m_{i-2}|)
with m_k the physical secant slope (grid spacing h), and a (b+c)/2
fallback when both weights vanish (e.g. a uniform field)."""
function akima_slope_axis(B::Array{Float64,3}, axis::Int, periodic::Bool, h::Float64)
    N = size(B, axis)
    perm = collect(1:3)
    perm[1], perm[axis] = perm[axis], perm[1]
    Bf = permutedims(B, perm)                 # (N, ., .)
    Bp = pad_front_axis(Bf, periodic)          # (N+4, ., .)
    m  = (Bp[2:end, :, :] .- Bp[1:end-1, :, :]) ./ h   # (N+3, ., .) physical secants
    a = m[1:N, :, :]; b = m[2:N+1, :, :]; c = m[3:N+2, :, :]; d = m[4:N+3, :, :]
    w1 = abs.(d .- c)
    w2 = abs.(b .- a)
    denom = w1 .+ w2
    safe_denom = ifelse.(denom .> 1e-12 / h, denom, 1.0)
    blended = (w1 .* b .+ w2 .* c) ./ safe_denom
    t_front = ifelse.(denom .> 1e-12 / h, blended, 0.5 .* (b .+ c))
    return permutedims(t_front, invperm(perm))
end

const AkimaField = @NamedTuple{B::Array{Float64,3}, TR::Array{Float64,3}, TZ::Array{Float64,3}, TP::Array{Float64,3}}

"""
    prepare_akima(B, spacings; periodic_axes=(3,))

One-time per-field-component preprocessing: nodal slope grids along all
three axes of `B` (shape (nr,nz,nph)). Call once per field component at
tracer-build time, never inside the hot integration loop.

`spacings = (dr, dz, dp)` uniform physical grid spacing along each axis.
`periodic_axes`: which axes wrap around (default axis 3 = phi, matching
this module's (R,Z,phi) axis convention)."""
function prepare_akima(B::Array{Float64,3}, spacings::NTuple{3,Float64}; periodic_axes::Tuple=(3,))
    h0, h1, h2 = spacings
    TR = akima_slope_axis(B, 1, 1 in periodic_axes, h0)
    TZ = akima_slope_axis(B, 2, 2 in periodic_axes, h1)
    TP = akima_slope_axis(B, 3, 3 in periodic_axes, h2)
    return AkimaField((B, TR, TZ, TP))
end

# ══════════════════════════════════════════════════════════════════════
# 3. Akima value + gradient (per query, inside the hot integration loop)
# ══════════════════════════════════════════════════════════════════════

"""Cubic Hermite value at normalized position t in [0,1] between nodes
with values y0,y1 and physical-space derivatives m0,m1, node spacing h."""
@inline function hermite(y0::Real, y1::Real, m0::Real, m1::Real, t::Real, h::Real)
    t2 = t * t
    t3 = t2 * t
    H00 = 2.0*t3 - 3.0*t2 + 1.0
    H10 = t3 - 2.0*t2 + t
    H01 = -2.0*t3 + 3.0*t2
    H11 = t3 - t2
    return H00*y0 + H10*h*m0 + H01*y1 + H11*h*m1
end

"""
    akima_val_grad(akima_field, ir, iz, ip, dr_i, dz_i, dp_i)

Exact value + gradient of the nested tensor-product cubic-Hermite (Akima)
interpolant. Returns `(val, dval_dR, dval_dphi, dval_dZ)`. `ir, iz, ip`
are continuous fractional grid indices (0-based, already clamped to the
interior -- same convention as `tracer2D.jl`'s `continuous_idx`)."""
function akima_val_grad(field::AkimaField, ir::Float64, iz::Float64, ip::Float64,
                         dr_i::Float64, dz_i::Float64, dp_i::Float64)
    B, TR, TZ, TP = field.B, field.TR, field.TZ, field.TP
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

    function value(x::AbstractVector)
        fr_, fz_, fp_ = x[1], x[2], x[3]
        # Step A: collapse phi at the 4 (R,Z) corners -- cubic Hermite for
        # the value, plain linear blend for the R/Z slopes carried through
        # (the documented "no cross/twist term" simplification).
        Bc00 = hermite(B000, B001, TP000, TP001, fp_, dp)
        Bc01 = hermite(B010, B011, TP010, TP011, fp_, dp)
        Bc10 = hermite(B100, B101, TP100, TP101, fp_, dp)
        Bc11 = hermite(B110, B111, TP110, TP111, fp_, dp)

        TRc00 = (1.0 - fp_)*TR000 + fp_*TR001
        TRc01 = (1.0 - fp_)*TR010 + fp_*TR011
        TRc10 = (1.0 - fp_)*TR100 + fp_*TR101
        TRc11 = (1.0 - fp_)*TR110 + fp_*TR111

        TZc00 = (1.0 - fp_)*TZ000 + fp_*TZ001
        TZc01 = (1.0 - fp_)*TZ010 + fp_*TZ011
        TZc10 = (1.0 - fp_)*TZ100 + fp_*TZ101
        TZc11 = (1.0 - fp_)*TZ110 + fp_*TZ111

        # Step B: collapse Z at the 2 R corners.
        Br0 = hermite(Bc00, Bc01, TZc00, TZc01, fz_, dz)
        Br1 = hermite(Bc10, Bc11, TZc10, TZc11, fz_, dz)

        TRr0 = (1.0 - fz_)*TRc00 + fz_*TRc01
        TRr1 = (1.0 - fz_)*TRc10 + fz_*TRc11

        # Step C: collapse R.
        return hermite(Br0, Br1, TRr0, TRr1, fr_, dr)
    end

    x = SVector(fr, fz, fp)
    val  = value(x)
    grad = ForwardDiff.gradient(value, x)   # (dval_dfr, dval_dfz, dval_dfp)

    return val, grad[1]*dr_i, grad[3]*dp_i, grad[2]*dz_i
end
