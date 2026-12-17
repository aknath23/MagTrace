
"""Permutation that reorders a variable's actual on-disk axis order into
`target` (e.g. `("radius","mn_mode")`). VMEC wout files can have their
axes reported in either storage order depending on the netCDF binding --
rather than assume one, we read each variable's `dimnames` and permute
to the order this code expects."""
function _dim_permutation(actual::NTuple{N,String}, target::NTuple{N,String}) where {N}
    return ntuple(i -> findfirst(==(target[i]), actual), N)
end

"""Save (via CairoMakie, for high-quality static output) and/or display
(via GLMakie, for an interactive window) a figure."""
function _save_and_show(fig, save_file, show::Bool; label::AbstractString="Figure")
    if save_file !== nothing
        CairoMakie.activate!()
        save(save_file, fig)
        println("  $label saved → $save_file")
    end
    if show
        GLMakie.activate!()
        screen = display(fig)
        wait(screen)   # block until the window is closed
    end
end

function _detect_nslices(plot_file::AbstractString)
    n = 0
    while isfile("$(plot_file).$(n+1).plot")
        n += 1
    end
    return n > 0 ? n : 8
end

"""Read Phi (toroidal flux) for all confined surfaces (iout==0) from .flxqnt."""
function _read_confined_phi(flxqnt_file::AbstractString)
    phi_vals = Float64[]
    try
        open(flxqnt_file) do f
            for line in eachline(f)
                parts = split(line)
                if length(parts) >= 6
                    s = lstrip(parts[1], '-')
                    if !isempty(s) && all(isdigit, s) && parse(Int, parts[2]) == 0
                        push!(phi_vals, parse(Float64, parts[6]))
                    end
                end
            end
        end
    catch
    end
    return phi_vals
end

function _read_plot_xy(fname::AbstractString)
    isfile(fname) || return nothing
    try
        raw = readdlm(fname, ',')
        return Float64.(raw[:, 1:2])
    catch
        return nothing
    end
end

"""
    plot_poincare_vmec(plot_file, wout_file; panels=nothing, nslices=nothing,
                        vmec_surfaces=nothing, theta_spokes=0, theta_pts=360,
                        figsize=nothing, save_file=nothing, show=true)

Plot Poincaré cross-sections overlaid on VMEC flux surfaces. `plot_file` is
the MagTrace output basename (reads `plot_file.N.plot` / `plot_file.flxqnt`);
`wout_file` is a VMEC wout netCDF path.

- `panels`: toroidal planes to show (`nothing` = all)
- `vmec_surfaces`: VMEC surfaces to draw (`nothing` = matched to the traced
  surfaces by toroidal flux)
- `theta_spokes`: number of constant-theta reference lines per panel
"""
function plot_poincare_vmec(plot_file::AbstractString, wout_file::AbstractString;
                             panels=nothing, nslices=nothing, vmec_surfaces=nothing,
                             theta_spokes::Int=0, theta_pts::Int=360,
                             figsize=nothing, save_file=nothing, show::Bool=true)
    if nslices === nothing
        nslices = _detect_nslices(plot_file)
        println("  nslices (auto-detected): $nslices")
    end

    panels_ = panels === nothing ? collect(0:nslices-1) : collect(panels)

    bad = filter(p -> p < 0 || p >= nslices, panels_)
    if !isempty(bad)
        error("panels $bad out of range for nslices=$nslices " *
              "(valid indices: 0..$(nslices - 1)). " *
              "Update panels in your input_poincare script to match NSLICES.")
    end

    ds   = NCDataset(wout_file, "r")
    # VMEC wout files can report rmnc/zmns's two axes in either storage
    # order depending on the netCDF binding (same issue as the mgrid reader
    # in tracer2D.jl) -- detect the actual order and permute to (radius, mn_mode).
    rmnc_perm = _dim_permutation(NCDatasets.dimnames(ds["rmnc"]), ("radius", "mn_mode"))
    rmnc      = permutedims(Float64.(ds["rmnc"][:, :]), rmnc_perm)
    zmns      = permutedims(Float64.(ds["zmns"][:, :]), rmnc_perm)
    xm        = Float64.(ds["xm"][:])
    xn        = Float64.(ds["xn"][:])
    phi_vmec  = Float64.(ds["phi"][:])
    nfp       = Int(ds["nfp"][])
    rmin_surf = Float64(ds["rmin_surf"][])
    rmax_surf = Float64(ds["rmax_surf"][])
    zmax_surf = Float64(ds["zmax_surf"][])
    close(ds)

    phi_confined = _read_confined_phi("$(plot_file).flxqnt")
    local srf_idx
    if !isempty(phi_confined)
        srf_idx = sort(unique([argmin(abs.(phi_vmec .- p)) for p in phi_confined]))
        println("  Matched $(length(srf_idx)) VMEC surfaces to confined Poincaré surfaces")
    else
        nsurf   = vmec_surfaces !== nothing ? vmec_surfaces : 15
        srf_idx = sort(unique(round.(Int, range(1, length(phi_vmec), length=nsurf))))
        println("  vmec_surfaces (fallback): $nsurf")
    end

    pi2  = 2 * pi
    pi2m = pi2 / nfp

    theta    = [pi2 * k / theta_pts for k in 0:theta_pts-1]
    xm_theta = xm * theta'   # (mnmax, theta_pts)

    if rmax_surf <= rmin_surf || zmax_surf <= 0
        zeta_samples = range(0, pi2m, length=8)
        Rlcfs = Float64[]; Zlcfs = Float64[]
        for zc in zeta_samples
            angle = xm .* theta' .- xn .* zc
            append!(Rlcfs, vec(rmnc[end, :]' * cos.(angle)))
            append!(Zlcfs, vec(zmns[end, :]' * sin.(angle)))
        end
        rmin_surf, rmax_surf = extrema(Rlcfs)
        zmax_surf = maximum(abs, Zlcfs)
        println("  rmin_surf/rmax_surf/zmax_surf unset in wout (NITER-capped run) -- " *
                "recomputed from LCFS Fourier coefficients instead: " *
                "R=[$( round(rmin_surf,digits=4)),$(round(rmax_surf,digits=4))]  |Z|<=$(round(zmax_surf,digits=4))")
    end

    pad  = 0.05 * (rmax_surf - rmin_surf)
    xlim = (rmin_surf - pad, rmax_surf + pad)
    ylim = (-(zmax_surf + pad), zmax_surf + pad)

    n = length(panels_)
    # Size each panel to the data's own R:Z aspect ratio -- otherwise
    # DataAspect() squeezes a fixed-width panel down to fit a tall/narrow
    # (R range << Z range) plot, crowding the R-axis tick labels together.
    panel_h = 480
    panel_w = max(280, panel_h * (xlim[2] - xlim[1]) / (ylim[2] - ylim[1]) + 90)
    fsize = figsize !== nothing ? figsize : (panel_w * n, panel_h)
    fig = Figure(size=fsize, backgroundcolor=:white)

    for (col, plane_idx) in enumerate(panels_)
        ax = Axis(fig[1, col], aspect=DataAspect(), xticklabelrotation=π/6)
        zeta     = plane_idx * pi2m / nslices
        phi_norm = plane_idx / nslices

        angle = xm_theta .- (xn .* zeta)
        cos_a = cos.(angle); sin_a = sin.(angle)

        # Poincaré points drawn first (underneath), VMEC reference curves
        # drawn on top -- otherwise a dense point cloud can fully cover the
        # thin VMEC lines.
        poincare_handle = nothing
        data = _read_plot_xy("$(plot_file).$(plane_idx + 1).plot")
        if data !== nothing && size(data, 1) > 0
            poincare_handle = scatter!(ax, data[:, 1], data[:, 2],
                                       color=:royalblue, markersize=3)
        end

        vmec_handle = nothing
        for s in srf_idx
            R = vec(rmnc[s, :]' * cos_a)
            Z = vec(zmns[s, :]' * sin_a)
            Rc = vcat(R, R[1:1]); Zc = vcat(Z, Z[1:1])
            l = lines!(ax, Rc, Zc, color=:darkorange, linewidth=1.6)
            vmec_handle === nothing && (vmec_handle = l)
        end

        handles = []; labels = String[]
        if vmec_handle !== nothing
            push!(handles, vmec_handle); push!(labels, "VMEC surface")
        end
        if poincare_handle !== nothing
            push!(handles, poincare_handle); push!(labels, "Poincaré")
        end
        if !isempty(handles)
            axislegend(ax, handles, labels; position=:rb, labelsize=8)
        end

        xlims!(ax, xlim...); ylims!(ax, ylim...)
        ax.xlabel = "R (m)"
        ax.title  = "φ·N_FP/2π = $(round(phi_norm, digits=3))"
        if col == 1
            ax.ylabel = "Z (m)"
        else
            ax.yticklabelsvisible = false
        end
    end

    _save_and_show(fig, save_file, show; label="Poincaré plot")
    return fig
end

_atleast2d(x::AbstractMatrix{<:Real}) = Float64.(x)
_atleast2d(x::AbstractVector{<:Real}) = reshape(Float64.(x), 1, length(x))

"""
    plot_particle_trajectory(R, phi, Z; vpar=nothing, figsize=nothing,
                              save_file=nothing, show=true)

Plot a guiding-center trajectory (or a batch of them: one row per particle).
`vpar`, if given, adds a v_parallel-vs-step panel.
"""
function plot_particle_trajectory(R, phi, Z; vpar=nothing,
                                   figsize=nothing, save_file=nothing, show::Bool=true)
    Rm    = _atleast2d(R)
    phim  = _atleast2d(phi)
    Zm    = _atleast2d(Z)
    vparm = vpar === nothing ? nothing : _atleast2d(vpar)

    n     = size(Rm, 1)
    steps = 0:size(Rm, 2)-1

    nrows = vparm === nothing ? 1 : 2
    fsize = figsize !== nothing ? figsize : (nrows == 2 ? (1100, 900) : (1100, 450))

    fig = Figure(size=fsize)
    ax_top = Axis(fig[1, 1], aspect=DataAspect(), title="Top view",
                  xlabel="X (m)", ylabel="Y (m)")
    ax_pol = Axis(fig[1, 2], aspect=DataAspect(), title="Poloidal view",
                  xlabel="R (m)", ylabel="Z (m)")

    for k in 1:n
        X = Rm[k, :] .* cos.(phim[k, :])
        Y = Rm[k, :] .* sin.(phim[k, :])
        lines!(ax_top, X, Y, linewidth=1.2)
        lines!(ax_pol, Rm[k, :], Zm[k, :], linewidth=1.2)
    end

    if vparm !== nothing
        ax_r = Axis(fig[2, 1], title="R vs step", xlabel="Step", ylabel="R (m)")
        ax_v = Axis(fig[2, 2], title="v_parallel vs step", xlabel="Step", ylabel="v_parallel (m/s)")
        for k in 1:n
            lines!(ax_r, steps, Rm[k, :], linewidth=1.2)
            lines!(ax_v, steps, vparm[k, :], linewidth=1.2)
        end
    end

    _save_and_show(fig, save_file, show; label="Particle trajectory plot")
    return fig
end
