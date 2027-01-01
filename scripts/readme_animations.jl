# Generate dark and light animated WebP figures for the SparseIdentification.jl README:
#   Conservative double-well Duffing oscillator: HamiltonianSINDy vs classical SINDy
#   identified from identical noisy derivatives (η = 0.35).
#
# Run from the repository root using the docs environment (which provides CairoMakie,
# GeometricEquations, GeometricIntegrators, and GeometricProblems), with `img2webp`
# (from the `webp` package) on PATH:
#
#   julia --startup-file=no --project=docs scripts/readme_animations.jl --results-dir results
#
# Pass `--keyframes-only` to render static keyframe PNGs without encoding animations.

using CairoMakie
using CairoMakie: Point2f, RGBf, RGBAf
using GeometricEquations: HODEProblem, ODEProblem
using GeometricIntegrators: Gauss, ImplicitMidpoint, RK4, integrate
using GeometricProblems: DuffingOscillator
using Random
using SparseIdentification

struct ThemeSpec
    name::String
    bg::RGBf
    panel_bg::RGBf
    border::RGBf
    grid::RGBAf
    text::RGBf
    subtext::RGBf
    ref_line::RGBAf
    sep_line::RGBAf
    geo_color::RGBf
    geo_glow::RGBAf
    base_color::RGBf
    base_glow::RGBAf
    well_color::RGBf
    tail_glow_alpha::Float64
end

const DARK_THEME = ThemeSpec(
    "dark",
    RGBf(0.051, 0.067, 0.090),        # #0D1117 GitHub Dark
    RGBf(0.075, 0.098, 0.133),        # #131922 elevated slate
    RGBf(0.165, 0.208, 0.275),        # #2A3546 card border
    RGBAf(1.0, 1.0, 1.0, 0.065),      # subtle grid
    RGBf(0.902, 0.929, 0.953),        # #E6EDF3 primary text
    RGBf(0.580, 0.635, 0.714),        # #94A2B6 muted text
    RGBAf(0.65, 0.74, 0.86, 0.22),    # contour lines
    RGBAf(0.65, 0.74, 0.86, 0.42),    # homoclinic separatrix
    RGBf(0.220, 0.741, 0.973),        # #38BDF8 sky cyan (HamiltonianSINDy)
    RGBAf(0.220, 0.741, 0.973, 0.30),
    RGBf(0.984, 0.573, 0.235),        # #FB923C coral-amber (classical SINDy)
    RGBAf(0.984, 0.573, 0.235, 0.28),
    RGBf(0.204, 0.827, 0.600),        # #34D399 emerald (stable wells)
    0.26
)

const LIGHT_THEME = ThemeSpec(
    "light",
    RGBf(1.0, 1.0, 1.0),              # #FFFFFF GitHub Light
    RGBf(0.973, 0.980, 0.988),        # #F8FAFC slate-50
    RGBf(0.847, 0.878, 0.914),        # #D8E0E9 card border
    RGBAf(0.05, 0.10, 0.20, 0.065),   # subtle grid
    RGBf(0.059, 0.090, 0.165),        # #0F172A slate text
    RGBf(0.329, 0.392, 0.482),        # #54647B muted text
    RGBAf(0.15, 0.25, 0.40, 0.18),    # contour lines
    RGBAf(0.15, 0.25, 0.40, 0.36),    # homoclinic separatrix
    RGBf(0.008, 0.518, 0.780),        # #0284C7 ocean blue (HamiltonianSINDy)
    RGBAf(0.008, 0.518, 0.780, 0.22),
    RGBf(0.918, 0.345, 0.047),        # #EA580C vermilion-orange (classical SINDy)
    RGBAf(0.918, 0.345, 0.047, 0.20),
    RGBf(0.020, 0.588, 0.412),        # #059669 emerald (stable wells)
    0.16
)

function tail_colors(base::RGBf, n::Int; power::Float64 = 2.2, max_alpha::Float64 = 1.0)
    n <= 1 && return [RGBAf(base.r, base.g, base.b, max_alpha)]
    return [RGBAf(base.r, base.g, base.b, max_alpha * ((i - 1) / (n - 1))^power)
            for i in 1:n]
end

function style_axis!(ax::Axis, th::ThemeSpec)
    ax.backgroundcolor = th.panel_bg
    ax.xgridcolor = th.grid
    ax.ygridcolor = th.grid
    ax.xminorgridvisible = false
    ax.yminorgridvisible = false
    ax.topspinecolor = th.border
    ax.bottomspinecolor = th.border
    ax.leftspinecolor = th.border
    ax.rightspinecolor = th.border
    ax.spinewidth = 1.0
    ax.xlabelcolor = th.subtext
    ax.ylabelcolor = th.subtext
    ax.xticklabelcolor = th.subtext
    ax.yticklabelcolor = th.subtext
    ax.xtickcolor = th.border
    ax.ytickcolor = th.border
    ax.titlecolor = th.text
    ax.xlabelsize = 12.5
    ax.ylabelsize = 12.5
    ax.xticklabelsize = 10.5
    ax.yticklabelsize = 10.5
    ax.titlesize = 12.5
    ax.titlegap = 6
    return ax
end

function find_img2webp()
    img2webp = Sys.which("img2webp")
    img2webp === nothing &&
        error("`img2webp` is not on PATH; install `webp` (e.g. `brew install webp` or `apt install webp`)")
    return img2webp
end

function encode_webp(frames_dir::String, out_webp::String; fps::Int = 28,
        hold_ms::Int = 1400, quality::Int = 82)
    img2webp = find_img2webp()
    pngs = sort(filter(f -> endswith(f, ".png"), readdir(frames_dir; join = true)))
    frame_ms = round(Int, 1000 / fps)
    args = String["-loop", "0", "-mixed", "-q", string(quality), "-m", "4"]
    for (i, p) in enumerate(pngs)
        d = (i == length(pngs)) ? hold_ms : frame_ms
        push!(args, "-d", string(d), p)
    end
    out_dir = dirname(abspath(out_webp))
    tmp_webp = tempname(out_dir; cleanup = false) * ".webp"
    push!(args, "-o", tmp_webp)
    errbuf = IOBuffer()
    try
        run(pipeline(Cmd([img2webp; args]); stdout = devnull, stderr = errbuf))
        mv(tmp_webp, out_webp; force = true)
    catch err
        isfile(tmp_webp) && rm(tmp_webp; force = true)
        msg = strip(String(take!(errbuf)))
        isempty(msg) ? rethrow(err) : error("img2webp failed: $msg")
    end
    return filesize(out_webp)
end

function compute_duffing_data()
    params_c = (m = 1.0, α = -1.0, β = 1.0)
    ics_c = [([0.2], [0.0]), ([1.6], [0.0]), ([-1.5], [0.8]), ([0.0], [1.2])]

    Z_cols = Vector{Vector{Float64}}()
    dZ_cols = Vector{Vector{Float64}}()
    for (q0_i, p0_i) in ics_c
        sol_i = integrate(
            DuffingOscillator.hodeproblem(q0_i, p0_i;
                timespan = (0.0, 6.0), timestep = 0.05, parameters = params_c),
            Gauss(2))
        sd_i = SINDyData(sol_i)
        for j in 1:nsamples(sd_i)
            push!(Z_cols, sd_i.x[j])
            push!(dZ_cols, sd_i.ẋ[j])
        end
    end
    Z_c = reduce(hcat, Z_cols)
    dZ_c = reduce(hcat, dZ_cols)
    dZ_noisy = dZ_c .+ 0.35 .* randn(MersenneTwister(901), size(dZ_c))

    res_h = identify(SINDyData(Z_c, dZ_noisy),
        HamiltonianSINDy(hamiltonian_basis(polyorder = 4); λ = 0.05))
    res_s = identify(SINDyData(Z_c, dZ_noisy),
        SINDy(CompoundBasis(polyorder = 3); λ = 0.05))

    q0_t, p0_t = [1.45], [0.35]
    T = 60.0
    Δt = 0.02
    sol_ref = integrate(
        DuffingOscillator.hodeproblem(q0_t, p0_t;
            timespan = (0.0, T), timestep = Δt, parameters = params_c),
        ImplicitMidpoint())
    sol_h = integrate(HODEProblem(res_h, (0.0, T), Δt, q0_t, p0_t), ImplicitMidpoint())
    sol_s = integrate(ODEProblem(res_s, (0.0, T), Δt, vcat(q0_t, p0_t)), RK4())

    idx = collect(eachindex(sol_ref.q))
    ts = Float64[sol_ref.t[n] for n in idx]
    H_true(q, p) = DuffingOscillator.hamiltonian(0.0, q, p, params_c)
    a_h = (a = parameters(res_h),)
    H_id(q, p) = res_h.hamiltonian.H(0.0, q, p, a_h)

    H0 = H_true(q0_t, p0_t)
    Hid0 = H_id(q0_t, p0_t)

    qh = [sol_h.q[n][1] for n in idx]
    ph = [sol_h.p[n][1] for n in idx]
    qs = [sol_s.q[n][1] for n in idx]
    ps = [sol_s.q[n][2] for n in idx]
    qref = [sol_ref.q[n][1] for n in idx]
    pref = [sol_ref.p[n][1] for n in idx]

    dH_h = [max(abs(H_true([qh[k]], [ph[k]]) - H0), 1e-6) for k in eachindex(ts)]
    dHid_h = [max(abs(H_id([qh[k]], [ph[k]]) - Hid0), 1e-6) for k in eachindex(ts)]
    dH_s = [max(abs(H_true([qs[k]], [ps[k]]) - H0), 1e-6) for k in eachindex(ts)]

    qg = collect(range(-1.85, 1.85; length = 160))
    pg = collect(range(-1.45, 1.45; length = 160))
    H_grid = [H_true([q], [p]) for q in qg, p in pg]

    return (;
        T, ts, qh, ph, qs, ps, qref, pref, dH_h, dHid_h, dH_s,
        qg, pg, H_grid, nterms_h = nterms(res_h), nterms_s = nterms(res_s))
end

function render_duffing(data, th::ThemeSpec, outdir::String;
        nframes::Int = 220, fps::Int = 26, keyframes_only::Bool = false)
    fig = Figure(size = (960, 500), backgroundcolor = th.bg,
        figure_padding = (14, 18, 12, 14))

    time_str = Observable("t =  0.0")
    left = fig[1, 1] = GridLayout(; halign = :left)
    Label(left[1, 1], "Double-Well Duffing Identification";
        fontsize = 16.5, font = :bold, color = th.text, halign = :left, tellwidth = false)
    Label(left[2, 1],
        "Noisy derivatives η = 0.35  •  HamiltonianSINDy ($(data.nterms_h) terms) vs SINDy ($(data.nterms_s) terms)";
        fontsize = 11.5, color = th.subtext, halign = :left, tellwidth = false)
    rowgap!(left, 1, 2)

    right = fig[1, 2] = GridLayout(; halign = :right)
    leg_elems = [
        [LineElement(color = th.geo_color, linewidth = 2.6),
            MarkerElement(color = th.geo_color, marker = :circle, markersize = 8)],
        [LineElement(color = th.base_color, linewidth = 2.6),
            MarkerElement(color = th.base_color, marker = :circle, markersize = 8)]
    ]
    Legend(right[1, 1], leg_elems, ["HamiltonianSINDy", "Classical SINDy"];
        orientation = :horizontal, framevisible = false, labelcolor = th.text,
        labelsize = 12.0, patchsize = (22, 12), colgap = 18, halign = :right,
        padding = (0, 0, 0, 0))
    Label(right[2, 1], time_str;
        fontsize = 11.5, color = th.subtext, halign = :right, tellwidth = false)
    rowgap!(right, 1, 2)

    ax_ph = Axis(fig[2:3, 1];
        title = "Phase Portrait  (q, p)  with Separatrix H = 0",
        xlabel = L"q", ylabel = L"p",
        limits = ((-1.82, 1.82), (-1.38, 1.38)),
        xticks = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
        yticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
    )
    style_axis!(ax_ph, th)

    contour!(ax_ph, data.qg, data.pg, data.H_grid;
        levels = [-0.15, 0.15, 0.45, 0.85], color = th.ref_line, linewidth = 0.9)
    contour!(ax_ph, data.qg, data.pg, data.H_grid;
        levels = [0.0], color = th.sep_line, linestyle = :dash, linewidth = 1.2)
    lines!(
        ax_ph, vcat(data.qref[1:482], data.qref[1]), vcat(data.pref[1:482], data.pref[1]);
        color = th.ref_line, linestyle = :dot, linewidth = 1.2)
    scatter!(ax_ph, [-1.0, 1.0], [0.0, 0.0];
        color = th.well_color, marker = :cross, markersize = 10)

    ax_e1 = Axis(fig[2, 2];
        title = "True Hamiltonian Error  |H(z(t)) − H(z₀)|",
        ylabel = L"|\Delta H|",
        yscale = log10,
        limits = ((0.0, data.T), (1e-4, 2.0)),
        xticks = [0, 15, 30, 45, 60],
        yticks = ([1e-4, 1e-3, 1e-2, 1e-1, 1.0],
            [L"10^{-4}", L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
        xticklabelsvisible = false
    )
    style_axis!(ax_e1, th)

    ax_e2 = Axis(fig[3, 2];
        title = "Identified Hamiltonian Error  (ImplicitMidpoint)",
        xlabel = L"t", ylabel = L"|\Delta H_{\mathrm{id}}|",
        yscale = log10,
        limits = ((0.0, data.T), (1e-6, 1e-2)),
        xticks = [0, 15, 30, 45, 60],
        yticks = ([1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
            [L"10^{-6}", L"10^{-5}", L"10^{-4}", L"10^{-3}", L"10^{-2}"])
    )
    style_axis!(ax_e2, th)
    text!(
        ax_e2, data.T * 0.98, 4.5e-3; text = "conserved by construction (no secular drift)",
        color = th.subtext, fontsize = 9.5, align = (:right, :top))

    colsize!(fig.layout, 1, Relative(0.50))
    colsize!(fig.layout, 2, Relative(0.50))
    rowsize!(fig.layout, 1, Auto())
    rowgap!(fig.layout, 1, 10)
    rowgap!(fig.layout, 2, 10)
    colgap!(fig.layout, 1, 16)

    s_wake = Observable(Point2f[Point2f(data.qs[1], data.ps[1])])
    h_wake = Observable(Point2f[Point2f(data.qh[1], data.ph[1])])
    s_tail = Observable(Point2f[Point2f(data.qs[1], data.ps[1])])
    h_tail = Observable(Point2f[Point2f(data.qh[1], data.ph[1])])
    s_tcol = Observable(RGBAf[RGBAf(th.base_color.r, th.base_color.g, th.base_color.b, 1.0)])
    h_tcol = Observable(RGBAf[RGBAf(th.geo_color.r, th.geo_color.g, th.geo_color.b, 1.0)])
    s_gcol = Observable(RGBAf[RGBAf(th.base_color.r, th.base_color.g, th.base_color.b, th.tail_glow_alpha)])
    h_gcol = Observable(RGBAf[RGBAf(th.geo_color.r, th.geo_color.g, th.geo_color.b, th.tail_glow_alpha)])
    s_head = Observable(Point2f[Point2f(data.qs[1], data.ps[1])])
    h_head = Observable(Point2f[Point2f(data.qh[1], data.ph[1])])

    t_obs = Observable(Float64[data.ts[1]])
    e1_s_obs = Observable(Float64[data.dH_s[1]])
    e1_h_obs = Observable(Float64[data.dH_h[1]])
    e2_h_obs = Observable(Float64[data.dHid_h[1]])
    e1_s_pt = Observable(Point2f[Point2f(data.ts[1], data.dH_s[1])])
    e1_h_pt = Observable(Point2f[Point2f(data.ts[1], data.dH_h[1])])
    e2_h_pt = Observable(Point2f[Point2f(data.ts[1], data.dHid_h[1])])

    lines!(ax_ph, s_wake;
        color = RGBAf(th.base_color.r, th.base_color.g, th.base_color.b, 0.25), linewidth = 1.05)
    lines!(ax_ph, h_wake;
        color = RGBAf(th.geo_color.r, th.geo_color.g, th.geo_color.b, 0.16), linewidth = 1.0)
    lines!(ax_ph, s_tail; color = s_gcol, linewidth = 6.5, linecap = :round)
    lines!(ax_ph, h_tail; color = h_gcol, linewidth = 6.8, linecap = :round)
    lines!(ax_ph, s_tail; color = s_tcol, linewidth = 2.5, linecap = :round)
    lines!(ax_ph, h_tail; color = h_tcol, linewidth = 2.7, linecap = :round)
    scatter!(ax_ph, s_head; color = th.base_glow, markersize = 20)
    scatter!(ax_ph, s_head; color = th.base_color, markersize = 8.5,
        strokecolor = th.bg, strokewidth = 1.1)
    scatter!(ax_ph, h_head; color = th.geo_glow, markersize = 20)
    scatter!(ax_ph, h_head; color = th.geo_color, markersize = 8.5,
        strokecolor = th.bg, strokewidth = 1.1)

    lines!(ax_e1, t_obs, e1_s_obs; color = th.base_color, linewidth = 1.8)
    lines!(ax_e1, t_obs, e1_h_obs; color = th.geo_color, linewidth = 1.6)
    scatter!(ax_e1, e1_s_pt; color = th.base_color, markersize = 7,
        strokecolor = th.bg, strokewidth = 1.0)
    scatter!(ax_e1, e1_h_pt; color = th.geo_color, markersize = 7,
        strokecolor = th.bg, strokewidth = 1.0)

    lines!(ax_e2, t_obs, e2_h_obs; color = th.geo_color, linewidth = 1.5)
    scatter!(ax_e2, e2_h_pt; color = th.geo_color, markersize = 7,
        strokecolor = th.bg, strokewidth = 1.0)

    nt = length(data.ts)
    tail_len = 240

    function update_frame!(frac::Float64)
        k = clamp(round(Int, 1 + frac * (nt - 1)), 2, nt)
        k0 = max(1, k - tail_len)
        time_str[] = "t = $(lpad(string(round(data.ts[k]; digits = 1)), 4))"

        s_wake[] = [Point2f(data.qs[i], data.ps[i]) for i in 1:2:k]
        h_wake[] = [Point2f(data.qh[i], data.ph[i]) for i in 1:2:k]
        st = [Point2f(data.qs[i], data.ps[i]) for i in k0:k]
        ht = [Point2f(data.qh[i], data.ph[i]) for i in k0:k]
        s_tail[] = st
        h_tail[] = ht
        ntail = length(st)
        s_tcol[] = tail_colors(th.base_color, ntail; power = 2.2, max_alpha = 1.0)
        h_tcol[] = tail_colors(th.geo_color, ntail; power = 2.2, max_alpha = 1.0)
        s_gcol[] = tail_colors(th.base_color, ntail; power = 2.6, max_alpha = th.tail_glow_alpha)
        h_gcol[] = tail_colors(th.geo_color, ntail; power = 2.6, max_alpha = th.tail_glow_alpha)
        s_head[] = [Point2f(data.qs[k], data.ps[k])]
        h_head[] = [Point2f(data.qh[k], data.ph[k])]

        sub = 2:2:k
        t_obs[] = data.ts[sub]
        e1_s_obs[] = data.dH_s[sub]
        e1_h_obs[] = data.dH_h[sub]
        e2_h_obs[] = data.dHid_h[sub]
        e1_s_pt[] = [Point2f(data.ts[k], data.dH_s[k])]
        e1_h_pt[] = [Point2f(data.ts[k], data.dH_h[k])]
        e2_h_pt[] = [Point2f(data.ts[k], data.dHid_h[k])]
    end

    if keyframes_only
        update_frame!(0.95)
        out_png = joinpath(outdir, "duffing_sindy_$(th.name)_keyframe.png")
        save(out_png, fig; px_per_unit = 1.5)
        return out_png
    end

    out_webp = joinpath(outdir, "duffing_sindy_$(th.name).webp")
    mktempdir() do fdir
        for fi in 1:nframes
            update_frame!((fi - 1) / (nframes - 1))
            save(joinpath(fdir, "frame_$(lpad(fi, 4, '0')).png"), fig; px_per_unit = 1.25)
        end
        encode_webp(fdir, out_webp; fps = fps, hold_ms = 1400, quality = 82)
    end
    return out_webp
end

function parse_args(args::Vector{String})
    results_dir = joinpath(pwd(), "results")
    keyframes_only = false
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--results-dir"
            i < length(args) || error("--results-dir requires a path argument")
            val = args[i + 1]
            (isempty(val) || startswith(val, "-")) &&
                error("--results-dir requires a path argument")
            results_dir = val
            i += 2
        elseif startswith(arg, "--results-dir=")
            val = String(split(arg, "="; limit = 2)[2])
            isempty(val) && error("--results-dir requires a path argument")
            results_dir = val
            i += 1
        elseif arg == "--keyframes-only"
            keyframes_only = true
            i += 1
        else
            error("unknown argument: $arg")
        end
    end
    return (; results_dir, keyframes_only)
end

function main(args::Vector{String} = ARGS)
    opts = parse_args(args)
    opts.keyframes_only || find_img2webp()
    mkpath(opts.results_dir)
    data = compute_duffing_data()
    outputs = String[]
    for th in (DARK_THEME, LIGHT_THEME)
        push!(outputs, render_duffing(data, th, opts.results_dir;
            keyframes_only = opts.keyframes_only))
    end
    return outputs
end

if abspath(PROGRAM_FILE) == @__FILE__
    for path in main()
        println("Wrote ", path, " (", round(filesize(path) / 1024; digits = 1), " KiB)")
    end
end
