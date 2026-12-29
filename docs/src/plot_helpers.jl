# Shared CairoMakie styling and figure builders for SparseIdentification.jl documentation.
#
# Included by `@example` blocks that generate figures. Writes output assets relative to the
# active Documenter working directory so no untracked files are created in the repository root.

using CairoMakie
using SparseIdentification: ParetoSweepResult

"""
Okabe-Ito colourblind-safe palette used across all documentation figures.
"""
const MONOGRAPH_PALETTE = (
    blue = "#0072B2",
    vermilion = "#D55E00",
    bluish_green = "#009E73",
    orange = "#E69F00",
    sky_blue = "#56B4E9",
    reddish_purple = "#CC79A7",
    yellow = "#F0E442",
    black = "#1A1A1A",
    grey = "#6E6E6E"
)

"""
Ordered vector of primary Okabe-Ito colours for multi-curve plots.
"""
const MONOGRAPH_COLORS = [
    MONOGRAPH_PALETTE.blue,
    MONOGRAPH_PALETTE.vermilion,
    MONOGRAPH_PALETTE.bluish_green,
    MONOGRAPH_PALETTE.orange,
    MONOGRAPH_PALETTE.reddish_purple,
    MONOGRAPH_PALETTE.sky_blue,
    MONOGRAPH_PALETTE.black
]

"""
    monograph_theme(; fontsize = 11)

Return a clean publication-style `CairoMakie.Theme` using the Okabe-Ito palette.
"""
function monograph_theme(; fontsize::Real = 11)
    return Theme(
        fontsize = fontsize,
        figure_padding = (10, 14, 10, 10),
        palette = (color = MONOGRAPH_COLORS,),
        Axis = (
            topspinevisible = false,
            rightspinevisible = false,
            spinewidth = 0.9,
            xgridcolor = (:black, 0.08),
            ygridcolor = (:black, 0.08),
            xgridwidth = 0.7,
            ygridwidth = 0.7,
            xticksize = 4,
            yticksize = 4,
            xtickwidth = 0.8,
            ytickwidth = 0.8,
            titlesize = fontsize + 1,
            titlefont = :bold,
            xlabelsize = fontsize,
            ylabelsize = fontsize
        ),
        Legend = (
            framevisible = false,
            patchsize = (18, 10),
            rowgap = 3,
            labelsize = fontsize - 1
        ),
        Lines = (
            linewidth = 1.8,
        ),
        Scatter = (
            markersize = 7,
        )
    )
end

"""
    apply_monograph_theme!(; fontsize = 11)

Activate [`monograph_theme`](@ref) globally for subsequent `CairoMakie` figures.
"""
function apply_monograph_theme!(; fontsize::Real = 11)
    CairoMakie.set_theme!(monograph_theme(; fontsize))
    return nothing
end

"""
    save_figure(path, fig; px_per_unit = 2.0)

Save `fig` to `path` (creating any missing parent directory) and return `path`.
"""
function save_figure(path::AbstractString, fig; px_per_unit::Real = 2.0)
    dir = dirname(path)
    !isempty(dir) && mkpath(dir)
    CairoMakie.save(path, fig; px_per_unit = px_per_unit)
    return path
end

"""
    pareto_sweep_figure(psr::ParetoSweepResult;
        true_nterms = nothing, size = (860, 380))

Render a two-panel monograph figure for a [`ParetoSweepResult`](@ref):

  - Left panel: active term count `k(λ)` and model-selection score versus threshold `λ`
    (log-scaled over positive `λ`), marking the selected threshold `λ*`.
  - Right panel: sparsity-accuracy Pareto frontier (residual or rollout MSE versus active term
    count, floored at a small positive display value for exact-zero losses), highlighting the
    selected model and an optional `true_nterms` reference line.
"""
function pareto_sweep_figure(psr::ParetoSweepResult;
        true_nterms::Union{Nothing, Int} = nothing,
        size::Tuple{Int, Int} = (860, 380))
    return with_theme(monograph_theme()) do
        pos_idx = findall(>(0), psr.lambdas)
        λ_pos = Float64[psr.lambdas[i] for i in pos_idx]
        k_pos = Int[psr.nterms[i] for i in pos_idx]
        s_pos = Float64[psr.scores[i] for i in pos_idx]
        best_i = psr.best_index
        λ_best = Float64(psr.lambdas[best_i])
        k_best = psr.nterms[best_i]
        loss_best = Float64(psr.losses[best_i])

        crit_label = psr.criterion === :aicc ? "AICc" :
                     psr.criterion === :bic ? "BIC" : "Rollout MSE"

        fig = Figure(; size)

        # Panel (a): active terms and model-selection criterion vs λ
        k_max = isempty(k_pos) ? max(1, something(true_nterms, 0)) :
                max(maximum(k_pos), something(true_nterms, 0))
        k_step = max(1, ceil(Int, k_max / 6))
        k_ticks = collect(0:k_step:(k_max + k_step))

        ax_k = Axis(fig[1, 1];
            xscale = log10,
            yticks = k_ticks,
            xlabel = L"Threshold $\lambda$",
            ylabel = L"Active terms $k(\lambda)$",
            ylabelcolor = MONOGRAPH_PALETTE.blue,
            yticklabelcolor = MONOGRAPH_PALETTE.blue,
            title = "(a) Threshold sweep")

        ax_s = Axis(fig[1, 1];
            xscale = log10,
            yaxisposition = :right,
            ylabel = crit_label,
            ylabelcolor = MONOGRAPH_PALETTE.vermilion,
            yticklabelcolor = MONOGRAPH_PALETTE.vermilion,
            rightspinevisible = true,
            leftspinevisible = false,
            bottomspinevisible = false,
            topspinevisible = false,
            xgridvisible = false,
            ygridvisible = false,
            xticksvisible = false,
            xticklabelsvisible = false)
        hidespines!(ax_s, :l, :b, :t)
        linkxaxes!(ax_k, ax_s)

        sweep_entries = Any[]
        sweep_labels = Any[]

        if !isempty(pos_idx)
            l_k = lines!(ax_k, λ_pos, k_pos; color = MONOGRAPH_PALETTE.blue)
            s_k = scatter!(ax_k, λ_pos, k_pos; color = MONOGRAPH_PALETTE.blue)
            push!(sweep_entries, [l_k, s_k])
            push!(sweep_labels, L"$k(\lambda)$")

            finite_s = findall(isfinite, s_pos)
            if !isempty(finite_s)
                l_s = lines!(ax_s, λ_pos[finite_s], s_pos[finite_s];
                    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dash)
                s_s = scatter!(ax_s, λ_pos[finite_s], s_pos[finite_s];
                    color = MONOGRAPH_PALETTE.vermilion, marker = :utriangle)
                push!(sweep_entries, [l_s, s_s])
                push!(sweep_labels, crit_label)
            end
        end

        if true_nterms !== nothing
            h_true = hlines!(ax_k, [true_nterms];
                color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dot, linewidth = 1.4)
            push!(sweep_entries, h_true)
            push!(sweep_labels, "True support ($true_nterms)")
        end
        if λ_best > 0
            v_best = vlines!(ax_k, [λ_best];
                color = MONOGRAPH_PALETTE.grey, linestyle = :dashdot, linewidth = 1.2)
            push!(sweep_entries, v_best)
            push!(sweep_labels, L"Selected $\lambda^*$")
        end

        if !isempty(sweep_entries)
            Legend(fig[2, 1], sweep_entries, sweep_labels;
                orientation = :horizontal, nbanks = 2,
                tellheight = true, tellwidth = false)
        end

        # Panel (b): Pareto frontier (MSE vs active terms)
        valid_p = findall(l -> isfinite(l) && l >= 0, psr.losses)
        k_p_vals = Int[psr.nterms[i] for i in valid_p]
        if isfinite(loss_best) && loss_best >= 0
            push!(k_p_vals, k_best)
        end
        k_p_max = isempty(k_p_vals) ? max(1, something(true_nterms, 0)) :
                  max(maximum(k_p_vals), something(true_nterms, 0))
        k_p_step = max(1, ceil(Int, k_p_max / 6))
        k_p_ticks = collect(0:k_p_step:(k_p_max + k_p_step))

        loss_label = psr.criterion === :rollout ? "Rollout MSE" : "Residual MSE"
        ax_p = Axis(fig[1, 2];
            yscale = log10,
            xticks = k_p_ticks,
            xlabel = L"Active terms $k$",
            ylabel = loss_label,
            title = "(b) Sparsity–accuracy Pareto front")

        pos_losses = Float64[psr.losses[i] for i in valid_p if psr.losses[i] > 0]
        loss_floor = isempty(pos_losses) ? eps(Float64) :
                     max(1e-250, min(eps(Float64), minimum(pos_losses) / 10))
        has_p_legend = false
        if !isempty(valid_p)
            ord = sort(valid_p; by = i -> (psr.nterms[i], psr.losses[i]))
            ks = Int[psr.nterms[i] for i in ord]
            ls = Float64[max(Float64(psr.losses[i]), loss_floor) for i in ord]
            lines!(ax_p, ks, ls; color = MONOGRAPH_PALETTE.sky_blue, linewidth = 1.4)
            scatter!(ax_p, ks, ls;
                color = MONOGRAPH_PALETTE.blue, markersize = 7, label = "Candidates")
            has_p_legend = true
        end
        if isfinite(loss_best) && loss_best >= 0
            scatter!(ax_p, [k_best], [max(loss_best, loss_floor)];
                color = MONOGRAPH_PALETTE.vermilion, marker = :star5, markersize = 14,
                strokecolor = MONOGRAPH_PALETTE.black, strokewidth = 0.7,
                label = "Selected (k = $k_best)")
            has_p_legend = true
        end
        if true_nterms !== nothing
            vlines!(ax_p, [true_nterms];
                color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dot, linewidth = 1.4,
                label = "True k = $true_nterms")
            has_p_legend = true
        end
        if has_p_legend
            axislegend(ax_p; position = :rt)
        end

        return fig
    end
end

raw"""
    phase_comparison_figure(t_ref, z_ref, t_id, z_id;
        q_idx = 1, p_idx = 2,
        labels = ("Reference", "Identified"),
        xlabel = L"$q$", ylabel = L"$p$",
        tlabel = L"Time $t$",
        size = (840, 330))

Render a two-panel comparison of reference and identified trajectories: phase portrait `(q, p)`
on the left and coordinate time series `q(t)` on the right. `z_ref` and `z_id` are `d × N`
matrices whose columns are states.
"""
function phase_comparison_figure(t_ref, z_ref::AbstractMatrix, t_id, z_id::AbstractMatrix;
        q_idx::Int = 1, p_idx::Int = 2,
        labels::Tuple{AbstractString, AbstractString} = ("Reference", "Identified"),
        xlabel = L"$q$", ylabel = L"$p$", tlabel = L"Time $t$",
        size::Tuple{Int, Int} = (840, 330))
    return with_theme(monograph_theme()) do
        fig = Figure(; size)
        ax1 = Axis(fig[1, 1]; xlabel, ylabel, title = "(a) Phase-space orbit")
        lines!(ax1, vec(z_ref[q_idx, :]), vec(z_ref[p_idx, :]);
            color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = labels[1])
        lines!(ax1, vec(z_id[q_idx, :]), vec(z_id[p_idx, :]);
            color = MONOGRAPH_PALETTE.vermilion, linestyle = :dash, linewidth = 1.6,
            label = labels[2])
        axislegend(ax1; position = :rt)

        ax2 = Axis(fig[1, 2]; xlabel = tlabel, ylabel = xlabel, title = "(b) Trajectory evolution")
        lines!(ax2, t_ref, vec(z_ref[q_idx, :]);
            color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = labels[1])
        lines!(ax2, t_id, vec(z_id[q_idx, :]);
            color = MONOGRAPH_PALETTE.vermilion, linestyle = :dash, linewidth = 1.6,
            label = labels[2])
        axislegend(ax2; position = :rt)

        return fig
    end
end

raw"""
    energy_drift_figure(t, series;
        xlabel = L"Time $t$",
        ylabel = L"$|H(z(t)) - H(z(0))|$",
        title = "Hamiltonian Conservation",
        logscale = true,
        floor = 1e-16,
        size = (700, 320))

Plot energy drift curves `series` (an iterable of `label => values` pairs) over time grid `t`.
When `logscale = true`, values are clamped below at `floor` so exact zeros render cleanly.
"""
function energy_drift_figure(t, series;
        xlabel = L"Time $t$",
        ylabel = L"$|H(z(t)) - H(z(0))|$",
        title::AbstractString = "Hamiltonian Conservation",
        logscale::Bool = true,
        floor::Real = 1e-16,
        size::Tuple{Int, Int} = (700, 320))
    return with_theme(monograph_theme()) do
        fig = Figure(; size)
        ax = Axis(fig[1, 1];
            yscale = logscale ? log10 : identity,
            xlabel, ylabel, title)

        for (idx, (lbl, vals)) in enumerate(series)
            c = MONOGRAPH_COLORS[mod1(idx, length(MONOGRAPH_COLORS))]
            y = logscale ? max.(Float64.(vals), Float64(floor)) : Float64.(vals)
            lines!(ax, t, y; color = c, label = String(lbl))
        end
        axislegend(ax; position = :rb)

        return fig
    end
end

raw"""
    hamiltonian_slice_figure(grid, H_true, H_id;
        xlabel = L"Coordinate $q$",
        ylabel = L"$H(q, p_0) - H(q_0, p_0)$",
        title = "Hamiltonian Slice",
        size = (700, 320))

Compare true and identified Hamiltonians along a one-dimensional phase-space slice, shifted to
match at the first grid point to remove the additive gauge constant.
"""
function hamiltonian_slice_figure(grid, H_true, H_id;
        xlabel = L"Coordinate $q$",
        ylabel = L"$H(q, p_0) - H(q_0, p_0)$",
        title::AbstractString = "Hamiltonian Slice",
        size::Tuple{Int, Int} = (700, 320))
    return with_theme(monograph_theme()) do
        h_t = Float64.(H_true) .- Float64(first(H_true))
        h_i = Float64.(H_id) .- Float64(first(H_id))

        fig = Figure(; size)
        ax = Axis(fig[1, 1]; xlabel, ylabel, title)
        lines!(ax, grid, h_t;
            color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "True H")
        lines!(ax, grid, h_i;
            color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.8,
            label = "Identified H")
        axislegend(ax; position = :rt)

        return fig
    end
end

"""
    inclusion_bar_figure(labels, probs;
        threshold = 0.5,
        title = "Ensemble Inclusion Probabilities",
        size = (700, 320))

Render a horizontal bar chart of ensemble term inclusion probabilities with the selection
threshold marked as a vertical dashed line.
"""
function inclusion_bar_figure(labels::AbstractVector{<:AbstractString},
        probs::AbstractVector{<:Real};
        threshold::Real = 0.5,
        title::AbstractString = "Ensemble Inclusion Probabilities",
        size::Tuple{Int, Int} = (700, 320))
    return with_theme(monograph_theme()) do
        n = length(probs)
        colors = [p ≥ threshold ? MONOGRAPH_PALETTE.blue : MONOGRAPH_PALETTE.grey
                  for p in probs]

        fig = Figure(; size)
        ax = Axis(fig[1, 1];
            xlabel = "Inclusion probability",
            yticks = (1:n, String.(labels)),
            limits = ((0, 1.05), nothing),
            title)
        barplot!(ax, 1:n, Float64.(probs); direction = :x, color = colors)
        vlines!(ax, [Float64(threshold)];
            color = MONOGRAPH_PALETTE.vermilion, linestyle = :dash, linewidth = 1.5,
            label = "Threshold = $threshold")
        axislegend(ax; position = :rb)

        return fig
    end
end
