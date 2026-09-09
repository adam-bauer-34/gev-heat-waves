"""Two-panel Kuiper statistic figure: schematic of the calculation (A) next to
the ECDFs of the observed and misspecification Kuiper statistics (B).

Panel A is a flowchart of what actually happens in
``evt_heat_waves.era5.kuiper.kuiper_fitting``: one branch produces ``obs_k``,
the other produces ``mis_k`` via the common-random-number draw from the
free-shape fit. Panel B is the figure previously made by
``plot_kuiper_max_min_ecdf_alt`` in the analysis notebook.

Adam Michael Bauer
UChicago
"""

import matplotlib.pyplot as plt

from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from evt_heat_waves.config import MLE_FIT_ATTRS
from evt_heat_waves.utils import compute_ecdf
from evt_heat_waves.plotting.utils import make_figure_filename

# ---------------------------------------------------------------------------
# style constants: kept together so the schematic and the ECDF panel can be
# recolored in one place
# ---------------------------------------------------------------------------

# colorblind-safe palette; matches the first two entries of the prop_cycle in
# plotting_presets so the schematic branches read as the panel B curves
OBS_COLOR = "#000000"
MIS_COLOR = "#E69F00"
SHARED_COLOR = "#4D4D4D"

# box fills: very light tints of the branch colors
OBS_FILL = "#EDEDED"
MIS_FILL = "#FDF1DC"
SHARED_FILL = "#FFFFFF"

BOX_LW = 1.8
ARROW_LW = 1.8
BOX_FONTSIZE = 12.5
RESULT_FONTSIZE = 16
PANEL_LABEL_FONTSIZE = 18

# the boxstyle pad is drawn *outside* the nominal box rect, so the layout below
# has to leave room for it or the top box gets clipped at the axes edge
BOX_PAD = 0.006
BOXSTYLE = f"round,pad={BOX_PAD},rounding_size=0.012"

# ---------------------------------------------------------------------------
# wording that tracks the run: which extremum was fit, and which anomaly the
# fit was run on. Anomaly keys are the suffixes the Kuiper variables carry (the
# same keys as suffix_map in era5.kuiper.kuiper_fitting)
# ---------------------------------------------------------------------------

# the input box wants an adjective, the draw box and panel B legend a plural
EXTREMUM_ADJ = {"max": "annual maximum", "min": "annual minimum"}
EXTREMUM_NOUN = {"max": "maxima", "min": "minima"}

# appended to the input box's first line; raw data has no anomaly clause
ANOM_CLAUSES = {
    "raw": "",
    "anom_annmean": " anomalies relative to annual mean",
    "anom_trend": " anomalies relative to warming trend",
}


def _lookup(table, key, what, override):
    """Table lookup that names the valid keys and the escape hatch on miss."""

    try:
        return table[key]

    except KeyError:
        raise ValueError(
            f"No {what} for {key!r}. Expected one of: {list(table)}. "
            f"Pass {override}= to override."
        ) from None


def _resolve_data_label(k_type, ex_type):
    """First line of the input box for this extremum and anomaly type."""

    adj = _lookup(EXTREMUM_ADJ, ex_type, "input-box wording", "data_label")
    clause = _lookup(ANOM_CLAUSES, k_type, "input-box wording", "data_label")

    return f"ERA5 {adj} $T_{{2m}}${clause}"


def _resolve_extremum_noun(ex_type):
    """Plural noun for the synthetic draws in the schematic and legend."""

    return _lookup(EXTREMUM_NOUN, ex_type, "plural noun", "extremum_noun")


def _resolve_family(fit):
    """Name and fixed-shape annotation for the constrained fit being tested.

    A 'gumbel' fit pins the shape at zero; the other fixed-shape fits pin it at
    some negative value, which is a Weibull. That pinned value is the xi the
    data is *assumed* to have, so it's written as xi* rather than a number.

    Returns
    -------
    (family, shape_note): tuple of str
        distribution name, and the parenthesised constraint for the fit boxes
    """

    attrs = _lookup(MLE_FIT_ATTRS, fit, "fit attributes", "family")

    # the schematic contrasts a pinned shape against the free-shape fit, so a
    # fit that estimates the shape has no misspecification test to draw
    if "shape" in attrs["param_names"]:
        raise ValueError(
            f"Fit type {fit!r} leaves the shape parameter free, so there is no "
            f"misspecification test for this schematic to describe. Expected a "
            f"fit that pins the shape (e.g. 'stat_gumbel', 'stat_minxi')."
        )

    if "gumbel" in fit:
        return "Gumbel", r"$\xi \equiv 0$"

    return "Weibull", r"$\xi \equiv \xi^{*}$"


def _fmt_bound(value):
    """Render a shape bound without trailing zeros: -0.5 -> '-0.5', 0.0 -> '0'."""

    return f"{value:g}"


def _resolve_free_shape_note(fit):
    """The shape constraint shown in the fit boxes of the free-shape figure.

    Free-shape fits still bound the shape (stat_new to [-0.5, 0], stat to
    [-1, 1]), and that interval is the point of the supplementary figure, so
    it's spelled out rather than written as 'free'.
    """

    attrs = _lookup(MLE_FIT_ATTRS, fit, "fit attributes", "shape_note")

    # mirror image of _resolve_family: this figure has no fixed-shape null, so
    # a fit that pins the shape isn't what it describes
    if "shape" not in attrs["param_names"]:
        raise ValueError(
            f"Fit type {fit!r} pins the shape parameter, so its Kuiper output "
            f"has a misspecification test. Use plot_kuiper_schematic_ecdf for "
            f"that; this figure is for fits that estimate the shape."
        )

    lo, hi = attrs.get("bounds", {}).get("shape", (None, None))

    if lo is None or hi is None:
        return r"$\xi$ free"

    return rf"${_fmt_bound(lo)} \leq \xi \leq {_fmt_bound(hi)}$"


# ---------------------------------------------------------------------------
# schematic geometry, in axes-fraction coordinates of panel A
# ---------------------------------------------------------------------------

# the two branches sit in the left/right columns; the shared input spans both
COL_L, COL_R = 0.255, 0.745
BOX_W = 0.45
RESULT_W = 0.30

# the shared input box spans both columns exactly, so their outer edges line up
INPUT_W = (COL_R - COL_L) + BOX_W

# row heights: two- vs three-line boxes, plus the terminal result boxes
H_SMALL = 0.095
H_LARGE = 0.130
H_RESULT = 0.085

# vertical stacking. The right branch is the long one, so it sets the rows; the
# left branch reuses the rows it needs and runs a long arrow to the result.
STACK_TOP = 1.0 - BOX_PAD
ROW_GAP = 0.062
STACK_HEIGHTS = [H_SMALL, H_SMALL, H_LARGE, H_SMALL, H_LARGE, H_RESULT]


def _stack_centers(top, heights, gap):
    """Vertical box centers for a stack running downward from ``top``."""

    centers, y = [], top
    for h in heights:
        centers.append(y - h / 2)
        y -= h + gap

    return centers


# row centers: [input, fit, draw, refit, kuiper, result]
ROWS = _stack_centers(STACK_TOP, STACK_HEIGHTS, ROW_GAP)
ROW_INPUT, ROW_FIT, ROW_DRAW, ROW_REFIT, ROW_KUIPER, ROW_RESULT = ROWS

# the branch elbow sits halfway down the gap below the shared input box
SPLIT_Y = ROW_INPUT - H_SMALL / 2 - ROW_GAP / 2


def _draw_box(
    ax,
    xc,
    yc,
    text,
    facecolor,
    edgecolor,
    width=BOX_W,
    height=H_SMALL,
    fontsize=BOX_FONTSIZE,
    fontweight="normal",
    boxstyle=BOXSTYLE,
    lw=BOX_LW,
    textcolor="black",
    zorder=3,
):
    """Draw a single rounded flowchart box and return its (xc, yc, w, h).

    Coordinates are box centers in axes fraction, which keeps the row/column
    layout above readable as a table of positions.
    """

    ax.add_patch(
        FancyBboxPatch(
            (xc - width / 2, yc - height / 2),
            width,
            height,
            boxstyle=boxstyle,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=lw,
            mutation_aspect=1.0,
            transform=ax.transAxes,
            zorder=zorder,
        )
    )

    ax.text(
        xc,
        yc,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=textcolor,
        linespacing=1.45,
        transform=ax.transAxes,
        zorder=zorder + 1,
    )

    return (xc, yc, width, height)


def _arrow(ax, start, end, color, lw=ARROW_LW, mutation_scale=16, linestyle="-"):
    """Draw a straight arrow between two axes-fraction points."""

    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=lw,
            linestyle=linestyle,
            color=color,
            shrinkA=0,
            shrinkB=0,
            transform=ax.transAxes,
            zorder=2,
        )
    )


def _draw_result_box(ax, xc, label, color, width=RESULT_W, height=H_RESULT):
    """Draw a terminal (result) box: heavier border, branch-colored label."""

    return _draw_box(
        ax,
        xc,
        ROW_RESULT,
        label,
        "white",
        color,
        width=width,
        height=height,
        fontsize=RESULT_FONTSIZE,
        fontweight="bold",
        lw=BOX_LW + 1.2,
        textcolor=color,
    )


def _arrow_between(ax, box_from, box_to, color, **kwargs):
    """Vertical arrow from the bottom edge of one box to the top of another."""

    x_from, y_from, _, h_from = box_from
    x_to, y_to, _, h_to = box_to

    _arrow(
        ax,
        (x_from, y_from - h_from / 2),
        (x_to, y_to + h_to / 2),
        color,
        **kwargs,
    )


def _draw_schematic_annotations(ax, note_panel):
    """The two italic notes both flowcharts end with.

    ``note_panel`` is the letter of the ECDF panel the schematic feeds, which
    differs between the standalone figures (B) and the stacked one (B and D).
    """

    # label the long left arrow rather than leaving it bare: the white bbox
    # breaks the shaft, which reads as an edge annotation
    ax.text(
        COL_L,
        (ROW_DRAW + ROW_RESULT) / 2,
        "Departure of the\nobservations from\nthe fitted model",
        ha="center",
        va="center",
        fontsize=11.5,
        style="italic",
        color=SHARED_COLOR,
        linespacing=1.4,
        transform=ax.transAxes,
        zorder=4,
        bbox=dict(facecolor="white", edgecolor="none", pad=4.0),
    )

    # closing note tying the schematic to its ECDF panel
    ax.text(
        0.5,
        ROW_RESULT - H_RESULT / 2 - 0.035,
        "Repeated at every land gridcell "
        rf"$\longrightarrow$ Distributions in panel {note_panel}",
        ha="center",
        va="center",
        fontsize=12,
        style="italic",
        color=SHARED_COLOR,
        transform=ax.transAxes,
    )


def draw_kuiper_schematic(ax, data_label=None, extremum_noun="maxima",
                          family="Gumbel", shape_note=r"$\xi \equiv 0$",
                          n_reps_label=None, note_panel="B"):
    """Draw the flowchart explaining how obs_k and mis_k are computed.

    Parameters
    ----------
    ax: matplotlib.axes.Axes
        axes to draw into; all spines/ticks are removed

    data_label: str or None
        first line of the input box, naming what the sample is. None falls
        back to the annual-maximum, annual-mean-anomaly wording; see
        _resolve_data_label for how it's normally built

    extremum_noun: str
        plural noun for the synthetic draws, from EXTREMUM_NOUN

    family: str
        name of the constrained distribution being tested ('Gumbel' or
        'Weibull'), from _resolve_family

    shape_note: str
        the parenthesised shape constraint shown in the fit boxes

    n_reps_label: str or None
        replicate count to name in the averaging line of the final
        misspecification box. None (the n_reps=1 default of the pipeline) drops
        that line, since there's nothing to average over

    note_panel: str
        letter of the ECDF panel the closing note points at
    """

    if data_label is None:
        data_label = _resolve_data_label("anom_annmean", "max")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    # ---- shared input -----------------------------------------------------
    box_data = _draw_box(
        ax,
        0.5,
        ROW_INPUT,
        f"{data_label}\n"
        r"at one land gridcell: "
        r"$\{x_t\}_{t=T_{\mathrm{min}}}^{N_{\mathrm{years}}}$",
        SHARED_FILL,
        SHARED_COLOR,
        width=INPUT_W,
    )

    # split the shared input into the two branches with an elbow. linestyle is
    # forced: the rcParams prop_cycle otherwise hands these lines 'dashed'
    ax.plot(
        [0.5, 0.5],
        [box_data[1] - H_SMALL / 2, SPLIT_Y],
        color=SHARED_COLOR,
        lw=ARROW_LW,
        linestyle="solid",
        transform=ax.transAxes,
        zorder=2,
        solid_capstyle="butt",
    )
    ax.plot(
        [COL_L, COL_R],
        [SPLIT_Y, SPLIT_Y],
        color=SHARED_COLOR,
        lw=ARROW_LW,
        linestyle="solid",
        transform=ax.transAxes,
        zorder=2,
        solid_capstyle="round",
    )

    # ---- left branch: observed Kuiper statistic ---------------------------
    box_fit_fix = _draw_box(
        ax,
        COL_L,
        ROW_FIT,
        f"Fit {family} to $\\{{x_t\\}}$ using MLE\n"
        f"({shape_note}): " r"$\hat{\mu},\ \hat{\sigma}$",
        OBS_FILL,
        OBS_COLOR,
    )
    _arrow(ax, (COL_L, SPLIT_Y), (COL_L, ROW_FIT + H_SMALL / 2), OBS_COLOR)

    box_k_obs = _draw_box(
        ax,
        COL_L,
        ROW_DRAW,
        "Kuiper distance between\n"
        r"empirical CDF of $\{x_t\}$ and"
        "\n"
        f"{family}" r"($\hat{\mu},\hat{\sigma}$) CDF",
        OBS_FILL,
        OBS_COLOR,
        height=H_LARGE,
    )
    _arrow_between(ax, box_fit_fix, box_k_obs, OBS_COLOR)

    # ---- right branch: misspecification Kuiper statistic ------------------
    box_fit_free = _draw_box(
        ax,
        COL_R,
        ROW_FIT,
        r"Fit GEV to $\{x_t\}$ with $\xi$ free using MLE" "\n"
        r"$\tilde{\xi},\ \tilde{\mu},\ \tilde{\sigma}$",
        MIS_FILL,
        MIS_COLOR,
    )
    _arrow(ax, (COL_R, SPLIT_Y), (COL_R, ROW_FIT + H_SMALL / 2), MIS_COLOR)

    box_draw = _draw_box(
        ax,
        COL_R,
        ROW_DRAW,
        f"Draw $N_{{\\mathrm{{years}}}}$ synthetic {extremum_noun}\n"
        r"$x_t^{*} \sim \mathrm{GEV}(\tilde{\xi},\tilde{\mu},\tilde{\sigma})$",
        MIS_FILL,
        MIS_COLOR,
        height=H_LARGE,
    )
    _arrow_between(ax, box_fit_free, box_draw, MIS_COLOR)

    box_refit = _draw_box(
        ax,
        COL_R,
        ROW_REFIT,
        f"Fit {family} to $\\{{x_t^{{*}}\\}}$ using MLE\n"
        f"({shape_note}): " r"$\hat{\mu}^{*},\ \hat{\sigma}^{*}$",
        MIS_FILL,
        MIS_COLOR,
    )
    _arrow_between(ax, box_draw, box_refit, MIS_COLOR)

    k_mis_text = (
        "Kuiper distance between\n"
        r"empirical CDF of $\{x_t^{*}\}$ and"
        "\n"
        f"{family}" r"($\hat{\mu}^{*},\hat{\sigma}^{*}$) CDF"
    )
    if n_reps_label is not None:
        k_mis_text += f",\naveraged over {n_reps_label} replicates"

    box_k_mis = _draw_box(
        ax,
        COL_R,
        ROW_KUIPER,
        k_mis_text,
        MIS_FILL,
        MIS_COLOR,
        height=H_LARGE,
    )
    _arrow_between(ax, box_refit, box_k_mis, MIS_COLOR)

    # ---- results ----------------------------------------------------------
    box_v_obs = _draw_result_box(ax, COL_L, r"$V_{\mathrm{obs}}$", OBS_COLOR)
    _arrow_between(ax, box_k_obs, box_v_obs, OBS_COLOR)

    box_v_mis = _draw_result_box(ax, COL_R, r"$V_{\mathrm{syn}}$", MIS_COLOR)
    _arrow_between(ax, box_k_mis, box_v_mis, MIS_COLOR)

    _draw_schematic_annotations(ax, note_panel)


def plot_kuiper_schematic_ecdf(
    ds_max,
    k_type,
    ex_type="max",
    fit="stat_gumbel",
    k_min=0.09,
    k_max=0.38,
    xlim=True,
    data_label=None,
    n_reps_label=None,
    figsize=(16.5, 8.0),
    save_figs=False,
    filename_args=("kuiper_schematic", None, "png"),
):
    """Two-panel figure: schematic of the Kuiper calculation + ECDFs.

    Parameters
    ----------
    ds_max: xarray.Dataset
        the Kuiper output dataset, containing 'obs_k_{k_type}' and
        'mis_k_{k_type}'

    k_type: str
        the anomaly-type suffix (e.g., 'anom_annmean')

    ex_type: str
        'max' or 'min', matching the extremum the fit was run on. Sets the
        wording in the input box, the draw box, and the panel B legend

    fit: str
        the MLE fit type the Kuiper statistics came from. Fits with 'gumbel'
        in the name pin the shape at zero and are drawn as Gumbel; the other
        fixed-shape fits pin it at a negative value and are drawn as Weibull

    k_min, k_max: float
        x-axis limits for panel B; k_max also caps the values kept, matching
        the notebook version of this plot

    xlim: bool
        whether to apply (k_min, k_max) to panel B

    data_label: str or None
        first line of the schematic's input box. None builds the wording from
        k_type and ex_type

    n_reps_label: str or None
        replicate count named in the schematic; None matches the n_reps=1
        default of the Kuiper pipeline

    figsize: tuple
        figure size in inches

    save_figs: bool
        whether to write the figure to disk

    filename_args: tuple
        passed to make_figure_filename as (name, outdir, ext)

    Returns
    -------
    fig, (ax_schematic, ax_ecdf)
    """

    extremum_noun = _resolve_extremum_noun(ex_type)
    family, shape_note = _resolve_family(fit)

    def draw(ax):
        draw_kuiper_schematic(
            ax,
            data_label=data_label or _resolve_data_label(k_type, ex_type),
            extremum_noun=extremum_noun,
            family=family,
            shape_note=shape_note,
            n_reps_label=n_reps_label,
        )

    return _plot_two_panel(
        ds_max,
        k_type,
        null_var="mis_k_",
        obs_label=f"ERA5 versus {family} Fit " r"($V_{\mathrm{obs}}$)",
        null_label=f"Synthetic {extremum_noun.capitalize()} versus {family} Fit "
                   r"($V_{\mathrm{syn}}$)",
        draw_schematic=draw,
        k_min=k_min,
        k_max=k_max,
        xlim=xlim,
        figsize=figsize,
        save_figs=save_figs,
        filename_args=filename_args,
    )


def _ecdf_panel(ax, ds_max, k_type, null_var, obs_label, null_label,
                k_min, k_max, xlim):
    """Draw the observed vs null Kuiper ECDFs into one axes."""

    obs_k = ds_max["obs_k_" + k_type].values.flatten()
    null_k = ds_max[null_var + k_type].values.flatten()

    # ignore the -1 sentinel (too few years) and the ocean NaNs
    obs_k = obs_k[(obs_k >= 0.0) & (obs_k < k_max)]
    null_k = null_k[(null_k >= 0.0) & (null_k < k_max)]

    obs_x, obs_p = compute_ecdf(obs_k, extend_lower=True, extend_upper=False)
    null_x, null_p = compute_ecdf(null_k, extend_lower=True, extend_upper=False)

    ax.plot(obs_x, obs_p, color=OBS_COLOR, linestyle="solid", linewidth=3,
            label=obs_label)
    ax.plot(null_x, null_p, color=MIS_COLOR, linestyle="dashed", linewidth=2.5,
            label=null_label)

    ax.set_xlabel("Kuiper statistic")
    ax.set_ylabel("CDF")
    ax.set_ylim((0, 1.02))
    ax.legend(loc="lower right", fontsize=13)

    if xlim:
        ax.set_xlim((k_min, k_max))


def _panel_label(ax, label):
    """Bold panel letter, placed outside the axes so it collides with nothing."""

    ax.text(
        -0.02,
        1.02,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_FONTSIZE,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _schematic_ecdf_row(fig, gs_cell_left, gs_cell_right, draw_schematic,
                        ecdf_kwargs, labels):
    """One schematic + ECDF row, returning (schematic axes, ECDF axes).

    The ECDF cell is padded vertically so its axes doesn't stretch to the full
    height of the (tall) schematic beside it.
    """

    ax_schematic = fig.add_subplot(gs_cell_left)

    # invisible axes over the whole right cell, so its panel letter sits at the
    # same height as the schematic's rather than at the top of the padded axes
    ax_right_label = fig.add_subplot(gs_cell_right)
    ax_right_label.set_axis_off()

    gs_padded = gs_cell_right.subgridspec(3, 1, height_ratios=[0.14, 1.0, 0.14])
    ax_ecdf = fig.add_subplot(gs_padded[1, 0])

    draw_schematic(ax_schematic)
    _ecdf_panel(ax_ecdf, **ecdf_kwargs)

    for ax, label in zip((ax_schematic, ax_right_label), labels):
        _panel_label(ax, label)

    return ax_schematic, ax_ecdf


def _save(fig, save_figs, filename_args):
    """Write the figure out if asked, and say where it went."""

    if save_figs:
        fname = make_figure_filename(*filename_args)
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {fname}")


def _plot_two_panel(ds_max, k_type, null_var, obs_label, null_label,
                    draw_schematic, k_min, k_max, xlim, figsize, save_figs,
                    filename_args):
    """Assemble the schematic + ECDF figure around a given panel A drawer.

    Both single-row figures differ only in which null they compare the observed
    Kuiper statistic against and which flowchart explains it, so the layout,
    curve styling, panel labels and saving live here.
    """

    fig = plt.figure(figsize=figsize, constrained_layout=True)

    # the extra figure width goes to the ECDF panel: the schematic's boxes are
    # sized in axes fractions, so narrowing it would crowd the widest boxes
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.1])

    ax_a, ax_b = _schematic_ecdf_row(
        fig,
        gs[0, 0],
        gs[0, 1],
        draw_schematic,
        dict(
            ds_max=ds_max,
            k_type=k_type,
            null_var=null_var,
            obs_label=obs_label,
            null_label=null_label,
            k_min=k_min,
            k_max=k_max,
            xlim=xlim,
        ),
        ("A", "B"),
    )

    _save(fig, save_figs, filename_args)

    return fig, (ax_a, ax_b)


def draw_kuiper_bootstrap_schematic(ax, data_label=None,
                                    extremum_noun="maxima",
                                    shape_note=r"$\xi$ free",
                                    note_panel="B"):
    """Flowchart for a free-shape fit: obs_k against its parametric bootstrap.

    Different topology from draw_kuiper_schematic. There, two competing fits
    are made and the branches split above them. Here a single GEV fit is both
    the model under test and the distribution the synthetic draws come from, so
    the fit box spans the figure and the branches split *below* it.

    Parameters
    ----------
    ax: matplotlib.axes.Axes
        axes to draw into; all spines/ticks are removed

    data_label: str or None
        first line of the input box; see _resolve_data_label

    extremum_noun: str
        plural noun for the synthetic draws, from EXTREMUM_NOUN

    shape_note: str
        the parenthesised shape constraint, from _resolve_free_shape_note

    note_panel: str
        letter of the ECDF panel the closing note points at
    """

    if data_label is None:
        data_label = _resolve_data_label("anom_annmean", "max")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    # ---- shared input, then the one fit both branches hang off -------------
    _draw_box(
        ax,
        0.5,
        ROW_INPUT,
        f"{data_label}\n"
        r"at one land gridcell: "
        r"$\{x_t\}_{t=T_{\mathrm{min}}}^{N_{\mathrm{years}}}$",
        SHARED_FILL,
        SHARED_COLOR,
        width=INPUT_W,
    )

    box_fit = _draw_box(
        ax,
        0.5,
        ROW_FIT,
        r"Fit GEV to $\{x_t\}$ using MLE" "\n"
        f"({shape_note}): "
        r"$\hat{\xi},\ \hat{\mu},\ \hat{\sigma}$",
        SHARED_FILL,
        SHARED_COLOR,
        width=INPUT_W,
    )
    _arrow(
        ax,
        (0.5, ROW_INPUT - H_SMALL / 2),
        (0.5, ROW_FIT + H_SMALL / 2),
        SHARED_COLOR,
    )

    # the split sits below the fit box, in the gap above the next row
    split_y = ROW_FIT - H_SMALL / 2 - ROW_GAP / 2
    ax.plot(
        [0.5, 0.5],
        [box_fit[1] - H_SMALL / 2, split_y],
        color=SHARED_COLOR,
        lw=ARROW_LW,
        linestyle="solid",
        transform=ax.transAxes,
        zorder=2,
        solid_capstyle="butt",
    )
    ax.plot(
        [COL_L, COL_R],
        [split_y, split_y],
        color=SHARED_COLOR,
        lw=ARROW_LW,
        linestyle="solid",
        transform=ax.transAxes,
        zorder=2,
        solid_capstyle="round",
    )

    # ---- left branch: the observed Kuiper statistic ------------------------
    box_k_obs = _draw_box(
        ax,
        COL_L,
        ROW_DRAW,
        "Kuiper distance between\n"
        r"empirical CDF of $\{x_t\}$ and"
        "\n"
        r"GEV($\hat{\xi},\hat{\mu},\hat{\sigma}$) CDF",
        OBS_FILL,
        OBS_COLOR,
        height=H_LARGE,
    )
    _arrow(ax, (COL_L, split_y), (COL_L, ROW_DRAW + H_LARGE / 2), OBS_COLOR)

    # ---- right branch: the parametric bootstrap null -----------------------
    box_draw = _draw_box(
        ax,
        COL_R,
        ROW_DRAW,
        f"Draw $N_{{\\mathrm{{years}}}}$ synthetic {extremum_noun}\n"
        r"$x_t^{*} \sim \mathrm{GEV}(\hat{\xi},\hat{\mu},\hat{\sigma})$",
        MIS_FILL,
        MIS_COLOR,
        height=H_LARGE,
    )
    _arrow(ax, (COL_R, split_y), (COL_R, ROW_DRAW + H_LARGE / 2), MIS_COLOR)

    box_refit = _draw_box(
        ax,
        COL_R,
        ROW_REFIT,
        r"Fit GEV to $\{x_t^{*}\}$ using MLE" "\n"
        f"({shape_note}): "
        r"$\hat{\xi}^{*},\ \hat{\mu}^{*},\ \hat{\sigma}^{*}$",
        MIS_FILL,
        MIS_COLOR,
    )
    _arrow_between(ax, box_draw, box_refit, MIS_COLOR)

    box_k_syn = _draw_box(
        ax,
        COL_R,
        ROW_KUIPER,
        "Kuiper distance between\n"
        r"empirical CDF of $\{x_t^{*}\}$ and"
        "\n"
        r"GEV($\hat{\xi}^{*},\hat{\mu}^{*},\hat{\sigma}^{*}$) CDF",
        MIS_FILL,
        MIS_COLOR,
        height=H_LARGE,
    )
    _arrow_between(ax, box_refit, box_k_syn, MIS_COLOR)

    # ---- results -----------------------------------------------------------
    box_v_obs = _draw_result_box(ax, COL_L, r"$V_{\mathrm{obs}}$", OBS_COLOR)
    _arrow_between(ax, box_k_obs, box_v_obs, OBS_COLOR)

    box_v_syn = _draw_result_box(ax, COL_R, r"$V_{\mathrm{syn}}$", MIS_COLOR)
    _arrow_between(ax, box_k_syn, box_v_syn, MIS_COLOR)

    _draw_schematic_annotations(ax, note_panel)


def plot_kuiper_bootstrap_schematic_ecdf(
    ds_max,
    k_type,
    ex_type="max",
    fit="stat_new",
    k_min=0.09,
    k_max=0.38,
    xlim=True,
    data_label=None,
    figsize=(16.5, 8.0),
    save_figs=False,
    filename_args=("kuiper_bootstrap_schematic", None, "png"),
):
    """Supplementary two-panel figure for a free-shape fit (e.g. 'stat_new').

    Same layout as plot_kuiper_schematic_ecdf, but the null is the parametric
    bootstrap 'syn_k' rather than the misspecification 'mis_k': there is no
    misspecification test when the fit estimates the shape itself.

    Parameters
    ----------
    ds_max: xarray.Dataset
        the Kuiper output dataset, containing 'obs_k_{k_type}' and
        'syn_k_{k_type}'

    k_type: str
        the anomaly-type suffix (e.g., 'anom_annmean')

    ex_type: str
        'max' or 'min', matching the extremum the fit was run on

    fit: str
        the MLE fit type the Kuiper statistics came from; must be one that
        estimates the shape parameter. Its shape bounds are quoted in the fit
        boxes

    k_min, k_max: float
        x-axis limits for panel B; k_max also caps the values kept

    xlim: bool
        whether to apply (k_min, k_max) to panel B

    data_label: str or None
        first line of the schematic's input box. None builds the wording from
        k_type and ex_type

    figsize: tuple
        figure size in inches

    save_figs: bool
        whether to write the figure to disk

    filename_args: tuple
        passed to make_figure_filename as (name, outdir, ext)

    Returns
    -------
    fig, (ax_schematic, ax_ecdf)
    """

    extremum_noun = _resolve_extremum_noun(ex_type)
    shape_note = _resolve_free_shape_note(fit)

    def draw(ax):
        draw_kuiper_bootstrap_schematic(
            ax,
            data_label=data_label or _resolve_data_label(k_type, ex_type),
            extremum_noun=extremum_noun,
            shape_note=shape_note,
        )

    return _plot_two_panel(
        ds_max,
        k_type,
        null_var="syn_k_",
        obs_label=r"ERA5 versus GEV Fit ($V_{\mathrm{obs}}$)",
        null_label=f"Synthetic {extremum_noun.capitalize()} versus GEV Fit "
                   r"($V_{\mathrm{syn}}$)",
        draw_schematic=draw,
        k_min=k_min,
        k_max=k_max,
        xlim=xlim,
        figsize=figsize,
        save_figs=save_figs,
        filename_args=filename_args,
    )


def plot_kuiper_stacked_ecdf(
    ds_free,
    ds_fixed,
    k_type,
    ex_type="max",
    fit_free="stat_new",
    fit_fixed="stat_gumbel",
    k_min=0.09,
    k_max=0.38,
    xlim=True,
    data_label=None,
    n_reps_label=None,
    figsize=(16.5, 16.0),
    save_figs=False,
    filename_args=("kuiper_schematic_stacked", None, "png"),
):
    """Four-panel figure stacking both Kuiper comparisons.

    Top row (A, B): the free-shape fit, whose null is the parametric bootstrap
    and which therefore neglects model misspecification. Bottom row (C, D): the
    fixed-shape fit, whose null carries the cost of pinning the shape.

    The two rows come from different fits, so they need their own Kuiper
    datasets: ds_free must carry 'syn_k_{k_type}' and ds_fixed 'mis_k_{k_type}'.

    Parameters
    ----------
    ds_free: xarray.Dataset
        Kuiper output from the free-shape fit, for panels A and B

    ds_fixed: xarray.Dataset
        Kuiper output from the fixed-shape fit, for panels C and D

    k_type: str
        the anomaly-type suffix (e.g., 'anom_annmean')

    ex_type: str
        'max' or 'min', matching the extremum both fits were run on

    fit_free: str
        the free-shape MLE fit type ds_free came from

    fit_fixed: str
        the fixed-shape MLE fit type ds_fixed came from

    k_min, k_max: float
        x-axis limits for the ECDF panels; k_max also caps the values kept

    xlim: bool
        whether to apply (k_min, k_max) to the ECDF panels

    data_label: str or None
        first line of both input boxes. None builds the wording from k_type
        and ex_type

    n_reps_label: str or None
        replicate count named in the bottom schematic; None matches the
        n_reps=1 default of the Kuiper pipeline

    figsize: tuple
        figure size in inches

    save_figs: bool
        whether to write the figure to disk

    filename_args: tuple
        passed to make_figure_filename as (name, outdir, ext)

    Returns
    -------
    fig, (ax_a, ax_b, ax_c, ax_d)
    """

    extremum_noun = _resolve_extremum_noun(ex_type)
    free_shape_note = _resolve_free_shape_note(fit_free)
    family, shape_note = _resolve_family(fit_fixed)

    data_label = data_label or _resolve_data_label(k_type, ex_type)

    def draw_top(ax):
        draw_kuiper_bootstrap_schematic(
            ax,
            data_label=data_label,
            extremum_noun=extremum_noun,
            shape_note=free_shape_note,
            note_panel="B",
        )

    def draw_bottom(ax):
        draw_kuiper_schematic(
            ax,
            data_label=data_label,
            extremum_noun=extremum_noun,
            family=family,
            shape_note=shape_note,
            n_reps_label=n_reps_label,
            note_panel="D",
        )

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.1])

    ax_a, ax_b = _schematic_ecdf_row(
        fig,
        gs[0, 0],
        gs[0, 1],
        draw_top,
        dict(
            ds_max=ds_free,
            k_type=k_type,
            null_var="syn_k_",
            obs_label=r"ERA5 versus GEV Fit ($V_{\mathrm{obs}}$)",
            null_label=f"Synthetic {extremum_noun.capitalize()} versus GEV Fit "
                       r"($V_{\mathrm{syn}}$)",
            k_min=k_min,
            k_max=k_max,
            xlim=xlim,
        ),
        ("A", "B"),
    )

    ax_c, ax_d = _schematic_ecdf_row(
        fig,
        gs[1, 0],
        gs[1, 1],
        draw_bottom,
        dict(
            ds_max=ds_fixed,
            k_type=k_type,
            null_var="mis_k_",
            obs_label=f"ERA5 versus {family} Fit " r"($V_{\mathrm{obs}}$)",
            null_label=f"Synthetic {extremum_noun.capitalize()} versus {family}"
                       r" Fit ($V_{\mathrm{syn}}$)",
            k_min=k_min,
            k_max=k_max,
            xlim=xlim,
        ),
        ("C", "D"),
    )

    _save(fig, save_figs, filename_args)

    return fig, (ax_a, ax_b, ax_c, ax_d)
