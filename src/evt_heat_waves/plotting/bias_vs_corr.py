import warnings

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull, QhullError
from scipy.stats import linregress
import pandas as pd

from evt_heat_waves.config import (
    MLE_FIT_ATTRS,
    CHECKS_PATH,
    FIGS_PATH,
    ERA5_PATH,
    MIP_FIT_PATH_DICT,
)
from evt_heat_waves.mip_fit.cmip_dataclass import CMIP6EnsembleConfig
from evt_heat_waves.plotting.utils import make_figure_filename
from evt_heat_waves.utils import extract_model_name

# Set color and marker sets for CMIP models
# 10 High-Contrast, Colorblind-Friendly Hex Codes (Paul Tol / Okabe-Ito)
colors = ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', 
          '#AA3377', '#EE7733', '#009988', '#332288', '#BBBBBB']

# Marker Set
markers = ['o', 's', 'D', '^', 'v', 'P', 'X', '*', 'h', 'p'] # Circle, Square, Diamond

title_map = {
    'loc': 'Location Parameter',
    'loc_t': 'Location Parameter Trend',
    'scale': 'Scale Parameter',
    'scale_t': 'Scale Parameter Trend',
    'shape': 'Shape Parameter',
    'shape_t': 'Shape Parameter Trend'
}

xlabel_map = {
    'loc': r'$\mu^{ERA5}_0$ ($^\circ$C)',
    'loc_t': r"$\mu^{ERA5}_1'$ ($^\circ$C/decade)",
    'scale': r'$\sigma^{ERA5}_0$ ($^\circ$C)',
    'scale_t': r"$\sigma^{ERA5}_1'$ ($^\circ$C/decade)",
    'shape': r'$\xi^{ERA5}_0$ ($-$)',
    'shape_t': r"$\xi^{ERA5}_1'$ (decade$^{-1}$)"
}

ylabel_maps = {
    'cmip': {
        'loc': r'$\mu^{CMIP}_0$ ($^\circ$C)',
        'loc_t': r"$\mu^{CMIP}_1'$ ($^\circ$C/decade)",
        'scale': r'$\sigma^{CMIP}_0$ ($^\circ$C)',
        'scale_t': r"$\sigma^{CMIP}_1'$ ($^\circ$C/decade)",
        'shape': r'$\xi^{CMIP}_0$ ($-$)',
        'shape_t': r"$\xi^{CMIP}_1'$ (decade$^{-1}$)"
    },
    'amip': {
        'loc': r'$\mu^{AMIP}_0$ ($^\circ$C)',
        'loc_t': r"$\mu^{AMIP}_1'$ ($^\circ$C/decade)",
        'scale': r'$\sigma^{AMIP}_0$ ($^\circ$C)',
        'scale_t': r"$\sigma^{AMIP}_1'$ ($^\circ$C/decade)",
        'shape': r'$\xi^{AMIP}_0$ ($-$)',
        'shape_t': r"$\xi^{AMIP}_1'$ (decade$^{-1}$)"   
    }
}

corr_title_map = {
    'loc': r'Location Parameter | $\mu$ $(^\circ$C$)$',
    'loc_t': r"Location Parameter Trend | $\mu_{trend}$ $(^\circ$C / dec$)$",
    'scale': r'Scale Parameter | $\sigma$ $(^\circ$C$)$',
    'scale_t': r"Scale Parameter Trend | $\sigma_{trend}$ $(^\circ$C / dec$)$",
    'shape': r'Shape Parameter | $\xi$ $(-)$',
    'shape_t': r"Shape Parameter Trend | $\xi_{trend}$ $($dec$^{-1})$"
}

panel_labels = ['A', 'B', 'C', 'D', 'E', 'F']

# mapping for number of parameters to grid shape and figure size
param_num_to_grid = {
    2: {'grid': (1, 2), 'figsize': (12, 6)},
    3: {'grid': (1, 3), 'figsize': (18, 6)},
    4: {'grid': (2, 2), 'figsize': (12, 12)},
    5: {'grid': (2, 3), 'figsize': (18, 12)}
}

xlabels = {
    'med': "Median absolute deviation: MODEL $-$ ERA5",
    'mean': "Mean absolute deviation: MODEL $-$ ERA5"
}

corr_plot_attrs = {
    2: {
        'grid': (1, 2),
        'figsize': (14, 6),
        'have_ylabels': [0],
        'have_xlabels': [0, 1],
        'legend_panel': 1,
        'legend': {
            'loc': 'center',
            'bbox_to_anchor': (0.5, 1.15),
            'ncol': 5,
        },
    },
    3: {
        'grid': (2, 2),
        'figsize': (25, 20),
        'have_ylabels': [0, 2],
        'have_xlabels': [0, 1, 2],
        'legend_panel': (1,0),
        'legend': {
            'loc': 'center',
            'bbox_to_anchor': (1.63, 0.6),
            'ncol': 3,
            'frameon': True
        },
    },
    4: {
        'have_ylabels': [0, 2],
        'have_xlabels': [2, 3],
        'legend_panel': 3,
        'legend': {
            'loc': 'center',
            'bbox_to_anchor': (0.5, 1.15),
            'ncol': 6,
            'fontsize': 12
        },
    }
}

trend_vars = ['loc_t', 'scale_t', 'shape_t']

def discover_allmems_models(data_path, fit, anom_type, active_names,
                            allmems_models=None):
    """Find the all-members fit files available for a fit/anomaly combination.

    Model names are read back out of each filename rather than globbed on the
    name, so a short name cannot pick up a longer model's file (MIROC6 vs.
    MIROC-ES2L, CESM2 vs. CESM2-WACCM).

    Parameters
    ----------
    data_path : pathlib.Path
        Directory holding the gev fit files.
    fit : str
        Fit name from MLE_FIT_ATTRS.
    anom_type : str
        Anomaly type: 'raw', 'trend', or 'annmean'.
    active_names : list of str
        Names of the active models for the variable being analyzed.
    allmems_models : list of str or None
        Restrict to (and order by) these models. None discovers every active
        model that has an all-members file. Requested models without a file
        are skipped with a warning, so adding a model is just a matter of
        writing its file.

    Returns
    -------
    dict
        Mapping of model name -> all-members filepath, ordered as requested
        (or in `active_names` order when discovering).
    """
    on_disk = {
        extract_model_name(f): f
        for f in sorted(data_path.glob(f'*_{fit}_*allmems*{anom_type}*.nc'))
    }

    if allmems_models is None:
        return {n: on_disk[n] for n in active_names if n in on_disk}

    matcher = {}
    for name in allmems_models:
        if name not in on_disk:
            warnings.warn(
                f"No all-members file for {name} ({fit}, {anom_type}); skipping it."
            )
            continue
        if name not in active_names:
            warnings.warn(
                f"{name} has an all-members file but is not an active model; "
                "including it anyway."
            )
        matcher[name] = on_disk[name]

    return matcher


def compute_primary_member_bias_vs_corr(
    fit,
    anom_type,
    ex_type,
    data_type,
    tmin,
    grid,
    mip,
    plo=5,
    phi=95,
    allmems_models=None,
):
    """Run the notebook bias-vs-corr analysis and return computed arrays.

    Parameters
    ----------
    fit : str
        Nonstationary fit name from MLE_FIT_ATTRS.
    anom_type : str
        Anomaly type: 'raw', 'trend', or 'annmean'.
    ex_type : str
        Extreme type: 'max' or 'min'.
    data_type : str
        The data field suffix used in the files, e.g. 'raw' or 'anom_annmean'.
    tmin : int
        Minimum year used in the ERA5 filename.
    grid : str
        Grid resolution string such as '1deg'.
    mip : str
        Dataset group name, e.g. 'cmip' or 'amip'.
    plo : float
        Lower percentile for masking.
    phi : float
        Upper percentile for masking.
    allmems_models : list of str or None
        Models to include in the all-members analysis. None (default)
        discovers every active model that has an all-members fit file on
        disk, so newly fitted models are picked up automatically.

    Returns
    -------
    dict
        Dictionary containing the generated metrics and masks:
        - era5_data
        - modelname_filepath_matcher
        - med_abs_dev_prim, mean_abs_dev_prim, slopes_prim,
          intercepts_prim, r2s_prim: {param: array over active models}
        - med_abs_dev_most, mean_abs_dev_most, slopes_most,
          intercepts_most, r2s_most: {param: {model: array over members}},
          ordered largest ensemble first
        - era5_masked_prim, mip_masked_prim, era5_masked_most,
          mip_masked_most
        - models_with_most, n_members_most, allmems_filepaths
        - member_ids_most: {model: [member_id, ...]}, ordered to match the
          per-member metric arrays, so a member can be named from its index
        - model_with_most: the largest ensemble, kept for convenience
    """

    # Determine data suffix when not explicitly provided
    if data_type is None:
        # For raw anomalies the files use 'raw', otherwise use 'anom_<type>' convention
        data_type = 'raw' if anom_type == 'raw' else f'anom_{anom_type}'

    # Variable naming conventions for ERA5 vs CMIP in filepaths
    era5_variable = f't2m_annual_{ex_type}'
    cmip_variable = f'tas_annual_{ex_type}'

    # Construct ERA5 file path and open dataset
    era5_path = (
        ERA5_PATH / 'gev' /
        f'era5_{era5_variable}_{grid}_landonly_gev_{fit}_TMIN{tmin}_{anom_type}.nc'
    )
    ds_era5 = xr.open_dataset(era5_path, engine='netcdf4')
    # convert trend parameters to per-decade units (dataset stored per-year)
    per_decade_conversion_factor = 10 / len(ds_era5.year.values)

    # Extract ERA5 fit parameter arrays into a simple dict of flattened numpy arrays
    # For trend parameters apply the per-decade conversion factor
    era5_data = {
        p: ds_era5[f'{p}_{data_type}'].values.flatten() * per_decade_conversion_factor
        if p in trend_vars
        else ds_era5[f'{p}_{data_type}'].values.flatten()
        for p in MLE_FIT_ATTRS[fit]['param_names']
    }

    # Load CMIP6 ensemble configuration (metadata + QC) for the requested MIP
    CMIPConfig = CMIP6EnsembleConfig.from_yaml(
        MIP_FIT_PATH_DICT[mip]['config']['meta'],
        MIP_FIT_PATH_DICT[mip]['config']['qc']
    )

    # Build list of primary model files (exclude multi-member 'allmems' files)
    data_path = MIP_FIT_PATH_DICT[mip]['data'] / cmip_variable / 'gev'
    fnames = [
        f for f in data_path.glob(f'*_{fit}_*{anom_type}*.nc')
        if 'allmems' not in f.name
    ]
    # Map model short name -> filepath for quick lookup
    modelname_filepath_matcher = {
        extract_model_name(f): f for f in fnames
    }

    # Prepare arrays to collect metrics for the primary (one-file-per-model) analysis
    N_active_models = len(list(CMIPConfig.iter_active_models(cmip_variable)))
    med_abs_dev_prim = {p: np.zeros(N_active_models) for p in MLE_FIT_ATTRS[fit]['param_names']}
    mean_abs_dev_prim = {p: np.zeros(N_active_models) for p in MLE_FIT_ATTRS[fit]['param_names']}
    slopes_prim = {p: np.zeros(N_active_models) for p in MLE_FIT_ATTRS[fit]['param_names']}
    intercepts_prim = {p: np.zeros(N_active_models) for p in MLE_FIT_ATTRS[fit]['param_names']}
    r2s_prim = {p: np.zeros(N_active_models) for p in MLE_FIT_ATTRS[fit]['param_names']}

    # Every model with an all-members fit is analyzed, not just the largest
    # ensemble: the '*_most' outputs below are keyed {param: {model: array}}
    active_names = [m.name for m in CMIPConfig.iter_active_models(cmip_variable)]
    allmems_filepaths = discover_allmems_models(
        data_path, fit, anom_type, active_names, allmems_models=allmems_models
    )
    if not allmems_filepaths:
        raise FileNotFoundError(
            f'No allmems files found in {data_path} for fit={fit}, anom_type={anom_type}'
        )

    # Prepare containers for the multi-member analysis, one entry per model
    med_abs_dev_most = {p: {} for p in MLE_FIT_ATTRS[fit]['param_names']}
    mean_abs_dev_most = {p: {} for p in MLE_FIT_ATTRS[fit]['param_names']}
    slopes_most = {p: {} for p in MLE_FIT_ATTRS[fit]['param_names']}
    intercepts_most = {p: {} for p in MLE_FIT_ATTRS[fit]['param_names']}
    r2s_most = {p: {} for p in MLE_FIT_ATTRS[fit]['param_names']}
    n_members_most = {}
    member_ids_most = {}

    # Loop over every all-members model, then over its ensemble members
    era5_masked_most = []
    mip_masked_most = []
    for model_name, allmems_path in allmems_filepaths.items():
        print(f"⚒️ Working on all members of {model_name}...")
        ds_most = xr.open_dataset(allmems_path, engine='netcdf4')

        member_ids = ds_most.member_id.values

        # An allmems file on disk can predate a meta.yaml edit, so it may still
        # carry members that were since dropped from the config (NorCPM1
        # r1/r10/r11: r10/r11 have no raw data at all and r1 only covers
        # 2010-2024). Those members are all-NaN or short-record, and an all-NaN
        # member makes mutual_mask_perc return empty arrays, which linregress
        # rejects. Restricting to the configured members reproduces what a refit
        # would give; this is a no-op once the file is regenerated.
        configured = getattr(
            CMIPConfig.ensemble_config.get(model_name, None), 'ensemble_members', None
        )
        if configured:
            keep = [m for m in member_ids if str(m) in set(configured)]
            # only filter if the names actually line up, so a naming mismatch
            # doesn't silently drop the whole ensemble
            if keep and len(keep) < len(member_ids):
                dropped = [str(m) for m in member_ids if str(m) not in set(configured)]
                warnings.warn(
                    f"{model_name}: skipping {len(dropped)} member(s) present in "
                    f"{allmems_path.name} but not in the config: "
                    f"{', '.join(dropped)}. Refit this model to regenerate the file."
                )
                member_ids = np.array(keep, dtype=member_ids.dtype)

        N_members = len(member_ids)
        n_members_most[model_name] = N_members
        # kept in the same order as the metric arrays below, so a member can be
        # named from its index (used when reporting hull outliers)
        member_ids_most[model_name] = [str(m) for m in member_ids]

        # per-member metrics for this model, filled in below
        for param in MLE_FIT_ATTRS[fit]['param_names']:
            med_abs_dev_most[param][model_name] = np.zeros(N_members)
            mean_abs_dev_most[param][model_name] = np.zeros(N_members)
            slopes_most[param][model_name] = np.zeros(N_members)
            intercepts_most[param][model_name] = np.zeros(N_members)
            r2s_most[param][model_name] = np.zeros(N_members)

        for idx, mem in enumerate(member_ids):
            tmp_ds = ds_most.sel(member_id=mem)
            for param in MLE_FIT_ATTRS[fit]['param_names']:
                # trend parameters need per-decade scaling
                if param in trend_vars:
                    mip_vals = tmp_ds[f'{param}_{data_type}'].values.flatten() * per_decade_conversion_factor
                else:
                    mip_vals = tmp_ds[f'{param}_{data_type}'].values.flatten()

                # Apply mutual percentile mask between ERA5 and model values
                era5_masked, mip_masked = mutual_mask_perc(era5_data[param], mip_vals, plo, phi)
                era5_masked_most.append(era5_masked)
                mip_masked_most.append(mip_masked)

                # An all-NaN field leaves nothing after the percentile mask, and
                # linregress raises on empty input. Record NaN metrics instead;
                # the plotting and summary paths already drop non-finite points.
                if era5_masked.size < 2:
                    warnings.warn(
                        f"{model_name} member {mem} ({param}): no valid overlap "
                        "with ERA5 after masking; metrics set to NaN."
                    )
                    for container in (med_abs_dev_most, mean_abs_dev_most,
                                      slopes_most, intercepts_most, r2s_most):
                        container[param][model_name][idx] = np.nan
                    continue

                # Absolute deviation metrics: median and mean of (model - ERA5)
                abs_dev = mip_masked - era5_masked
                med_abs_dev_most[param][model_name][idx] = np.nanmedian(abs_dev)
                mean_abs_dev_most[param][model_name][idx] = np.nanmean(abs_dev)

                # Linear regression between ERA5 and model for each member
                reg = linregress(era5_masked, mip_masked)
                slopes_most[param][model_name][idx] = reg.slope
                intercepts_most[param][model_name][idx] = reg.intercept
                r2s_most[param][model_name][idx] = reg.rvalue**2

            tmp_ds.close()
        ds_most.close()

    # largest ensemble first, so legends and the single-model default read
    # the same way they did before this became a multi-model loop
    models_with_most = sorted(n_members_most, key=lambda n: -n_members_most[n])
    model_with_most = models_with_most[0]

    # reorder the per-model dicts to match, since downstream plotting walks
    # them in insertion order
    for container in (med_abs_dev_most, mean_abs_dev_most, slopes_most,
                      intercepts_most, r2s_most):
        for param, by_model in container.items():
            container[param] = {n: by_model[n] for n in models_with_most}

    allmems_filepaths = {n: allmems_filepaths[n] for n in models_with_most}
    member_ids_most = {n: member_ids_most[n] for n in models_with_most}

    # Repeat the same analysis but using the single-file primary member for each active model
    era5_masked_prim = []
    mip_masked_prim = []
    for idx, m in enumerate(list(CMIPConfig.iter_active_models(cmip_variable))):
        tmp_ds = xr.open_dataset(modelname_filepath_matcher[m.name], engine='netcdf4')
        for param in MLE_FIT_ATTRS[fit]['param_names']:
            if param in trend_vars:
                mip_vals = tmp_ds[f'{param}_{data_type}'].values.flatten() * per_decade_conversion_factor
            else:
                mip_vals = tmp_ds[f'{param}_{data_type}'].values.flatten()

            era5_masked, mip_masked = mutual_mask_perc(era5_data[param], mip_vals, plo, phi)
            era5_masked_prim.append(era5_masked)
            mip_masked_prim.append(mip_masked)

            abs_dev = mip_masked - era5_masked
            med_abs_dev_prim[param][idx] = np.nanmedian(abs_dev)
            mean_abs_dev_prim[param][idx] = np.nanmean(abs_dev)

            reg = linregress(era5_masked, mip_masked)
            slopes_prim[param][idx] = reg.slope
            intercepts_prim[param][idx] = reg.intercept
            r2s_prim[param][idx] = reg.rvalue**2

        tmp_ds.close()

    # Return all computed arrays and metadata needed by downstream plotting routines
    return {
        'era5_data': era5_data,
        'modelname_filepath_matcher': modelname_filepath_matcher,
        'med_abs_dev_prim': med_abs_dev_prim,
        'mean_abs_dev_prim': mean_abs_dev_prim,
        'slopes_prim': slopes_prim,
        'intercepts_prim': intercepts_prim,
        'r2s_prim': r2s_prim,
        'med_abs_dev_most': med_abs_dev_most,
        'mean_abs_dev_most': mean_abs_dev_most,
        'slopes_most': slopes_most,
        'intercepts_most': intercepts_most,
        'r2s_most': r2s_most,
        'era5_masked_prim': era5_masked_prim,
        'mip_masked_prim': mip_masked_prim,
        'era5_masked_most': era5_masked_most,
        'mip_masked_most': mip_masked_most,
        'model_with_most': model_with_most,
        'models_with_most': models_with_most,
        'n_members_most': n_members_most,
        'member_ids_most': member_ids_most,
        'allmems_filepaths': allmems_filepaths,
        'cmip_config': CMIPConfig,
        'ds_era5': ds_era5,
    }


def find_iqr_outliers(x, y, n_iqr):
    """Flag points lying far outside a cloud's interquartile box.

    Uses a Tukey fence widened by `n_iqr`: a point is an outlier if either
    coordinate sits more than `n_iqr` interquartile ranges beyond that axis's
    first or third quartile. Deliberately a very loose criterion — the intent
    is to stop one freak member from stretching a convex hull across the
    panel, not to trim the cloud.

    Quartiles are per axis, so the fence is a rectangle around the bulk of the
    cloud rather than an ellipse; a point has to be extreme in a single
    coordinate to be flagged, which is what produces the long hull spikes this
    screens out.

    Parameters
    ----------
    x, y : array_like
        Coordinates of the cloud.
    n_iqr : float
        Fence width in interquartile ranges beyond the quartiles. Tukey's
        classic "far out" fence is 3; larger values screen less.

    Returns
    -------
    tuple of numpy.ndarray
        (keep, outliers, score): boolean mask of the points inside the fence,
        the indices of the flagged points ordered most extreme first, and each
        point's fence score in IQRs. An axis with zero IQR contributes no
        flags, so a degenerate cloud is left alone.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    score = np.zeros(x.shape, dtype=float)
    for v in (x, y):
        finite = np.isfinite(v)
        if finite.sum() < 4:
            # too few points for meaningful quartiles
            continue
        q1, q3 = np.percentile(v[finite], [25, 75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        # how far beyond the nearer quartile the point sits, in IQRs
        axis_score = np.maximum(q1 - v, v - q3) / iqr
        score = np.maximum(score, np.where(finite, axis_score, 0.0))

    keep = score <= n_iqr
    outliers = np.flatnonzero(~keep)
    return keep, outliers[np.argsort(score[outliers])[::-1]], score


def plot_cloud_hull(a, x, y, label=None, color='grey', alpha_face=0.12,
                    alpha_edge=0.45, mean_marker='X', mean_size=160,
                    hull_zorder=1, center='mean'):
    """Outline a cloud of points with its convex hull and mark its center.

    Used in place of plotting every ensemble member individually: the hull
    shows the extent of the cloud and the marker shows where its center
    sits. Falls back to a plain scatter when the cloud is too small or
    degenerate (fewer than three points, or all points collinear) for a
    hull to exist.

    Parameters
    ----------
    a : matplotlib.axes.Axes
        Axes to draw on.
    x, y : array_like
        Coordinates of the cloud.
    label : str or None
        Legend label attached to the mean marker.
    color : str
        Color of the hull and the mean marker.
    alpha_face, alpha_edge : float
        Opacities of the hull fill and the hull outline.
    mean_marker : str
        Marker style used for the cloud center.
    mean_size : float
        Marker size (points^2) used for the cloud center.
    hull_zorder : float
        Draw order of the hull fill; the outline sits one level above it.
        Bump this when two hulls share a panel so the outlines stay legible.
    center : {'mean', 'median'}
        Statistic used for the marker. Taken per coordinate, so 'median' is
        the pair of marginal medians rather than a geometric median; it is
        the robust choice when a few points sit far from the bulk, and it is
        not guaranteed to be a point of the cloud.
    """
    if center not in ('mean', 'median'):
        raise ValueError(f"center must be 'mean' or 'median', got {center!r}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]

    if x.size == 0:
        return

    pts = np.column_stack([x, y])

    try:
        hull = ConvexHull(pts)
    except (QhullError, ValueError):
        # degenerate cloud: nothing to outline, so show the points instead
        a.scatter(x, y, s=60, marker='.', color=color, zorder=hull_zorder)
    else:
        verts = pts[hull.vertices]
        a.add_patch(Polygon(verts, closed=True, facecolor=color,
                            edgecolor=color, alpha=alpha_face,
                            linewidth=0, zorder=hull_zorder))
        a.add_patch(Polygon(verts, closed=True, facecolor='none',
                            edgecolor=color, alpha=alpha_edge,
                            linewidth=1.5, zorder=hull_zorder + 1))

    # cloud center, drawn above the hulls but below the per-model markers
    center_fn = np.mean if center == 'mean' else np.median
    a.scatter(center_fn(x), center_fn(y), s=mean_size, marker=mean_marker,
              color=color, edgecolor='k', linewidth=0.8,
              zorder=50 + hull_zorder, label=label)


def points_within_xlim(x, y, xlim):
    """Keep only the points whose x value falls inside `xlim`.

    Used to stop off-scale outliers from stretching a convex hull across
    the whole panel: the hull should describe the cloud that is actually
    visible, not a vertex sitting far outside the axes.

    Parameters
    ----------
    x, y : array_like
        Cloud coordinates.
    xlim : tuple of float or None
        Inclusive (lo, hi) bounds on x. If None, nothing is dropped.

    Returns
    -------
    x_keep, y_keep : ndarray
        Retained coordinates.
    dropped : ndarray of int
        Indices of the points that were dropped.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if xlim is None:
        return x, y, np.array([], dtype=int)

    keep = (x >= xlim[0]) & (x <= xlim[1])
    return x[keep], y[keep], np.where(~keep)[0]


def as_cloud_dict(values, default_name):
    """Normalize an all-members metric to {model name: ndarray}.

    `compute_primary_member_bias_vs_corr` returns {param: {model: array}}
    now that any number of models can have an all-members fit, but a bare
    array (the single-model shape this module used to produce) is still
    accepted and labelled with `default_name`.
    """
    if isinstance(values, dict):
        return {k: np.asarray(v, dtype=float) for k, v in values.items()}

    return {default_name: np.asarray(values, dtype=float)}


def resolve_most_colors(most_names, most_hull_color, models, avoid=()):
    """Pick a color per all-members model.

    A single string paints every cloud the same (fine when there is only one).
    A list is used as given. None — the default — keeps one cloud grey but
    gives each cloud its own color once there are several, matching the color
    of that model's primary-member marker where the model appears in `models`
    so the hull and the marker read as the same model.

    Parameters
    ----------
    most_names : list of str
        All-members model names, in plotting order.
    most_hull_color : str, list of str, or None
        Explicit color(s), or None to derive them.
    models : list
        Active models, used to match a cloud to its marker color.
    avoid : iterable of str
        Colors already spoken for elsewhere in the panel (e.g. the
        primary-member hull). Derived colors skip these, and skip each other,
        so no two clouds end up indistinguishable.
    """
    if isinstance(most_hull_color, (list, tuple)):
        return {n: most_hull_color[i % len(most_hull_color)]
                for i, n in enumerate(most_names)}

    if isinstance(most_hull_color, str):
        return {n: most_hull_color for n in most_names}

    if len(most_names) == 1:
        return {most_names[0]: 'grey'}

    model_names = [m.name for m in models]
    taken = set(avoid)
    resolved = {}

    # first pass: models that have a primary marker keep its color
    for n in most_names:
        if n in model_names:
            c = colors[model_names.index(n) % 10]
            if c not in taken:
                resolved[n] = c
                taken.add(c)

    # second pass: everything else takes the next color not already in use
    spare = [c for c in colors if c not in taken]
    for n in most_names:
        if n in resolved:
            continue
        resolved[n] = spare.pop(0) if spare else colors[len(resolved) % 10]
        taken.add(resolved[n])

    return {n: resolved[n] for n in most_names}


def plot_bias_vs_corr(abs_dev_prim, r2s_prim,
                      abs_dev_most, r2s_most,
                      param_order, N_params,
                      models, model_with_most, med_or_mean,
                      fname: str, save_figs: bool = True,
                      xlim_percentiles: tuple = (1, 99),
                      hull_panels: tuple = (0, 1),
                      show_points_in_hull_panels: bool = False,
                      fontsize_scale: float = 1.2,
                      hulls_only: bool = False,
                      prim_label: str = 'CMIP6 Model Ensemble',
                      prim_hull_color: str = '#4477AA',
                      most_hull_color=None,
                      panel_xlims=None,
                      clip_hull_to_xlim: bool = True,
                      hull_center: str = 'mean',
                      hull_outlier_iqr=None,
                      member_ids_most=None):
    """Bias vs. r^2 scatter panels for the primary members of each model,
    overlaid with the ensemble-member cloud of every all-members model.

    Two display modes:

    - default (`hulls_only=False`): each model's primary member is a colored
      marker, and each ensemble-member cloud is summarized by a convex hull
      plus its center in the panels listed in `hull_panels` (individual
      points elsewhere).
    - `hulls_only=True`: the primary-member cloud becomes a hull too, in
      every panel — no individual points anywhere. See
      `plot_bias_vs_corr_hulls_only` for a named entry point.

    Parameters
    ----------
    abs_dev_most, r2s_most : dict
        {param: {model: array over members}} as returned by
        `compute_primary_member_bias_vs_corr`; one cloud is drawn per model,
        so adding a newly fitted model needs no change here. A bare array per
        param is still accepted and labelled with `model_with_most`.
    model_with_most : str or list of str
        Only used to label a legacy single-cloud input; model names otherwise
        come from the keys of `abs_dev_most`.
    hull_panels : tuple of int
        Flattened panel indices (0 = A, 1 = B, ...) where the member cloud
        is drawn as a convex hull instead of individual points. Ignored when
        `hulls_only` is True (all panels get hulls).
    show_points_in_hull_panels : bool
        If True, also scatter the individual points inside each hull, as small
        dots in that hull's own color: one set per ensemble cloud, plus the
        primary-member points in `hulls_only` mode. Points clipped out of the
        primary hull by `clip_hull_to_xlim` are not drawn, since they fall
        outside the panel's x limits anyway.
    fontsize_scale : float
        Multiplier applied to every text element in this figure (titles,
        axis labels, tick labels, panel letters, legend). Scales the base
        sizes locally so the shared plotting presets are left untouched.
    hulls_only : bool
        If True, summarize the primary-member cloud with a convex hull as
        well, so each panel shows exactly two hulls and two mean markers.
    prim_label : str
        Legend label stem for the primary-member cloud in `hulls_only` mode.
        The number of models in that cloud is appended in parentheses, the
        same way each ensemble entry carries its member count.
    prim_hull_color : str
        Color of the primary-member hull.
    most_hull_color : str, list of str, or None
        Color of the ensemble-member hulls. None (default) is grey for a
        single cloud and one color per model once there are several, matched
        to each model's primary-marker color. A string paints them all the
        same; a list is used in model order.
    xlim_percentiles : tuple of float
        Percentiles used to derive each panel's x limits from the data when
        `panel_xlims` is not given.
    panel_xlims : list of (float, float) or None
        Explicit x limits, one entry per panel in `param_order` order. Use
        None for an individual entry to fall back to the percentile-derived
        limits for that panel.
    clip_hull_to_xlim : bool
        If True (default), points outside the panel's x limits are excluded
        from the convex hulls and from the cloud centers, so a single
        off-scale model or member cannot drag a hull vertex out of the panel.
        Excluded models are named in a printed note.
    hull_center : {'mean', 'median'}
        Statistic marked inside each hull, and the word used in its legend
        entry. 'median' is the robust option when the cloud is skewed.
    hull_outlier_iqr : float or None
        If given, screen each all-members cloud with `find_iqr_outliers` at
        this fence width before building its hull, and print a warning naming
        every excluded member. Applies only to the ensemble clouds: the
        primary-member cloud is never screened, since each of its points is a
        different model and a distant one is a result rather than a freak.
        Excluded members are still drawn as points when
        `show_points_in_hull_panels` is on, so nothing disappears silently —
        only the hull outline and its center stop seeing them. None (default)
        disables screening.
    member_ids_most : dict or None
        {model: [member_id, ...]} as returned by
        `compute_primary_member_bias_vs_corr`, used to name members in the
        outlier warning. Falls back to positional labels when absent, or when
        the list length disagrees with the metric arrays.
    """

    # base text sizes for this figure, scaled together so nothing drifts out
    # of proportion when the figure is enlarged
    title_fs = 20 * fontsize_scale
    label_fs = 18 * fontsize_scale
    tick_fs = 16 * fontsize_scale
    panel_fs = 16 * fontsize_scale

    # the 4-parameter layout carries its own legend fontsize; scale whatever
    # is there rather than fighting it with a duplicate keyword
    legend_kwargs = dict(corr_plot_attrs[N_params]['legend'])
    legend_kwargs['fontsize'] = legend_kwargs.get('fontsize', 16) * fontsize_scale

    if hulls_only:
        # one entry per cloud plus a few key entries, so the multi-column
        # model legend layout would leave a very wide, mostly empty box
        legend_kwargs['ncol'] = 1

    if panel_xlims is not None and len(panel_xlims) != len(param_order):
        raise ValueError(
            f"panel_xlims length ({len(panel_xlims)}) must match number of "
            f"parameters ({len(param_order)})"
        )

    # one cloud per all-members model, however many of those there are
    default_most_name = (model_with_most if isinstance(model_with_most, str)
                         else ', '.join(model_with_most))
    x_most_by_model = {p: as_cloud_dict(abs_dev_most[p], default_most_name)
                       for p in param_order}
    y_most_by_model = {p: as_cloud_dict(r2s_most[p], default_most_name)
                       for p in param_order}

    most_names = list(x_most_by_model[param_order[0]].keys())

    def member_label(model_name, member_idx):
        """Name a member by position, falling back to its index."""
        ids = (member_ids_most or {}).get(model_name)
        n_pts = len(x_most_by_model[param_order[0]][model_name])
        if ids is not None and len(ids) == n_pts:
            return ids[member_idx]
        return f'{model_name} member #{member_idx}'

    # in hulls_only mode the primary hull occupies its own color, so derived
    # cloud colors must steer clear of it
    most_colors = resolve_most_colors(most_names, most_hull_color, models,
                                      avoid=(prim_hull_color,) if hulls_only else ())

    # x limits are resolved before anything is drawn so the hulls can be built
    # from the points that actually land inside the panel
    panel_xlim = {}
    for idx, param in enumerate(param_order):
        if panel_xlims is not None and panel_xlims[idx] is not None:
            panel_xlim[param] = tuple(panel_xlims[idx])
            continue

        all_x = np.concatenate(
            [np.asarray(abs_dev_prim[param], dtype=float)[:len(models)]]
            + [x_most_by_model[param][n] for n in most_names]
        )
        x_lo = all_x[all_x >= np.percentile(all_x, xlim_percentiles[0])].min() * 1.1
        x_hi = all_x[all_x <= np.percentile(all_x, xlim_percentiles[1])].max() * 1.05
        panel_xlim[param] = (x_lo, x_hi)

    # bound used when building hulls: None disables the exclusion entirely
    hull_xlim = {p: (panel_xlim[p] if clip_hull_to_xlim else None) for p in param_order}

    fig, ax = plt.subplots(
        *corr_plot_attrs[N_params]['grid'],
        figsize=corr_plot_attrs[N_params]['figsize']
    )

    for (idx, (a, var, param)) in enumerate(zip(ax.flatten(), r2s_prim.keys(), param_order)):
        a.axvline(0, 0, 1, linestyle='solid', color='k')
        a.axhline(0, -1, 1, linestyle='solid', color='k')

        if hulls_only:
            # one hull for the spread across models, drawn above the member
            # hull so the two outlines stay readable where they overlap
            x_hull, y_hull, dropped = points_within_xlim(
                np.asarray(abs_dev_prim[param], dtype=float)[:len(models)],
                np.asarray(r2s_prim[param], dtype=float)[:len(models)],
                hull_xlim[param]
            )
            if dropped.size:
                dropped_names = ', '.join(models[d].name for d in dropped)
                print(f"Note [{param}]: excluded from primary-member hull "
                      f"(outside x limits): {dropped_names}")

            # legend entries for this mode are built explicitly below, so the
            # artists themselves stay unlabeled
            plot_cloud_hull(a, x_hull, y_hull, label=None,
                            color=prim_hull_color, mean_marker='X',
                            hull_zorder=10, center=hull_center)
            if show_points_in_hull_panels:
                # dots in the hull color, just above the primary hull so they
                # read as belonging to it rather than to an ensemble cloud
                a.scatter(x_hull, y_hull, s=60, marker='.',
                          color=prim_hull_color, zorder=12)
        else:
            for mdx, m in enumerate(models):
                marker = markers[mdx // 10]
                color = colors[mdx % 10]
                a.scatter(abs_dev_prim[param][mdx], r2s_prim[param][mdx], s=90, marker=marker, color=color, label=m.name, zorder=100)

        a.set_title(corr_title_map[param], fontsize=title_fs)
        if idx in corr_plot_attrs[N_params]['have_ylabels']:
            a.set_ylabel("$r^2$", fontsize=label_fs)
        if idx in corr_plot_attrs[N_params]['have_xlabels']:
            a.set_xlabel(xlabels[med_or_mean].replace('Absolute ', '').replace('absolute ', ''),
                         fontsize=label_fs)

    for (idx, (a, var, param)) in enumerate(zip(ax.flatten(), r2s_most.keys(), param_order)):
        a.axvline(0, 0, 1, linestyle='solid', color='k')
        a.axhline(0, -1, 1, linestyle='solid', color='k')

        for ndx, name in enumerate(most_names):
            x_most = x_most_by_model[param][name]
            y_most = y_most_by_model[param][name]
            cloud_color = most_colors[name]

            if hulls_only or idx in hull_panels:
                # Outlier screening runs before the x-limit clip and on the
                # full cloud, so flagged positions still index into this
                # model's member id list and can be named in the warning.
                x_cloud, y_cloud = x_most, y_most
                if hull_outlier_iqr is not None:
                    keep, flagged, score = find_iqr_outliers(
                        x_most, y_most, hull_outlier_iqr)
                    if flagged.size:
                        named = ', '.join(f'{member_label(name, i)} '
                                          f'({score[i]:.1f} IQR)'
                                          for i in flagged)
                        print(f"Warning [{param}]: excluded {flagged.size} "
                              f"{name} member(s) from the ensemble hull as "
                              f"outliers (beyond {hull_outlier_iqr:g} x IQR "
                              f"past the cloud quartiles): {named}")
                    x_cloud = np.asarray(x_most, dtype=float)[keep]
                    y_cloud = np.asarray(y_most, dtype=float)[keep]

                x_hull, y_hull, dropped = points_within_xlim(x_cloud, y_cloud,
                                                             hull_xlim[param])
                if dropped.size:
                    print(f"Note [{param}]: excluded {dropped.size} {name} "
                          f"member(s) from the ensemble hull (outside x limits)")

                # all ensemble hulls share the base draw order, distinguished
                # by color; the primary hull stays above them at zorder 10
                plot_cloud_hull(
                    a, x_hull, y_hull,
                    label=(None if hulls_only
                           else f'All {name} Ensemble Members ({hull_center})'),
                    color=cloud_color, center=hull_center)
                if show_points_in_hull_panels:
                    a.scatter(x_most, y_most, s=60, marker='.',
                              color=cloud_color, zorder=3)
            else:
                a.scatter(x_most, y_most, s=60, marker='.', color=cloud_color,
                          zorder=1, label=f'All {name} Ensemble Members')

        a.set_title(corr_title_map[param], fontsize=title_fs)
        a.tick_params(axis='both', labelsize=tick_fs)
        if idx in corr_plot_attrs[N_params]['have_ylabels']:
            a.set_ylabel("r$^2$", fontsize=label_fs)
        if idx in corr_plot_attrs[N_params]['have_xlabels']:
            a.set_xlabel(xlabels[med_or_mean].replace('Absolute ', '').replace('absolute ', ''),
                         fontsize=label_fs)

    # Set axis limits per panel
    for idx, (a, var) in enumerate(zip(ax.flatten(), param_order)):
        x_prim = np.asarray(abs_dev_prim[var], dtype=float)[:len(models)]
        all_x = np.concatenate([x_prim] + [x_most_by_model[var][n] for n in most_names])
        all_r2 = np.concatenate(
            [np.asarray(r2s_prim[var], dtype=float)[:len(models)]]
            + [y_most_by_model[var][n] for n in most_names]
        )

        # limits were resolved up front (percentiles or explicit panel_xlims)
        x_lo, x_hi = panel_xlim[var]

        a.set_xlim(x_lo, x_hi)

        n_clipped = np.sum((all_x < x_lo) | (all_x > x_hi))
        if n_clipped > 0:
            clipped_models = [m.name for mdx, m in enumerate(models)
                              if x_prim[mdx] < x_lo or x_prim[mdx] > x_hi]
            # ensemble members have no names, so report a count per model
            clipped_most = []
            for name in most_names:
                x_name = x_most_by_model[var][name]
                n_out = int(np.sum((x_name < x_lo) | (x_name > x_hi)))
                if n_out:
                    clipped_most.append(f'{n_out} {name}')

            msg = f"Warning [{var}]: x-axis limits [{x_lo:.3f}, {x_hi:.3f}] clips"
            if clipped_models:
                msg += f" models: {', '.join(clipped_models)}"
            if clipped_most:
                msg += f" + {', '.join(clipped_most)} ensemble member(s)"
            print(msg)

        if np.nanmax(all_r2) > 0.2:
            a.set_ylim(0, 1)

    if N_params == 3:
        ax[1, 1].set_visible(False)

    if hulls_only:
        # Two kinds of entry: colored ones naming each cloud and how many
        # points it holds, then grey ones explaining what a mark inside any
        # cloud means. Built by hand rather than collected from the artists so
        # the color-identity and shape-meaning halves stay separable.
        handles = [
            Line2D([], [], marker='X', linestyle='None',
                   color=prim_hull_color, markeredgecolor='k',
                   markeredgewidth=0.8, markersize=12,
                   label=f'{prim_label} ({len(models)})')
        ]
        for name in most_names:
            n_mem = len(x_most_by_model[param_order[0]][name])
            handles.append(
                Line2D([], [], marker='X', linestyle='None',
                       color=most_colors[name], markeredgecolor='k',
                       markeredgewidth=0.8, markersize=12,
                       label=f'{name} ({n_mem})')
            )

        handles.append(
            Line2D([], [], marker='X', linestyle='None', color='grey',
                   markeredgecolor='k', markeredgewidth=0.8, markersize=12,
                   label=f'Ensemble {hull_center.title()}')
        )
        handles.append(
            Patch(facecolor='grey', edgecolor='grey', alpha=0.45,
                  label='Convex Hull of Ensemble Members')
        )
        if show_points_in_hull_panels:
            handles.append(
                Line2D([], [], marker='.', linestyle='None', color='grey',
                       markersize=9, label='All Ensemble Members')
            )

        labels = [h.get_label() for h in handles]
    else:
        # gather handles across panels so the hull-mean entry (drawn only in the
        # hull panels) still appears in the single shared legend
        handles, labels = [], []
        for a in ax.flatten():
            h, l = a.get_legend_handles_labels()
            for hh, ll in zip(h, l):
                if ll not in labels:
                    handles.append(hh)
                    labels.append(ll)

    ax[corr_plot_attrs[N_params]['legend_panel']].legend(
        handles, labels, **legend_kwargs
    )

    for a, label in zip(ax.flatten(), panel_labels):
        a.text(0.025, 0.97, label, transform=a.transAxes,
            fontsize=panel_fs, fontweight='bold', va='top', ha='left')

    if save_figs:
        fname = make_figure_filename(fname, outdir=FIGS_PATH)
        fig.savefig(fname, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {fname}")


def plot_bias_vs_corr_hulls_only(abs_dev_prim, r2s_prim,
                                 abs_dev_most, r2s_most,
                                 param_order, N_params,
                                 models, model_with_most, med_or_mean,
                                 fname: str, save_figs: bool = True,
                                 **kwargs):
    """Two-hull version of `plot_bias_vs_corr`.

    Every panel — including the trend panel that the default mode leaves as
    a point cloud — shows exactly two convex hulls with a center marker each:
    one for the spread across model primary members, one for the ensemble
    members of `model_with_most`. No individual points are drawn.

    Accepts the same keyword arguments as `plot_bias_vs_corr`
    (`fontsize_scale`, `prim_label`, `prim_hull_color`, `most_hull_color`,
    `xlim_percentiles`, `panel_xlims`, `clip_hull_to_xlim`, `hull_center`,
    `show_points_in_hull_panels`, `hull_outlier_iqr`, `member_ids_most`,
    ...); `hulls_only` is forced on.
    """
    kwargs['hulls_only'] = True

    return plot_bias_vs_corr(
        abs_dev_prim, r2s_prim, abs_dev_most, r2s_most,
        param_order, N_params, models, model_with_most, med_or_mean,
        fname=fname, save_figs=save_figs, **kwargs
    )


def plot_scatter_regression(x_data, y_data, slopes, intercepts, r2s,
                            fit, mip, model_name,
                            fname: str):
    ylabel_map = ylabel_maps[mip]  # map for y labels

    # Set up the plotting grid
    fig, ax = plt.subplots(
        *param_num_to_grid[MLE_FIT_ATTRS[fit]['N_params']]['grid'],
        figsize=param_num_to_grid[MLE_FIT_ATTRS[fit]['N_params']]['figsize']
    )

    for (a, param, x, y, slope, intercept, r2) in zip(ax.flatten(), MLE_FIT_ATTRS[fit]['param_names'], x_data, y_data, slopes, intercepts, r2s):
        # data and regression lines
        a.scatter(x, y, s=1, marker='.', c='grey')  # data
        a.plot(np.arange(min(x), max(x), (max(x) - min(x))/1000),
                np.arange(min(x), max(x), (max(x) - min(x))/1000),
                linewidth=2.5, linestyle='dashed', color='r')  # one to one line
        a.plot(x, slope * x + intercept, linestyle='solid', color='b', linewidth=2.5, label=f"r$^2$={r2:.2f}")  # regression line

        # aesthetics
        a.set_title(title_map[param])
        a.set_xlabel(xlabel_map[param])
        a.set_ylabel(ylabel_map[param])
        a.legend()
    
    fig.suptitle(f"Model: {model_name}")
    fig.tight_layout()

    fname = make_figure_filename(fname, outdir=CHECKS_PATH)
    fig.savefig(fname, dpi=300)
    print(f"     Figure saved to: {fname}")

def mutual_mask_perc(x, y, p_lo, p_hi):
    xnew = x[
        (x >= np.nanpercentile(x, p_lo)) & (x <= np.nanpercentile(x, p_hi))
    ]
    ynew = y[
        (x >= np.nanpercentile(x, p_lo)) & (x <= np.nanpercentile(x, p_hi))
    ]

    yfinal = ynew[
        (ynew >= np.nanpercentile(y, p_lo)) & (ynew <= np.nanpercentile(y, p_hi))
    ]

    xfinal = xnew[
        (ynew >= np.nanpercentile(y, p_lo)) & (ynew <= np.nanpercentile(y, p_hi))
    ]

    return xfinal, yfinal

def print_summary(r2s_prim, r2s_most, cmip_config, cmip_variable,
                  model_with_most=None, N_members=None, fit=None,
                  per_model=True):
    """Print R^2 comparisons for primary members vs. primary + all members.

    Handles any number of all-members models: `r2s_most` may be
    {param: {model: array}} (the current shape) or a bare array per param
    (the old single-model shape), in which case `model_with_most` labels it.

    Parameters
    ----------
    r2s_prim : dict
        {param: array over active models}.
    r2s_most : dict
        {param: {model: array over members}} or {param: array}.
    cmip_config : CMIP6EnsembleConfig
        Used for the primary-member index labels.
    cmip_variable : str
        Variable name passed to `iter_active_models`.
    model_with_most : str or None
        Label for a legacy single-cloud `r2s_most`.
    N_members : int or None
        Unused; kept so existing positional calls keep working. Member counts
        now come from the arrays themselves.
    fit : str
        Fit name, used to order the parameters in the printout.
    per_model : bool
        If True, also print a line per all-members model.
    """
    params = MLE_FIT_ATTRS[fit]['param_names'] if fit is not None else list(r2s_prim.keys())

    # normalize to {param: {model: array}} so one code path covers both shapes
    most_by_model = {p: as_cloud_dict(r2s_most[p], model_with_most or 'all members')
                     for p in r2s_prim.keys()}
    most_names = list(most_by_model[list(r2s_prim.keys())[0]].keys())

    merged_dict = {
        var: np.hstack([r2s_prim[var]] + [most_by_model[var][n] for n in most_names])
        for var in r2s_prim.keys()
    }

    models = list(cmip_config.iter_active_models(cmip_variable))
    prim_index = [m.name for m in models]
    merged_index = prim_index + [
        f'{n}_member_{i}'
        for n in most_names
        for i in range(len(most_by_model[list(r2s_prim.keys())[0]][n]))
    ]

    df_prim = pd.DataFrame(r2s_prim, index=prim_index)
    df_merged = pd.DataFrame(merged_dict, index=merged_index)

    prim_means = df_prim.mean()
    merged_means = df_merged.mean()
    prim_meds = df_prim.median()
    merged_meds = df_merged.median()
    prim_maxs = df_prim.max()
    merged_maxs = df_merged.max()

    print("SUMMARY STATISTICS")
    print(f"All-members models: {', '.join(most_names)}")
    print("-" * 80)
    for p in params:
        print(f"Parameter: {p}")
        print(f"    Primary members only - mean R^2: {prim_means[p]:.3f}, median R^2: {prim_meds[p]:.3f}, max R^2: {prim_maxs[p]:.3f}")
        print(f"    Primary + all members - mean R^2: {merged_means[p]:.3f}, median R^2: {merged_meds[p]:.3f}, max R^2: {merged_maxs[p]:.3f}")
        if per_model:
            for n in most_names:
                arr = most_by_model[p][n]
                print(f"      {n} ({len(arr)} members) - mean R^2: {np.nanmean(arr):.3f}, "
                      f"median R^2: {np.nanmedian(arr):.3f}, max R^2: {np.nanmax(arr):.3f}")
        print()
