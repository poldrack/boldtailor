"""Offline cortical views of existing grayordinate statistics."""

from pathlib import Path

from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from nilearn.plotting import plot_surf
from nilearn.surface import load_surf_mesh

from boldtailor.cifti import CORTEX_STRUCTURES, cortical_values

VIEWS = (
    ("left", "lateral"),
    ("left", "medial"),
    ("right", "medial"),
    ("right", "lateral"),
)


def find_surface_meshes(fmriprep_dir, subject, *, paths=None):
    """Find subject fsLR 32k midthickness meshes, or use explicit left/right paths.

    Return None if either hemisphere is unavailable. fMRIPrep 25 may write a
    ``desc-preproc`` copy beside the plain mesh; the plain one is preferred.
    Other multiple matches require explicit paths, preventing an arbitrary
    choice across anatomical sessions. Explicit meshes must use the same fsLR
    vertex ordering as the CIFTI data.
    """
    if paths is not None:
        if set(paths) != {"left", "right"}:
            raise ValueError("surface_meshes must provide both left and right paths")
        result = {hemi: Path(path).expanduser() for hemi, path in paths.items()}
        for path in result.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        return result
    folder = Path(fmriprep_dir) / subject
    result = {}
    for hemi, code in (("left", "L"), ("right", "R")):
        matches = _unique_mesh(
            folder.rglob(f"*_hemi-{code}_space-fsLR_den-32k*_midthickness.surf.gii")
        )
        if len(matches) > 1:
            raise ValueError(
                "Found multiple fsLR surfaces; set surface_meshes explicitly"
            )
        if matches:
            result[hemi] = matches[0]
    return result if len(result) == 2 else None


def _unique_mesh(matches):
    """Drop desc-preproc copies that shadow a plain mesh in the same folder."""
    matches = sorted(matches)
    found = set(matches)

    def shadowed(path):
        plain = path.with_name(path.name.replace("_desc-preproc_", "_"))
        return plain != path and plain in found

    return [path for path in matches if not shadowed(path)]


def _load_meshes(paths, brain):
    if set(paths) != {"left", "right"}:
        raise ValueError("meshes must contain left and right surfaces")
    meshes = {hemi: load_surf_mesh(path) for hemi, path in paths.items()}
    for hemi, mesh in meshes.items():
        expected = brain.nvertices.get(CORTEX_STRUCTURES[hemi])
        if expected is not None and len(mesh.coordinates) != expected:
            raise ValueError(
                f"{hemi} mesh has {len(mesh.coordinates)} vertices; CIFTI expects {expected}"
            )
    return meshes


STATISTICS = ("r2", "delta_r2", "delta_r2_difference", "rt", "t", "peak_time")
ESTIMATOR_LABELS = {
    "GLM": "GLM",
    "TrialOLS": "trial OLS",
    "TrialRidge": "trial ridge",
    "TrialRidgeCV": "trial alpha CV",
    "TrialFractionalCV": "trial fractional CV",
}


def delta_r2_differences(delta_r2):
    """Pair ``Canonical<suffix>`` with ``Optimized<suffix>`` ΔR² maps by estimator.

    Returns ``{suffix: optimized - canonical}`` in canonical first-seen order, NaN
    wherever either side is non-finite. Suffixes present on one side only are
    omitted; the inputs are not modified.
    """
    differences = {}
    for name, canonical in delta_r2.items():
        if not name.startswith("Canonical"):
            continue
        suffix = name[len("Canonical") :]
        optimized = delta_r2.get("Optimized" + suffix)
        if optimized is None:
            continue
        canonical, optimized = np.asarray(canonical), np.asarray(optimized)
        finite = np.isfinite(canonical) & np.isfinite(optimized)
        differences[suffix] = np.where(finite, optimized - canonical, np.nan)
    return differences


def _symmetric_limit(finite):
    limit = float(np.max(np.abs(finite))) if len(finite) else 1.0
    return limit or 1.0


def _color_scale(projected, statistic):
    if statistic not in STATISTICS:
        raise ValueError("statistic must be one of " + ", ".join(STATISTICS))
    arrays = [
        a[np.isfinite(a)] for mapping in projected.values() for a in mapping.values()
    ]
    finite = np.concatenate(arrays) if arrays else np.array([])
    if statistic == "peak_time":
        lower, upper = (
            (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 1.0)
        )
        if lower == upper:
            lower, upper = max(0.0, lower - 0.5), upper + 0.5
        return (lower, upper), "viridis", "Mean time-to-peak (seconds)"
    if statistic == "t":
        return (-10.0, 10.0), "RdBu_r", "Beta-series t versus zero (independent trials)"
    if statistic == "rt":
        label = "Within-run-centered beta–RT Pearson r"
        limit = _symmetric_limit(finite)
        return (-limit, limit), "RdBu_r", label
    if statistic == "delta_r2_difference":
        limit = _symmetric_limit(finite)
        return (-limit, limit), "RdBu_r", "Optimized − canonical task ΔR²"
    lower = min(0.0, float(np.min(finite))) if len(finite) else 0.0
    label = (
        "Pooled BOLD ΔR² (full − confound-only)"
        if statistic == "delta_r2"
        else "Pooled BOLD full-model R²"
    )
    cmap = (
        ListedColormap(colormaps["afmhot"](np.sqrt(np.linspace(0, 1, 1024))))
        if statistic == "delta_r2"
        else "viridis"
    )
    return (lower, 1.0), cmap, label


def _label(name):
    for prefix in ("Canonical", "Optimized"):
        if name.startswith(prefix):
            suffix = name[len(prefix) :]
            return prefix + "\n" + ESTIMATOR_LABELS.get(suffix, suffix)
    return ESTIMATOR_LABELS.get(name, name)


def _draw_surface_panel(axis, mesh, values, hemi, view, limits, cmap):
    """Draw one surface panel on the supplied axis."""
    # A triangle touching an undefined vertex is gray; no zero-filling or
    # averaging across missing vertices at the medial wall or a subset boundary.
    plot_surf(
        mesh,
        surf_map=values,
        hemi=hemi,
        view=view,
        engine="matplotlib",
        colorbar=False,
        avg_method="mean",
        alpha=1,
        cmap=cmap,
        vmin=limits[0],
        vmax=limits[1],
        axes=axis,
    )
    axis.set_box_aspect(None, zoom=1.25)


def surface_figure(maps, brain, meshes, *, statistic, title=None):
    """Compare maps in four cortical views with a shared scale and no threshold.

    R² and ΔR² span 0–1 (extended below zero when needed). ΔR² uses a square-root
    heat-color progression to emphasize small values, with ticks in original units.
    RT uses a symmetric range covering all finite cortical values; t uses ±10.
    ``delta_r2_difference`` (optimized − canonical ΔR², see
    :func:`delta_r2_differences`) uses the same symmetric red–blue rule as RT.
    Peak time uses a sequential scale spanning finite cortical values in seconds.
    Volumetric structures
    never affect the plots or color limits. Input maps and meshes are unchanged.
    """
    if not maps:
        raise ValueError("provide at least one map")
    projected = {name: cortical_values(values, brain) for name, values in maps.items()}
    loaded = _load_meshes(meshes, brain)
    limits, cmap, colorbar_label = _color_scale(projected, statistic)
    # An unmanaged Figure displays only when explicitly requested by the
    # notebook; pyplot registration would also display it at the cell boundary.
    fig = Figure(figsize=(13, 2.6 * len(maps) + 0.8))
    axes = fig.subplots(
        len(maps),
        4,
        subplot_kw={"projection": "3d"},
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.15, right=0.91, bottom=0.05, top=0.90, wspace=0, hspace=0.05
    )
    for row, (name, values) in enumerate(projected.items()):
        for col, (hemi, view) in enumerate(VIEWS):
            mesh = loaded[hemi]
            data = values.get(hemi, np.full(len(mesh.coordinates), np.nan))
            _draw_surface_panel(axes[row, col], mesh, data, hemi, view, limits, cmap)
            if row == 0:
                axes[row, col].set_title(f"{hemi.title()} {view}", fontsize=10)
        axes[row, 0].text2D(
            -0.08,
            0.5,
            _label(name),
            transform=axes[row, 0].transAxes,
            ha="right",
            va="center",
            fontsize=10,
        )
    cax = fig.add_axes([0.94, 0.2, 0.014, 0.58])
    fig.colorbar(
        ScalarMappable(norm=Normalize(*limits), cmap=cmap),
        cax=cax,
        label=colorbar_label,
    )
    fig.suptitle(title or colorbar_label, fontsize=13, y=0.99)
    return fig
