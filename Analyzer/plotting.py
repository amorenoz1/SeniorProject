"""
Plot output helpers shared by every script: everything is saved as PNG, and legends never cover
the data.

save_png(fig, path)      finalise the figure (legends outside) and save one PNG
PngPages(path)           drop-in replacement for PdfPages: every page becomes its own PNG,
                         <name>_<tag>.png (or <name>_<page number>.png); a single untagged page
                         is saved as <name>.png

Legends outside the plot: on every axes, the legend and the text boxes with fit results or
statistics (text in axes coordinates drawn with a box) are merged into one legend placed to the
right of the axes (to the right of its colour bar, if it has one). The figure is widened by the
legend width so neighbouring panels keep their size and nothing overlaps.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Annotation

DPI = 130
PAD = 0.02          # gap between an axes (or its colour bar) and its legend, in axes fraction


def _is_colorbar(ax):
    return ax.get_label() == "<colorbar>" or hasattr(ax, "_colorbar")


def _colorbar_of(fig, ax):
    """The colour-bar axes attached to ax (to its right), if any."""
    for cax in fig.axes:
        if cax is ax or not _is_colorbar(cax):
            continue
        cb = getattr(cax, "_colorbar", None)
        mappable = getattr(cb, "mappable", None) if cb is not None else None
        if mappable is not None and getattr(mappable, "axes", None) is ax:
            return cax
    return None


def _info_texts(ax):
    """Text boxes in axes coordinates (fit results, statistics); annotations of points are left alone."""
    out = []
    for t in ax.texts:
        if isinstance(t, Annotation) or t.get_transform() != ax.transAxes:
            continue
        if t.get_bbox_patch() is None or not t.get_text().strip():
            continue
        out.append(t)
    return out


def _merge_legend(ax):
    """Replace the legend and the info text boxes of ax by one legend; returns it (or None)."""
    leg = ax.get_legend()
    texts = _info_texts(ax)
    if leg is None and not texts:
        return None
    handles, labels, size = [], [], None
    if leg is not None:
        labels = [t.get_text() for t in leg.get_texts()]
        # the original artists keep their legend style (e.g. error bars with markers); the legend's
        # own proxy handles are used only when the legend was built from explicit handles
        orig_h, orig_l = ax.get_legend_handles_labels()
        handles = list(orig_h) if list(orig_l) == labels else list(leg.legend_handles)
        size = leg.get_texts()[0].get_fontsize() if leg.get_texts() else None
        leg.remove()
    for t in texts:
        handles.append(Line2D([], [], linestyle="none"))
        labels.append(t.get_text())
        size = min(size, t.get_fontsize()) if size else t.get_fontsize()
        t.remove()
    new = ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1 + PAD, 1.0), borderaxespad=0.0,
                    fontsize=size or 8, handlelength=1.6, frameon=True, framealpha=1.0)
    new.set_in_layout(True)
    return new


def _suptitle_top(fig, renderer):
    st = fig._suptitle
    if st is None or not st.get_text():
        return 1.0
    h = st.get_window_extent(renderer).height / (fig.get_figheight() * fig.dpi)
    return max(0.6, 1.0 - h - 0.02)


def _layout(fig):
    """
    tight_layout, which also makes room for the legends outside the axes. Grids where some panels
    span several columns are not supported by tight_layout; those use the constrained layout.
    """
    import warnings
    if getattr(fig, "_png_constrained", False):
        fig.canvas.draw()
        return
    renderer = fig.canvas.get_renderer()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.tight_layout(rect=(0, 0, 1, _suptitle_top(fig, renderer)))
    if any("not compatible with tight_layout" in str(w.message) for w in caught):
        fig.set_layout_engine("constrained")
        fig._png_constrained = True
        fig.canvas.draw()


def _place_beside_colorbars(fig, legends):
    """Move legends of axes with a colour bar to the right of the colour bar and its labels."""
    renderer = fig.canvas.get_renderer()
    for ax, leg in legends:
        cax = _colorbar_of(fig, ax)
        if cax is None:
            continue
        right = cax.get_tightbbox(renderer).x1                  # display coords, incl. tick labels + label
        x = ax.transAxes.inverted().transform((right, 0))[0]
        leg.set_bbox_to_anchor((x + PAD, 1.0), transform=ax.transAxes)


def finalize(fig):
    """Put every legend (and info box) outside its axes, widen the figure to make room, lay it out."""
    axes = [ax for ax in fig.axes if not _is_colorbar(ax)]
    legends = [(ax, leg) for ax in axes if (leg := _merge_legend(ax)) is not None]
    if not legends:
        return fig
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # extra width per grid column = widest legend in that column (+ its colour bar, if any)
    extra = {}
    for ax, leg in legends:
        w = leg.get_window_extent(renderer).width / fig.dpi + 0.15
        cax = _colorbar_of(fig, ax)
        spec = ax.get_subplotspec()
        col = spec.colspan.stop if spec is not None else 0
        extra[col] = max(extra.get(col, 0.0), w)
    W, H = fig.get_size_inches()
    fig.set_size_inches(W + sum(extra.values()), H)
    for _ in range(2):          # colour-bar positions depend on the layout, so place and lay out twice
        fig.canvas.draw()
        _place_beside_colorbars(fig, legends)
        _layout(fig)
    fig.canvas.draw()
    _place_beside_colorbars(fig, legends)
    return fig


def save_png(fig, path, dpi=DPI, close=True, verbose=True):
    """Finalise fig (legends outside) and save it as PNG (the extension of path is replaced by .png)."""
    path = os.path.splitext(path)[0] + ".png"
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    finalize(fig)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    if close:
        plt.close(fig)
    if verbose:
        print(f"Saved {path}")
    return path


class PngPages:
    """
    Use like PdfPages:
        with PngPages("plots/residuals.png") as pages:
            pages.savefig(fig, "tracker0")      -> plots/residuals_tracker0.png
    Untagged pages are numbered; if only one untagged page is written it is saved as plots/residuals.png.
    """

    def __init__(self, path, dpi=DPI):
        self.stem = os.path.splitext(path)[0]
        self.dpi = dpi
        self.saved = []
        self._untagged = 0

    def __enter__(self):
        return self

    def savefig(self, fig, tag=None):
        if tag is None:
            self._untagged += 1
            tag = str(self._untagged)
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(tag))
        path = save_png(fig, f"{self.stem}_{safe}.png", self.dpi, close=False, verbose=False)
        self.saved.append(path)

    def close(self):
        if len(self.saved) == 1 and self._untagged == 1:
            final = self.stem + ".png"
            os.replace(self.saved[0], final)
            self.saved = [final]
        if len(self.saved) == 1:
            print(f"Saved {self.saved[0]}")
        elif self.saved:
            print(f"Saved {len(self.saved)} PNGs: {os.path.basename(self.saved[0])} ... "
                  f"{os.path.basename(self.saved[-1])} in {os.path.dirname(self.saved[0]) or '.'}")

    def __exit__(self, *exc):
        self.close()
        return False
