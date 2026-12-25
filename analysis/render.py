"""
render.py -- Draw any Fig with matplotlib in the house style (theme.py). One renderer makes the
paper's PDF/SVG/PNG, the dashboard's inline SVG and the explorer's images.

Everything happens inside the theme's rc context, including saving: matplotlib reads font embedding
and face colours at save time, not draw time.
"""
import io
import math
import numbers
import textwrap

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from .spec import FORMATS, tex_sci
from .theme import HEAT, ON, THEMES, rc, series_roles

WIDTH_IN = 6.9                               # two-column page width; ~3.35 for a single column
LABEL_FS = 5.6                               # value labels on bars


def _num(v):
    # numbers.Real, not (int, float): a NaN-free pandas column holds numpy int64, which is neither
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)


def _log_axis(axis, fmt, lo=None, hi=None):
    """Decade ticks; 1-2-5 ticks too when the axis spans under two decades (else it shows one or two)."""
    narrow = lo and hi and hi / lo < 100
    axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if narrow else (1.0,), numticks=12))
    axis.set_minor_formatter(NullFormatter())
    if fmt == "sci":
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{round(math.log10(v))}}}$"
                                               if v > 0 and abs(math.log10(v) - round(math.log10(v))) < 1e-9 else ""))
    else:
        axis.set_major_formatter(FuncFormatter(lambda v, _: FORMATS["rate" if fmt == "rate" else "count"](v)))


def _legend(ax, handles, max_cols=6):
    """One legend row above the axes (more if needed), read left to right then down. matplotlib fills
    columns first, so the handles are reordered to make the rows come out in series order."""
    if not handles:
        return
    rows = math.ceil(len(handles) / max_cols)
    cols = math.ceil(len(handles) / rows)
    order = [r * cols + c for c in range(cols) for r in range(rows) if r * cols + c < len(handles)]
    ax.legend(handles=[handles[i] for i in order], loc="lower left", bbox_to_anchor=(0, 1.0), ncols=cols,
              frameon=False, handlelength=1.1, columnspacing=1.1, borderaxespad=0.2)


def _wrap_ticks(ax, labels, fontsize=7):
    """Wrap category labels that would overrun their slot (mathtext lines are left whole)."""
    f = ax.figure
    slot = f.get_figwidth() * 72 * 0.85 / max(len(labels), 1)
    width = max(6, int(slot / (0.52 * fontsize)))
    return ["\n".join(ln if "$" in ln or len(ln) <= width else textwrap.fill(ln, width, break_on_hyphens=False)
                      for ln in str(lab).split("\n")) for lab in labels]


REF_GAP_PT = 15                              # two 5.8 pt label lines plus a little air


def _ref_labels(ax, refs, t, log):
    """Reference lines, labelled in the right margin. Labels start level with their line; _spread_refs
    nudges close ones apart once the layout (and so the axes height) is final."""
    lo, hi = ax.get_ylim()
    pos = lambda y: ((math.log10(y) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) if log
                     else (y - lo) / (hi - lo))
    ax._refs = []
    for lab, y in sorted(refs, key=lambda r: r[1]):
        ax.axhline(y, color=t["muted"], linewidth=0.6, linestyle=(0, (4, 2)), zorder=1)
        ann = ax.annotate(f"{lab}\n{tex_sci(y)}", (1.0, pos(y)), xycoords="axes fraction", xytext=(4, 0),
                          textcoords="offset points", va="center", fontsize=5.8, color=t["muted"],
                          linespacing=0.95, annotation_clip=False)
        ax._refs.append((ann, pos(y)))


def _spread_refs(ax):
    if not getattr(ax, "_refs", None):
        return
    gap = REF_GAP_PT / (ax.get_window_extent().height * 72 / ax.figure.dpi)
    ys = []
    for _, fy in ax._refs:                      # bottom-up: push each label clear of the one below
        ys.append(max(fy, ys[-1] + gap) if ys else fy)
    shift = max(0.0, ys[-1] - 1.02)             # then pull the stack down if it overran the top
    for (ann, _), fy in zip(ax._refs, ys):
        ann.xy = (1.0, fy - shift)


def _fit_inside(ax, t):
    """A label that doesn't fit inside its bar moves on top of it, joining the label already there."""
    r = ax.figure.canvas.get_renderer()
    for ann, bar, above in getattr(ax, "_inside", []):
        if ann.get_window_extent(r).height <= bar.get_window_extent(r).height - 3:
            continue
        if above is not None:
            above.set_text(f"{above.get_text()}  {ann.get_text()}")
            ann.set_visible(False)
        else:
            ann.xyann = (0, 1.5)
            ann.set_va("bottom")
            ann.set_color(t["muted"])


# --- kinds ---------------------------------------------------------------------------------------
def _bars(fig, ax, t):
    cats = fig.categories()
    series = fig.series_values() if fig.series else [None]
    n = len(series)
    roles = series_roles(n, fig.ordinal)
    w = 0.8 / n
    label = FORMATS[fig.fmt]
    shown, inner = [], []
    ax._inside = []
    for j, s in enumerate(series):
        col, on = t[roles[j]], t[ON[roles[j]]]
        for i, x in enumerate(cats):
            r = fig.cell(x, s) if s is not None else fig.data[fig.data[fig.x] == x].iloc[0]
            xc = i - 0.4 + w * (j + 0.5)
            if r is None:
                continue
            if _num(r["value"]):
                v = r["value"]
                bar = ax.bar(xc, v, w * 0.9, color=col, zorder=2)[0]
                if fig.refs:                         # inside the bar top, clear of the reference lines
                    ax._inside.append((ax.annotate(label(v), (xc, v), xytext=(0, -2), textcoords="offset points",
                                                   ha="center", va="top", fontsize=LABEL_FS, color=on,
                                                   rotation=90, zorder=3), bar, None))
                else:
                    ax.annotate(label(v), (xc, v), xytext=(0, 1.5), textcoords="offset points", ha="center",
                                va="bottom", fontsize=LABEL_FS, color=t["muted"], rotation=90 if n > 2 else 0)
                shown.append(v)
                txt = r.get(fig.inner) if fig.inner else None
                if isinstance(txt, str) and txt:
                    inner.append((xc, v, txt, bar, on))
            elif _num(r["fallback"]):
                fb = r["fallback"]
                box = ax.bar(xc, fb, w * 0.9, facecolor="none", edgecolor=col, linewidth=0.8,
                             linestyle=(0, (2, 1.5)), zorder=2)[0]
                above = None
                if not fig.refs:
                    above = ax.annotate(label(fb), (xc, fb), xytext=(0, 1.5), textcoords="offset points",
                                        ha="center", va="bottom", fontsize=LABEL_FS, color=t["muted"],
                                        rotation=90 if n > 2 else 0)
                ax._inside.append((ax.annotate(r["note"], (xc, fb), xytext=(0, -2), textcoords="offset points",
                                               ha="center", va="top", fontsize=LABEL_FS, color=t["fg"],
                                               rotation=90, fontweight="bold", zorder=3), box, above))
                shown.append(fb)
            else:
                ax.annotate(r["note"] or "n/a", (xc, 0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=LABEL_FS,
                            color=t["muted"], rotation=90)
    refs = list(fig.refs)
    span = shown + [y for _, y in refs]
    if fig.log:
        ax.set_yscale("log")
        if span:
            ax.set_ylim(min(span) / 2.5, max(span) * (8 if n > 2 else 4))
        _log_axis(ax.yaxis, fig.fmt, *ax.get_ylim())
    else:
        ax.set_ylim(0, max(span) * 1.2 if span else 1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: label(v) if v else "0"))
    lo = ax.get_ylim()[0]
    for xc, v, txt, bar, on in inner:             # text inside each bar, clipped to it
        mid = math.sqrt(lo * v) if fig.log else v / 2
        ax.text(xc, mid, txt, rotation=90, ha="center", va="center", fontsize=5.2,
                color=on, zorder=3).set_clip_path(bar)
    _ref_labels(ax, refs, t, fig.log)
    ax.set_xticks(range(len(cats)), _wrap_ticks(ax, [fig.x_fmt(x) for x in cats]))
    ax.set_xlim(-0.55, len(cats) - 0.45)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(fig.ylabel)
    if fig.xlabel:
        ax.set_xlabel(fig.xlabel)
    if fig.series:
        _legend(ax, [Patch(color=t[roles[j]], label=fig.series_fmt(s)) for j, s in enumerate(series)])


def _heatmap(fig, ax, t):
    rows, cols = fig.series_values(), fig.categories()
    ok = [r["value"] for _, r in fig.data.iterrows() if r["status"] == "ok" and _num(r["value"]) and r["value"] > 0]
    lo, hi = (math.log10(min(ok)), math.log10(max(ok))) if ok else (0, 1)
    fills = {"infeas": "infeas", "nofit": "nofit", "over": "over", "under": "under"}
    for i, rw in enumerate(rows):
        for j, c in enumerate(cols):
            r = fig.cell(c, rw)
            if r is None:
                continue
            if r["status"] == "ok" and _num(r["value"]) and r["value"] > 0:
                k = 0 if hi <= lo else round((math.log10(r["value"]) - lo) / (hi - lo) * (len(HEAT) - 1))
                fill, txt = HEAT[k], ("fg" if k < 3 else "bg")
            else:
                fill = fills.get(r["status"], "nofit")
                txt = "bg" if r["status"] in ("over", "under") else "fg"
            ax.add_patch(Rectangle((j, i), 0.96, 0.92, color=t[fill], linewidth=0))
            ax.text(j + 0.48, i + 0.46, r["text"], ha="center", va="center", fontsize=6.5, color=t[txt])
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + 0.48 for j in range(len(cols))], [fig.x_fmt(c) for c in cols])
    ax.set_yticks([i + 0.46 for i in range(len(rows))], [fig.series_fmt(r) for r in rows])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(fig.xlabel)
    ax.set_ylabel(fig.ylabel)


def _tornado(fig, ax, t):
    levers = fig.categories()
    finite = [v for k in ("lo", "hi") for v in fig.data[k] if _num(v)]
    cap = max(2.0, max(finite) * 1.6)            # where a lever that breaks the run is drawn
    for i, lv in enumerate(levers):
        r = fig.data[fig.data[fig.x] == lv].iloc[0]
        if all(_num(r[k]) and abs(r[k] - 1) < 0.005 for k in ("lo", "hi")):
            ax.annotate("no effect", (1, i), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=LABEL_FS, color=t["muted"], fontstyle="italic")
            continue
        for key, role, dy in (("lo", "s1", -0.18), ("hi", "s2", 0.18)):
            v = r[key]
            vv = min(v, cap) if _num(v) else cap
            ax.barh(i + dy, vv - 1, left=1, height=0.34, color=t[role], zorder=2)
            if _num(v) and abs(v - 1) < 0.005:
                continue                             # unchanged: no bar, no label
            txt = f"{v:.2f}x" if _num(v) and v < cap else "breaks (no-fit)"
            ax.annotate(txt, (vv, i + dy), xytext=(3 if vv >= 1 else -3, 0), textcoords="offset points",
                        ha="left" if vv >= 1 else "right", va="center", fontsize=LABEL_FS, color=t["muted"])
    ax.axvline(1, color=t["fg"], linewidth=0.7)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=12))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(min(finite + [1]) / 1.3, cap * 1.5)
    ax.set_yticks(range(len(levers)), levers)
    ax.set_ylim(len(levers) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel(fig.xlabel)
    _legend(ax, [Patch(color=t["s1"], label=fig.labels[0]), Patch(color=t["s2"], label=fig.labels[1])])


def _hbars(fig, ax, t):
    rows = fig.categories()
    for i, x in enumerate(rows):
        r = fig.data[fig.data[fig.x] == x].iloc[0]
        v = r["value"]
        ax.barh(i, v, height=0.6, color=t["s2"] if v > 0 else t["s1"], zorder=2)
        if _num(r.get("lo")) and _num(r.get("hi")):
            ax.plot([r["lo"], r["hi"]], [i, i], color=t["fg"], linewidth=0.8, zorder=3)
            ax.plot([r["lo"]] * 2 + [None] + [r["hi"]] * 2, [i - .15, i + .15, None, i - .15, i + .15],
                    color=t["fg"], linewidth=0.8, zorder=3)
        ax.annotate(FORMATS[fig.fmt](v), (1.0, i), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=6.5, color=t["fg"],
                    fontweight="semibold")
    ax.axvline(0, color=t["fg"], linewidth=0.7)
    ax.set_yticks(range(len(rows)), [fig.x_fmt(x) for x in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel(fig.xlabel)


def _multiples(fig, axes, t, f):
    items = fig.categories()
    axes = list(axes) if len(items) > 1 else [axes]
    roles = ("s1", "s2")
    label = FORMATS[fig.fmt]
    for k, (ax, it) in enumerate(zip(axes, items)):
        r = fig.data[fig.data[fig.x] == it].iloc[0]
        vals = [r["predicted"], r["published"]]
        top = max([v for v in vals if _num(v)] + [r["hi"] if _num(r.get("hi")) else 0] + [1e-9])
        whisker = r["hi"] if _num(r.get("hi")) else None
        for b, (v, role) in enumerate(zip(vals, roles)):
            if _num(v):
                ax.bar(b, v, 0.72, color=t[role], zorder=2)
                ax.annotate(label(v), (b, max(v, whisker) if b == 0 and whisker else v), xytext=(0, 1.5), textcoords="offset points", ha="center",
                            va="bottom", fontsize=5.2, color=t["muted"], rotation=90)
            else:
                ax.annotate("n/a", (b, 0), xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=LABEL_FS, color=t["muted"])
        if _num(r.get("lo")) and _num(r.get("hi")):
            ax.plot([0, 0], [r["lo"], r["hi"]], color=t["fg"], linewidth=0.8, zorder=3)
            ax.plot([-.12, .12, None, -.12, .12], [r["lo"], r["lo"], None, r["hi"], r["hi"]],
                    color=t["fg"], linewidth=0.8, zorder=3)
        ax.set_ylim(0, top * 1.32)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xticks([])
        ax.set_title(fig.x_fmt(it), fontsize=7, fontweight="semibold", color=t["fg"])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: label(v) if v else "0"))
        ax.tick_params(axis="y", labelsize=6)
        if k == 0:
            ax.set_ylabel(fig.ylabel)
    f.legend(handles=[Patch(color=t[roles[0]], label=fig.labels[0]), Patch(color=t[roles[1]], label=fig.labels[1])],
             loc="outside upper left", ncols=2, frameon=False, handlelength=1.1)


def _pairs(fig, ax, t):
    """Predicted and published bars side by side on one linear axis, with the error above. The groups in
    fig.series are named along the top and set apart by a small gap."""
    rows = [fig.data[fig.data[fig.x] == x].iloc[0] for x in fig.categories()]
    groups = list(dict.fromkeys(r[fig.series] for r in rows))
    xs = [i + 0.35 * groups.index(r[fig.series]) for i, r in enumerate(rows)]
    for x, r in zip(xs, rows):
        for dx, v, role in ((-0.2, r["predicted"], "s1"), (0.2, r["published"], "s2")):
            ax.bar(x + dx, v, 0.36, color=t[role], zorder=2)
        ax.annotate(FORMATS["pct"]((r["predicted"] / r["published"] - 1) * 100), (x, max(r["predicted"], r["published"])),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.4, color=t["fg"])
    for g in groups:
        at = [x for x, r in zip(xs, rows) if r[fig.series] == g]
        ax.annotate(g, ((at[0] + at[-1]) / 2, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 1),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.6, color=t["muted"])
    label = FORMATS[fig.fmt]
    ax.set_ylim(0, 1.14 * max(max(r["predicted"], r["published"]) for r in rows))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: label(v) if v else "0"))
    ax.set_xticks(xs, [fig.x_fmt(x) for x in fig.categories()], fontsize=6.6)
    ax.set_xlim(-0.55, xs[-1] + 0.55)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(fig.xlabel)
    ax.set_ylabel(fig.ylabel)
    ax.figure.legend(handles=[Patch(color=t[role], label=name) for role, name in zip(("s1", "s2"), fig.labels)],
                     loc="outside upper left", ncols=2, frameon=False, handlelength=1.1)


GUIDE_STYLES = ((0, (4, 2)), (0, (1, 1.5)), (0, (6, 2, 1, 2)))


def _lines(fig, ax, t):
    """Numeric x on a log axis, one line per series. Guides are dashed reference curves named in the
    legend (a roofline's walls); marks are circled, labelled points."""
    series = fig.series_values() if fig.series else [None]
    roles = series_roles(len(series), fig.ordinal)
    handles, ys = [], []
    for j, s in enumerate(series):
        d = fig.data if s is None else fig.data[fig.data[fig.series] == s]
        pts = sorted((float(x), float(v)) for x, v in zip(d[fig.x], d["value"]) if _num(v))
        col = t[roles[j]]
        handles.append(Line2D([], [], color=col, marker="o", ms=3.2, lw=1.4, label=fig.series_fmt(s)))
        if pts:
            xs, vs = zip(*pts)
            ax.plot(xs, vs, "-o", color=col, lw=1.4, ms=3.2, zorder=3)
            ys += vs
    shade = 0.0                                               # opacity where the bands so far overlap
    for i, (label, lo, hi) in enumerate(fig.bands):
        d = fig.data.dropna(subset=[lo, hi]).sort_values(fig.x)
        a = 0.35 if i == 0 else 0.55
        ax.fill_between([float(x) for x in d[fig.x]], d[lo], d[hi], color=t["s0"], alpha=a, linewidth=0, zorder=1)
        shade = 1 - (1 - shade) * (1 - a)
        handles.append(Patch(color=t["s0"], alpha=shade, linewidth=0, label=label))
        ys += [float(v) for c in (lo, hi) for v in d[c] if v > 0]
    for g, (label, pts) in enumerate(fig.guides):
        ls = GUIDE_STYLES[g % len(GUIDE_STYLES)]
        ax.plot(*zip(*pts), color=t["muted"], lw=0.9, ls=ls, zorder=2)
        handles.append(Line2D([], [], color=t["muted"], lw=0.9, ls=ls, label=label))
    for label, x, y in fig.marks:
        ax.plot([x], [y], marker="o", ms=7, mfc="none", mec=t["fg"], mew=0.9, zorder=4)
        ax.annotate(label, (x, y), xytext=(7, -7), textcoords="offset points", ha="left", va="top",
                    fontsize=6.5, color=t["fg"])
    cats = [float(c) for c in fig.categories()]
    ax.set_xscale("log")
    ax.set_xlim(min(cats) / 1.3, max(cats) * 1.3)
    ax.set_xticks(cats, [fig.x_fmt(c) for c in fig.categories()])
    ax.xaxis.set_minor_formatter(NullFormatter())
    label = FORMATS[fig.fmt]
    if fig.log:
        ax.set_yscale("log")
        if ys:
            ax.set_ylim(min(ys) / 1.6, max(ys) * 1.8)
        if fig.refs:
            _ref_labels(ax, [r for r in fig.refs if ax.get_ylim()[0] < r[1] < ax.get_ylim()[1]], t, True)
        _log_axis(ax.yaxis, fig.fmt, *ax.get_ylim())
    else:
        ax.set_ylim(0, max(ys) * 1.2 if ys else 1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: label(v) if v else "0"))
    ax.set_ylabel(fig.ylabel)
    if fig.xlabel:
        ax.set_xlabel(fig.xlabel)
    _legend(ax, handles, max_cols=3)


SIDE_X = 1.10                                # ranges: centre of the right-hand text column, in axes widths


def _ranges(fig, ax, t):
    """One bar per row, from the default out to the values under a pessimistic and an optimistic setting,
    under group headings. Rows with quartiles are drawn as intervals: median, 50% and 5-95% ranges."""
    rows = [fig.data.iloc[i] for i in range(len(fig.data))]
    base = float(rows[0]["value"])                                    # the first row is the default
    seen = [float(r[k]) for r in rows for k in ("lo", "value", "hi") if _num(r[k]) and r[k] > 0]
    unit = math.floor(math.log10(base))
    def lab(v):
        v /= 10 ** unit
        return f"{v:.0f}" if v >= 9.95 else f"{v:.1f}" if v >= 0.995 else f"{v:.2g}"
    fs, tr = 6.5, ax.get_yaxis_transform()
    text = lambda x, y, s, ha="left", dx=0, **kw: ax.annotate(
        s, (x, y), xytext=(dx, 0), textcoords="offset points", ha=ha, va="center", fontsize=fs, **kw)
    y, group, ticks = 0.0, rows[0][fig.series], []
    for r in rows:
        interval = _num(r.get("q25"))
        if r[fig.series] != group:
            group = r[fig.series]
            y += 0.1
            ax.annotate(group, (0, y), xycoords=tr, xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=7, fontweight="bold", color=t["muted"], zorder=5,
                        bbox=dict(facecolor=t["bg"], edgecolor="none", pad=1))
            if interval:
                ax.annotate("reached in", (SIDE_X, y), xycoords=tr, ha="center", va="center", fontsize=fs, color=t["muted"])
            y += 0.75
        lo, hi = (float(r[k]) if _num(r[k]) and r[k] > 0 else None for k in ("lo", "hi"))
        first = not ticks
        if first:
            text(base, y, lab(base), dx=3, fontweight="bold")
        elif interval:
            x0 = lo or min(seen)
            ax.plot([x0, hi], [y, y], color=t["s1"], linewidth=1.2, zorder=2)
            ax.plot([max(float(r["q25"]), x0), r["q75"]], [y, y], color=t["s1"], linewidth=5, solid_capstyle="butt", zorder=2)
            ax.plot(r["value"], y, "o", markersize=6, color=t["bg"], markeredgecolor=t["s1"], markeredgewidth=1.4, zorder=4)
            text(x0, y, lab(lo) if lo else "0", "right", -4)
            text(hi, y, lab(hi), dx=4)
        else:
            neutral = group == "Workload"
            for v, role in ((lo, "s2"), (hi, "s3")):
                if v and abs(math.log(v / base)) > 0.012:
                    ax.barh(y, v - base, left=base, height=0.5, color=t["s1" if neutral else role], linewidth=0, zorder=2)
            ends = [v for v in (lo, hi) if v]
            if ends and min(ends) < base / 1.012:
                text(min(ends), y, lab(min(ends)), "right", -3)
            if ends and max(ends) > base * 1.012:
                text(max(ends), y, lab(max(ends)), dx=3)
            if ends and all(abs(math.log(v / base)) <= 0.012 for v in ends):
                text(base, y, "no change", dx=4, color=t["muted"])
        ax.annotate(r["side"], (SIDE_X, y), xycoords=tr, ha="center", va="center", fontsize=fs,
                    fontweight="bold" if first else "normal")
        ticks.append((y, fig.x_fmt(r[fig.x])))
        y += 1
    ax.annotate(fig.side_label, (SIDE_X, 1.0), xycoords="axes fraction", xytext=(0, 1), textcoords="offset points",
                ha="center", va="bottom", fontsize=fs, fontweight="bold")
    ax.axvline(base, color=t["fg"], linewidth=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(min(seen) / 1.8, max(seen) * 1.7)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 3), numticks=12))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: tex_sci(v)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(1,), numticks=12))
    ax.set_yticks([k for k, _ in ticks], [s for _, s in ticks])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.3, -0.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel(f"{fig.xlabel}; labels in $10^{{{unit}}}$")
    _legend(ax, [Patch(color=t["s2"], label=fig.labels[0]), Patch(color=t["s3"], label=fig.labels[1])])


def _panels(fig, axes, t, f):
    """Two panels sharing their rows: bars from the default to each side's value, left for the maximum
    compute and right for the GPUs a budget needs. Infeasible budgets are pale bars to the panel's edge. A
    tested side whose printed value does not move says so on its own side of the default, so no mark means not tested."""
    d = fig.data
    base = d[d[fig.x] == "Default"].iloc[0]
    rows = [c for c in fig.categories() if c != "Default"]
    unit = math.floor(math.log10(base["value"]))
    def sci(v):
        v /= 10 ** unit
        return f"{v:.0f}" if v >= 9.95 else f"{v:.1f}" if v >= 0.995 else f"{v:.2g}"
    def count(v):
        return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:.0f}k" if v >= 9_950 else f"{v:,.0f}"
    for ax, col, lab in zip(axes, ("value", "gpus"), (sci, count)):
        zero = float(base[col]) if _num(base[col]) else None
        seen = [float(v) for v in d[col] if _num(v) and v > 0] or [1e4, 1e6]
        lo, hi = min(seen) / 1.6, max(seen) * 1.75
        origin = zero or hi                                          # an unreachable default sits at the edge
        note = lambda x, y, s, **kw: ax.annotate(s, (x, y), textcoords="offset points", va="center", fontsize=6.5, **kw)
        for y, row in enumerate(rows):
            sides = [(r[fig.series], float(r[col]) if _num(r[col]) and r[col] > 0 else None)
                     for _, r in d[d[fig.x] == row].iterrows()]
            moved = [(s, v) for s, v in sides if (v or hi) and abs(math.log((v or hi) / origin)) > 0.012]
            split = len(moved) == 2 and len({(v or hi) > origin for _, v in moved}) == 1     # both on one side
            for s, v in moved:
                role = "s2" if s == fig.labels[0] else "s3"
                yy, h = (y + (-0.19 if role == "s2" else 0.19), 0.36) if split else (y, 0.62)
                end = v or hi
                ax.barh(yy, end - origin, left=origin, height=h, color=t[role if v else "infeas"], linewidth=0, zorder=2)
                if v:
                    note(v, yy, lab(v), xytext=(3 if v > origin else -3, 0), ha="left" if v > origin else "right", zorder=4)
                else:
                    note(math.sqrt(origin * hi), yy, "infeasible", xytext=(0, 0), ha="center", zorder=4)
            if zero is None:
                if not moved:
                    note(origin, y, "infeasible", xytext=(-4, 0), ha="right", color=t["muted"])
                continue
            for s, v in sides:
                if (s, v) in moved:
                    continue
                pess = s == fig.labels[0]
                right = pess == (col == "gpus")                      # worse is less compute, or more GPUs
                change = (v / zero - 1) * 100
                note(origin, y, "no change" if lab(v) == lab(zero) else f"{change:+.1f}%".replace("-", "\u2212"),
                     xytext=(4 if right else -4, 0), ha="left" if right else "right", color=t["s2" if pess else "s3"], zorder=4)
        ax.axvline(origin, color=t["fg"], linewidth=0.9, zorder=3)
        ax.annotate(f"Default {lab(zero)}" if zero else "Default: infeasible", (origin, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, 2), textcoords="offset points", ha="center" if zero else "right", va="bottom", fontsize=6.5)
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        if col == "value":
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 3), numticks=12))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 10 ** unit:g}"))
        else:
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if hi / lo < 100 else (1,), numticks=12))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: count(v)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.minorticks_off()
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_yticks(range(len(rows)), [fig.x_fmt(r) for r in rows] if col == "value" else [""] * len(rows))
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
    axes[0].set_xlabel(f"{fig.xlabel} ($10^{{{unit}}}$ FLOP)")
    axes[1].set_xlabel(fig.right_label)
    f.legend(handles=[Patch(color=t["s2"], label=f"{fig.labels[0]} for the evader"),
                      Patch(color=t["s3"], label=f"{fig.labels[1]} for the evader")],
             loc="outside upper left", ncols=2, frameon=False, handlelength=1.1)


_KINDS = {"bars": _bars, "heatmap": _heatmap, "tornado": _tornado, "hbars": _hbars, "lines": _lines, "ranges": _ranges,
          "pairs": _pairs}


def _height(fig):
    if fig.height:
        return fig.height
    n = len(fig.categories())
    if fig.kind == "heatmap":
        return 0.28 * len(fig.series_values()) + 1.25
    if fig.kind in ("tornado", "hbars"):
        return 0.27 * n + 0.95
    if fig.kind == "panels":
        return 0.26 * (n - 1) + 0.95
    if fig.kind == "ranges":
        return 0.2 * (n + 0.85 * (len(fig.series_values()) - 1)) + 0.95
    return {"multiples": 2.35, "pairs": 2.25}.get(fig.kind, 2.9)


def _figure(size):
    """A figure on its own Agg canvas: no pyplot state (thread-safe under Streamlit), and a real
    renderer whatever backend the host process has selected."""
    f = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(f)
    return f


def _draw(fig, theme, title, width, scale=1.0):
    """scale > 1 enlarges all text relative to the chart (a poster) by drawing on a smaller canvas."""
    t = THEMES[theme]
    size = (width / scale, _height(fig) / scale)
    if fig.kind == "multiples":
        f = _figure(size)
        axes = f.subplots(1, len(fig.categories()))
        _multiples(fig, axes, t, f)
    elif fig.kind == "panels":
        f = _figure(size)
        _panels(fig, f.subplots(1, 2), t, f)
    else:
        f = _figure(size)
        ax = f.subplots()
        _KINDS[fig.kind](fig, ax, t)
    if title:
        f.suptitle(f"{fig.id}. {fig.title}", x=0.005, ha="left", fontweight="bold", fontsize=9.5, color=t["fg"])
    if any(getattr(a, "_refs", None) or getattr(a, "_inside", None) for a in f.axes):
        f.get_layout_engine().execute(f)          # these need the final axes size
        for a in f.axes:
            _spread_refs(a)
            _fit_inside(a, t)
    return f


def render(fig, fmt="svg", theme="light", title=True, width=WIDTH_IN, dpi=300):
    """One figure as bytes in `fmt` (svg | pdf | png)."""
    with matplotlib.rc_context(rc(theme)):
        f = _draw(fig, theme, title, width)
        buf = io.BytesIO()
        f.savefig(buf, format=fmt, dpi=dpi)
    return buf.getvalue()


def save(fig, stem, theme="light", width=WIDTH_IN, scale=1.0):
    """stem.pdf / .svg / .png for the paper: no title (it belongs in the caption), drawn once."""
    with matplotlib.rc_context(rc(theme)):
        f = _draw(fig, theme, False, width, scale)
        for ext in ("pdf", "svg"):
            f.savefig(f"{stem}.{ext}")
        f.savefig(f"{stem}.png", dpi=300 * scale)
