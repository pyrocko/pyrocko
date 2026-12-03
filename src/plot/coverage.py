# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

'''
Plot data coverage with Matplotlib.

Shows combined coverage, as returned by
:py:meth:`~pyrocko.squirrel.base.Squirrel.get_rich_coverage`, with one row per
time series, using the colour scheme of
:py:mod:`pyrocko.squirrel.coverage_style`.

.. note::

    This module is experimental and may change.
'''

from pyrocko.squirrel import coverage_style as cs


def _iter_spans(coverage, tmin, tmax):
    '''
    Yield ``(tmin, tmax, style_name, undetermined)`` for the covered spans of
    a rich coverage, merging adjacent spans of identical appearance.
    '''

    if coverage.changes is None:
        # Coverage information not available (query limit hit).
        a = max(coverage.tmin, tmin)
        b = min(coverage.tmax, tmax)
        if a < b:
            yield a, b, None, True

        return

    current = None
    changes = coverage.changes
    for (ta, value), (tb, _) in zip(changes[:-1], changes[1:]):
        ta = max(ta, tmin)
        tb = min(tb, tmax)
        if not ta < tb:
            continue

        key = (cs.get_coverage_style_name(value), cs.is_undetermined(value))
        if current is not None and current[2:] == key \
                and current[1] == ta:

            current = (current[0], tb) + key
            continue

        if current is not None and current[2] is not None:
            yield current

        current = (ta, tb) + key

    if current is not None and current[2] is not None:
        yield current


def plot(
        coverages,
        tmin=None,
        tmax=None,
        filename=None,
        format=None,
        dpi=100,
        fontsize=10.,
        width=None,
        title=None):

    '''
    Plot rich coverage, one row per time series.

    :param coverages:
        Combined coverages as returned by
        :py:meth:`~pyrocko.squirrel.base.Squirrel.get_rich_coverage`.
    :type coverages:
        :py:class:`list` of :py:class:`~pyrocko.squirrel.model.Coverage`

    :param tmin:
        Start time of plot. Default: earliest start of the coverages.
    :type tmin:
        :py:func:`~pyrocko.util.get_time_float`

    :param tmax:
        End time of plot. Default: latest end of the coverages.
    :type tmax:
        :py:func:`~pyrocko.util.get_time_float`

    :param filename:
        File name to pass to Matplotlib's ``savefig`` function. If ``None``,
        the plot is shown with :py:func:`matplotlib.pyplot.show`.
    :type filename:
        str

    :param format:
        File format passed to ``savefig``, by default determined from the
        file name extension.
    :type format:
        str

    :param dpi:
        Resolution for pixel image output.
    :type dpi:
        float

    :param fontsize:
        Font size [pt].
    :type fontsize:
        float

    :param width:
        Figure width [inch]. The height is determined by the number of rows.
        Default: width of A4 landscape.
    :type width:
        float

    :param title:
        Optional plot title.
    :type title:
        str
    '''

    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch
    from matplotlib.transforms import ScaledTranslation
    from pyrocko.plot import mpl_init, mpl_time_axis, mpl_papersize, \
        mpl_margins

    mpl_init(fontsize=fontsize)

    coverages = sorted(coverages, key=lambda coverage: coverage.codes)

    if coverages:
        if tmin is None:
            tmin = min(coverage.tmin for coverage in coverages)
        if tmax is None:
            tmax = max(coverage.tmax for coverage in coverages)

    if tmin is None or tmax is None or not tmin < tmax:
        tmin, tmax = 0.0, 1.0

    nrows = len(coverages)
    labels = [coverage.labels[0] for coverage in coverages]

    rows = [list(_iter_spans(coverage, tmin, tmax)) for coverage in coverages]
    used_styles = set(
        name for spans in rows for (_, _, name, _) in spans
        if name is not None)
    any_undetermined = any(
        undetermined for spans in rows for (_, _, _, undetermined) in spans)

    handles = []
    for name, style in cs.g_coverage_styles.items():
        if name in used_styles:
            handles.append(Patch(
                facecolor=to_rgba(style.color_hex, style.fill_opacity),
                edgecolor=to_rgba(style.color_hex, style.stroke_opacity),
                label=style.label))

    if any_undetermined:
        handles.append(Patch(
            facecolor='none',
            edgecolor=to_rgba('black', 0.5),
            linestyle='--',
            label='Coverage incomplete (undetermined)'))

    # Layout in inch.
    pt = 1.0 / 72.
    line_height = 1.45 * fontsize * pt
    row_height = 1.8 * fontsize * pt
    ncol_legend = 2
    nrows_legend = (len(handles) + ncol_legend - 1) // ncol_legend
    title_height = 2.0 * line_height if title else 0.0
    legend_height = nrows_legend * line_height
    max_label_len = max((len(label) for label in labels), default=0)
    margin_left = max(1.0, 0.65 * fontsize * pt * max_label_len + 0.3)
    margin_right = 0.4
    margin_top = 0.2 + title_height + legend_height + 0.25
    margin_bottom = 0.7

    if width is None:
        width = mpl_papersize('a4', 'landscape')[0]

    height = margin_top + margin_bottom + max(nrows, 1) * row_height

    fig = plt.figure(figsize=(width, height))

    def update_margins(*args):
        # Margins in absolute units, kept when the figure is resized.
        mpl_margins(
            fig,
            left=margin_left,
            right=margin_right,
            top=margin_top,
            bottom=margin_bottom,
            units='inch')

    update_margins()
    fig.canvas.mpl_connect('resize_event', update_margins)

    axes = fig.add_subplot(1, 1, 1)

    for irow, spans in enumerate(rows):
        for ta, tb, name, undetermined in spans:
            style = cs.g_coverage_styles.get(name)
            if style is not None:
                facecolor = to_rgba(style.color_hex, style.fill_opacity)
                edgecolor = to_rgba(style.color_hex, style.stroke_opacity)
            else:
                facecolor = 'none'
                edgecolor = to_rgba('black', 0.5)

            axes.broken_barh(
                [(ta, tb - ta)],
                (irow - 0.35, 0.7),
                facecolors=facecolor,
                edgecolors=edgecolor,
                linewidth=0.8,
                linestyle='--' if undetermined else '-')

    axes.set_yticks(range(nrows))
    axes.set_yticklabels(labels, family='monospace')
    axes.set_ylim(nrows - 0.5, -0.5)
    axes.tick_params(axis='y', length=0)
    axes.set_xlim(tmin, tmax)
    mpl_time_axis(axes)

    for spine in ('left', 'right', 'top'):
        axes.spines[spine].set_visible(False)

    def top_left_offset(dy):
        # Anchor at absolute offset [inch] from the top left of the figure.
        return fig.transFigure + ScaledTranslation(
            margin_left, -dy, fig.dpi_scale_trans)

    if title:
        fig.text(
            0.0, 1.0, title,
            transform=top_left_offset(0.2),
            ha='left', va='top', fontsize=fontsize * 1.2)

    if handles:
        fig.legend(
            handles=handles,
            loc='upper left',
            bbox_to_anchor=(0.0, 1.0),
            bbox_transform=top_left_offset(0.2 + title_height),
            borderaxespad=0.0,
            borderpad=0.0,
            ncol=ncol_legend,
            frameon=False,
            fontsize=fontsize * 0.9)

    if filename is not None:
        fig.savefig(filename, dpi=dpi, format=format)
        plt.close(fig)
    else:
        plt.show()


__all__ = ['plot']
