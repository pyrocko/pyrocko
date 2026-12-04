# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

'''
Colour scheme for the display of data coverage.

Maps combined coverage values, as produced by
:py:meth:`~pyrocko.squirrel.base.Squirrel.get_rich_coverage`, to a small set
of display categories (:py:class:`CoverageStyle`), so that the Squirrel
service, :app:`squirrel coverage` and :app:`squirrel snuffler` can present
data availability consistently.

The scheme is designed to be unobtrusive for the normal cases and to flag
only what is worth checking:

- metadata without waveforms: faint gray,
- waveforms: graded by the completeness of their metadata, from turtle (no
  metadata) over peacock (channel without response) to whale (channel and
  response),
- waveform promises (waveforms which could be downloaded): like waveforms,
  but fainter,
- carpets: frog,
- duplicate waveforms or carpets: hog,
- inconsistencies which should be checked (overlapping metadata epochs,
  response without channel, duplicate waveform promises, carpets sharing
  codes with waveforms): ape.

Colours are given as names of the Pyrocko palette
(:py:data:`pyrocko.color.g_pyrocko_colors`). Fill opacities are chosen to
work on light and dark backgrounds.

.. note::

    This colour scheme is experimental and may change.
'''

from pyrocko.guts import Object, String, Float
from pyrocko.color import g_pyrocko_colors

from .model import g_rich_coverage_kinds, unpack_rich

guts_prefix = 'squirrel'

#: Coverage states of a content kind within a rich coverage value.
NONE, NORMAL, DUPLICATE, UNDETERMINED = range(4)


class CoverageStyle(Object):
    '''
    Display style of a coverage category.
    '''

    name = String.T(
        help='Identifier of the coverage category.')
    label = String.T(
        help='Short human-readable description, e.g. for legends.')
    color = String.T(
        help='Name of the colour in the Pyrocko palette.')
    fill_opacity = Float.T(
        help='Opacity of the filled area.')
    stroke_opacity = Float.T(
        help='Opacity of the outline.')

    @property
    def color_hex(self):
        '''
        Colour as hex string, e.g. ``'#366ba1'``.
        '''
        return g_pyrocko_colors[self.color]


def _style(name, label, color, fill_opacity, stroke_opacity):
    return CoverageStyle(
        name=name,
        label=label,
        color=color,
        fill_opacity=fill_opacity,
        stroke_opacity=stroke_opacity)


#: Available coverage styles, by category name.
g_coverage_styles = dict((style.name, style) for style in [
    _style(
        'metadata',
        'Channel',
        'gray-4', 0.08, 0.2),
    _style(
        'waveform_no_metadata',
        'Waveform',
        'turtle', 0.09, 0.4),
    _style(
        'waveform_no_response',
        'Waveform + channel',
        'peacock', 0.17, 0.4),
    _style(
        'waveform',
        'Waveform + channel + response',
        'whale', 0.17, 0.4),
    _style(
        'promise_no_metadata',
        'Waveform promise',
        'turtle', 0.11, 0.2),
    _style(
        'promise_no_response',
        'Waveform promise + channel',
        'peacock', 0.11, 0.2),
    _style(
        'promise',
        'Waveform promise + channel + response',
        'whale', 0.11, 0.2),
    _style(
        'carpet',
        'Carpet',
        'frog', 0.2, 0.4),
    _style(
        'duplicate',
        'Duplicate',
        'hog', 0.35, 0.4),
    _style(
        'check',
        'Inconsistency',
        'ape', 0.2, 0.4),
])


def get_coverage_style_name(value):
    '''
    Get coverage category name for a rich coverage value.

    :param value:
        Combined coverage value, as in the
        :py:attr:`~pyrocko.squirrel.model.Coverage.changes` of the coverages
        returned by
        :py:meth:`~pyrocko.squirrel.base.Squirrel.get_rich_coverage`.
    :type value:
        int

    :returns:
        Key into :py:data:`g_coverage_styles`, or ``None`` if nothing is
        covered.
    '''

    if value == 0:
        return None

    states = unpack_rich(value)[:len(g_rich_coverage_kinds)]
    channel, response, waveform, promise, carpet = states

    if (response and not channel) \
            or DUPLICATE in (channel, response, promise) \
            or (carpet and (waveform or promise)):

        return 'check'

    if DUPLICATE in (waveform, carpet):
        return 'duplicate'

    if carpet:
        return 'carpet'

    if waveform or promise:
        prefix = 'waveform' if waveform else 'promise'
        if not channel:
            return prefix + '_no_metadata'
        elif not response:
            return prefix + '_no_response'
        else:
            return prefix

    return 'metadata'


def get_coverage_style(value):
    '''
    Get display style for a rich coverage value.

    :param value:
        Combined coverage value, see :py:func:`get_coverage_style_name`.
    :type value:
        int

    :returns:
        :py:class:`CoverageStyle` object, or ``None`` if nothing is covered.
    '''

    name = get_coverage_style_name(value)
    return None if name is None else g_coverage_styles[name]


def is_undetermined(value):
    '''
    Check if the coverage state of any content kind is undetermined.

    This happens when coverage information is incomplete, e.g. because a
    query limit was hit. Displays should mark such spans in addition to their
    colour, e.g. with a dashed outline.

    :param value:
        Combined coverage value, see :py:func:`get_coverage_style_name`.
    :type value:
        int

    :rtype:
        bool
    '''

    return UNDETERMINED in unpack_rich(value)[:len(g_rich_coverage_kinds)]


def get_coverage_style_table():
    '''
    Get coverage styles and their assignment to all possible coverage values.

    Used e.g. by the Squirrel service, so that the web frontend does not need
    to replicate the scheme.

    :returns:
        ``dict`` with entries ``styles`` (style properties by category name,
        including the colour as hex string), ``value_styles`` (category name
        or ``None``, indexed by coverage value) and ``value_undetermined``
        (see :py:func:`is_undetermined`, indexed by coverage value).
    '''

    values = range(4**len(g_rich_coverage_kinds))

    return dict(
        styles=dict(
            (name, dict(
                label=style.label,
                color=style.color_hex,
                color_name=style.color,
                fill_opacity=style.fill_opacity,
                stroke_opacity=style.stroke_opacity))
            for (name, style) in g_coverage_styles.items()),
        value_styles=[get_coverage_style_name(value) for value in values],
        value_undetermined=[is_undetermined(value) for value in values])


def iter_coverage_spans(coverage, tmin=None, tmax=None):
    '''
    Iterate over the styled spans of a rich coverage.

    Adjacent spans of identical appearance are merged. Uncovered spans are
    skipped.

    :param coverage:
        Rich coverage as returned by
        :py:meth:`~pyrocko.squirrel.base.Squirrel.get_rich_coverage`.
    :type coverage:
        :py:class:`~pyrocko.squirrel.model.Coverage`

    :param tmin:
        If given, clip spans to start no earlier than this time.
    :type tmin:
        :py:func:`~pyrocko.util.get_time_float`

    :param tmax:
        If given, clip spans to end no later than this time.
    :type tmax:
        :py:func:`~pyrocko.util.get_time_float`

    :yields:
        ``(tmin, tmax, name, undetermined)`` tuples, with ``name`` the
        coverage category (see :py:func:`get_coverage_style_name`) and
        ``undetermined`` as returned by :py:func:`is_undetermined`. If no
        coverage information is available at all, because the query limit
        was hit (``coverage.changes`` is ``None``), a single span with
        ``name=None`` and ``undetermined=True`` is yielded.
    '''

    tmin = coverage.tmin if tmin is None else max(coverage.tmin, tmin)
    tmax = coverage.tmax if tmax is None else min(coverage.tmax, tmax)

    if coverage.changes is None:
        if tmin < tmax:
            yield tmin, tmax, None, True

        return

    current = None
    changes = coverage.changes
    for (ta, value), (tb, _) in zip(changes[:-1], changes[1:]):
        ta = max(ta, tmin)
        tb = min(tb, tmax)
        if not ta < tb:
            continue

        key = (get_coverage_style_name(value), is_undetermined(value))
        if current is not None and current[2:] == key \
                and current[1] == ta:

            current = (current[0], tb) + key
            continue

        if current is not None and current[2] is not None:
            yield current

        current = (ta, tb) + key

    if current is not None and current[2] is not None:
        yield current


__all__ = [
    'CoverageStyle',
    'g_coverage_styles',
    'get_coverage_style_name',
    'get_coverage_style',
    'is_undetermined',
    'get_coverage_style_table',
    'iter_coverage_spans',
]
