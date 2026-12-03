# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

'''
Implementation of :app:`squirrel coverage`.
'''

import time
from shutil import get_terminal_size

from pyrocko import util
from pyrocko.plot import terminal
from pyrocko.squirrel.error import ToolError

from ..common import ldq


headline = 'Report time spans covered.'


def make_subparser(subparsers):
    return subparsers.add_parser(
        'coverage',
        help=headline,
        description=headline + '''

Time spans covered by the given data selection are listed or plotted.

By default, coverage is shown in the terminal, separately for each content
kind. With ``--plot``, a graphical overview is created instead, combining the
coverage of channel and response metadata, waveforms, waveform promises and
carpets into one row per time series. Colours indicate, e.g., waveforms
without metadata, duplicate data or inconsistencies worth checking (see
``pyrocko.squirrel.coverage_style``). With ``--kinds``, only the selected
content kinds are combined; colours are then assigned as if the other kinds
were absent, e.g. waveforms are shown as lacking metadata if ``channel`` and
``response`` are not selected.

Examples: ```squirrel coverage --dataset ds.yaml --plot``` -- show the
coverage plot in a window. ```squirrel coverage --dataset ds.yaml --plot
--save coverage.pdf``` -- save it to a file instead.
''')


def setup(parser):
    parser.add_squirrel_selection_arguments()
    parser.add_squirrel_query_arguments(without=['time'])

    style_choices = ['visual', 'summary', 'yaml']

    parser.add_argument(
        '--style',
        dest='style',
        choices=style_choices,
        default='visual',
        help='Set style of presentation. Choices: %s' % ldq(style_choices))

    parser.add_argument(
        '--plot',
        dest='plot',
        action='store_true',
        default=False,
        help='Create a plot of the combined coverage, instead of the '
             'terminal output.')

    parser.add_argument(
        '--save',
        dest='out_path',
        metavar='PATH',
        help='With --plot: save figure to file. The format is determined by '
             'the file name extension, e.g. ``.pdf``, ``.png``, ``.svg``.')

    parser.add_argument(
        '--dpi',
        dest='dpi',
        type=float,
        default=100.,
        help='With --plot: DPI setting for pixel image output. Default: '
             '100.')


def run(parser, args):
    from pyrocko import squirrel as sq

    if args.out_path and not args.plot:
        raise ToolError('--save can only be used together with --plot.')

    squirrel = args.make_squirrel()
    kwargs = args.squirrel_query
    kinds = kwargs.pop('kind', None)

    if args.plot:
        kinds = sq.model.get_rich_coverage_query_kinds(kinds)
        if not kinds:
            raise ToolError(
                'None of the selected content kinds can be plotted with '
                '--plot. Supported: %s' % ldq(
                    sq.model.g_rich_coverage_kinds))

    elif kinds is None:
        kinds = sq.supported_content_kinds()

    tmin_g, tmax_g = squirrel.get_time_span(kinds)

    sx, _ = get_terminal_size()

    now = time.time()
    if tmax_g is None or tmax_g > now:
        tmax_g = now

    codes = kwargs.pop('codes', None)
    tmin = kwargs.pop('tmin', tmin_g)
    tmax = kwargs.pop('tmax', tmax_g)
    if tmin is not None and tmax is not None:
        if not tmin < tmax:
            raise ToolError(
                'Invalid time span: %s - %s' % (
                    util.time_to_str(tmin), util.time_to_str(tmax)))

    if args.plot:
        from pyrocko.plot import coverage as coverage_plot

        coverages = squirrel.get_rich_coverage(
            tmin=tmin, tmax=tmax, codes=codes, kinds=kinds)

        if not coverages:
            raise ToolError('No coverage to plot for the given selection.')

        coverage_plot.plot(
            coverages,
            tmin=tmin,
            tmax=tmax,
            filename=args.out_path,
            dpi=args.dpi)

        return

    for kind in kinds:
        coverage = squirrel.get_coverage(
            kind,
            codes=codes if (codes is not None) else None,
            tmin=tmin,
            tmax=tmax,
            **kwargs)

        if coverage:

            if args.style == 'yaml':
                for entry in coverage:
                    print(entry)
            elif args.style == 'summary':
                for entry in coverage:
                    print(entry.summary)
            elif args.style == 'visual':
                slabels = [entry.labels for entry in coverage]

                scs = [
                    max(len(s) for s in entries)
                    for entries in zip(*slabels)]

                label = 'kind: %s' % kind
                sc = max(18, len(label), sum(scs)) + 1
                si = (sx-sc) - 2
                sl = si // 2
                sr = si - sl
                print(''.join((
                    label.ljust(sc),
                    terminal.ansi_dim,
                    terminal.bar_right,
                    util.time_to_str(tmin).ljust(sl),
                    util.time_to_str(tmax).rjust(sr),
                    terminal.bar_left,
                    terminal.ansi_dim_reset)))

                for (scodes, srate), entry in zip(slabels, coverage):
                    line = \
                        (scodes.ljust(scs[0])
                         + ' ' + srate.rjust(scs[1])).ljust(sc) \
                        + terminal.bar(
                            tmin, tmax, entry.changes,
                            entry.tmin, entry.tmax,
                            sx-sc)

                    print(line)

                for line in terminal.time_axis(tmin, tmax, sx-sc):
                    print(''.join((
                        ' '*sc,
                        terminal.ansi_dim,
                        line,
                        terminal.ansi_dim_reset)))
