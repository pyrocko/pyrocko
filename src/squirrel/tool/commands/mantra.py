# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

'''
Implementation of :app:`squirrel mantra`.
'''

import logging
import math

from pyrocko import progress, squirrel, util, guts
from pyrocko.io import FileSaveError
from pyrocko.squirrel.error import ToolError
from ..common import SquirrelCommand, add_mantra_arguments, \
    get_mantras_from_arguments, hint_codes_patterns_extra, \
    format_name_comment_list, builtin_names_no_match_error

headline = 'Processing pipelines and operator management.'

description = '''%s

A mantra is a chain of processing operators, configured in a YAML file and
selected with ``--mantra PATH[:PATTERN,...]``. Some common mantras are built
in. Select them with ``--mantra :PATTERN,...``, list them with ```squirrel
mantra list``` and print their configurations, e.g. as a starting point for
your own, with ```squirrel mantra show```.
''' % headline

logger = logging.getLogger('main')


g_filenames_all = set()


def check_append_hook(fn):
    return fn in g_filenames_all


def add_argument_mantra_names(parser):
    parser.add_argument(
        dest='mantra_names',
        nargs='*',
        metavar='NAMES',
        help='Restrict to built-in mantras with names matching given '
             '(glob-style) patterns. Built-in names start with ``:``, e.g. '
             '``:hv`` or ``:rms_*``.')


def get_matching_builtin_mantras(name_patterns):
    mantras = squirrel.get_builtin_mantras()
    try:
        return [
            mantras[name]
            for name in sorted(util.glob_filter(
                name_patterns or ['*'], mantras.keys(),
                raise_if_nomatch=True))]

    except util.GlobFilterNoMatch as e:
        raise builtin_names_no_match_error(
            e, name_patterns, mantras.keys()) from None


class List(SquirrelCommand):

    def make_subparser(self, subparsers):
        headline = 'List built-in mantras.'
        return subparsers.add_parser(
            'list',
            help=headline,
            description=headline + '''

Built-in mantras can be selected with ``--mantra :PATTERN,...``.''')

    def setup(self, parser):
        add_argument_mantra_names(parser)

    def run(self, parser, args):
        mantras = get_matching_builtin_mantras(args.mantra_names)
        if mantras:
            print(format_name_comment_list(
                (':' + mantra.name, mantra.comment) for mantra in mantras))


class Show(SquirrelCommand):

    def make_subparser(self, subparsers):
        headline = 'Print built-in mantra configurations.'
        return subparsers.add_parser(
            'show',
            help=headline,
            description=headline + '''

Print the configurations of the built-in mantras as YAML, e.g. as a starting
point for your own. Save to a file, adjust, and use it with ``--mantra
PATH``.

Up to Pyrocko v2026.11.20, this subcommand printed the operator mappings of
mantras applied to data. This is now done by ```squirrel mantra
mappings```.''')

    def setup(self, parser):
        add_argument_mantra_names(parser)

        parser.add_argument(
            '--out', '-o',
            dest='out_path',
            metavar='PATH',
            help='Write output YAML to PATH.')

    def run(self, parser, args):
        mantras = get_matching_builtin_mantras(args.mantra_names)
        if args.out_path:
            guts.dump_all(mantras, filename=args.out_path)
        else:
            print(guts.dump_all(mantras), end='')


class Mappings(SquirrelCommand):

    def make_subparser(self, subparsers):
        headline = 'Print operator mappings of mantras applied to data.'

        return subparsers.add_parser(
            'mappings',
            help=headline,
            description=headline + '''

Set up the selected mantras with the given data and print which input codes
are mapped to which output codes by each of their operators.''')

    def setup(self, parser):
        add_mantra_arguments(parser)
        parser.add_squirrel_selection_arguments()
        parser.add_squirrel_query_arguments()

    def run(self, parser, args):
        with progress.view():
            self.run_main(parser, args)

    def run_main(self, parser, args):
        mantras = get_mantras_from_arguments(args)
        if not mantras:
            raise ToolError('No mantra given. Use --mantra option.')

        sq = args.make_squirrel()
        for mantra in mantras:
            mantra.setup(sq)
            print(mantra.describe())


class Process(SquirrelCommand):

    def make_subparser(self, subparsers):
        headline = \
            'Apply operator to data.'

        return subparsers.add_parser(
            'process',
            help=headline,
            description=headline + '''

Process the data in time windows (see ``--tinc``) and store the output of each
mantra in the directory given with ``--out``. Carpets and waveforms are
stored, depending on which of these the mantra's last operator provides. The
output keeps the codes given by the operators' codes templates, the same as
seen e.g. with ```squirrel mantra mappings```. To keep the output of different
mantras apart in one output directory, include ``{o.mantra}``, the mantra's
name, in the template of the last operator. Carpets are stored as rug files.
Waveforms are stored as YAFF files, which, unlike Mini-SEED, can hold the
extra code. Use ```squirrel jackseis --rename-extra``` to convert them to
Mini-SEED.
''')

    def setup(self, parser):
        add_mantra_arguments(parser)

        parser.add_argument(
            '--tinc',
            dest='tinc',
            type=util.parse_duration,
            metavar='DURATION',
            default=3600.,
            help='Set processing batch size [s].')

        parser.add_argument(
            '--out',
            dest='out_storage_path',
            metavar='PATH',
            help='Store output in directory PATH.')

        parser.add_argument(
            '--force',
            dest='force',
            action='store_true',
            default=False,
            help='Force overwriting of existing files.')

        parser.add_argument(
            '--append',
            dest='append',
            action='store_true',
            default=False,
            help='Append to existing files. Checks are performed to ensure '
                 'that appended data has no overlap with already existing '
                 'data.')

        parser.add_argument(
            '--merge',
            dest='merge',
            action='store_true',
            default=False,
            help='Merge with existing data in files.')

        parser.add_squirrel_selection_arguments()
        parser.add_squirrel_query_arguments()

    def run(self, parser, args):
        with progress.view():
            self.run_main(parser, args)

    def run_main(self, parser, args):
        mantras = get_mantras_from_arguments(args)
        if not mantras:
            raise ToolError('No mantra given. Use --mantra option.')

        if not args.out_storage_path:
            raise ToolError(
                'Specify output storage directory with --out')

        # Files created in this run, to which appending is allowed.
        g_filenames_all.clear()

        storages = {
            'carpet': squirrel.get_storage_scheme('rug-store-100'),
            'waveform': squirrel.get_storage_scheme('yaff-store')}

        for storage in storages.values():
            storage.set_base_path(args.out_storage_path)

        sq = args.make_squirrel()
        for mantra in mantras:
            mantra.setup(sq)
            hint_codes_patterns_extra(
                mantra.outlet, args.squirrel_query.get('codes', []))

            kinds = [
                kind for kind in ('carpet', 'waveform')
                if kind in mantra.outlet.kind_provides]

            if not kinds:
                logger.warning(
                    'Mantra "%s" provides neither carpets nor waveforms. '
                    'Nothing to store.' % mantra.name)

            for kind in kinds:
                self.process_kind(args, mantra, kind, storages[kind])

    def process_kind(self, args, mantra, kind, storage):
        outlet = mantra.outlet

        # Without dummy limits, so that missing content gives None instead
        # of the whole working time range.
        sq_tmin, sq_tmax = outlet.get_time_span([kind], dummy_limits=False)

        tmin = args.squirrel_query.get('tmin', sq_tmin)
        tmax = args.squirrel_query.get('tmax', sq_tmax)

        if None in (tmin, tmax):
            logger.warning(
                'Mantra "%s": no input data available to produce %ss.' % (
                    mantra.name, kind))
            return

        chopper = {
            'carpet': outlet.chopper_carpets,
            'waveform': outlet.chopper_waveforms}[kind]

        task = progress.task(
            'Processing time window (%ss)' % kind, logger=logger)

        for batch in task(chopper(
                tmin=tmin,
                tmax=tmax,
                tinc=args.tinc,
                codes=args.squirrel_query.get('codes'),
                snap_window=True)):

            items = batch.carpets if kind == 'carpet' else batch.traces

            if not items:
                continue

            save_kwargs = dict(
                overwrite=args.force,
                check_append_hook=check_append_hook if not (args.append or args.merge) else None,  # noqa
                check_append_merge=args.merge)

            try:
                if kind == 'carpet':
                    g_filenames_all.update(storage.save_carpets(
                        items, **save_kwargs))

                else:
                    g_filenames_all.update(storage.save_traces(
                        items,
                        tmin=batch.tmin,
                        tmax=batch.tmax,
                        snap=(math.ceil, math.ceil),
                        **save_kwargs))

            except FileSaveError as e:
                raise ToolError(str(e))


def make_subparser(subparsers):
    return subparsers.add_parser(
        'mantra',
        help=headline,
        subcommands=[List(), Show(), Mappings(), Process()],
        description=description)


def setup(parser):
    pass


def run(parser, args):
    parser.print_help()
