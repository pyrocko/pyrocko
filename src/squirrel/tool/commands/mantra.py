# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

'''
Implementation of :app:`squirrel mantra`.
'''

import logging
import math

from pyrocko import progress, squirrel, util
from pyrocko.io import FileSaveError
from pyrocko.squirrel.error import ToolError
from ..common import SquirrelCommand, add_mantra_arguments, \
    get_mantras_from_arguments, hint_codes_patterns_extra

headline = 'Processing pipelines and operator management.'

description = '''%s''' % headline

logger = logging.getLogger('main')


g_filenames_all = set()


def check_append_hook(fn):
    return fn in g_filenames_all


class Show(SquirrelCommand):

    def make_subparser(self, subparsers):
        headline = \
            'Inspect available operator mappings.'

        return subparsers.add_parser(
            'show',
            help=headline,
            description=headline)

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
extra code of the output is set to the mantra's name. Carpets are stored as
rug files. Waveforms are stored as YAFF files, which, unlike Mini-SEED, can
hold the extra code. Use ```squirrel jackseis --rename-extra``` to convert them
to Mini-SEED.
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

        sq_tmin, sq_tmax = outlet.get_time_span([kind])

        tmin = args.squirrel_query.get('tmin', sq_tmin)
        tmax = args.squirrel_query.get('tmax', sq_tmax)

        if None in (tmin, tmax):
            logger.warning(
                'Mantra "%s": no %ss available.' % (mantra.name, kind))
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

            if kind == 'carpet':
                items = batch.carpets
                for carpet in items:
                    carpet.codes = carpet.codes.replace(extra=mantra.name)

            else:
                items = batch.traces
                for tr in items:
                    tr.set_codes(extra=mantra.name)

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
        subcommands=[Show(), Process()],
        description=description)


def setup(parser):
    pass


def run(parser, args):
    parser.print_help()
