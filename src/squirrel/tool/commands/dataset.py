import logging
import os

from pyrocko.util import glob_filter, GlobFilterNoMatch
from pyrocko import squirrel, guts
from ..common import SquirrelCommand, format_name_comment_list, \
    builtin_names_no_match_error

logger = logging.getLogger('psq.cli.dataset')

headline = 'Dataset managment.'

description = '''%s

Get information about built-in datasets.
''' % headline


def add_argument_dataset_names(parser, nargs):
    parser.add_argument(
        dest='dataset_names',
        nargs=nargs,
        metavar='NAMES',
        help='List only datasets with names matching given (glob-style) '
             'patterns.')


def get_matching_builtin_datasets(name_patterns):
    datasets = squirrel.dataset.get_builtin_datasets()
    try:
        return [
            (name, datasets[name])
            for name in sorted(glob_filter(
                name_patterns, datasets.keys(), raise_if_nomatch=True))]
    except GlobFilterNoMatch as e:
        raise builtin_names_no_match_error(
            e, name_patterns, datasets.keys()) from None


class List(SquirrelCommand):

    def make_subparser(self, subparsers):
        return subparsers.add_parser(
            'list',
            help='List builtin datasets.',
            description='List builtin datasets.')

    def setup(self, parser):
        add_argument_dataset_names(parser, '*')

    def run(self, parser, args):
        datasets = get_matching_builtin_datasets(args.dataset_names)
        if datasets:
            print(format_name_comment_list(
                (name, ds.comment) for (name, ds) in datasets))


class Show(SquirrelCommand):

    def make_subparser(self, subparsers):
        return subparsers.add_parser(
            'show',
            help='Print dataset description.',
            description='Print dataset description.')

    def setup(self, parser):
        add_argument_dataset_names(parser, '+')

    def run(self, parser, args):
        for (name, ds) in get_matching_builtin_datasets(args.dataset_names):
            print('# %s' % name)
            print(ds)


class Sources(SquirrelCommand):

    def make_subparser(self, subparsers):
        return subparsers.add_parser(
            'sources',
            help='List sources attached to Squirrel through datasets.',
            description='List sources attached to Squirrel through datasets.')

    def setup(self, parser):
        parser.add_squirrel_selection_arguments()

    def run(self, parser, args):
        squirrel = args.make_squirrel()
        for source in squirrel.get_sources():
            print(source.info())


class Create(SquirrelCommand):

    def make_subparser(self, subparsers):
        return subparsers.add_parser(
            'create',
            help='Create dataset configuration from command line arguments.',
            description='''
Create dataset configuration file based on given data collection options
(``--add``, ``--include``, ...) given on the command line. The resulting YAML
file can be used with the ``--dataset`` option.'''.strip())

    def setup(self, parser):
        parser.add_argument(
            '--out', '-o',
            dest='out_path',
            metavar='PATH',
            help='Write output YAML document to PATH.')

        parser.add_squirrel_selection_arguments_base()

    def run(self, parser, args):
        dataset = args.make_dataset()
        if args.out_path:
            basepath = dataset.get_basepath()
            dirname = os.path.dirname(args.out_path) or '.'
            dataset.change_basepath(dirname)
            guts.dump(dataset, filename=args.out_path)
            dataset.change_basepath(basepath)
        else:
            print(dataset)


def make_subparser(subparsers):
    return subparsers.add_parser(
        'dataset',
        help=headline,
        subcommands=[List(), Show(), Sources(), Create()],
        description=description)


def setup(parser):
    pass


def run(parser, args):
    parser.print_help()
