# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

'''
Implementation of :app:`squirrel spectrogram`.
'''

import logging

from pyrocko import progress, util
from pyrocko.io import FileSaveError
from pyrocko.squirrel.error import ToolError
from pyrocko.squirrel.storage import get_storage_scheme
from pyrocko.squirrel.model import QuantityType
from pyrocko.squirrel.tool.common import ldq

logger = logging.getLogger('psq.cli.spectrogram')

headline = 'Calculate multi-resolution spectrograms.'


g_filenames_all = set()


def check_append_hook(fn):
    return fn in g_filenames_all


def make_subparser(subparsers):
    return subparsers.add_parser(
        'spectrogram',
        help=headline,
        description=headline + '''

Compute spectrograms of the selected waveforms and store them as carpets.
Spectrograms with different FFT block lengths are merged into one, so that
each frequency is represented with a suitable time resolution (see
``--levels``, ``--block-size-exponent``). The instrument response is removed
to get the spectra of the physical quantity given with ``--quantity``, which
requires response information, e.g. from StationXML files. The values are
natural logarithms of the one-sided power spectral density, normalized like
with Welch's method, e.g. in units of (m/s)^2/Hz for velocity. Output codes
get ``MS`` appended to the extra code. Output files are organized in time
windows of length ``--tinc``.

The lowest frequencies require long stretches of continuous data: the longest
FFT blocks are assembled from ``(2**LEVELS - 1) * 2**BLOCK_SIZE_EXPONENT``
samples, e.g. about 7.3 h for 20 Hz data with the default settings. Because
these blocks lie on a fixed time grid and neighbouring blocks are
interpolated, in this case 9 to 11 h of continuous data are needed to get any
values at the lowest frequencies. Near the start and end of the data and
around gaps, only higher frequencies are available. For shorter recordings,
reduce ``--levels``.

A directory layout which works well with this and the related commands:
```data/raw/``` for the waveforms, ```meta/stations.xml``` for station and
response metadata, ```data/spectrograms/main/``` for the output of this
command and ```data/spectrograms/cascade/``` for overviews created with
```squirrel cascade```.

Example: ```squirrel spectrogram --add data/raw meta/stations.xml
--out-storage-path data/spectrograms/main``` -- compute spectrograms of all
waveforms in ```data/raw/```.

Next steps: create overviews with ```squirrel cascade --add
data/spectrograms/main --out-storage-path data/spectrograms/cascade``` and
browse the spectrograms with ```squirrel service --add data/spectrograms```.

Note: spectrograms and cascades for continuous recordings use a lot of disk
space. Use ``--tmin``, ``--tmax`` and ``--codes`` to restrict the computation
to certain time spans or channels.
''')


def setup(parser):
    parser.add_squirrel_selection_arguments()
    parser.add_squirrel_query_arguments()

    parser.add_argument(
        '--block-size-exponent',
        dest='nblock_exponent',
        type=int,
        metavar='INT',
        default=10,
        help='Set block size used to calculate FFTs as a power-of-two '
             'exponent. Default: 10 (2**10 = 1024).')

    parser.add_argument(
        '--levels',
        dest='nlevels',
        type=int,
        metavar='INT',
        default=9,
        help='Set number of levels for the multi-resolution spectrograms. '
             'Default: 9.')

    parser.add_argument(
        '--weighting-exponent',
        dest='weighting_exponent',
        type=int,
        metavar='INT',
        default=4,
        help='Set exponent for the weighting function which is used to '
             'merge the multi-resolution spectrogram components.')

    interpolation_choices = ['cos', 'nearest_neighbor']
    parser.add_argument(
        '--interpolation',
        dest='interpolation',
        choices=interpolation_choices,
        default='cos',
        help='Set interpolation method for multi-resolution spectrogram '
             'stitching. Choices: %s, Default: ``cos``'
             % ldq(interpolation_choices))

    merge_scale_choices = ['log', 'linear']
    parser.add_argument(
        '--merge-scale',
        dest='merge_scale',
        choices=merge_scale_choices,
        default='log',
        help='Set scale on which the multi-resolution spectrogram components '
             'are merged and interpolated in time. With ``linear``, strong '
             'transients are smeared over the long time windows of the '
             'coarse components. Choices: %s. Default: ``log``.'
             % ldq(merge_scale_choices))

    parser.add_argument(
        '--no-bias-correction',
        dest='bias_correction',
        action='store_false',
        default=True,
        help='Do not correct the bias of merging on log scale. The PSD is '
             'then underestimated where components overlap, by up to about '
             '25 %% for white noise.')

    parser.add_argument(
        '--tinc',
        dest='tinc',
        type=util.parse_duration,
        metavar='DURATION',
        default=3600.,
        help='Set time length of output files [s].')

    parser.add_argument(
        '--no-snap-window',
        dest='snap_window',
        default=True,
        action='store_false',
        help='Do not snap windows to multiples of the processing interval')

    parser.add_argument(
        '--show-construction',
        dest='show_construction',
        action='store_true',
        default=False,
        help='Show multi-resolution spectrogram construction plots (for '
             'debugging purposes).')

    parser.add_argument(
        '--quantity',
        dest='quantity',
        default='velocity',
        choices=QuantityType.choices,
        metavar='QUANTITY',
        help='Apply instrument correction for given ``QUANTITY``. Compatible '
             'instrument response information must be available. Set to '
             '``counts`` to disable. Choices: %s. Default: ``velocity``.'
             % ldq(QuantityType.choices))

    parser.add_argument(
        '--out-storage-path',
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
        help='Append to existing files. Checks are performed to ensure that '
             'appended data has no overlap with already existing data.')

    parser.add_argument(
        '--merge',
        dest='merge',
        action='store_true',
        default=False,
        help='Merge with existing data in files.')


def run(parser, args):
    from pyrocko.squirrel import MultiSpectrogramOperator, Pow2Windowing

    d = args.squirrel_query
    squirrel = args.make_squirrel()

    musop = MultiSpectrogramOperator(
        quantity=args.quantity,
        interpolation=args.interpolation,
        merge_scale=args.merge_scale,
        bias_correction=args.bias_correction,
        windowing=Pow2Windowing(
            nblock=2**args.nblock_exponent,
            nlevels=args.nlevels,
            weighting_exponent=args.weighting_exponent))

    musop.add_input(squirrel)

    sq_tmin, sq_tmax = squirrel.get_time_span(['waveform'], dummy_limits=False)
    if None in (sq_tmin, sq_tmax):
        raise ToolError(
            'No data. Add data with --add, --dataset or --persistent.')

    storage = get_storage_scheme('rug-store-100')
    if not args.out_storage_path and not args.show_construction:
        raise ToolError(
            'Specify output storage directory with --out-storage-path or use '
            '--show-construction')

    storage.set_base_path(args.out_storage_path)

    def log_startup(d):
        logger.info(
            'Processing time span %s - %s with %i windows of %s.',
            util.time_to_str(d['tmin']),
            util.time_to_str(d['tmax']),
            d['nwin'],
            util.str_duration(d['tinc']))

    with progress.view():
        task = progress.task('Calculating spectrograms', logger=logger)
        for batch in task(util.iter_windows(
                tmin=d.get('tmin', None),
                tmax=d.get('tmax', None),
                tinc=args.tinc,
                tpad=0.0,
                snap_window=args.snap_window,
                tmin_content=sq_tmin,
                tmax_content=sq_tmax,
                hook_startup=log_startup)):

            carpets = musop.get_carpets(
                d.get('codes'), tmin=batch.tmin, tmax=batch.tmax,
                show_construction=args.show_construction)

            for carpet in carpets:
                if args.out_storage_path:
                    try:
                        g_filenames_all.update(storage.save_carpets(
                            carpet,
                            overwrite=args.force,
                            check_append_hook=check_append_hook if not (args.append or args.merge) else None,  # noqa
                            check_append_merge=args.merge))

                    except FileSaveError as e:
                        raise ToolError(str(e))
