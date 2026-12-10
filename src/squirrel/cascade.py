# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

import re
import math
import logging
import warnings
import numpy as num
from pyrocko import util, progress
from pyrocko.trace import NoData
from pyrocko.plot import nice_time_tick_inc_approx_secs
from .storage import get_storage_scheme
from .model import g_overview_methods

logger = logging.getLogger('psq.cascade')

g_filenames_all = set()


def check_append_hook(fn):
    return fn in g_filenames_all


def snap_to_grid(t, deltat):
    # Time of the first sample at or after t on the absolute sampling grid.
    # Depends only on t and deltat, so that neighbouring windows agree on
    # their common boundary, regardless of rounding errors in the start
    # times of the carpets they are cut from.
    return math.ceil(t / deltat - 1e-6) * deltat


def _reduce_valid(function, data, axis):
    '''
    Apply a NaN-ignoring reduction with uniform handling of invalid values.

    Masked samples of a :py:class:`numpy.ma.MaskedArray` are ignored. The
    result is NaN where all samples are NaN (or masked) and where both
    ``+inf`` and ``-inf`` occur, like with :py:func:`numpy.nanmean`. It is
    masked where all samples are masked.
    '''

    mask = None
    if isinstance(data, num.ma.MaskedArray):
        mask = num.all(num.ma.getmaskarray(data), axis=axis)
        data = data.astype(float).filled(num.nan)

    data = num.asarray(data, dtype=float)
    with num.errstate(invalid='ignore', divide='ignore'), \
            warnings.catch_warnings():

        warnings.simplefilter('ignore', RuntimeWarning)
        result = num.array(function(data, axis=axis), dtype=float)

    result[num.logical_and(
        num.any(data == num.inf, axis=axis),
        num.any(data == -num.inf, axis=axis))] = num.nan

    if mask is not None:
        result = num.ma.MaskedArray(result, mask=mask)

    return result


def _linmean(data, axis):
    data_max = num.nanmax(data, axis=axis, keepdims=True)
    data_max[~num.isfinite(data_max)] = 0.0
    return num.log(num.nanmean(num.exp(data - data_max), axis=axis)) \
        + num.squeeze(data_max, axis=axis)


def nanlinmean(data, axis):
    '''
    Mean on the linear scale of log values, ignoring NaNs.

    Computes ``log(nanmean(exp(data)))`` in a numerically stable way. For
    carpets holding log power spectral densities (e.g. from
    :py:class:`~pyrocko.squirrel.operators.spectrogram.MultiSpectrogramOperator`),
    this is the log of the arithmetic mean of the PSD, whereas
    :py:func:`numpy.nanmean` gives the log of the geometric mean.

    Invalid values are handled as with :py:func:`nanmin`.
    '''

    return _reduce_valid(_linmean, data, axis)


def nanmin(data, axis):
    '''
    Minimum, ignoring NaNs.

    Like :py:func:`numpy.nanmin`, but NaN where both ``+inf`` and ``-inf``
    occur, consistent with :py:func:`numpy.nanmean`. Masked samples of a
    :py:class:`numpy.ma.MaskedArray` are ignored and the result is masked
    where all samples are masked.
    '''

    return _reduce_valid(num.nanmin, data, axis)


def nanmax(data, axis):
    '''
    Maximum, ignoring NaNs.

    Invalid values are handled as with :py:func:`nanmin`.
    '''

    return _reduce_valid(num.nanmax, data, axis)


g_method_functions = {
    'min': nanmin,
    'max': nanmax,
    'mean': num.nanmean,
    'linmean': nanlinmean,
}

assert set(g_method_functions) == set(g_overview_methods)


def level_codes_check(ilevel, codes, method):
    if ilevel == 0:
        assert not re.match(r'-L%s\d\d$' % method, codes.extra)
        return codes.replace(extra=codes.extra + '-L%s00' % method)
    else:
        assert codes.extra.endswith('-L%s%02i' % (method, ilevel-1))
        return codes.replace(
            extra=codes.extra[:-(4+len(method))] + '-L%s%02i' % (
                method, ilevel))


def cascade(
        squirrel,
        nlevels,
        storage_path,
        nfold=2,
        kinds=None,
        codes=None,
        tmin=None,
        tmax=None,
        methods=['max', 'mean', 'linmean', 'min'],
        accessor_id='default',
        storage_scheme='rug-store-100',
        force=False,
        append=False,
        merge=False):

    assert kinds is None or kinds == ['carpet']

    storage = get_storage_scheme(storage_scheme)
    storage.set_base_path(storage_path)

    tmin_content, tmax_content = squirrel.get_time_span(['carpet'])
    nsamples_block = nfold * 1000

    task_levels = progress.task('Cascading (level)', logger=logger)
    for ilevel in task_levels(range(nlevels)):
        task_channels = progress.task('Cascading (channel)', logger=logger)

        codes_next = set()

        paths = []
        codes_info = list(squirrel.get_codes_info('carpet', codes))
        for (pattern, kind_codes_id, codes_cand, deltat) in task_channels(
                codes_info):

            tinc = nice_time_tick_inc_approx_secs(deltat * nsamples_block)
            tpad = deltat * nfold

            task_time = progress.task(
                'Cascading (time)', logger=logger)

            for batch in task_time(util.iter_windows(
                    tmin=tmin,
                    tmax=tmax,
                    tinc=tinc,
                    tmin_content=tmin_content,
                    tmax_content=tmax_content,
                    snap_window=True)):

                for carpet in squirrel.get_carpets(
                        tmin=batch.tmin-tpad,
                        tmax=batch.tmax+tpad,
                        kind_codes_ids=[kind_codes_id],
                        accessor_id=accessor_id):

                    # carpet.data[carpet.data > 10000.] = num.nan

                    if ilevel == 0:
                        x_methods = methods
                    else:
                        m = re.search(
                            r'-L(%s)\d\d$' % '|'.join(methods),
                            carpet.codes.extra)

                        x_methods = [m.group(1)]

                    for method in x_methods:
                        try:
                            folded = carpet.fold(
                                carpet.deltat*nfold,
                                method=g_method_functions[method])

                            folded = folded.chop(
                                snap_to_grid(batch.tmin, folded.deltat),
                                snap_to_grid(batch.tmax, folded.deltat),
                                snap=(round, round))

                        except NoData:
                            continue

                        if folded.nsamples == 0:
                            continue

                        folded.codes = level_codes_check(
                            ilevel, carpet.codes, method)
                        codes_next.add(folded.codes)

                        folded.data = folded.data.astype(num.float32)

                        paths_this = storage.save_carpets(
                            folded,
                            overwrite=force,
                            check_append_hook=check_append_hook if not (append or merge) else None,  # noqa
                            check_append_merge=merge)

                        paths.extend(paths_this)
                        g_filenames_all.update(paths_this)

                squirrel.advance_accessor(accessor_id, 'carpet')

        squirrel.add(paths)
        codes = list(codes_next)
