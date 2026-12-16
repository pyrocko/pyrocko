# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

import logging
import math
import time
import hashlib
from collections import OrderedDict

import numpy as num
from scipy.special import gammaln

import matplotlib.pyplot as plt

from pyrocko import util, guts, plot, trace
from pyrocko.squirrel import model, error
from . import base
from ...carpet import Carpet

guts_prefix = 'squirrel.ops'

logger = logging.getLogger('psq.ops.spectrogram')


class LRU:
    def __init__(self, func, maxsize=128):
        self.cache = OrderedDict()
        self.func = func
        self.maxsize = maxsize

    def __call__(self, *args):
        if args in self.cache:
            self.cache.move_to_end(args)
            return self.cache[args]

        result = self.func(*args)
        self.cache[args] = result
        if len(self.cache) > self.maxsize:
            self.cache.popitem(last=False)

        return result


def is_pow2(x):
    return round(math.log(x) / math.log(2.0), 7) % 1.0 == 0.0


def antialiasing_taper(n, corner=0.9):
    h = num.ones(n)
    f = num.arange(n) / (n-1)
    mask = f > corner
    h[mask] *= (0.5 + 0.5 * num.cos(
        (f[mask] - corner) / (1.0 - corner) * num.pi))**2
    # h[mask] = 0.0
    return h


def cos_taper(x):
    return 0.5 - 0.5 * num.cos(x)


class Pow2Windowing(guts.Object):
    nblock = guts.Int.T(default=1024)
    nlevels = guts.Int.T(default=4)
    weighting_exponent = guts.Int.T(default=2)

    def __init__(self, **kwargs):
        guts.Object.__init__(self, **kwargs)
        if not is_pow2(self.nblock):
            raise ValueError(
                'Pow2Windowing: `nblock` must be a power of 2.')

        self.nfrequencies = self.nblock // 2 + 1
        self.taper_td = num.hanning(self.nblock)
        self.taper_fd_2 = antialiasing_taper(self.nfrequencies // 2 + 1, 0.9)
        self.taper_td_2_inv_center = 1.0 \
            / num.hanning(self.nblock // 2)[
                self.nblock // 8: 3 * self.nblock // 8]

    def hash(self):
        return hashlib.sha256(b'%i,%i' % (self.nblock, self.nlevels))

    def log_psd_normalization(self, deltat, ilevel=0):
        '''
        Get log factors converting raw block spectra to one-sided PSD.

        The raw spectrum of a block is ``|rfft(taper * samples)|**2``. With
        the sampling interval ``deltat_level = deltat * 2**ilevel`` of the
        level, the one-sided power spectral density, as computed with
        Welch's method, is ``2 * deltat_level / sum(taper**2)`` times the
        raw spectrum, except at zero and Nyquist frequency, where the factor
        2 does not apply.

        :returns:
            Natural logarithm of the factors, one for each frequency of the
            block, to be added to the log raw spectra.
        '''

        deltat_level = deltat * 2**ilevel
        lognorm = num.full(
            self.nfrequencies,
            math.log(2.0 * deltat_level / num.sum(self.taper_td**2)))

        lognorm[0] -= math.log(2.0)
        lognorm[-1] -= math.log(2.0)
        return lognorm

    def get_bias_correction(self, interpolation='cos'):
        '''
        Get calibrated bias correction factor for merging the levels.

        The levels are merged by averaging the log PSD (see
        :py:meth:`SpectrogramGroup.get_multi_spectrogram`). For independent
        exponentially distributed PSD estimates (Gaussian noise), the
        expected value of a weighted geometric mean ``prod(X_i**v_i)`` is
        ``PSD * prod(Gamma(1 + v_i))``. The estimates of the levels and time
        windows are not independent, however, they share samples. Dividing
        by this product would therefore overcompensate. Instead, its
        logarithm is scaled with the factor returned here. It is determined
        once for each windowing setup by merging simulated white noise (see
        :py:func:`calibrate_bias_correction`), so that the mean of ``exp``
        of the merged spectrogram matches the PSD of the noise.

        :param interpolation:
            Interpolation method in time, ``'cos'`` or
            ``'nearest_neighbor'``.

        :returns:
            The correction factor.
        '''

        key = (self.nblock, self.nlevels, self.weighting_exponent,
               interpolation)

        if key not in _bias_correction_cache:
            _bias_correction_cache[key] = calibrate_bias_correction(
                self, interpolation)

        return _bias_correction_cache[key]

    def time_increment(self, deltat, ilevel=0):
        if ilevel < 0:
            ilevel = self.nlevels + ilevel

        if not (0 <= ilevel < self.nlevels):
            raise ValueError(
                'Pow2Windowing: invalid `ilevel`: %i' % ilevel)

        return deltat * (self.nblock // 2) * 2**ilevel

    def iwindow_range(self, deltat, tmin, tmax, ilevel):
        itmin = int(round(tmin/deltat))
        itmax = int(round(tmax/deltat))
        tinc = self.time_increment(deltat, ilevel)
        itinc = int(round(tinc / deltat))
        imin = (itmin + (itinc-1)) // itinc
        imax = (itmax - 1) // itinc + 1
        iadd = 2 if ilevel > 0 else 0
        return num.arange(imin-iadd, imax+iadd)

    def frequencies_and_weights(self, deltat):
        eps1 = 1e-4
        eps2 = 1e-7
        nfrequencies = self.nfrequencies
        nfrequencies_all \
            = nfrequencies + nfrequencies // 2 * (self.nlevels - 1)

        frequencies_all = num.zeros(nfrequencies_all)
        ifmin = 0
        for ilevel in range(self.nlevels-1, -1, -1):
            if ilevel == self.nlevels-1:
                ifmax = ifmin + nfrequencies
                fmin_fill = 0.0
            else:
                ifmax = ifmin + nfrequencies // 2
                df = 1.0 / (deltat*self.nblock * 2**ilevel)
                fmin_fill = df * ((nfrequencies // 2) + 1)

            fmax = (0.5 / deltat) / 2**ilevel
            frequencies_all[ifmin:ifmax] = num.linspace(
                fmin_fill, fmax, ifmax - ifmin)

            ifmin = ifmax

        log_frequencies_all = num.zeros_like(frequencies_all)
        log_frequencies_all[1:] = num.log(frequencies_all[1:])

        norm_log_frequencies_all = \
            (log_frequencies_all[1:] - log_frequencies_all[1]) \
            / (log_frequencies_all[-1] - log_frequencies_all[1])

        weights = num.zeros((self.nlevels, frequencies_all.size))
        for ilevel in range(self.nlevels):
            fmin = 1.0 / (deltat*self.nblock * 2**ilevel)
            fmax = (0.5 / deltat) / 2**ilevel
            fmask = num.logical_and(
                fmin < frequencies_all, frequencies_all < fmax)

            # weights[ilevel, fmask] = cos_taper(
            #     num.sqrt((frequencies_all[fmask] - fmin) / (fmax - fmin))
            #     * 2.0 * num.pi)** self.weighting_exponent

            weights[ilevel, fmask] = cos_taper(
                (log_frequencies_all[fmask] - num.log(fmin))
                / (num.log(fmax) - num.log(fmin)) * 2.0 * num.pi) \
                ** self.weighting_exponent

            if ilevel == 0:
                weights[ilevel, 1:] += cos_taper(
                    norm_log_frequencies_all*num.pi)**2 * eps1

            if ilevel == self.nlevels - 1:
                weights[ilevel, 1:] += cos_taper(
                    (1.0 - norm_log_frequencies_all)*num.pi)**2 * eps1

        weights += eps2

        # A level has no usable estimate below its third frequency bin: the
        # zero frequency bin holds the (not response-corrected) mean and the
        # first bin is dominated by its leakage. As the levels are merged on
        # the PSD, even the small weights above would let these values
        # dominate. Frequencies are mapped to the bin at or below them (see
        # get_multi_spectrogram), so all frequencies below the third bin are
        # excluded. The deepest level is kept, its first two bins are the
        # first two of the merged spectrogram, which are cropped (see
        # MultiSpectrogramOperator.get_carpets).
        for ilevel in range(self.nlevels - 1):
            df = 1.0 / (deltat*self.nblock * 2**ilevel)
            weights[ilevel, frequencies_all < 2.0 * df * (1.0 - 1e-6)] = 0.0

        weights /= num.sum(weights, axis=0)[num.newaxis, :]

        return frequencies_all, weights


_bias_correction_cache = {}


def simulate_merge(
        windowing, interpolation='cos', nwindows=32, seed=0, istride=3):

    '''
    Merge the levels for simulated white noise, without bias correction.

    :param nwindows:
        Duration of the simulation, in time increments of the deepest level.

    :param seed:
        Seed of the random number generator.

    :param istride:
        Only every ``istride``-th sample in time is returned. Neighboring
        samples are strongly correlated. Should not be a power of 2, to
        sample all positions relative to the time windows of the levels.

    :returns:
        ``(frequencies, mean_log, correction)`` as
        :py:meth:`SpectrogramGroup._merge` returns them, for
        ``deltat=1``, with ``mean_log`` relative to the log PSD of the noise.
    '''

    deltat = 1.0
    nhalf = windowing.nblock // 2
    log_psd = math.log(2.0 * deltat)  # unit variance white noise

    def get_chunk(ichunk):
        return num.random.default_rng([seed, ichunk + 2**40]).normal(
            size=nhalf)

    def get_block_(ilevel, iwindow):
        if ilevel == 0:
            return make_block(0, windowing, num.concatenate(
                [get_chunk(iwindow), get_chunk(iwindow+1)]))
        else:
            return make_block_from_lower(
                ilevel, windowing, deltat, iwindow, get_block)

    get_block = LRU(get_block_, maxsize=8 * 2**windowing.nlevels + 64)

    tinc = windowing.time_increment(deltat, windowing.nlevels-1)
    mean_logs = []
    corrections = []
    for iwindow in range(nwindows):
        tmin = iwindow * tinc
        tmax = tmin + tinc
        group = SpectrogramGroup(
            codes=model.CodesNSLCE(),
            tmin=tmin,
            tmax=tmax,
            deltat=deltat,
            windowing=windowing,
            levels=make_levels(
                windowing, deltat, tmin, tmax, model.CodesNSLCE(),
                get_block))

        frequencies, mean_log, correction = group._merge(
            interpolation, min_weight=1.0)

        sel = num.round(
            group.levels[0].times / group.levels[0].deltat).astype(int) \
            % istride == 0

        mean_logs.append((mean_log[:, sel] - log_psd).astype(num.float32))
        corrections.append(correction[:, sel].astype(num.float32))

    return (
        frequencies,
        num.concatenate(mean_logs, axis=1),
        num.concatenate(corrections, axis=1))


def calibrate_bias_correction(
        windowing, interpolation='cos', nblocks_min=2048, nwindows_min=8,
        seed=0):

    '''
    Determine the bias correction factor by merging simulated white noise.

    See :py:meth:`Pow2Windowing.get_bias_correction` and
    :py:func:`simulate_merge`.

    For each frequency, the factor is determined which makes the mean of
    ``exp`` of the merged spectrogram equal to the PSD of the noise. The
    result is the median of these, weighted by the squared mean correction:
    the factors are only well determined where the correction is
    significant. They vary little with frequency, and the statistical
    uncertainty of individual frequencies, in particular of the lowest ones,
    is larger than that variation.

    :param nblocks_min:
        Minimum number of blocks of the first level to simulate.

    :param nwindows_min:
        Minimum number of time increments of the deepest level to simulate.
    '''

    t0 = time.time()
    # Number of blocks of the first level per time increment of the deepest
    # level.
    nblocks_window = 2**(windowing.nlevels-1)
    nwindows = max(
        nwindows_min,
        (nblocks_min + nblocks_window - 1) // nblocks_window)

    frequencies, mean_log, correction = simulate_merge(
        windowing, interpolation, nwindows, seed)

    strength = num.mean(correction, axis=1)**2
    strength[0] = 0.0
    if not num.any(strength > 0.0):
        return 1.0

    # Solve mean(exp(mean_log - alpha * correction)) = 1 for alpha, for
    # each frequency, by bisection. The correction is negative, the left
    # side increases with alpha.
    nf = frequencies.size
    alpha_min = num.full(nf, -2.0)
    alpha_max = num.full(nf, 4.0)
    for _ in range(40):
        alpha = 0.5 * (alpha_min + alpha_max)
        too_low = num.mean(
            num.exp(mean_log - alpha[:, num.newaxis] * correction),
            axis=1) < 1.0

        alpha_min[too_low] = alpha[too_low]
        alpha_max[~too_low] = alpha[~too_low]

    alpha = 0.5 * (alpha_min + alpha_max)

    isort = num.argsort(alpha)
    cumulative = num.cumsum(strength[isort])
    alpha_median = float(alpha[isort][
        num.searchsorted(cumulative, 0.5 * cumulative[-1])])

    logger.debug(
        'Calibrated spectrogram merge bias correction in %.1f s: %g'
        % (time.time() - t0, alpha_median))

    return alpha_median


def make_block(ilevel, windowing, samples_td):
    if num.all(samples_td == 0.0):
        return (
            num.full(samples_td.size // 2 + 1, num.nan),
            num.zeros(samples_td.size // 4))

    taper_td = windowing.taper_td
    taper_fd_2 = windowing.taper_fd_2
    taper_td_2_inv_center = windowing.taper_td_2_inv_center
    nblock = windowing.nblock
    # Taper-weighted mean: removes a constant offset completely, so that it
    # does not leak into the low frequency bins. It is added back to the
    # decimated samples below.
    dmean = num.sum(samples_td*taper_td) / num.sum(taper_td)
    samples_fd = num.fft.rfft((samples_td-dmean) * taper_td)
    nf = samples_fd.size
    samples_td_2 = num.fft.irfft(samples_fd[:nf//2 + 1] * taper_fd_2) / 2
    samples_td_2_center = samples_td_2[nblock//8:3*nblock//8]
    samples_td_2_center *= taper_td_2_inv_center
    samples_td_2_center += dmean
    samples_out = num.abs(samples_fd)
    # The zero frequency bin is zero by construction (mean removed) and
    # carries no information. Keep it finite.
    samples_out[0] = max(samples_out[0], num.finfo(float).tiny)
    samples_out[samples_out == 0.0] = num.nan
    # old_settings = num.seterr(divide='ignore')
    num.log(samples_out, out=samples_out)
    # num.seterr(**old_settings)
    samples_out *= 2.0  # raw power spectrum, see log_psd_normalization

    return (samples_out, samples_td_2_center)


def make_block_from_lower(ilevel, windowing, deltat, iwindow, get_block):
    '''
    Make a block of a level from the decimated samples of the level below.

    :param get_block:
        Function ``get_block(ilevel, iwindow)``, returning the blocks as
        :py:func:`make_block` does.
    '''

    blocks = [
        get_block(ilevel - 1, iwin)
        for iwin in range(iwindow*2-1, iwindow*2+4)]

    nblock = windowing.nblock
    aggregation = (
        [blocks[0][1][nblock//8:]]
        + [block[1] for block in blocks[1:4]]
        + [blocks[-1][1][:-nblock//8]])

    have_zero_block = any(
        num.all(block[1] == 0.0) for block in blocks)
    samples = num.concatenate(aggregation)
    if have_zero_block:
        samples[:] = 0.0

    return make_block(ilevel, windowing, samples)


def make_levels(windowing, deltat, tmin, tmax, codes, get_block, resp=None):
    '''
    Assemble the levels of a :py:class:`SpectrogramGroup`.

    :param get_block:
        Function ``get_block(ilevel, iwindow)``, returning the blocks as
        :py:func:`make_block` does.

    :param resp:
        Optional response to be removed from the PSD.

    :returns:
        List of :py:class:`~pyrocko.carpet.Carpet` objects with the log PSD,
        one for each level.
    '''

    # The spectrogram samples are attributed to the centers of the blocks,
    # which lie one time increment after their starts. Select the blocks so
    # that the centers fall into [tmin, tmax).
    tinc0 = windowing.time_increment(deltat, 0)

    levels = []
    for ilevel in range(windowing.nlevels):
        iwindows = windowing.iwindow_range(
            deltat, tmin - tinc0, tmax - tinc0, ilevel)

        times = iwindows * windowing.time_increment(deltat, ilevel)

        nwindows = iwindows.size
        nfrequencies = windowing.nfrequencies
        values = num.zeros((nfrequencies, nwindows))

        for i in range(nwindows):
            values[:, i] = get_block(ilevel, iwindows[i])[0]

        all_nan = not num.any(num.isfinite(values))

        frequency_delta = 1.0 / (deltat * windowing.nblock * 2**ilevel)
        frequencies = num.arange(nfrequencies) * frequency_delta

        values += windowing.log_psd_normalization(
            deltat, ilevel)[:, num.newaxis]

        if resp and not all_nan:
            values[1:, :] -= 2.0 * num.log(num.abs(resp.evaluate(
                frequencies[1:])))[:, num.newaxis]

        deltat_carpet = windowing.time_increment(deltat, ilevel)
        levels.append(Carpet(
            codes=codes,
            tmin=times[0]+deltat_carpet,
            deltat=deltat_carpet,
            component_axes={'frequency': frequencies},
            data=values))

    return levels


class SpectrogramGroup(guts.Object):
    codes = model.CodesNSLCE.T()
    tmin = guts.Timestamp.T()
    tmax = guts.Timestamp.T()
    deltat = guts.Float.T()
    windowing = Pow2Windowing.T()
    levels = guts.List.T(Carpet.T())

    def _merge(self, interpolation, min_weight, scale='log'):
        '''
        Weighted mean of the PSD over levels and time windows.

        :param scale:
            ``'log'`` to average the log PSD, ``'linear'`` to average the
            PSD.

        :returns:
            ``(frequencies, merged, correction)``. ``merged`` is the log of
            the weighted mean. With ``scale='log'``, ``correction`` is
            ``sum(gammaln(1 + v))`` over all normalized weights ``v`` (level
            weight times time interpolation weight) entering each value. It is
            the log bias of a weighted geometric mean of independent
            exponentially distributed estimates, see
            :py:meth:`Pow2Windowing.get_bias_correction`. With
            ``scale='linear'``, it is ``None``. Values are NaN where the levels
            with data hold less than ``min_weight`` of the total weight.
        '''

        if scale not in ('log', 'linear'):
            raise ValueError('invalid merge scale: %s' % scale)

        frequencies, weights = self.windowing.frequencies_and_weights(
            self.deltat)

        times = self.levels[0].times
        nf, nt = frequencies.size, times.size

        if scale == 'linear':
            # Reference value subtracted from the log PSD before
            # exponentiation, to stay clear of overflow/underflow.
            maxima = [
                num.max(level.data[num.isfinite(level.data)])
                for level in self.levels
                if num.any(num.isfinite(level.data))]

            log_ref = float(max(maxima)) if maxima else 0.0

        parts = []
        sum_weights = num.zeros((nf, nt))
        sum_weights_all = num.zeros(nf)

        nfcut = nf
        for ilevel, level in enumerate(self.levels):
            # Bin at or below each frequency, robust against rounding errors
            # for frequencies falling on a bin.
            index_f = num.floor(
                frequencies[:nfcut]
                / level.component_axes['frequency'][1] + 1e-6).astype(int)

            data = level.data[index_f]
            if scale == 'linear':
                data = num.exp(data - log_ref)

            if interpolation == 'nearest_neighbor' or ilevel == 0:
                index_t = num.round(
                    (times - level.tmin) / level.deltat).astype(int)

                values = data[:, index_t]
                wt = [num.ones(nt)]

            elif interpolation == 'cos':
                index_t = num.clip(
                    num.floor((times - level.tmin) / level.deltat)
                    .astype(int),
                    0,
                    level.times.size-2)

                w1 = cos_taper(
                    num.pi * (times - level.times[index_t]) / level.deltat)

                w0 = 1.0 - w1
                values = w0[num.newaxis, :] * data[:, index_t] \
                    + w1[num.newaxis, :] * data[:, index_t+1]

                wt = [w0, w1]

            else:
                raise ValueError(
                    'invalid interpolation method: %s' % interpolation)

            valid = num.isfinite(values)
            values[~valid] = 0.0
            weights_level = weights[ilevel, :nfcut][:, num.newaxis] * valid
            sum_weights[:nfcut] += weights_level
            sum_weights_all[:nfcut] += weights[ilevel, :nfcut]
            parts.append((nfcut, weights_level, wt, values))
            nfcut -= self.windowing.nfrequencies // 2

        ok = sum_weights >= (min_weight * (1.0 - 1e-9)) \
            * sum_weights_all[:, num.newaxis]

        sum_weights[~ok] = 1.0

        merged = num.zeros((nf, nt))
        correction = num.zeros((nf, nt)) if scale == 'log' else None
        for nfcut, weights_level, wt, values in parts:
            v = weights_level / sum_weights[:nfcut]
            merged[:nfcut] += v * values
            if correction is not None:
                for w in wt:
                    correction[:nfcut] += gammaln(
                        1.0 + v * w[num.newaxis, :])

        merged[~ok] = num.nan

        # No estimate at zero frequency (mean removed, see make_block).
        merged[0, :] = num.nan

        if scale == 'linear':
            merged = num.log(merged) + log_ref

        return frequencies, merged, correction

    def get_multi_spectrogram(
            self, interpolation='cos', min_weight=0.9, scale='log',
            bias_correction=True):

        '''
        Merge the levels into one spectrogram.

        Each frequency is a weighted average over the levels covering it.
        Levels without data (NaN) at a given time are left out and the
        weights of the others are renormalized. The result is NaN where the
        levels with data hold less than ``min_weight`` of the total weight.

        With ``scale='log'``, the averaging, as well as the interpolation
        between the time windows of a level, is done on the logarithm of the
        PSD. The resulting weighted geometric mean is biased low. With
        ``bias_correction=True``, this is corrected with a calibrated factor
        (see :py:meth:`Pow2Windowing.get_bias_correction`), so that ``exp``
        of the result is an unbiased PSD estimate for Gaussian noise.

        With ``scale='linear'``, the averaging and interpolation is done on
        the PSD itself, which is unbiased without correction. But a coarse
        level then dominates wherever its long window contains a strong
        transient, even where its weight is small: the transient is smeared
        over the window, with block-shaped artifacts.

        :param interpolation:
            Interpolation method in time, ``'cos'`` or
            ``'nearest_neighbor'``.

        :param scale:
            ``'log'`` or ``'linear'``.

        :param bias_correction:
            Whether to apply the bias correction with ``scale='log'``.
        '''

        frequencies, merged, correction = self._merge(
            interpolation, min_weight, scale)

        if correction is not None and bias_correction:
            merged -= self.windowing.get_bias_correction(interpolation) \
                * correction

        return Carpet(
            codes=self.codes,
            tmin=self.levels[0].tmin,
            deltat=self.levels[0].deltat,
            component_axes={'frequency': frequencies},
            data=merged)

    def get_frequency_range(self):
        return (
            1.0 / (self.deltat * self.windowing.nblock * 2**(
                self.windowing.nlevels-1)),
            0.5 / self.deltat)

    def fill_template(self, path):
        return path.format(
            codes=self.codes.safe_str,
            tmin=util.time_to_str(self.tmin, '%Y-%m-%dT%H-%M-%S'),
            tmax=util.time_to_str(self.tmax, '%Y-%m-%dT%H-%M-%S'))

    def plot_construction(
            self, path=None, interpolation='cos', scale='log',
            bias_correction=True):

        fig = plt.figure(figsize=(60, 20))
        fig.suptitle(self.fill_template('{codes} ({tmin} - {tmax})'))
        axes_over = fig.add_subplot(3, 1, 2)
        axes_over.set_xscale('log')

        fslice = slice(2, None)
        levels = [
            level.crop(fslice=fslice)
            for level in self.levels]

        vmin = min(level.stats.p10 for level in levels)
        vmax = max(level.stats.max for level in levels)

        axes = None
        for ilevel, level in enumerate(levels):

            axes = fig.add_subplot(
                3, self.windowing.nlevels + 1, ilevel+1,
                sharex=axes)

            level.mpl_draw(
                axes,
                vmin=vmin,
                vmax=vmax,
                component_axis='frequency')

            axes.set_xlim(self.tmin, self.tmax)
            axes.set_ylim(*self.get_frequency_range())
            plot.mpl_time_axis(axes)
            axes.set_yscale('log')

            mean_amps = num.nanmean(level.data, axis=1)
            axes_over.plot(level.component_axes['frequency'], mean_amps)

        spectrogram = self.get_multi_spectrogram(
            interpolation=interpolation,
            scale=scale,
            bias_correction=bias_correction) \
            .crop(fslice=fslice)

        axes = fig.add_subplot(
            3, self.windowing.nlevels + 1, self.windowing.nlevels + 1,
            sharex=axes)
        spectrogram.mpl_draw(
            axes,
            vmin=vmin,
            vmax=vmax,
            component_axis='frequency')

        axes.set_xlim(self.tmin, self.tmax)
        axes.set_ylim(*self.get_frequency_range())
        plot.mpl_time_axis(axes)
        axes.set_yscale('log')

        mean_amps = num.nanmean(spectrogram.data, axis=1)
        axes_over.plot(
            spectrogram.component_axes['frequency'],
            mean_amps, color='black', zorder=10)

        frequencies, weights = self.windowing.frequencies_and_weights(
            self.deltat)

        axes_weights = fig.add_subplot(3, 1, 3)
        axes_weights.set_xscale('log')

        for ilevel in range(self.windowing.nlevels):
            axes_weights.plot(
                frequencies[fslice], weights[ilevel, fslice])

        axes_weights.plot(
            frequencies[fslice], num.sum(weights, axis=0)[fslice])

        if path is not None:
            fig.savefig(self.fill_template(path))
        else:
            plt.show()


class MultiSpectrogramOperator(base.Operator):
    '''
    Multi-resolution spectrograms, provided as carpets.

    The carpet values are natural logarithms of the one-sided power spectral
    density (PSD), normalized like with Welch's method, e.g. in units of
    ``(m/s)**2 / Hz`` for ``quantity='velocity'`` or ``counts**2 / Hz`` for
    ``quantity='counts'``. For white noise with variance ``sigma**2``, the
    PSD is ``2 * sigma**2 * deltat``.

    By default, the levels are merged, and interpolated between time
    windows, on the logarithm of the PSD, with a calibrated bias correction,
    so that ``exp`` of the values is an unbiased PSD estimate for Gaussian
    noise. See ``merge_scale`` and ``bias_correction``, and
    :py:meth:`SpectrogramGroup.get_multi_spectrogram`. Averaging the
    logarithms, e.g. over time, yields geometric means: for a single PSD
    estimate of a Gaussian process, the expected value of its logarithm is
    ``log(PSD) - euler_gamma``. To get e.g. the variance by integrating over
    frequency, convert with ``exp`` before averaging over time.
    '''

    codes_projection = base.basic_codes_projection_t(
        '{i.network}.{i.station}.{i.location}.{i.channel}.{i.extra}MS')

    windowing = Pow2Windowing.T(
        default=Pow2Windowing.D())
    quantity = model.QuantityType.T(default='velocity')
    tinc_max = guts.Float.T(optional=True)
    interpolation = guts.StringChoice.T(
        choices=['cos', 'nearest_neighbor'], default='cos')
    merge_scale = guts.StringChoice.T(
        choices=['log', 'linear'],
        default='log',
        help='Scale on which the levels are merged and interpolated in time. '
             'With ``linear``, strong transients are smeared over the long '
             'time windows of the coarse levels.')
    bias_correction = guts.Bool.T(
        default=True,
        help='Correct the bias of merging on log scale.')

    def __init__(self, *args, **kwargs):
        base.Operator.__init__(self, *args, **kwargs)
        self._caches = {}
        self._tinc_max_effective = self.tinc_max
        self._accessor_id = 'spectrogram_%s' % str(self._operator_id)

    @property
    def kind_requires(self):
        if self.quantity == 'counts':
            return ('waveform',)
        else:
            return ('waveform', 'response')

    @property
    def kind_provides(self):
        return ('channel', 'carpet')

    def get_time_span(self, kinds, dummy_limits=True):
        '''
        Get time span available through this operator. For ``'carpet'``,
        the time span of the input waveforms is used.
        '''
        kinds = ['waveform' if kind == 'carpet' else kind for kind in kinds]
        return base.Operator.get_time_span(
            self, kinds, dummy_limits=dummy_limits)

    def get_coverage(self, kind, *args, **kwargs):
        '''
        Get coverage information. For ``'carpet'``, the coverage of the
        input waveforms is used.
        '''
        if kind != 'carpet':
            return base.Operator.get_coverage(self, kind, *args, **kwargs)

        coverages = base.Operator.get_coverage(
            self, 'waveform', *args, **kwargs)

        for coverage in coverages:
            coverage.kind_id = model.CARPET

        return coverages

    def make_block(self, deltat, kind_codes_id, ilevel, iwindow):
        if ilevel == 0:
            tmin_window = iwindow * self.windowing.time_increment(
                deltat, ilevel)
            tmax_window = tmin_window + self.windowing.nblock * deltat

            trs = self._input.get_waveforms(
                tmin=tmin_window-25*deltat,
                tmax=tmax_window+25*deltat,
                kind_codes_ids=[kind_codes_id],
                want_incomplete=True,
                maxgap=20,
                accessor_id=self._accessor_id)

            nblock = self.windowing.nblock

            # Only use a trace covering the complete window: a trace starting
            # after the window start would give a block shifted in time. The
            # end of the window is exclusive, so that a block ending with the
            # last sample of a trace is used.
            ydata = None
            for tr in trs:
                try:
                    tr_cut = tr.chop(tmin_window, tmax_window, inplace=False)
                except trace.NoData:
                    continue

                if abs(tr_cut.tmin - tmin_window) < 0.5 * deltat \
                        and tr_cut.ydata.size == nblock:

                    ydata = tr_cut.ydata
                    break

            if ydata is not None:
                return make_block(ilevel, self.windowing, ydata)

            else:
                return make_block(
                    ilevel, self.windowing, num.zeros(self.windowing.nblock))

        else:
            return make_block_from_lower(
                ilevel, self.windowing, deltat, iwindow,
                lambda ilevel_, iwindow_: self.get_block(
                    deltat, kind_codes_id, ilevel_, iwindow_))

    def get_block(self, deltat, kind_codes_id, ilevel, iwindow):
        k1 = (deltat, kind_codes_id, ilevel)
        if k1 not in self._caches:
            def make_get_block_window(deltat, kind_codes_id, ilevel):
                def get_block_window(iwindow):
                    return self.make_block(
                        deltat, kind_codes_id, ilevel, iwindow)

                cachesize = int(
                    max(
                        4 * self._tinc_max_effective,
                        16 * self.windowing.time_increment(
                            deltat, self.windowing.nlevels-1))
                    / (deltat*self.windowing.nblock))

                logger.debug('Cache size: %i' % cachesize)
                return LRU(get_block_window, maxsize=cachesize)

            self._caches[k1] = make_get_block_window(
                deltat, kind_codes_id, ilevel)

        return self._caches[k1](iwindow)

    def get_spectrogram_groups(
            self,
            obj=None,
            tmin=None,
            tmax=None,
            codes=None,
            nsamples_limit=None,
            **kwargs):

        if self._tinc_max_effective is None:
            self._tinc_max_effective = tmax - tmin

        if tmax - tmin > self._tinc_max_effective:
            logger.warning(
                'MultiSpectrogramOperator: Cache size may be too small. '
                'Try setting or increasing `tinc_max` parameter.')

        tmin, tmax, codes = model.get_selection_args(
            model.CHANNEL, obj, tmin, tmax, None, codes)

        if None in (tmin, tmax):
            raise ValueError('No time span given.')

        info = self._input.get_codes_info('waveform', codes=codes)
        groups = []

        for pattern, kind_codes_id, codes, deltat in info:
            nsamples_required = int(round((tmax - tmin) / deltat))
            if nsamples_limit is not None \
                    and nsamples_required > nsamples_limit:
                continue

            resp = None
            if self.quantity != 'counts':
                try:
                    resp = self._input \
                        .get_response(codes=codes, tmin=tmin, tmax=tmax) \
                        .get_effective(self.quantity)

                except error.SquirrelError as e:
                    logger.debug(e)
                    continue

            levels = make_levels(
                self.windowing, deltat, tmin, tmax, codes,
                lambda ilevel, iwindow: self.get_block(
                    deltat, kind_codes_id, ilevel, iwindow),
                resp=resp)

            groups.append(SpectrogramGroup(
                codes=codes,
                tmin=tmin,
                tmax=tmax,
                deltat=deltat,
                windowing=self.windowing,
                levels=levels))

        self.advance_accessor(self._accessor_id, 'waveform')

        return groups

    def get_carpets(
            self,
            codes=None,
            tmin=None,
            tmax=None,
            show_construction=False,
            nsamples_limit=None,
            accessor_id=None):

        # `accessor_id` is accepted for compatibility with other providers
        # but not used: this operator manages its own accessor.

        mappings, codes_want = self.get_mappings_and_matching_codes(codes)

        mappings.sort(key=lambda mapping: mapping.in_codes[0])

        carpets = []
        for mapping in mappings:
            (in_codes,) = mapping.in_codes
            (out_codes,) = mapping.out_codes

            groups = self.get_spectrogram_groups(
                codes=in_codes,
                tmin=tmin,
                tmax=tmax,
                nsamples_limit=nsamples_limit)

            for group in groups:
                if show_construction:
                    group.plot_construction(
                        interpolation=self.interpolation,
                        scale=self.merge_scale,
                        bias_correction=self.bias_correction)

                fslice = slice(2, None)
                carpet = group.get_multi_spectrogram(
                    interpolation=self.interpolation,
                    scale=self.merge_scale,
                    bias_correction=self.bias_correction).crop(fslice=fslice)

                carpet.data = carpet.data.astype(num.float32)
                carpet.codes = out_codes
                if codes_want is None or carpet.codes in codes_want:
                    carpets.append(carpet)

        return carpets


class BandRMSError(error.SquirrelError):
    '''
    Raised when a band RMS cannot be computed, e.g. because the band is not
    covered by the frequencies of a spectrogram.
    '''


def log_psd_to_band_rms(frequencies, log_psd, frequency_min, frequency_max):
    '''
    Integrate log power spectral densities over a frequency band.

    The PSD is integrated with the trapezoidal rule. At the band limits, the
    log PSD is interpolated linearly between the neighbouring frequencies.
    The frequencies may be spaced non-uniformly, as in the merged
    spectrograms of :py:class:`MultiSpectrogramOperator`.

    :param frequencies:
        Increasing frequencies [Hz] of the spectrogram.
    :type frequencies:
        :py:class:`numpy.ndarray`, shape ``(nfrequencies,)``

    :param log_psd:
        Natural logarithm of the one-sided PSD, one column per time.
        Masked values are treated as NaN.
    :type log_psd:
        :py:class:`numpy.ndarray`, shape ``(nfrequencies, ntimes)``

    :param frequency_min:
        Lower limit of the band [Hz].
    :type frequency_min:
        float

    :param frequency_max:
        Upper limit of the band [Hz].
    :type frequency_max:
        float

    :returns:
        RMS in the band, ``sqrt(integral PSD df)``, one value per time. NaN
        where any of the values needed in the band are NaN.
    :rtype:
        :py:class:`numpy.ndarray`, shape ``(ntimes,)``

    :raises:
        :py:exc:`BandRMSError` if the band is invalid or not covered by
        ``frequencies``.
    '''

    f = num.asarray(frequencies, dtype=float)
    if isinstance(log_psd, num.ma.MaskedArray):
        log_psd = log_psd.astype(float).filled(num.nan)

    log_psd = num.asarray(log_psd, dtype=float)

    if not frequency_min < frequency_max:
        raise BandRMSError(
            'Invalid frequency band: %g - %g Hz.'
            % (frequency_min, frequency_max))

    if f.size < 2 or not (f[0] <= frequency_min and frequency_max <= f[-1]):
        raise BandRMSError(
            'Frequency band %g - %g Hz is not covered by the spectrogram '
            '(%g - %g Hz).' % (
                frequency_min, frequency_max,
                f[0] if f.size else num.nan, f[-1] if f.size else num.nan))

    def log_psd_at(frequency):
        i = num.searchsorted(f, frequency, side='right') - 1
        i = min(i, f.size - 2)
        w = (frequency - f[i]) / (f[i+1] - f[i])
        if w == 0.0:
            return log_psd[i]
        elif w == 1.0:
            return log_psd[i+1]
        else:
            return (1.0 - w) * log_psd[i] + w * log_psd[i+1]

    inner = num.logical_and(frequency_min < f, f < frequency_max)
    f_band = num.concatenate([[frequency_min], f[inner], [frequency_max]])
    psd_band = num.exp(num.vstack([
        log_psd_at(frequency_min)[num.newaxis, :],
        log_psd[inner],
        log_psd_at(frequency_max)[num.newaxis, :]]))

    power = num.sum(
        0.5 * (psd_band[1:] + psd_band[:-1])
        * num.diff(f_band)[:, num.newaxis],
        axis=0)

    return num.sqrt(power)


def _band_str(frequency):
    return ('%g' % frequency).replace('.', 'p')


class SpectrogramBandRMS(base.Operator):
    '''
    RMS traces in a frequency band, computed from spectrograms.

    Requires ``'carpet'`` from its input and provides ``'waveform'``. The
    input carpets must hold natural logarithms of the one-sided power
    spectral density, as produced by :py:class:`MultiSpectrogramOperator`.
    For each time of the spectrogram, the PSD is integrated over the band
    :py:attr:`frequency_min` - :py:attr:`frequency_max` (see
    :py:func:`log_psd_to_band_rms`), giving the RMS of the band-limited
    signal, e.g. in m/s for velocity spectrograms. The output traces have
    the sampling interval of the spectrograms. Where the spectrogram has no
    data (NaN) in the band, the traces have gaps.

    Output codes get ``-RMS<band>`` appended to the extra code, where
    ``<band>`` is :py:attr:`band_name` or, if not given, derived from the
    frequencies, with ``p`` as decimal point, e.g. ``MS-RMS0p1-1`` for 0.1
    - 1 Hz.

    Example :py:class:`~pyrocko.squirrel.mantra.Mantra` configuration::

        --- !squirrel.Mantra
        name: rms
        operators:
        - !squirrel.ops.MultiSpectrogramOperator
          name: ms
          quantity: velocity
        - !squirrel.ops.SpectrogramBandRMS
          name: rms
          frequency_min: 0.1
          frequency_max: 1.0

    Note: the RMS of a single spectrogram time sample fluctuates strongly,
    because a single PSD estimate does. Its square is an unbiased estimate
    of the band power.
    '''

    name = guts.String.T(default='rms')
    codes_projection = base.basic_codes_projection_t(
        '{i.network}.{i.station}.{i.location}.{i.channel}'
        '.{i.extra}-RMS{o.band}')
    frequency_min = guts.Float.T(
        help='Lower limit of the frequency band [Hz].')
    frequency_max = guts.Float.T(
        help='Upper limit of the frequency band [Hz].')
    band_name = guts.String.T(
        optional=True,
        help='Name of the band in the output codes. Default: derived from '
             'the frequencies, e.g. ``0p1-1`` for 0.1 - 1 Hz.')

    @property
    def kind_requires(self):
        return ('carpet',)

    @property
    def kind_provides(self):
        return ('waveform',)

    def get_band_name(self):
        if self.band_name is not None:
            return self.band_name

        return '%s-%s' % (
            _band_str(self.frequency_min), _band_str(self.frequency_max))

    def get_outlets(self):
        '''
        Get outlets: a single one, tagged ``'waveform'``, with the band name
        as ``{o.band}``.
        '''
        return [base.Outlet(
            kinds=['waveform'],
            attributes=dict(band=self.get_band_name()))]

    def get_time_span(self, kinds, dummy_limits=True):
        kinds = ['carpet' if kind == 'waveform' else kind for kind in kinds]
        return base.Operator.get_time_span(
            self, kinds, dummy_limits=dummy_limits)

    def get_coverage(self, kind, *args, **kwargs):
        if kind != 'waveform':
            return []

        coverages = base.Operator.get_coverage(
            self, 'carpet', *args, **kwargs)

        for coverage in coverages:
            coverage.kind_id = model.WAVEFORM

        return coverages

    def get_waveforms(
            self,
            obj=None,
            tmin=None,
            tmax=None,
            time=None,
            codes=None,
            sample_rate_min=None,
            sample_rate_max=None,
            want_incomplete=True,
            accessor_id=None,
            **kwargs):

        '''
        Get band RMS traces. See
        :py:meth:`~pyrocko.squirrel.base.Squirrel.get_waveforms`.

        Only the time span, codes, sample rate limits, ``want_incomplete``
        and ``accessor_id`` arguments are considered, other arguments are
        accepted for compatibility and ignored.
        '''

        tmin, tmax, codes = model.get_selection_args(
            model.CHANNEL, obj, tmin, tmax, time, codes)

        mappings, codes_want = self.get_mappings_and_matching_codes(codes)
        in_codes = self.get_in_codes(mappings)
        if not in_codes:
            return []

        kwargs_carpets = {}
        if accessor_id is not None:
            kwargs_carpets['accessor_id'] = accessor_id

        codes_to_carpets = self.get_in_carpets(
            in_codes, tmin, tmax, **kwargs_carpets)

        traces = []
        for mapping in mappings:
            for in_codes_, out_codes in zip(
                    mapping.in_codes, mapping.out_codes):

                if codes_want is not None and out_codes not in codes_want:
                    continue

                for carpet in codes_to_carpets.get(in_codes_, []):
                    traces.extend(self._carpet_to_traces(carpet, out_codes))

        sample_rate_ok = []
        for tr in traces:
            rate = 1.0 / tr.deltat
            if sample_rate_min is not None and rate < sample_rate_min:
                continue

            if sample_rate_max is not None and rate > sample_rate_max:
                continue

            sample_rate_ok.append(tr)

        traces = sample_rate_ok

        if tmin is not None and tmax is not None:
            chopped = []
            for tr in traces:
                try:
                    # Half-open interval [tmin, tmax), consistent with the
                    # selection of spectrogram blocks, independent of the
                    # alignment of the sample times.
                    chopped.append(tr.chop(
                        tmin, tmax, inplace=False,
                        snap=(math.ceil, math.ceil),
                        want_incomplete=want_incomplete))

                except trace.NoData:
                    pass

            traces = chopped

        return traces

    def _carpet_to_traces(self, carpet, out_codes):
        try:
            frequencies = carpet.component_axes['frequency']
        except KeyError:
            logger.warning(
                'SpectrogramBandRMS: carpet without frequency axis: %s'
                % carpet.codes.safe_str)
            return []

        data = carpet.data if carpet.mask is None else carpet.masked_data
        try:
            rms = log_psd_to_band_rms(
                frequencies, data, self.frequency_min, self.frequency_max)

        except BandRMSError as e:
            logger.warning('SpectrogramBandRMS: %s: %s' % (
                carpet.codes.safe_str, str(e)))
            return []

        traces = []
        ok = num.isfinite(rms)
        iedges = num.flatnonzero(num.diff(
            num.concatenate([[False], ok, [False]]).astype(int)))

        for ibeg, iend in zip(iedges[0::2], iedges[1::2]):
            traces.append(trace.Trace(
                *out_codes.nslc,
                extra=out_codes.extra,
                tmin=carpet.tmin + ibeg * carpet.deltat,
                deltat=carpet.deltat,
                ydata=rms[ibeg:iend]))

        return traces


__all__ = [
    'Pow2Windowing',
    'SpectrogramGroup',
    'MultiSpectrogramOperator',
    'BandRMSError',
    'log_psd_to_band_rms',
    'SpectrogramBandRMS',
]
