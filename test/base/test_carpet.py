
import os
import tempfile
import unittest

import numpy as num

from pyrocko import trace, carpet
from pyrocko import util
from pyrocko.io import rug
from pyrocko.io.io_common import FileSaveError
from pyrocko.squirrel.model import CodesNSLCE


class CarpetTestCase(unittest.TestCase):

    def random_traces(
            self,
            tmin=util.str_to_time('1970-01-01 00:00:00'),
            n=10,
            deltat_choices=[0.5, 1., 2.],
            toffset_range=[-5., 5.],
            tlen_range=[200., 300.],
            dtype_choices=[float, int, num.int32]):

        tpad = max(
            trace.downsample_tpad(
                deltat, max(deltat_choices), allow_upsample_max=5)
            for deltat in deltat_choices)

        tpad += num.max(num.abs(toffset_range))

        tmin = tmin - tpad

        toffset = num.random.uniform(*toffset_range, n)
        deltats = num.random.choice(deltat_choices, n)
        tlens = num.random.uniform(*tlen_range, n) + 2 * tpad
        nsamples = (tlens / deltats).astype(int)
        dtypes = num.random.choice(dtype_choices, n)

        trs = []
        for i in range(n):
            data = num.random.normal(0., 1000., nsamples[i]).astype(dtypes[i])
            trs.append(trace.Trace(
                'NX', 'S%03i' % i, 'RAW', 'Z',
                tmin=tmin+toffset[i],
                deltat=deltats[i],
                ydata=data))

        return trs

    def test_creation(self):
        tmin = util.str_to_time('2023-06-13 00:00:00')
        tlen_range = [200., 300.]
        traces = self.random_traces(n=100, tmin=tmin, tlen_range=tlen_range)
        traces = trace.make_traces_compatible(traces)
        mt = carpet.Carpet(traces)
        assert mt.tmin <= tmin
        assert mt.tmax >= tmin + tlen_range[0]
        # mt.snuffle()

    def test_downsample(self):
        traces = self.random_traces(n=100)
        for tr in traces:
            tpad = trace.downsample_tpad(tr.deltat, 2.)
            tr_orig = tr.copy()
            tr.downsample_to(2., cut=True, snap=True)
            assert tr.tmin <= tr_orig.tmin + tpad
            assert tr_orig.tmax - tpad <= tr.tmax

    def _make_rug_carpet(self, tmin, nsamples, value, deltat=1.0, ncomp=3):
        codes = CodesNSLCE('XX.ABC..SPEC')
        return carpet.Carpet(
            codes=codes,
            component_codes=[codes] * ncomp,
            component_axes={'frequency': num.arange(ncomp, dtype=float)},
            nsamples=nsamples,
            data=num.full((ncomp, nsamples), value, dtype=float),
            tmin=tmin,
            deltat=deltat)

    def _save_initial_rug_file(self, path):
        rug.save(
            [self._make_rug_carpet(0., 10, 1.)], path, overwrite=True)

    def test_squirrel_chopper_carpets(self):
        from pyrocko import squirrel
        from pyrocko.squirrel import database as dbm

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'test.rug')
            cp = self._make_rug_carpet(0., 100, 0.)
            cp.data[:, :] = num.arange(100)[num.newaxis, :]
            rug.save([cp], path)

            database = squirrel.Database()
            self.addCleanup(dbm.close_database, database)
            sq = squirrel.Squirrel(database=database)
            sq.add(path)

            batches = list(sq.chopper_carpets(tinc=25.))
            assert [batch.i for batch in batches] == [0, 1, 2, 3]
            for batch in batches:
                assert batch.traces == []
                cp_batch, = batch.carpets
                assert cp_batch.tmin == batch.tmin
                assert cp_batch.nsamples == 25
                num.testing.assert_equal(
                    cp_batch.data[0], num.arange(25) + batch.i * 25)

    def test_save_check_append_hook_permit(self):
        # A hook returning True behaves like no hook at all: the
        # append proceeds normally.
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'test.rug')
            self._save_initial_rug_file(path)

            rug.save(
                [self._make_rug_carpet(20., 10, 2.)],
                path,
                append=True,
                check_append_hook=lambda fn: True)

            carpets = list(cp for (_, cp) in rug.iload(path))
            self.assertEqual(len(carpets), 2)

    def test_save_check_append_hook_deny_overwrite(self):
        # A hook returning False vetoes the append; with overwrite
        # allowed, this falls back to truncating the file instead.
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'test.rug')
            self._save_initial_rug_file(path)

            rug.save(
                [self._make_rug_carpet(20., 10, 2.)],
                path,
                append=True,
                overwrite=True,
                check_append_hook=lambda fn: False)

            carpets = list(cp for (_, cp) in rug.iload(path))
            self.assertEqual(len(carpets), 1)
            self.assertEqual(carpets[0].tmin, 20.)

    def test_save_check_append_hook_deny_no_overwrite(self):
        # A hook returning False vetoes the append; with overwrite
        # also forbidden, saving must fail outright.
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'test.rug')
            self._save_initial_rug_file(path)

            with self.assertRaises(FileSaveError):
                rug.save(
                    [self._make_rug_carpet(20., 10, 2.)],
                    path,
                    append=True,
                    overwrite=False,
                    check_append_hook=lambda fn: False)

    def test_save_check_append_merge(self):
        # Overlapping carpets are rejected on append by default...
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'test.rug')
            self._save_initial_rug_file(path)

            with self.assertRaises(FileSaveError):
                rug.save(
                    [self._make_rug_carpet(5., 10, 2.)],
                    path,
                    append=True,
                    check_append=True)

            # ...but merge in cleanly, with the new data taking
            # precedence over the overlapping part of the old, when
            # check_append_merge is enabled.
            rug.save(
                [self._make_rug_carpet(5., 10, 2.)],
                path,
                append=True,
                check_append=True,
                check_append_merge=True)

            carpets = list(cp for (_, cp) in rug.iload(path))
            self.assertEqual(len(carpets), 1)
            cp = carpets[0]
            self.assertEqual(cp.tmin, 0.)
            self.assertEqual(cp.nsamples, 15)
            self.assertTrue(num.all(cp.data[0, :5] == 1.))
            self.assertTrue(num.all(cp.data[0, 5:] == 2.))

    def test_save_check_append_merge_inside(self):
        # New carpet strictly inside the stored one: the stored data after
        # the new carpet must be kept.
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'test.rug')
            rug.save(
                [self._make_rug_carpet(0., 100, 1.)], path, overwrite=True)

            rug.save(
                [self._make_rug_carpet(40., 10, 2.)],
                path,
                append=True,
                check_append=True,
                check_append_merge=True)

            carpets = list(cp for (_, cp) in rug.iload(path))
            self.assertEqual(len(carpets), 1)
            cp = carpets[0]
            self.assertEqual(cp.tmin, 0.)
            self.assertEqual(cp.nsamples, 100)
            self.assertTrue(num.all(cp.data[:, :40] == 1.))
            self.assertTrue(num.all(cp.data[:, 40:50] == 2.))
            self.assertTrue(num.all(cp.data[:, 50:] == 1.))

    def _make_masked_carpet(self, tmin=0., nsamples=12, dtype=float):
        data = num.arange(2 * nsamples, dtype=dtype).reshape(2, nsamples)
        mask = num.zeros(data.shape, dtype=bool)
        mask[0, 3:5] = True
        return carpet.Carpet(
            data=data, mask=mask, tmin=tmin, deltat=1.0,
            component_codes=[
                CodesNSLCE('N.S..BHZ.'), CodesNSLCE('N.S..BHN.')])

    def test_defaults(self):
        cp = carpet.Carpet(data=num.ones((2, 5)))
        self.assertEqual(cp.tmin, 0.)
        self.assertEqual(cp.deltat, 1.)
        self.assertIsNone(cp.mask)
        self.assertEqual(type(cp.data), num.ndarray)

    def test_mask_normalization(self):
        data = num.ones((2, 5))
        cp = carpet.Carpet(data=data, mask=num.zeros((2, 5), dtype=bool))
        self.assertIsNone(cp.mask)

        mdata = num.ma.MaskedArray(data.copy())
        mdata[1, 2] = num.ma.masked
        cp = carpet.Carpet(data=mdata)
        self.assertEqual(type(cp.data), num.ndarray)
        self.assertEqual(cp.mask.sum(), 1)
        self.assertTrue(cp.mask[1, 2])

        with self.assertRaises(ValueError):
            carpet.Carpet(data=data, mask=num.zeros((2, 4), dtype=bool))

        cp = carpet.Carpet(data=num.array([[1., num.nan, num.inf, 2.]]))
        self.assertIsNone(cp.mask)
        cp.mask_invalid()
        self.assertEqual(cp.mask.tolist(), [[False, True, True, False]])

    def test_merge_traces_mask(self):
        trs = [
            trace.Trace('N', 'S', '', 'Z', tmin=0., deltat=1.,
                        ydata=num.ones(5)),
            trace.Trace('N', 'S', '', 'Z', tmin=8., deltat=1.,
                        ydata=num.ones(2))]
        cp = carpet.Carpet(trs, assemble='merge')
        self.assertEqual(cp.nsamples, 10)
        self.assertEqual(cp.mask[0].tolist(), [False]*5 + [True]*3 + [False]*2)
        valid = cp.get_valid_traces()
        self.assertEqual(
            [(tr.tmin, tr.data_len()) for tr in valid], [(0., 5), (8., 2)])

    def test_iload_missing_file(self):
        from pyrocko.io.io_common import FileLoadError
        with self.assertRaises(FileLoadError):
            list(rug.iload('/nonexistent/file.rug'))

    def test_mask_io_roundtrip(self):
        from pyrocko import guts
        cp = self._make_masked_carpet()
        cp_nomask = carpet.Carpet(data=num.ones((1, 9)), tmin=20.)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'test.rug')
            rug.save([cp, cp_nomask], path)
            loaded = [c for (_, c) in rug.iload(path)]
            self.assertEqual(len(loaded), 2)
            num.testing.assert_equal(loaded[0].mask, cp.mask)
            num.testing.assert_equal(
                loaded[0].data[~cp.mask], cp.data[~cp.mask])
            self.assertIsNone(loaded[1].mask)

            # Metadata only: no data, no mask.
            meta_only = [c for (_, c) in rug.iload(path, load_data=False)]
            self.assertIsNone(meta_only[0].data)
            self.assertIsNone(meta_only[0].mask)
            self.assertEqual(meta_only[0].nsamples, cp.nsamples)

        cp.meta['note'] = 'test'
        cp2 = guts.load_string(cp.dump())
        num.testing.assert_equal(cp2.mask, cp.mask)
        num.testing.assert_equal(cp2.data, cp.data)
        self.assertEqual(cp2.meta, {'note': 'test'})
        self.assertEqual(cp2.ncomponents, 2)

    def test_mask_operations(self):
        cp = self._make_masked_carpet()

        self.assertEqual(cp.chop(2., 6.).mask[0].tolist(),
                         [False, True, True, False])
        self.assertEqual(cp.crop(slice(1, 2)).mask, None)
        self.assertIsNot(cp.copy().mask, cp.mask)
        self.assertIs(cp.copy(data='reference').mask, cp.mask)
        self.assertIsNone(cp.copy(data='drop').mask)
        self.assertEqual(
            [w.mask is None for w in cp.chopper(4.)], [False, False, True])

        # join keeps the mask
        cp_b = carpet.Carpet(
            data=num.ones((2, 12)), tmin=12., deltat=1.0,
            component_codes=cp.component_codes)
        joined, = carpet.join([cp, cp_b])
        self.assertEqual(joined.nsamples, 24)
        self.assertEqual(joined.mask.sum(), 2)
        self.assertTrue(num.all(joined.mask[0, 3:5]))

        # fold skips masked samples, masks only fully masked blocks
        cp_fold = self._make_masked_carpet()
        cp_fold.set_mask(None)
        mask = cp_fold.get_mask().copy()
        mask[0, 2:5] = True
        cp_fold.set_mask(mask)
        folded = cp_fold.fold(2.)
        self.assertEqual(folded.mask[0].tolist(), [False, True] + [False]*4)
        self.assertEqual(folded.data[0, 0], 0.5)

        # stats ignore masked samples
        cp_stats = self._make_masked_carpet()
        cp_stats.data[0, 3:5] = 1e20
        self.assertEqual(cp_stats.stats.max, 23.)

    def test_bleed(self):
        cp = self._make_masked_carpet()
        cp.bleed(1.)
        expect = [True, False, True, True, True, True] + [False]*5 + [True]
        self.assertEqual(cp.mask[0].tolist(), expect)
        self.assertEqual(cp.mask[1].tolist(), [True] + [False]*10 + [True])

        cp = carpet.Carpet(data=num.ones((1, 6)))
        cp.bleed(0.1)
        self.assertIsNone(cp.mask)

    def test_filter_masked(self):
        cp = self._make_masked_carpet()
        cp.data[0, 3:5] = 1e20
        cp.lowpass(2, 0.2)
        self.assertTrue(num.all(num.isfinite(cp.data)))
        self.assertLess(num.max(num.abs(cp.data)), 100.)
        self.assertTrue(num.all(cp.mask[0, 3:5]))

        cp = self._make_masked_carpet()
        cp.data[0, 3:5] = 1e20
        spec = cp.get_spectrum()[2]
        self.assertLess(num.max(num.abs(spec)), 1000.)

    def test_sum_masked(self):
        a = self._make_masked_carpet()
        b = self._make_masked_carpet()
        b.mask = None
        s = carpet.sum([a, b], normalize=True)
        num.testing.assert_allclose(s.data, b.data)
        a.mask[:] = True
        s = carpet.sum([a, a])
        self.assertTrue(num.all(num.isnan(s.data)))

    def test_reduce(self):
        cp = self._make_masked_carpet()
        cp.component_axes = {'x': num.array([1., 2.])}
        cp.reduce(lambda data: data.sum(axis=0), CodesNSLCE('N.S..BH.'))
        self.assertEqual(cp.ncomponents, 1)
        self.assertEqual(cp.component_axes, {})
        self.assertIsNone(cp.mask)
        self.assertEqual(cp.data[0, 3], 15.)

    def test_fixed_bugs(self):
        cp = self._make_masked_carpet()
        self.assertEqual(cp.itime(100., out_of_bounds='clip'), 11)
        self.assertEqual(cp.itime(-5., out_of_bounds='clip'), 0)
        with self.assertRaises(ValueError):
            cp.itime(100.)

    def test_energy_codes(self):
        cp = self._make_masked_carpet()
        for name in ['get_energy', 'get_rms', 'get_log_rms', 'get_log10_rms']:
            result = getattr(cp, name)()
            self.assertEqual(
                result.component_codes, [CodesNSLCE('N.S..BH.P')])

    def test_log_rms(self):
        codes = [CodesNSLCE('N', 'S', '', 'BH' + c) for c in 'ZNE']
        for n in [1, 2, 7]:
            cp = carpet.Carpet(
                data=num.ones((3, n)), deltat=1., component_codes=codes)
            num.testing.assert_allclose(
                cp.get_log_rms().data, 0.5 * num.log(3.))
            num.testing.assert_allclose(
                cp.get_log10_rms().data, 0.5 * num.log10(3.))

        # masked samples are left out of the smoothing, and set to zero
        data = num.ones((3, 10))
        data[:, 4:6] = 1e6
        mask = num.zeros((3, 10), dtype=bool)
        mask[:, 4:6] = True
        cp = carpet.Carpet(
            data=data, mask=mask, deltat=1., component_codes=codes)
        result = cp.get_log_rms()
        num.testing.assert_equal(result.mask, mask[:1])
        num.testing.assert_allclose(
            result.data[0, ~mask[0]], 0.5 * num.log(3.))
        num.testing.assert_allclose(result.data[0, mask[0]], 0.)

    def test_smooth_whiten_normalized(self):
        nsamples = 1000
        rstate = num.random.RandomState(1)
        data = num.ones((2, nsamples)) * num.array([[1.], [3.]])
        for t in [0.01, 0.1, 5., 200.]:  # incl. one-sample window
            cp = carpet.Carpet(data=data.copy(), deltat=0.1)
            cp.smooth(t)
            num.testing.assert_allclose(cp.data, data, rtol=1e-9)

        # masked samples are left out, also when they contain garbage
        mask = num.zeros((2, nsamples), dtype=bool)
        mask[0, 300:400] = True
        mask[1, :50] = True
        cp = carpet.Carpet(
            data=num.where(mask, 1e6, data), mask=mask, deltat=0.1)
        cp.smooth(5.)
        num.testing.assert_allclose(cp.data[~mask], data[~mask], rtol=1e-9)
        num.testing.assert_equal(cp.mask, mask)

        # gap longer than the window
        num.testing.assert_allclose(cp.data[0, 340:360], 0.0)

        noise = rstate.normal(size=(2, nsamples)) * num.array([[1.], [100.]])
        # running mean of |x| of gaussian noise is sqrt(2/pi) times its rms
        expect = num.sqrt(num.pi/2.)
        for mask in [None, num.zeros((2, nsamples), dtype=bool)]:
            if mask is not None:
                mask[:, 400:600] = True

            cp = carpet.Carpet(
                data=num.where(mask, 0.0, noise) if mask is not None
                else noise.copy(),
                mask=mask, deltat=0.1)

            cp.normalize(10.)
            data = cp.masked_data
            rms = num.sqrt(num.mean(data**2, axis=1))
            num.testing.assert_allclose(rms, expect, rtol=0.05)
            for sl in [slice(0, 100), slice(300, 400), slice(600, 700)]:
                rms = num.sqrt(num.mean(data[:, sl]**2, axis=1))
                num.testing.assert_allclose(rms, expect, rtol=0.15)

        cp = carpet.Carpet(data=noise.copy(), deltat=0.1)
        cp.whiten(0.5)
        amp = num.abs(num.fft.rfft(cp.data, axis=1))
        num.testing.assert_allclose(
            num.median(amp, axis=1), 1.0, rtol=0.3)

    def test_resample_band(self):
        frequencies = num.linspace(0., 10., 501)
        log_f = num.log(frequencies[1:])
        nt = 4

        def make(data, mask=None):
            return carpet.Carpet(
                data=data, mask=mask, deltat=1.,
                component_axes={'frequency': frequencies})

        # Constant: the band averages are exact, also for bands narrower
        # than the spacing of the input. Component 0 is at 0 Hz, which is
        # dropped for the logarithmic scale.
        for nf in [7, 100, 2000]:
            cp = make(num.full((frequencies.size, nt), 2.)).resample_band(
                0.05, 9., nf)
            self.assertEqual(cp.data.shape, (nf, nt))
            num.testing.assert_allclose(cp.data, 2., rtol=1e-9)

        # Linear in log frequency: the band averages are close to the value
        # at the band centre, within the resolution of the input (log
        # spacing < 0.02 above 1 Hz).
        data = num.zeros((frequencies.size, nt))
        data[1:, :] = (3. + 2. * log_f)[:, num.newaxis]
        for nf in [7, 100, 2000]:
            cp = make(data).resample_band(1., 9., nf)
            f_out = cp.component_axes['frequency']
            num.testing.assert_allclose(
                cp.data, num.repeat(
                    (3. + 2. * num.log(f_out))[:, num.newaxis], nt, axis=1),
                atol=0.04)

        # Bands outside the range of the input are NaN.
        cp = make(data).resample_band(1e-3, 20., 30)
        f_out = cp.component_axes['frequency']
        inside = num.logical_and(
            f_out > frequencies[1], f_out < frequencies[-1])
        self.assertTrue(num.all(num.isnan(cp.data[f_out < frequencies[1]])))
        self.assertTrue(num.all(num.isnan(cp.data[f_out > frequencies[-1]])))
        self.assertTrue(num.all(num.isfinite(cp.data[inside][1:-1])))

        # NaN and masked samples are left out: bands partially covered keep
        # the value of their valid part, bands without data become NaN.
        const = num.full((frequencies.size, nt), -25.)
        gaps = num.zeros(const.shape, dtype=bool)
        gaps[:100, 0] = True  # low frequencies missing
        gaps[300:303, 1] = True  # a few components missing
        gaps[:, 2] = True  # everything missing
        nan_data = const.copy()
        nan_data[gaps] = num.nan

        for cp in [make(nan_data), make(const, mask=gaps)]:
            result = cp.resample_band(0.05, 9., 40).data
            f_out = cp.resample_band(0.05, 9., 40).component_axes['frequency']
            ok = num.isfinite(result)
            num.testing.assert_allclose(result[ok], -25., rtol=1e-12)
            self.assertTrue(num.all(ok[:, 1]))
            self.assertTrue(num.all(ok[:, 3]))
            self.assertTrue(num.all(~ok[:, 2]))
            self.assertTrue(num.all(~ok[f_out < frequencies[99], 0]))
            self.assertTrue(num.all(ok[f_out > frequencies[101], 0]))

        # Zero is a valid result.
        zero = make(num.zeros((frequencies.size, nt))).resample_band(
            0., 10., 10, scale='lin')
        num.testing.assert_equal(zero.data, 0.)
