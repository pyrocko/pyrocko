
import os
import unittest
import numpy as num
import time
import tempfile
import random
from functools import wraps
from random import choice as rc
from os.path import join as pjoin
import shutil

from pyrocko import io, guts
from pyrocko.io import FileLoadError
from pyrocko.io import mseed, trace, util, suds, quakeml, io_common

from .. import common

abc = 'abcdefghijklmnopqrstuvwxyz'
op = os.path


def rn(n):
    return ''.join([random.choice(abc) for i in range(n)])


def get_random_trace(nsamples, code='12', deltat=0.01,
                     dtype=num.int32, limit=None):
    assert isinstance(nsamples, int)
    try:
        info = num.iinfo(dtype)
        data = num.random.randint(
            info.min, info.max, size=nsamples).astype(dtype)
    except ValueError:
        info = num.finfo(num.float32)
        data = num.random.uniform(
            info.min + 1., info.max - 1., size=nsamples)\
            .astype(dtype)

    if limit is not None:
        data[data < limit] = -abs(limit)
        data[data > limit] = abs(limit)

    return trace.Trace(
        code, code, code, code,
        ydata=data, deltat=deltat)


def random_traces(nsamples, code='12', deltat=0.01,
                  dtypes=(num.int8, num.int32, num.float32, num.float64),
                  limit=None):
    def decorator(func):

        @wraps(func)
        def wrapper(*args, **kwargs):
            for dtype in dtypes:
                tr = get_random_trace(nsamples, code, deltat, dtype, limit)
                func(*(args + (tr,)), **kwargs)

        return wrapper

    return decorator


def has_nptdms():
    try:
        import nptdms  # noqa
        return True
    except ImportError:
        return False


class IOTestCase(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pyrocko')

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def testWriteRead(self):
        now = time.time()
        n = 10
        deltat = 0.1

        networks = [rn(2) for i in range(5)]

        traces1 = [
            trace.Trace(
                rc(networks), rn(4), rn(2), rn(3),
                tmin=now+i*deltat*n*2,
                deltat=deltat,
                ydata=num.arange(n, dtype=num.int32),
                mtime=now)

            for i in range(3)]

        for format in ('mseed', 'sac', 'yaff', 'gse2'):
            fns = io.save(
                traces1,
                pjoin(
                    self.tmpdir,
                    '%(network)s_%(station)s_%(location)s_%(channel)s'),
                format=format)

            for fn in fns:
                assert io.detect_format(fn) == format

            traces2 = []
            for fn in fns:
                traces2.extend(io.load(fn, format='detect'))

            for tr in traces1:
                assert tr in traces2, 'failed for format %s' % format

            for fn in fns:
                os.remove(fn)

    def testYAFFLoadMissingFile(self):
        from pyrocko.io import yaff
        with self.assertRaises(FileLoadError):
            list(yaff.iload(pjoin(self.tmpdir, 'nonexistent.yaff')))

    def testYAFFExtraCode(self):
        from pyrocko.io import yaff
        from pyrocko import file as pfile

        for extra in ['', 'spec']:
            tr = trace.Trace(
                'NE', 'STA', '', 'BHZ', extra=extra, deltat=0.5,
                ydata=num.arange(10, dtype=num.int32))

            fn = pjoin(self.tmpdir, 'extra_%s.yaff' % extra)
            yaff.save([tr], fn)

            tr2, = list(yaff.iload(fn))
            assert tr2.extra == extra
            assert tr2.codes == tr.codes
            assert tr2 == tr

            # an empty extra code is not stored, files look like before
            with open(fn, 'rb') as f:
                tf = pfile.File(
                    f, type_label='YAFF', version='0000',
                    record_formats=yaff.record_formats,
                    optional_entries=yaff.optional_entries)
                keys = [key for (key, _, _) in tf.next_record().entries()]
                assert ('extra' in keys) == bool(extra)

    def testMSeedExtraCode(self):
        tr = trace.Trace(
            'NE', 'STA', '', 'BHZ', extra='spec', deltat=0.5,
            ydata=num.arange(10, dtype=num.int32))

        fn = pjoin(self.tmpdir, 'extra.mseed')
        with self.assertRaises(mseed.ExtraCodeNotSupported):
            io.save([tr], fn)

        with self.assertRaises(mseed.ExtraCodeNotSupported):
            mseed.get_bytes([tr])

        assert not os.path.exists(fn)

        tr.set_codes(extra='')
        io.save([tr], fn)
        tr2, = io.load(fn)
        assert tr2.extra == ''

    def testWriteText(self):
        networks = [rn(2) for i in range(5)]
        deltat = 0.1
        tr = trace.Trace(
            rc(networks), rn(4), rn(2), rn(3),
            tmin=time.time()+deltat,
            deltat=deltat,
            ydata=num.arange(100, dtype=num.int32),
            mtime=time.time())
        io.save(
            tr,
            pjoin(
                self.tmpdir,
                '%(network)s_%(station)s_%(location)s_%(channel)s'),
            format='text')

    def testReadEmpty(self):
        tempfn = os.path.join(self.tmpdir, 'empty')
        with open(tempfn, 'wb'):
            pass

        try:
            list(mseed.iload(tempfn))
        except FileLoadError as e:
            assert str(e).find('No SEED data detected') != -1

    def testReadSac(self):
        fpath = common.test_data_file('test1.sac')
        tr = io.load(fpath, format='sac')[0]
        assert tr.meta['cmpaz'] == 0.0
        assert tr.meta['cmpinc'] == 0.0

    def testReadSac2(self):
        fpath = common.test_data_file('test2.sac')
        tr = io.load(fpath, format='sac')[0]
        assert tr.location == ''

    def testLongCode(self):
        c = '1234567'
        tr = trace.Trace(c, c, c, c, ydata=num.zeros(10))
        try:
            io.save(tr, 'test.mseed')
        except mseed.CodeTooLong as e:
            assert isinstance(e, mseed.CodeTooLong)

    @random_traces(nsamples=1000)
    def testMSeedRecordLength(self, tr):
        for exp in range(8, 20):
            tempfn = os.path.join(self.tmpdir, 'reclen')
            io.save(tr, tempfn, record_length=2**exp)
            assert os.stat(tempfn).st_size / 2**exp % 1. == 0.
            tr2 = io.load(tempfn)[0]
            assert tr == tr2

    @random_traces(nsamples=10000, limit=2**27, dtypes=[num.int32])
    def testMSeedSTEIM(self, tr):

        fn1 = os.path.join(self.tmpdir, 'steim1')
        fn2 = os.path.join(self.tmpdir, 'steim2')
        fn3 = os.path.join(self.tmpdir, 'steimX')

        io.save(tr, fn1, steim=1)
        tr1 = io.load(fn1)[0]

        io.save(tr, fn2, steim=2)
        tr2 = io.load(fn2)[0]

        assert tr == tr1
        assert tr == tr2
        assert tr1 == tr2

        for steim in (0, 3):
            with self.assertRaises(ValueError):
                io.save(tr, fn3, steim=steim)

    def testMSeedDetect(self):
        fpath = common.test_data_file('test2.mseed')
        io.load(fpath, format='detect')

    def testMSeedBytes(self):
        from pyrocko.io.mseed import get_bytes
        c = '12'
        nsample = 100
        for exp in range(8, 20):
            record_length = 2**exp

            for dtype in (num.int32, num.float32, num.float64, num.int16):
                tr = trace.Trace(
                    c, c, c, c, ydata=num.random.randint(
                        -200, 200, size=nsample).astype(dtype))

                mseed_bytes = get_bytes(
                    [tr],
                    record_length=record_length, steim=2)

                fn = os.path.join(self.tmpdir, 'mseed_bytes')
                with open(fn, 'wb') as f:
                    f.write(mseed_bytes)

                ltr = io.load(fn, format='mseed')[0]
                num.testing.assert_equal(tr.ydata, ltr.ydata)

    def testMSeedAppend(self):
        c = '12'
        nsample = 100
        deltat = .01

        def get_ydata():
            return num.random.randint(
                -1000, 1000, size=nsample).astype(num.int32)

        tr1 = trace.Trace(
            c, c, c, c,
            ydata=get_ydata(), tmin=0., deltat=deltat)
        tr2 = trace.Trace(
            c, c, c, c,
            ydata=get_ydata(), tmin=0. + nsample*deltat, deltat=deltat)

        for tra, trb in [(tr1, tr2), (tr2, tr1)]:
            fn = os.path.join(self.tmpdir, 'mseed_append')
            io.save([tra], fn)
            io.save([trb], fn, append=True)

            trs_load = io.load(fn)

            assert len(trs_load) == 1

            tr_load = trs_load[0]

            num.testing.assert_equal(
                tr_load.ydata, num.concatenate([tr1.ydata, tr2.ydata]))

            fn = os.path.join(self.tmpdir, 'mseed_append')
            io.save([tra], fn)
            io.save([trb], fn, append=True, check_append=True)

            tr_load = io.load(fn)[0]

            num.testing.assert_equal(
                tr_load.ydata, num.concatenate([tr1.ydata, tr2.ydata]))

            with self.assertRaises(io_common.FileSaveError):
                io.save([tra], fn, append=True, check_append=True)

            with self.assertRaises(io_common.FileSaveError):
                io.save([trb], fn, append=True, check_append=True)

    def testYAFFAppend(self):
        nsample = 100
        deltat = .01
        rstate = num.random.RandomState(3)
        ydata = rstate.normal(size=2*nsample)

        def make_trace(i0, i1):
            return trace.Trace(
                'N', 'STA', '', 'Z', extra='X',
                ydata=ydata[i0:i1].copy(), tmin=i0*deltat, deltat=deltat)

        tr1 = make_trace(0, nsample)
        tr2 = make_trace(nsample, 2*nsample)

        def load(fn):
            trs = sorted(io.load(fn, format='yaff'), key=lambda tr: tr.tmin)
            assert all(tr.extra == 'X' for tr in trs)
            return trace.degapper(trs, maxgap=0, maxlap=0)

        fn = os.path.join(self.tmpdir, 'yaff_append')
        for tra, trb in [(tr1, tr2), (tr2, tr1)]:
            io.save([tra], fn, format='yaff')
            io.save([trb], fn, format='yaff', append=True, check_append=True)

            tr_load, = load(fn)
            num.testing.assert_equal(tr_load.ydata, ydata)

            for tr in (tra, trb):
                with self.assertRaises(io_common.FileSaveError):
                    io.save(
                        [tr], fn, format='yaff', append=True,
                        check_append=True)

        # Without append, existing files are overwritten or protected.
        io.save([tr1], fn, format='yaff')
        tr_load, = load(fn)
        num.testing.assert_equal(tr_load.ydata, tr1.ydata)
        with self.assertRaises(io_common.FileSaveError):
            io.save([tr2], fn, format='yaff', overwrite=False)

        # Hook refuses appending: truncate, or fail without overwrite.
        io.save(
            [tr2], fn, format='yaff', append=True, check_append=True,
            check_append_hook=lambda fn: False)
        tr_load, = load(fn)
        num.testing.assert_equal(tr_load.ydata, tr2.ydata)
        with self.assertRaises(io_common.FileSaveError):
            io.save(
                [tr1], fn, format='yaff', append=True, check_append=True,
                check_append_hook=lambda fn: False, overwrite=False)

        # Merge overlapping data.
        io.save([tr1], fn, format='yaff')
        io.save(
            [make_trace(nsample // 2, 2*nsample)], fn, format='yaff',
            append=True, check_append=True, check_append_merge=True)
        tr_load, = load(fn)
        num.testing.assert_equal(tr_load.ydata, ydata)

    def testMSeedOffset(self):
        from pyrocko.io.mseed import iload
        c = '12'
        nsample = 500
        deltat = .01

        def get_ydata():
            return num.random.randint(
                0, 1000, size=nsample).astype(num.int32)

        tr1 = trace.Trace(
            c, c, c, c,
            ydata=get_ydata(), tmin=0., deltat=deltat)

        fn = os.path.join(self.tmpdir, 'mseed_offset')
        io.save([tr1], fn, record_length=512)

        trs = tuple(iload(fn, offset=0, segment_size=512))

        trs_nsamples = sum(tr.ydata.size for tr in trs)
        assert nsample == trs_nsamples
        assert len(trs) == os.path.getsize(fn) // 512

        trs = [tr for tr in iload(
                fn,
                offset=512,
                segment_size=512,
                nsegments=1)]
        assert len(trs) == 1
        assert trs[0].tmin != 0.

    def testMSeedWindow(self):
        from pyrocko.io.mseed import iload

        c = '12'
        deltat = .01
        length_seconds = 60.0 * 5.0
        nsamples = int(length_seconds / deltat)

        def get_ydata():
            return num.random.randint(
                0, 1000, size=nsamples).astype(num.int32)

        tr1 = trace.Trace(
            c, c, c, c,
            ydata=get_ydata(), tmin=0., deltat=deltat)

        fn = os.path.join(self.tmpdir, 'mseed_window_read')
        io.save([tr1], fn, record_length=512)

        trs = tuple(iload(fn))

        trs_nsamples = sum(tr.ydata.size for tr in trs)
        assert nsamples == trs_nsamples

        load_from = 60.0
        length = 120.0
        trs = list(iload(
                fn,
                tmin=load_from,
                tmax=load_from + length))

        assert len(trs) == 1
        assert trs[0].tmin == load_from
        assert trs[0].tmax == load_from + length - trs[0].deltat

    def testReadSEGY(self):
        fpath = common.test_data_file('test2.segy')
        i = 0
        for tr in io.load(fpath, format='segy'):
            assert tr.meta['orfield_num'] == 1111
            i += 1

        assert i == 24

    def testReadGSE1(self):
        fpath = common.test_data_file('test1.gse1')
        i = 0
        for tr in io.load(fpath, format='detect'):
            i += 1

        assert i == 19

    def testReadSUDS(self):
        fpath = common.test_data_file('test.suds')
        i = 0
        for tr in io.load(fpath, format='detect'):
            assert all(isinstance(code, str) for code in tr.nslc_id)
            i += 1

        assert i == 251

        stations = suds.load_stations(fpath)

        assert len(stations) == 91

    def testReadCSS(self):
        wfpath = common.test_data_file('test_css1.w')  # noqa
        fpath = common.test_data_file('test_css.wfdisc')
        i = 0
        for tr in io.load(fpath, format='css'):
            i += 1

        assert i == 1

    def testReadSeisan(self):
        fpath = common.test_data_file('test.seisan_waveform')
        i = 0
        for tr in io.load(fpath, format='seisan'):
            i += 1

        assert i == 39

    def testReadKan(self):
        fpath = common.test_data_file('01.kan')
        i = 0
        for tr in io.load(fpath, format='kan'):
            i += 1

        assert i == 1

    def testReadGcf(self):
        fpath = common.test_data_file('test.gcf')

        i = 0
        for tr in io.load(fpath, format='gcf'):
            i += 1

        assert i == 1

    def testReadQuakeML(self):

        fpath = common.test_data_file('test.quakeml')
        qml = quakeml.QuakeML.load_xml(filename=fpath)
        events = qml.get_pyrocko_events()
        assert len(events) == 1
        e = events[0]
        assert e.lon == -116.9945
        assert e.lat == 33.986
        assert e.depth == 17300
        assert e.time == util.stt('1999-04-02 17:05:10.500')

        fpath = common.test_data_file('example-catalog.xml')
        qml = quakeml.QuakeML.load_xml(filename=fpath)
        events = qml.get_pyrocko_events()
        assert len(events) == 2
        assert events[0].moment_tensor is not None

        s = qml.dump_xml(ns_ignore=True)
        qml2 = quakeml.QuakeML.load_xml(string=s)
        qml3 = guts.load_xml(string=s)
        assert qml2.dump_xml() == qml3.dump_xml()

    def testReadQuakeMLCreationInfo(self):
        def load(fn):
            fpath = common.test_data_file(fn)
            return quakeml.QuakeML.load_xml(
                filename=fpath).get_pyrocko_events()

        # only event-level creation info
        (e,) = load('test.quakeml')
        assert e.name == 'quakeml:ci.anss.org/event/09082344'
        assert e.extras['catalog_origin_id'] \
            == 'quakeml:ci.anss.org/origin/09082344'
        assert e.extras['catalog_time_modified'] \
            == util.stt('2013-03-05 19:04:21.285')
        assert e.extras['catalog_version'] == '2'

        # event created earlier than origin, focal mechanism latest
        e = load('example-catalog.xml')[0]
        assert e.extras['catalog_time_modified'] \
            >= util.stt('2017-10-27 09:06:38')
        assert e.extras['catalog_version'] == '100'

        # origin version preferred over event
        (e,) = load('usgs.quakeml')
        assert e.extras['catalog_time_modified'] \
            >= util.stt('2018-02-14 03:37:36')
        assert e.extras['catalog_version'] == '75'

        # no creation times at all
        (e,) = load('isc.quakeml')
        assert 'catalog_time_modified' not in e.extras
        assert 'catalog_version' not in e.extras

    def testReadQuakeML2(self):
        for fn in ['usgs.quakeml', 'isc.quakeml']:
            fpath = common.test_data_file(fn)
            qml = quakeml.QuakeML.load_xml(filename=fpath)
            s = qml.dump_xml()

            qml2 = quakeml.QuakeML.load_xml(string=s)
            s2 = qml2.dump_xml()
            assert len(s) == len(s2)

    def testReadStationXML(self):
        from pyrocko.io import stationxml  # noqa

        fpath = common.test_data_file('test1.stationxml')
        sx = guts.load_xml(filename=fpath)
        s = sx.dump_xml(ns_ignore=True)
        sx2 = guts.load_xml(string=s)
        assert sx.dump_xml() == sx2.dump_xml()

    def testReadTDMSiDAS(self):
        from pyrocko.io import tdms_idas
        fpath = common.test_data_file('test_idas.tdms')

        traces = io.load(fpath, format='tdms_idas')
        tdms = tdms_idas.TdmsReader(fpath)

        assert len(traces) == tdms.n_channels
        assert traces[0].deltat == 1./1000
        for tr in traces:
            assert tr.ydata is not None
            assert tr.ydata.size == tdms.channel_length
            assert tr.ydata.data.contiguous

        traces = io.load(fpath, format='tdms_idas', getdata=False)
        assert len(traces) == tdms.n_channels
        assert traces[0].deltat == 1./1000
        for tr in traces:
            assert tr.ydata is None

    def testReadTDMSNative(self):
        from pyrocko.io import tdms_idas
        fpath = common.test_data_file('test_idas.tdms')

        tdms = tdms_idas.TdmsReader(fpath)
        tdms.get_properties()
        data = tdms.get_data()
        assert data.size > 0


if __name__ == '__main__':
    util.setup_logging('test_io', 'warning')
    unittest.main()
