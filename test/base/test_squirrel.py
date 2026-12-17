
import sys
import gc
import time
import math
import warnings
import os
import copy
import pickle
import unittest
import tempfile
import shutil
import os.path as op
import logging
from collections import defaultdict

import numpy as num

from .. import common
from pyrocko import squirrel, util, pile, io, trace, model as pmodel
from pyrocko.squirrel import database as dbm
from pyrocko import progress
from pyrocko.parimap import parimap
from pyrocko.client import fdsn
try:
    from StringIO import StringIO
except ImportError:
    from io import StringIO


progress.g_force_viewer_off = True
fdsn.g_timeout = 40.


logger = logging.getLogger('test_squirrel.py')


class SquirrelTestCase(unittest.TestCase):
    tempdirs = []

    test_files = [
        ('test1.mseed', 'mseed'),
        ('test2.mseed', 'mseed'),
        ('test1.sac', 'sac'),
        ('test1.stationxml', 'stationxml'),
        ('test2.stationxml', 'stationxml'),
        ('test1.stations', 'pyrocko_stations'),
        ('test1.cube', 'datacube'),
        ('events2.txt', 'pyrocko_events')]

    @classmethod
    def setUpClass(cls):
        cls.tempdirs.append(tempfile.mkdtemp())
        cls.tempdir = cls.tempdirs[0]

    @classmethod
    def tearDownClass(cls):
        for d in cls.tempdirs:
            if os.path.exists(d):
                shutil.rmtree(d)

    def test_nslce_codes(self):

        C = squirrel.CodesNSLCE

        for invalid in [
                '', 'sta', 'net.sta', 'net.sta.loc',
                'net.sta.loc.cha.ext.ext']:

            with self.assertRaises(squirrel.CodesError):
                C(invalid)

        for invalid in [
                ('n.n', 's', 'l', 'c'),
                ('n.n', 's', 'l', 'c', 'e')]:

            with self.assertRaises(squirrel.CodesError):
                C(*invalid)

        for valid in [
                'net.sta.loc.cha.',
                '....',
                'net.sta.loc.cha.ext']:

            c = C(valid)
            assert (c.network, c.station, c.location, c.channel, c.extra) \
                == c.as_tuple()

            assert str(c) == valid
            assert C(valid) is C(*c.as_tuple())
            assert C(valid) == C(*c.as_tuple())
            assert C(valid) is C(**c.as_dict())
            assert C(valid) == C(**c.as_dict())
            d1 = c.replace(station='sta2')
            d2 = C(c.network, 'sta2', c.location, c.channel, c.extra)
            assert d1 is d2
            assert d1 == d2
            assert d1 is copy.deepcopy(d2)
            assert d1 is copy.copy(d2)
            assert d1 is pickle.loads(pickle.dumps(d2))

        sta = squirrel.Channel(
            codes='net.sta.loc.cha',
            lat=11.,
            lon=12.,
            depth=1000.)

        assert sta.codes is C('net.sta.loc.cha')

    def test_codes_guess(self):
        from pyrocko.squirrel.model import codes_patterns_for_kind, CHANNEL

        C = squirrel.CodesNSLCE
        available = [
            C('GR.GRA1..BHZ.'), C('GR.GRA2..BHZ.'), C('GR.GRA1..BHZ.MS')]

        def match(s):
            patterns = codes_patterns_for_kind(
                CHANNEL, squirrel.to_codes_guess(s))
            return [
                str(codes) for codes in available
                if any(codes.matches(pattern) for pattern in patterns)]

        assert match('GRA1') == ['GR.GRA1..BHZ.', 'GR.GRA1..BHZ.MS']
        assert match('GR.GRA1') == ['GR.GRA1..BHZ.', 'GR.GRA1..BHZ.MS']
        assert match('GR.GRA1.') == ['GR.GRA1..BHZ.', 'GR.GRA1..BHZ.MS']
        assert match('GR.GRA1..BHZ') == ['GR.GRA1..BHZ.']
        assert match('GR.GRA1..BHZ.*') == [
            'GR.GRA1..BHZ.', 'GR.GRA1..BHZ.MS']

        assert squirrel.to_codes_guess('cat') == squirrel.CodesX('cat')
        assert C(squirrel.CodesX('')) == C('*.*.*.*.*')

    def test_hint_codes_patterns_extra(self):
        from pyrocko.squirrel.tool.common import hint_codes_patterns_extra

        C = squirrel.CodesNSLCE

        class Source:
            def get_codes(self):
                return [C('GR.GRA1..BHZ.MS'), squirrel.CodesX('cat')]

        def hints(s):
            with self.assertLogs('psq.tool.common', 'WARNING') as cm:
                hint_codes_patterns_extra(
                    Source(), [squirrel.to_codes_guess(s)])
                logging.getLogger('psq.tool.common').warning('end')

            return cm.output[:-1]

        assert len(hints('GR.GRA1..BHZ')) == 1
        assert hints('GR.GRA1..BHZ.*') == []
        assert hints('GR.GRA1') == []
        assert hints('XX.GRA1..BHZ') == []

    def test_detect(self):
        for (fn, format) in SquirrelTestCase.test_files:
            fpath = common.test_data_file(fn)
            self.assertEqual(format, squirrel.detect_format(fpath))

        fpath = op.join(self.tempdir, 'emptyfile')
        with open(fpath, 'wb'):
            pass

        with self.assertRaises(squirrel.FormatDetectionFailed):
            squirrel.detect_format(fpath)

        with self.assertRaises(squirrel.FormatDetectionFailed):
            squirrel.detect_format('nonexist')

    def test_misc_waveform_formats(self):
        from pyrocko import io

        for fn, format, detectable in [
                ('01.kan', 'kan', False),
                ('test2.segy', 'segy', False),
                ('test.seisan_waveform', 'seisan', False),
                ('test.seisan_waveform', 'seisan.l', False),
                ('test1.gse1', 'gse1', True),
                ('test.norsar.gse2', 'gse2', True),
                ('test.gcf', 'gcf', False),
                ('test.suds', 'suds', True),
                ('test_css.wfdisc', 'css', False)]:

            fpath = common.test_data_file(fn)
            if fn == 'test_css.wfdisc':
                common.test_data_file('test_css1.w')

            def summary(traces):
                return sorted(
                    (tr.codes, tr.tmin, tr.tmax, tr.deltat, tr.ydata.size)
                    for tr in traces)

            expect = summary(io.load(fpath, format=format))

            formats = [format]
            if detectable:
                formats.append('detect')
                assert squirrel.detect_format(fpath) == format

            for format_add in formats:
                sq = squirrel.Squirrel(database=squirrel.Database())
                sq.add(fpath, format=format_add)
                trs = sq.get_waveforms(uncut=True)
                assert summary(trs) == expect, (fn, format_add)

        # Errors from the readers do not abort adding further files.
        fpath = op.join(self.tempdir, 'broken.kan')
        with open(fpath, 'wb') as f:
            f.write(b'not a kan file')

        sq = squirrel.Squirrel(database=squirrel.Database())
        sq.add([fpath, common.test_data_file('01.kan')], format='kan')
        assert len(sq.get_waveforms(uncut=True)) == 1

    def test_load(self):
        ii = 0
        for (fn, format) in SquirrelTestCase.test_files:
            fpath = common.test_data_file(fn)
            for nut in squirrel.iload(fpath, content=[]):
                ii += 1

        assert ii == 425

        ii = 0
        database = squirrel.Database()
        for (fn, _) in SquirrelTestCase.test_files:
            fpath = common.test_data_file(fn)
            for nut in squirrel.iload(fpath, content=[], database=database):
                ii += 1

        assert ii == 425

        ii = 0
        for (fn, _) in SquirrelTestCase.test_files:
            fpath = common.test_data_file(fn)
            for nut in squirrel.iload(fpath, content=[], database=database):
                ii += 1

        ii = 0
        for (fn, _) in SquirrelTestCase.test_files:
            fpath = common.test_data_file(fn)
            for nut in squirrel.iload(fpath, database=database):
                ii += 1

        assert ii == 425

        fpaths = [
            common.test_data_file(fn)
            for (fn, _) in SquirrelTestCase.test_files]

        ii = 0
        for nut in squirrel.iload(fpaths, content=[], database=database):
            ii += 1

        assert ii == 425

        fpath = op.join(self.tempdir, 'emptyfile')
        with open(fpath, 'wb'):
            pass

        ii = 0
        for nut in squirrel.iload(fpath):
            ii += 1

        assert ii == 0

        with self.assertRaises(squirrel.UnknownFormat):
            for nut in squirrel.iload(fpath, format='nonexist'):
                pass

    def test_squirrel(self):
        db_path = os.path.join(self.tempdir, 'test.squirrel')
        self.addCleanup(dbm.close_database, dbm.get_database(db_path))
        for kinds in [None, 'waveform', ['station', 'channel']]:
            for persistent in [None, 'my_selection1', 'my_selection2']:
                sq = squirrel.Squirrel(database=db_path, persistent=persistent)
                for (fn, format) in SquirrelTestCase.test_files[:]:
                    fpath = common.test_data_file(fn)
                    sq.add(fpath, kinds=kinds)

                sq.get_stats()
                if kinds is not None:
                    if isinstance(kinds, str):
                        kinds_ = [kinds]
                    else:
                        kinds_ = kinds

                    for k in sq.get_kinds():
                        assert k in kinds_

                all_codes = set()
                for k in sq.get_kinds():
                    for codes in sq.get_codes(k):
                        all_codes.add(codes)

                assert all_codes == set(sq.get_codes())

                all_kinds = set()
                for c in sq.get_codes():
                    for kind in sq.get_kinds(c):
                        all_kinds.add(kind)

                assert all_kinds == set(sq.get_kinds())

                counts = sq.get_counts()
                for k in counts:
                    assert set(counts[k]) == set(sq.get_counts(k))

                db = sq.get_database()
                counts = db.get_counts()
                for k in counts:
                    assert set(counts[k]) == set(db.get_counts(k))

                if persistent is not None:
                    sq._delete()
                else:
                    del sq

    def test_dig_undig(self):
        nuts = []
        for path in 'abcde':
            path = 'virtual:' + path
            for file_element in range(2):
                nuts.append(squirrel.Nut(
                    file_path=path,
                    file_format='test',
                    file_segment=0,
                    file_element=file_element,
                    kind_id=squirrel.to_kind_id('undefined')))

        database = squirrel.Database()
        database.dig(nuts)

        data = defaultdict(list)
        for path in 'abcde':
            path = 'virtual:' + path
            nuts2 = database.undig(path)
            for nut in nuts2:
                data[nut.file_path].append(nut.file_element)

        for path in 'abcde':
            path = 'virtual:' + path
            self.assertEqual([0, 1], sorted(data[path]))

        data = defaultdict(list)
        for path in 'ac':
            path = 'virtual:' + path
            nuts2 = database.undig(path)
            for nut in nuts2:
                data[nut.file_path].append(nut.file_element)

        for path in 'ac':
            path = 'virtual:' + path
            self.assertEqual([0, 1], sorted(data[path]))

        data = defaultdict(list)
        for fn, nuts3 in database.undig_all():
            for nut in nuts3:
                data[nut.file_path].append(nut.file_element)

        for path in 'abcde':
            path = 'virtual:' + path
            self.assertEqual([0, 1], sorted(data[path]))

    def test_add_update(self):

        tempdir = os.path.join(self.tempdir, 'test_add_update')

        def make_files(vers):
            trs = [
                trace.Trace(
                    station='%02i' % i,
                    tmin=float(vers),
                    deltat=1.0,
                    ydata=num.array([vers, vers], dtype=num.int32))
                for i in range(2)]

            return io.save(trs, op.join(tempdir, 'traces_%(station)s.mseed'))

        try:
            database = squirrel.Database(log_statements=True)

            sq = squirrel.Squirrel(database=database)

            assert sq.get_nfiles() == 0
            assert sq.get_nnuts() == 0
            assert sq.get_total_size() == 0

            fns = make_files(0)
            sq.add(fns)
            assert sq.get_nfiles() == 2
            assert sq.get_nnuts() == 2
            sq.add(fns)
            assert sq.get_nfiles() == 2
            assert sq.get_nnuts() == 2

            assert sq.get_time_span() == (0., 2.)

            f = StringIO()
            sq.print_tables(stream=f)
            database.print_tables(stream=f)

            time.sleep(1.1)  # make sure modification time is different
            fns = make_files(1)
            sq.add(fns, check=False)
            assert sq.get_nfiles() == 2
            assert sq.get_nnuts() == 2

            assert sorted(sq.get_codes()) == [
                ('', '00', '', '', ''), ('', '01', '', '', '')]
            assert list(sq.iter_kinds()) == ['waveform']

            assert len(sq.get_nuts('waveform', tmin=-10., tmax=10.)) == 2
            assert len(sq.get_nuts('waveform', tmin=-1., tmax=0.)) == 0
            assert len(sq.get_nuts('waveform', tmin=0., tmax=1.)) == 2
            assert len(sq.get_nuts('waveform', tmin=1., tmax=2.)) == 2
            assert len(sq.get_nuts('waveform', tmin=2., tmax=3.)) == 0
            assert len(sq.get_nuts('waveform', tmin=-1., tmax=0.5)) == 2
            assert len(sq.get_nuts('waveform', tmin=0.5, tmax=1.5)) == 2
            assert len(sq.get_nuts('waveform', tmin=0.2, tmax=0.7)) == 2

            sq.add(fns, check=True)
            assert sq.get_nfiles() == 2
            assert sq.get_nnuts() == 2

            assert sorted(sq.get_codes()) == [
                ('', '00', '', '', ''), ('', '01', '', '', '')]
            assert list(sq.iter_kinds()) == ['waveform']

            assert len(sq.get_nuts('waveform', tmin=0., tmax=1.)) == 0
            assert len(sq.get_nuts('waveform', tmin=1., tmax=2.)) == 2
            assert len(sq.get_nuts('waveform', tmin=2., tmax=3.)) == 2
            assert len(sq.get_nuts('waveform', tmin=3., tmax=4.)) == 0

            shutil.rmtree(tempdir)

            sq.add(fns, check=True)
            assert sq.get_nfiles() == 2
            assert sq.get_nnuts() == 0

            assert list(sq.iter_codes()) == []
            assert list(sq.iter_kinds()) == []

            assert len(sq.get_nuts('waveform', tmin=-10., tmax=10.)) == 0

            time.sleep(1.1)  # make sure modification time is different
            fns = make_files(2)
            sq.add(fns)
            assert sq.get_nfiles() == 2
            assert sq.get_nnuts() == 2

            time.sleep(1.1)  # make sure modification time is different
            fns = make_files(3)
            assert len(sq.get_nuts('waveform', tmin=1., tmax=2.)) == 0
            assert len(sq.get_nuts('waveform', tmin=2., tmax=3.)) == 2
            assert len(sq.get_nuts('waveform', tmin=3., tmax=4.)) == 2
            assert len(sq.get_nuts('waveform', tmin=4., tmax=5.)) == 0
            sq.reload()
            assert len(sq.get_nuts('waveform', tmin=2., tmax=3.)) == 0
            assert len(sq.get_nuts('waveform', tmin=3., tmax=4.)) == 2
            assert len(sq.get_nuts('waveform', tmin=4., tmax=5.)) == 2
            assert len(sq.get_nuts('waveform', tmin=5., tmax=6.)) == 0

            time.sleep(1.1)  # make sure modification time is different
            fns = make_files(4)
            # late detection
            for tr in sq.get_waveforms():
                assert abs(tr.tmin - 4.) < 1e-6

            for nut in sq.get_nuts('waveform'):
                assert abs(nut.tmin - 4.) < 1e-6

            sq.remove(fns)
            assert sq.get_nfiles() == 0
            assert sq.get_nnuts() == 0

        finally:
            shutil.rmtree(tempdir)

    def test_chop_suey(self):
        tmin_t = util.stt('2000-01-01 00:00:00')
        tmin_e = util.stt('2001-01-01 00:00:00')

        nt = 3
        nf = 10
        deltat = 0.5

        ne = 2

        all_nuts = []
        for it in range(nt):
            path = 'virtual:test_chop_suey_%i' % it
            tmin = tmin_t + (it*nf) * deltat
            tmax = tmin_t + ((it+1)*nf) * deltat
            tmin_seconds, tmin_offset = squirrel.model.tsplit(tmin)
            tmax_seconds, tmax_offset = squirrel.model.tsplit(tmax)
            all_nuts.append(squirrel.Nut(
                file_path=path,
                file_format='virtual',
                tmin_seconds=tmin_seconds,
                tmin_offset=tmin_offset,
                tmax_seconds=tmax_seconds,
                tmax_offset=tmax_offset,
                deltat=deltat,
                kind_id=squirrel.to_kind_id('undefined')))

        for ie in range(ne):
            path = 'virtual:test_chop_suey_%i' % (nt+ie)
            tmin = tmax = tmin_e + nt*nf*deltat + ie*deltat
            tmin_seconds, tmin_offset = squirrel.model.tsplit(tmin)
            tmax_seconds, tmax_offset = squirrel.model.tsplit(tmax)
            all_nuts.append(squirrel.Nut(
                file_path=path,
                file_format='virtual',
                tmin_seconds=tmin_seconds,
                tmin_offset=tmin_offset,
                tmax_seconds=tmax_seconds,
                tmax_offset=tmax_offset,
                kind_id=squirrel.to_kind_id('undefined')))

        squirrel.io.backends.virtual.add_nuts(all_nuts)
        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)

        sq.add(
            ('virtual:test_chop_suey_%i' % it for it in range(nt+ne)),
            check=False)

        for it in range(-1, nt+1):
            tmin = tmin_t + (it*nf) * deltat
            tmax = tmin_t + ((it+1)*nf) * deltat
            # open - open
            assert len(sq.get_nuts(tmin=tmin, tmax=tmax)) == int(0 <= it < nt)
            # closed - open
            assert len(sq.get_nuts(tmin=tmin, tmax=tmin)) == int(0 <= it < nt)

        for ie in range(-1, ne+1):
            tmin = tmin_e + nt*nf*deltat + ie*deltat
            tmax = tmin_e + nt*nf*deltat + (ie+1)*deltat
            # open - closed
            assert len(sq.get_nuts(tmin=tmin, tmax=tmax)) == int(0 <= ie < ne)
            # closed - closed
            assert len(sq.get_nuts(tmin=tmin, tmax=tmin)) == int(0 <= ie < ne)

    def test_chop(self):
        self.run_chop()

    def benchmark_chop(self):
        bench = self.run_chop(100000, ne=10)
        print(bench)

    def run_chop(self, nt=100, ne=10):

        tmin_g = util.stt('2000-01-01 00:00:00')
        tmax_g = util.stt('2020-01-01 00:00:00')

        txs = num.sort(num.random.uniform(tmin_g, tmax_g, nt+1))
        txs[0] = tmin_g
        txs[-1] = tmax_g

        kind = 'undefined'

        all_nuts = []
        for it in range(nt):
            path = 'virtual:test_chop_%i' % it
            tmin = txs[it]
            tmax = txs[it+1] - 10.
            tmin_seconds, tmin_offset = squirrel.model.tsplit(tmin)
            tmax_seconds, tmax_offset = squirrel.model.tsplit(tmax)
            for file_element in range(ne):
                all_nuts.append(squirrel.Nut(
                    file_path=path,
                    file_format='virtual',
                    file_segment=0,
                    file_element=file_element,
                    codes=squirrel.CodesX('c%02i' % file_element),
                    tmin_seconds=tmin_seconds,
                    tmin_offset=tmin_offset,
                    tmax_seconds=tmax_seconds,
                    tmax_offset=tmax_offset,
                    deltat=[0.5, 1.0][file_element % 2],
                    kind_id=squirrel.to_kind_id(kind)))

        squirrel.io.backends.virtual.add_nuts(all_nuts)

        db_file_path = os.path.join(self.tempdir, 'squirrel_benchmark_chop.db')
        if os.path.exists(db_file_path):
            os.unlink(db_file_path)

        filldb = not os.path.exists(db_file_path)

        database = squirrel.Database(db_file_path)
        self.addCleanup(dbm.close_database, database)

        bench = common.Benchmark('test_chop (%i x %i)' % (nt, ne))

        if filldb:
            with bench.run('init db'):
                database.dig(all_nuts)

        with bench.run('undig all'):
            it = 0
            for fn, nuts in database.undig_all():
                it += 1

            assert it == nt

        with bench.run('add to squirrel'):
            sq = squirrel.Squirrel(database=database)
            sq.add(
                ('virtual:test_chop_%i' % it for it in range(nt)),
                check=False)

        with bench.run('get time span'):
            tmin, tmax = sq.get_time_span()

        with bench.run('get codes'):
            for codes in sq.iter_codes():
                pass

        with bench.run('get total size'):
            sq.get_total_size()

        expect = []
        nwin = 100
        tinc = 24 * 3600.

        with bench.run('undig span naiv'):
            for iwin in range(nwin):
                tmin = tmin_g + iwin * tinc
                tmax = tmin_g + (iwin+1) * tinc

                expect.append(
                    len(list(sq.iter_nuts(
                        kind, tmin=tmin, tmax=tmax, naiv=True))))
                assert expect[-1] >= 10

        with bench.run('undig span'):
            for iwin in range(nwin):
                tmin = tmin_g + iwin * tinc
                tmax = tmin_g + (iwin+1) * tinc

                assert len(sq.get_nuts(
                    kind, tmin=tmin, tmax=tmax)) == expect[iwin]

        with bench.run('get deltat span'):
            assert sq.get_deltat_span(kind) == (0.5, 1.0)

        with bench.run('get coverage'):
            for codes in sq.get_codes():
                sq.get_coverage(kind, None, None, codes, limit=10)

        sq._conn.execute(sq._sql('DROP INDEX %(db)s.%(coverage)s_time'))
        with bench.run('get coverage (no index)'):
            for codes in sq.get_codes():
                sq.get_coverage(kind, None, None, codes, limit=10)

        return bench

    def test_coverage(self):

        def val_at(ref, t):
            cr_last = 0
            for tr, cr in ref:
                if t < tr:
                    return cr_last

                cr_last = cr

            return cr_last

        def assert_coverage_equal(ref, part):
            for tp, cp in part:
                assert val_at(ref, tp) == cp

        def iter_qtranges():
            for qtmin in [None, -1., 0., 1., 5., 10., 15., 20., 25., 30.]:
                for qtmax in [None, -1., 0., 1., 5., 10., 15., 20., 25., 30.]:
                    if None in (qtmin, qtmax) or qtmin <= qtmax:
                        yield qtmin, qtmax

        tempdir = os.path.join(self.tempdir, 'test_coverage')
        try:
            for deci in [1, 2]:
                nsamples = 1000
                trs = []
                for sta, tmin1, tmin2 in [
                            ('a', 0.0, 0.0),
                            ('b', 0.0, 5.0),
                            ('c', 0.0, 10.0),
                            ('d', 0.0, 15.0)]:

                    tr1 = trace.Trace(
                        station=sta,
                        tmin=tmin1,
                        deltat=0.01,
                        ydata=num.zeros(nsamples, dtype=num.int32))

                    tr2 = trace.Trace(
                        station=sta,
                        tmin=tmin2,
                        deltat=0.01*deci,
                        ydata=num.zeros(nsamples//deci, dtype=num.int32))

                    trs.append(tr1)
                    trs.append(tr2)

                fns = io.save(
                    trs,
                    op.join(tempdir, 'data.mseed'),
                    check_overlaps=False)

                database = squirrel.Database()
                sq = squirrel.Squirrel(database=database)
                sq.add(fns)
                changes_ref = {}
                for qtmin, qtmax in iter_qtranges():

                    coverages = sq.get_coverage(
                        'waveform', tmin=qtmin, tmax=qtmax)

                    if deci == 1:
                        assert len(coverages) == 4

                    if deci == 2:
                        assert len(coverages) == 8

                    for coverage in coverages:
                        k = coverage.codes, coverage.deltat
                        changes = coverage.changes
                        if k not in changes_ref:
                            changes_ref[k] = changes
                        else:
                            assert_coverage_equal(changes_ref[k], changes)

                # sq.snuffle()

        finally:
            shutil.rmtree(tempdir)

    def test_long_cover(self):

        tmin = util.str_to_time('2021-01-01 00:00:00')

        d = 24*60*60.
        deltat = 1./200.
        n = int(round(d / deltat))
        tempdir = os.path.join(self.tempdir, 'test_long_coverage')

        for iday in range(3):
            ydata = num.random.randint(-2**31, 2**31-1, n, dtype=num.int32)
            tr = trace.Trace(
                '', 'STA', '', 'HHZ',
                tmin=tmin + iday * d,
                deltat=deltat,
                ydata=ydata)

            io.save(tr, os.path.join(tempdir, 'data-%03i.mseed' % iday))

        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        sq.add(tempdir)

        assert 2 == len(
            sq.get_coverage(
                'waveform', tmin, tmin + 3*d)[0].changes)

    def test_loading(self):
        self.run_loading()

    def benchmark_loading(self):
        bench = self.run_loading(hours=24, with_pile=False)
        print(bench)

    def run_loading(self, with_pile=False, hours=1):
        dir = op.join(self.tempdir, 'testdataset_d_%i' % hours)

        if not os.path.exists(dir):
            common.make_dataset(dir, tinc=36., tlen=hours*common.H)

        fns = sorted(util.select_files([dir], show_progress=False))

        bench = common.Benchmark('test_loading (%i files)' % len(fns))
        if with_pile:
            cachedirname = tempfile.mkdtemp('testcache', dir=self.tempdir)

            with bench.run('pile, initial scan'):
                pile.make_pile(
                    fns, fileformat='detect', cachedirname=cachedirname,
                    show_progress=False)

            with bench.run('pile, rescan'):
                pile.make_pile(
                    fns, fileformat='detect', cachedirname=cachedirname,
                    show_progress=False)

            shutil.rmtree(cachedirname)

        with bench.run('plain load baseline'):
            ii = 0
            for fn in fns:
                for tr in io.load(fn, getdata=False):
                    ii += 1

        with bench.run('iload, without db'):
            ii = 0
            for nut in squirrel.iload(fns, content=[]):
                ii += 1

            assert ii == len(fns)

        db_file_path = op.join(self.tempdir, 'db.squirrel')
        if os.path.exists(db_file_path):
            os.unlink(db_file_path)
        database = squirrel.Database(db_file_path)
        self.addCleanup(dbm.close_database, database)
        s = database.get_stats()
        assert s.nfiles == 0
        assert s.nnuts == 0
        assert s.kinds == []

        with bench.run('iload, with db'):
            ii = 0
            for nut in squirrel.iload(fns, content=[], database=database):
                ii += 1

            assert ii == len(fns)

        with bench.run('iload, rescan'):
            ii = 0
            for nut in squirrel.iload(fns, content=[], database=database):
                ii += 1

            assert ii == len(fns)

        with bench.run('iload, rescan, no mtime check'):
            ii = 0
            for nut in squirrel.iload(fns, content=[], database=database,
                                      check=False):
                ii += 1

            assert ii == len(fns)

        sel = database.new_selection(fns)

        with bench.run('iload, skip unchanged, files are new'):
            ii = 0
            for nut in squirrel.iload(sel, content=[],
                                      skip_unchanged=True, check=True):
                ii += 1

            assert ii == len(fns)

        sel._set_file_states_known()

        with bench.run('iload, skip unchanged, files are known and unchanged'):
            ii = 0
            for nut in squirrel.iload(sel, content=[],
                                      skip_unchanged=True, check=True):
                ii += 1

            assert ii == 0

        with bench.run('iload, skip unchanged (no check), '
                       'files are known and unchanged'):
            ii = 0
            for nut in squirrel.iload(sel, content=[],
                                      skip_unchanged=True, check=False):
                ii += 1

            assert ii == 0

        del sel

        with bench.run('undig'):
            ii = 0
            for fn, nuts in database.undig_many(fns):
                ii += 1

            assert ii == len(fns)

        with bench.run('stats'):
            s = database.get_stats()
            assert s.nfiles == len(fns)
            assert s.nnuts == len(fns)
            assert s.kinds == ['waveform']
            for kind in s.kinds:
                for codes in s.codes:
                    assert s.counts[kind][codes] == len(fns) // 30

        with bench.run('add to squirrel'):
            sq = squirrel.Squirrel(database=database)
            sq.add(fns)

        with bench.run('stats'):
            s = sq.get_stats()
            assert s.nfiles == len(fns)
            assert s.nnuts == len(fns)
            assert s.kinds == ['waveform']
            for kind in s.kinds:
                for codes in s.codes:
                    assert s.counts[kind][codes] == len(fns) // 30

        with bench.run('get deltat span'):
            sq.get_deltat_span('waveform')

        return bench

    def test_sub_squirrel(self):

        try:
            tempdir = os.path.join(self.tempdir, 'test_sub_squirrel')

            def make_files(vers, name):
                tr = trace.Trace(
                    tmin=float(vers),
                    deltat=1.0,
                    ydata=num.array([vers, vers], dtype=num.int32))

                return io.save(tr, op.join(tempdir, '%s.mseed' % name))

            database = squirrel.Database()
            sq = squirrel.Squirrel(database=database)

            fns1 = make_files(0, '1')
            fns2 = make_files(0, '2')
            fns3 = make_files(0, '3')

            sq.add(fns1)

            sq2 = squirrel.Squirrel(database=sq.get_database())
            sq2.add(fns2)
            del sq2

            sq.add(fns3)

        finally:
            shutil.rmtree(tempdir)

    @common.require_internet
    def test_fdsn_source(self):
        tmin = util.str_to_time('2018-01-01 00:00:00')
        tmax = util.str_to_time('2018-01-01 02:00:00')
        database = squirrel.Database()
        try:
            sq = squirrel.Squirrel(database=database)
            tempdir = os.path.join(self.tempdir, 'test_fdsn_source')
            sq.add_fdsn(
                'geofon',
                dict(
                    network='GE',
                    station='EIL,BOAB,PUL',
                    channel='LH?'),
                cache_path=tempdir)

            sq.update(tmin=tmin, tmax=tmax)

            assert len(sq.get_stations()) == 3
            assert len(sq.get_channels()) == 9

            sq.update_waveform_promises(tmin=tmin, tmax=tmax)
            for trs in sq.pile.chopper(
                    tmin=tmin, tmax=tmax, include_last=True,
                    trace_selector=lambda tr: tr.station == 'EIL'):

                assert len(trs) == 3
                for tr in trs:
                    assert tr.tmin == tmin
                    assert tr.tmax == tmax

            nnuts = sq.get_nnuts()

            sq = squirrel.Squirrel(database=database)
            sq.add_fdsn(
                'geofon',
                dict(
                    network='GE',
                    station='EIL,BOAB,PUL',
                    channel='LH?'),
                expires=1000.,
                cache_path=tempdir)

            assert sq.get_nnuts() == nnuts
            sq.update(tmin=tmin, tmax=tmax)
            assert sq.get_nnuts() == nnuts

            sq = squirrel.Squirrel(database=database)
            sq.add_fdsn(
                'geofon',
                dict(
                    network='GE',
                    station='EIL,BOAB,PUL',
                    channel='LH?'),
                expires=0.,
                cache_path=tempdir)

            assert sq.get_nnuts() == nnuts
            sq.update(tmin=tmin, tmax=tmax)
            assert sq.get_nnuts() == nnuts

        finally:
            shutil.rmtree(tempdir)

    @common.require_internet
    @common.require_bgr_fdsn
    def test_operators(self):
        # 1994 Bolivia earthquake
        tmin = util.str_to_time('1994-06-09 00:00:00')
        tmax = util.str_to_time('1994-06-09 03:00:00')
        database = squirrel.Database()
        traces = []
        try:
            sq = squirrel.Squirrel(database=database)
            tempdir = os.path.join(self.tempdir, 'test_restitution')
            sq.add_fdsn(
                'bgr',
                dict(
                    network='GR',
                    station='BFO,MOX',
                    channel='LH?'),
                cache_path=tempdir)

            sq.update(tmin=tmin, tmax=tmax)
            sq.update_waveform_promises(tmin=tmin, tmax=tmax)
            sq.update_responses()

            op_rest = squirrel.Restitution(
                quantity='displacement',
                frequency_min=0.002,
                frequency_max=10.0)

            op_enz = squirrel.ToENZ()
            op_rest.add_input(sq)
            op_enz.add_input(op_rest)

            op_enz2 = squirrel.ToENZ()
            op_enz2.add_input(sq)

            print(op_rest.describe())
            print(op_enz.describe())
            print(op_enz2.describe())

            for channel in op_rest.get_channels():
                print(channel.summary)

            for channel in op_enz.get_channels():
                print(channel.summary)

            traces.extend(
                op_rest.get_waveforms(
                    tmin=tmin,
                    tmax=tmax,
                    codes=('GR', '*', '', 'LH?', '*')))

            traces.extend(
                op_enz.get_waveforms(
                    tmin=tmin, tmax=tmax,
                    codes=('GR', '*', '', 'LH?', '*')))

            op_trz = squirrel.ToTRZ(origin=pmodel.Location(lat=0., lon=0.))
            op_trz.add_input(sq)
            print(op_trz.describe())
            for channel in op_trz.get_channels():
                print(channel)

            trs_trz = op_trz.get_waveforms(
                tmin=tmin, tmax=tmax)

            for tr in trs_trz:
                print(tr.summary)

            for coverage in op_enz.get_coverage('waveform'):
                print(coverage)

            for coverage in op_enz.get_coverage('waveform', codes='x.y.z.a'):
                print(coverage)

        finally:
            shutil.rmtree(tempdir)

    @common.require_internet
    @common.require_bgr_fdsn
    def test_promises(self):
        # 1994 Bolivia earthquake
        tmin = util.str_to_time('1994-06-09 00:00:00')
        tmax = util.str_to_time('1994-06-09 03:00:00')
        database = squirrel.Database()
        tempdir = os.path.join(self.tempdir, 'test_promises')
        try:
            def make_squirrel():
                sq = squirrel.Squirrel(database=database)
                sq.add_fdsn(
                    'bgr',
                    dict(
                        network='GR',
                        station='BFO',
                        channel='LH?'),
                    cache_path=tempdir)
                return sq

            sq = make_squirrel()
            sq.update(tmin=tmin, tmax=tmax)
            sq.update_waveform_promises(tmin=tmin, tmax=tmax)
            nuts = sq.get_nuts(kind='waveform_promise')
            assert len(nuts) == 3
            del sq

            sq = make_squirrel()
            nuts = sq.get_nuts(kind='waveform_promise')
            assert len(nuts) == 3
            sq.remove_waveform_promises(from_database='selection')
            nuts = sq.get_nuts(kind='waveform_promise')
            assert len(nuts) == 0
            del sq

            sq = make_squirrel()
            nuts = sq.get_nuts(kind='waveform_promise')
            assert len(nuts) == 3
            sq.remove_waveform_promises(from_database='global')
            nuts = sq.get_nuts(kind='waveform_promise')
            assert len(nuts) == 0
            del sq

            sq = make_squirrel()
            nuts = sq.get_nuts(kind='waveform_promise')
            assert len(nuts) == 0
            del sq

        finally:
            shutil.rmtree(tempdir)

    def test_stations(self):
        fpath = common.test_data_file('test1.stationxml')
        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        sq.add(fpath)
        stations = sq.get_stations()
        assert len(stations) == 3
        stations = sq.get_stations(model='pyrocko')
        assert len(stations) == 2
        stations = sq.get_stations(
            model='pyrocko', codes='GE.EIL.*')
        assert len(stations) == 2
        stations = sq.get_stations(
            model='pyrocko', codes='GE.EIL.')
        assert len(stations) == 2
        stations = sq.get_stations(
            model='pyrocko', codes=squirrel.CodesNSL('GE.EIL.'))
        assert len(stations) == 2
        stations = sq.get_stations(
            model='pyrocko', codes=squirrel.CodesNSLCE('GE.EIL..BHZ'))
        assert len(stations) == 2
        stations = sq.get_stations(model='stationxml')
        assert len(stations) == 3

    def test_responses(self):
        fpath = common.test_data_file('test1.stationxml')
        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        sq.add(fpath)
        responses = sq.get_responses()
        assert len(responses) == 12

        responses = sq.get_responses(model='stationxml')
        assert len(responses) == 12

    def test_counts_empty(self):
        sq = squirrel.Squirrel(database=squirrel.Database())
        assert sq.get_counts('response') == {}
        assert sq.pile.nslc_ids == {}

    def test_volatile_stationxml(self):
        from pyrocko.io import stationxml
        fpath = common.test_data_file('test1.stationxml')
        sx = stationxml.load_xml(filename=fpath)

        sq_file = squirrel.Squirrel(database=squirrel.Database())
        sq_file.add(fpath)

        sq = squirrel.Squirrel(database=squirrel.Database())
        path = sq.add_volatile_stationxml(sx)

        for kind in ('station', 'channel', 'response'):
            assert sq.get_counts(kind) == sq_file.get_counts(kind)

        resp = sq.get_response(
            codes='GE.EIL..BHZ', time=sq_file.get_channels()[0].tmin)

        assert resp.codes == squirrel.CodesNSLCE('GE.EIL..BHZ')
        assert sq.get_stations(model='stationxml')[0].code == 'EIL'

        sq.remove(path)
        assert sq.get_counts('response') == {}

    def test_response_effective_modes(self):
        fpath = common.test_data_file('test1.stationxml')
        sq = squirrel.Squirrel(database=squirrel.Database())
        sq.add(fpath)
        resp = sq.get_responses(codes='GE.EIL..BHZ')[0]
        freqs = num.array([0.1, 1.0, 9.0])

        complete = resp.get_effective().evaluate(freqs)
        sensor = resp.get_effective(
            mode='sensor', gain_frequency=0.02).evaluate(freqs)

        # The FIR stages reduce the response near the Nyquist frequency
        # (20 Hz), which is only seen in mode 'complete'.
        assert abs(abs(complete[2] / sensor[2]) - 1.0) > 0.01
        num.testing.assert_allclose(
            resp.get_effective().evaluate(freqs), complete)

    def test_dead_listeners(self):
        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)

        class Listener:
            def __init__(self):
                self.events = []

            def __call__(self, event, *args):
                self.events.append(event)

        alive = Listener()
        database.add_listener(alive)
        dead = [Listener() for _ in range(3)]
        for listener in dead:
            database.add_listener(listener.__call__)

        del dead, listener
        gc.collect()

        sq.add(common.test_data_file('test1.stationxml'))
        assert all(ref() is not None for ref in database._listeners)
        sq.add(common.test_data_file('test2.mseed'))
        assert alive.events and set(alive.events) == {'modified'}

    def test_listener_exception(self):
        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)

        def listener(event, *args):
            raise ValueError('listener failed')

        listener_ref = database.add_listener(listener)
        with self.assertRaises(ValueError):
            sq.add(common.test_data_file('test1.stationxml'))

        # Further transactions are still possible.
        database.remove_listener(listener_ref)
        sq.add(common.test_data_file('test2.mseed'))
        assert sq.get_codes('waveform')

    def test_close_reentrant(self):
        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        sq.add(common.test_data_file('test2.mseed'))

        # Simulate the garbage collector closing the database's selections
        # while the selection is being closed.
        delete = sq._delete

        def _delete():
            database.close_selections()
            delete()

        sq._delete = _delete
        sq.close()
        assert sq._conn is None
        assert database._selections == []

    def test_rich_coverage(self):
        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        sq.add([
            common.test_data_file(fn) for fn in [
                'grf-nuke-2017.mseed', 'grf-nuke-2017.stationxml']])

        coverages = sq.get_rich_coverage()
        codes = [str(coverage.codes) for coverage in coverages]
        assert 'GR.GRA1..BHZ.' in codes
        for coverage in coverages:
            assert coverage.tmin <= coverage.tmax

    def test_events(self):
        fpath = common.test_data_file('events2.txt')
        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        sq.add(fpath)
        events = sq.get_events()
        events2 = pmodel.load_events(fpath)
        assert len(events) == len(events2)

    @common.require_internet
    def test_catalog_source(self):
        tmin = util.str_to_time('2017-01-01 00:00:00')
        tmax = util.str_to_time('2017-01-03 00:00:00')
        tmax2 = util.str_to_time('2017-01-06 00:00:00')

        database = squirrel.Database()
        try:
            tempdir = os.path.join(self.tempdir, 'test_catalog')
            sq = squirrel.Squirrel(database=database)
            sq.add_catalog(
                'geofon', cache_path=tempdir, query_args={'magmin': 5.9})
            sq.update(tmin=tmin, tmax=tmax)
            assert len(sq.get_events()) == 1
            sq.update(tmin=tmin, tmax=tmax2)
            assert len(sq.get_events()) == 3

        finally:
            shutil.rmtree(tempdir)

    def test_pile_load_files_and_conversion(self):
        from pyrocko import pile as classic_pile
        from pyrocko.squirrel import pile as squirrel_pile

        fpaths = [
            common.test_data_file('test2.mseed'),
            common.test_data_file('01.kan'),
            common.test_data_file('test2.segy')]

        def summary(traces):
            return sorted(
                (tr.codes, tr.tmin, tr.tmax, tr.ydata.size) for tr in traces)

        expect = summary(
            tr for fpath in fpaths
            for tr in io.load(fpath, format='from_extension'))

        p = squirrel.Squirrel(database=squirrel.Database()).pile
        p.load_files(fpaths, fileformat='from_extension')
        assert summary(p._squirrel.get_waveforms(uncut=True)) == expect

        traces = io.load(common.test_data_file('test2.segy'), format='segy')
        assert p.get_deltats() == sorted(set(
            tr.deltat for fpath in fpaths
            for tr in io.load(fpath, format='from_extension')))
        assert p.nslc_ids[traces[0].nslc_id] == 1
        assert len(p.nslc_ids) == len(traces) + 2

        # Classic pile with files and in-memory traces.
        tr_mem = trace.Trace(
            'XX', 'MEM', '', 'Z', tmin=0., deltat=1.0,
            ydata=num.arange(10, dtype=float))

        cp = classic_pile.make_pile(
            fpaths, fileformat='from_extension', show_progress=False)
        cp.add_file(classic_pile.MemTracesFile(None, [tr_mem]))

        p = squirrel_pile.from_classic_pile(
            cp, squirrel.Squirrel(database=squirrel.Database()))

        assert summary(p._squirrel.get_waveforms(uncut=True)) \
            == sorted(expect + summary([tr_mem]))

    def test_pile_injector(self):
        # Live data injection as used by Snuffler's acquisition sources.
        from pyrocko import pile as classic_pile

        sq = squirrel.Squirrel(database=squirrel.Database())
        dpath = tempfile.mkdtemp(dir=self.tempdir)
        injector = classic_pile.Injector(
            sq.pile,
            fixation_length=100.,
            path=op.join(
                dpath,
                'trace-%(network)s.%(station)s.%(location)s.%(channel)s.'
                '%(tmin_ms)s.yaff'))

        t0 = 1000000000.
        for i in range(25):
            injector.inject(trace.Trace(
                'XX', 'LIVE', '', 'HHZ', tmin=t0 + i*10., deltat=1.0,
                ydata=num.full(10, float(i))))

        def check():
            trs = sq.get_waveforms(
                tmin=t0, tmax=t0 + 250., want_incomplete=True)

            assert len(trs) == 1
            assert trs[0].tmin == t0 and trs[0].tmax == t0 + 249.
            num.testing.assert_equal(
                trs[0].ydata, num.repeat(num.arange(25.), 10))

        check()
        assert len(os.listdir(dpath)) == 2
        injector.fixate_all()
        check()
        assert len(os.listdir(dpath)) == 3

    def test_fake_pile(self):
        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        assert len(list(sq.pile.chopper())) == 0
        assert sq.pile.tmin is None
        assert sq.pile.tmax is None
        assert sq.pile.get_tmin() is None
        assert sq.pile.get_tmax() is None
        assert not sq.pile.is_relevant(0., 1.)
        assert sq.pile.is_empty()

        fpath = common.test_data_file('test1.mseed')
        sq.pile.load_files(fpath)

        assert not sq.pile.is_empty()

        assert sq.pile.tmin is not None
        assert sq.pile.tmax is not None
        assert sq.pile.get_tmin() is not None
        assert sq.pile.get_tmax() is not None

        assert list(sq.pile.networks) == ['']
        assert list(sq.pile.stations) == ['LGG01']
        assert list(sq.pile.locations) == ['']
        assert list(sq.pile.channels) == ['BHZ']

        assert len(list(sq.pile.chopper())[0]) == 1
        assert len(list(sq.pile.chopper(want_incomplete=False))[0]) == 1
        assert len(list(sq.pile.chopper(load_data=False))[0]) == 1

        tmin, tmax = sq.pile.tmin, sq.pile.tmax
        assert len(list(sq.pile.chopper(
            tmin=tmin-10., tmax=tmax+10, want_incomplete=False))[0]) == 0
        assert len(list(sq.pile.chopper(
            tmin=0., tmax=10.))) == 0
        assert len(list(sq.pile.chopper(
            tmin=tmin-10., tmax=tmax+10, want_incomplete=False))[0]) == 0
        assert len(list(sq.pile.chopper(
            tmin=tmin+10., tmax=tmax-10, want_incomplete=False))[0]) == 1

        # assert len(list(sq.pile.iter_traces())) == 1
        sq.pile.reload_modified()

        assert list(sq.pile.gather_keys(
            gather=lambda tr: tr.station,
            selector=lambda tr: tr.channel == 'BHZ')) == ['LGG01']

    def make_many_files(
            self, nfiles, nsamples, networks, stations, channels, tmin):

        def rc(ll, i):
            return ll[(i // 3) % len(ll)]

        traces = []
        deltat = 1.0
        for i in range(nfiles):
            ctmin = tmin+i*nsamples*deltat

            data = num.ones(nsamples)
            traces.append(
                trace.Trace(
                    rc(networks, i), rc(stations, i), '', rc(channels, i),
                    ctmin, None, deltat, data))

        datadir = tempfile.mkdtemp(dir=self.tempdir)
        fnt = os.path.join(
            datadir,
            'data',
            '%(network)s-%(station)s-%(location)s-%(channel)s-%(tmin)s.mseed')

        io.save(traces, fnt, format='mseed')
        return datadir

    @common.skip_on_windows
    def test_chopper(self):

        nfiles = 200
        nsamples = 1000

        stations = ['S%02i' % i for i in range(10)]
        channels = ['C%01i' % i for i in range(3)]
        networks = ['xx']

        tmin = 1234567890
        datadir = self.make_many_files(
            nfiles, nsamples, networks, stations, channels, tmin)

        squirrel.init_environment(datadir)

        sq = squirrel.Squirrel(datadir, persistent='bla')
        sq.add(os.path.join(datadir, 'data'))
        database = sq.get_database()
        sq.close()
        dbm.close_database(database)

        try:
            work = [
                (ijob, datadir, nfiles, nsamples, tmin, (None, 1))
                for ijob in range(12)]

            tstart = time.time()
            for ijob in parimap(do_chopper, work, nprocs=4):
                logger.info('Done with job %i after %i s.' % (
                    ijob, time.time() - tstart))

        finally:
            shutil.rmtree(datadir)

    def test_chopper_single(self):

        nfiles = 100
        nsamples = 100

        stations = ['S%02i' % i for i in range(10)]
        channels = ['C%01i' % i for i in range(3)]
        networks = ['xx']

        tmin = 1234567890.
        datadir = self.make_many_files(
            nfiles, nsamples, networks, stations, channels, tmin)

        squirrel.init_environment(datadir)

        try:
            for (group_by, mult) in [
                    (None, 1),
                    ('{i.network}....', 1),
                    ('{i.network}.{i.station}...', 10),
                    ('{i.network}.{i.station}.{i.location}.{i.channel}.', 30),
                    ('{i.network}.{i.station}.{i.location}.{i.channel_no_component}.', 10)]:  # noqa

                do_chopper(
                    (0, datadir, nfiles, nsamples, tmin, (group_by, mult)))

        finally:
            shutil.rmtree(datadir)

    def test_add_waveforms(self):
        traces = []

        ntraces = 10
        nsamples = 3600
        deltat = 1.0
        tmin = util.str_to_time('2020-01-01 00:00:00')
        for itrace in range(ntraces):
            ctmin = tmin+itrace*nsamples*deltat
            data = num.ones(nsamples)
            traces.append(
                trace.Trace(
                    'N', 'STA', '', 'Z',
                    tmin=ctmin, deltat=deltat, ydata=data))

        tmax = traces[-1].tmax

        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        handle = sq.add_volatile_waveforms(traces)
        for tr in sq.get_waveforms(include_last=True):
            assert tr.tmin == tmin and tr.tmax == tmax

        sq.remove(handle)
        assert len(sq.get_waveforms(tmin=tmin, tmax=tmax)) == 0

    def test_dir_lock(self):
        from pyrocko.squirrel.lock import LockDir
        tempdir = self.tempdir

        with LockDir(tempdir):
            with self.assertRaises(EnvironmentError):
                with LockDir(tempdir):
                    pass

    def test_merge_codes(self):
        C = squirrel.CodesNSLCE
        codes = [
            C('GR.A01.A.BH1.A'),
            C('GR.A01.A.BH2.A'),
            C('GR.A01.A.BH3.A'),
            C('GR.A02.B.BH1.AB'),
            C('GR.A02.B.BH2.AB'),
            C('GR.A02.B.BH3.AB')]

        assert squirrel.merge_codes(codes, 'join') \
            == C('GR.A01|A02.A|B.BH1|BH2|BH3.A|AB')
        assert squirrel.merge_codes(codes, 'replace') \
            == C('GR.*.*.*.*')
        assert squirrel.merge_codes(codes, 'replace_deep') \
            == C('GR.A0?.*.BH?.*')

    def test_jackseis_rename(self):
        from pyrocko.squirrel.tool.commands.jackseis import (
            Converter, Chain, parse_rename_rule_from_string)

        for rule, extra in [
                ('', ''),
                ('xyz', 'xyz'),
                ('/sp/SP/', 'SPec'),
                ('spec:a,other:b', 'a')]:

            converter = Converter(rename={
                'extra': parse_rename_rule_from_string(rule),
                'station': 'STB'})

            rules = converter.get_effective_rename_rules(Chain(converter))
            tr = trace.Trace('NE', 'STA', '', 'BHZ', extra='spec', tmax=1.)
            converter.do_rename(rules, tr)
            assert tr.station == 'STB'
            assert tr.extra == extra

    def test_operator_inputs(self):
        tmin = util.str_to_time('2020-01-01 00:00:00')
        traces = [
            trace.Trace(
                'N', sta, '', 'Z', tmin=tmin, deltat=1.0,
                ydata=num.zeros(100))
            for sta in ['A', 'B']]

        sq = squirrel.Squirrel(database=squirrel.Database())
        sq.add_volatile_waveforms(traces)

        # Several inputs: raw Squirrel and another operator.
        op_pre = squirrel.Operator()
        op_pre.add_input(sq)

        op = squirrel.Operator()
        op.add_input(sq)
        op.add_input(op_pre)

        assert op.get_squirrel() is sq
        counter = op.update_mappings()
        assert op.update_mappings() == counter
        assert len(op.get_codes()) == 2

        # Grouping in chopper.
        op_single = squirrel.Operator()
        op_single.add_input(sq)
        batches = list(op_single.chopper_waveforms(
            tmin=tmin, tmax=tmin+100., group_by='{i.network}.{i.station}...'))

        assert sorted(
            tuple(tr.station for tr in batch.traces) for batch in batches) \
            == [('A',), ('B',)]

    def test_rotation_operators(self):
        from pyrocko.io import stationxml
        from pyrocko.squirrel.model import ProjectionError

        tmin = util.str_to_time('2020-01-01 00:00:00')
        nsamples = 100
        deltat = 0.1
        tmax = tmin + nsamples * deltat

        station = pmodel.Station(
            'N', 'STA', '', lat=10., lon=20., channels=[
                pmodel.Channel('BHE', azimuth=90., dip=0.),
                pmodel.Channel('BHN', azimuth=0., dip=0.),
                pmodel.Channel('BHZ', azimuth=0., dip=-90.)])

        fn = op.join(self.tempdir, 'stations.xml')
        stationxml.FDSNStationXML.from_pyrocko_stations([station]) \
            .dump_xml(filename=fn)

        def make_p_wave(backazimuth, incidence):
            # Particle motion along the ray, away from the source.
            s = num.sin(num.linspace(0., 4.*num.pi, nsamples))
            azi = (backazimuth + 180.) * (num.pi / 180.)
            inc = incidence * (num.pi / 180.)
            ampl = {
                'E': num.sin(inc) * num.sin(azi),
                'N': num.sin(inc) * num.cos(azi),
                'Z': num.cos(inc)}

            return s, [
                trace.Trace(
                    'N', 'STA', '', 'BH' + comp, tmin=tmin, deltat=deltat,
                    ydata=ampl[comp] * s)
                for comp in 'ENZ']

        def check(op_lqt, s, backazimuth, incidence):
            trs = {
                tr.channel[-1]: tr
                for tr in op_lqt.get_waveforms(tmin=tmin, tmax=tmax)}

            assert sorted(trs.keys()) == ['L', 'Q', 'T']
            num.testing.assert_allclose(trs['L'].ydata, s, atol=1e-9)
            num.testing.assert_allclose(trs['Q'].ydata, 0., atol=1e-9)
            num.testing.assert_allclose(trs['T'].ydata, 0., atol=1e-9)

            channels = {
                channel.codes.channel[-1]: channel
                for channel in op_lqt.get_channels()}

            def wrap(x):
                return (x + 180.) % 360. - 180.

            assert abs(wrap(
                channels['L'].azimuth - (backazimuth + 180.))) < 1e-9
            assert abs(channels['L'].dip - incidence) < 1e-9
            assert abs(channels['Q'].dip - (90. - incidence)) < 1e-9
            assert abs(wrap(
                channels['T'].azimuth - (backazimuth + 270.))) < 1e-9

        # Explicit backazimuth and incidence (plane wave).
        database = squirrel.Database()
        self.addCleanup(dbm.close_database, database)
        sq = squirrel.Squirrel(database=database)
        sq.add(fn)
        s, traces = make_p_wave(30., 25.)
        sq.add_volatile_waveforms(traces)

        op_lqt = squirrel.ToLQT(backazimuth=30., incidence=25.)
        op_lqt.add_input(sq)
        check(op_lqt, s, 30., 25.)

        # Automatic, from source location.
        origin = pmodel.Location(lat=0., lon=0., depth=10000.)
        op_lqt = squirrel.ToLQT(origin=origin)
        sq_sensor, = sq.get_sensors()
        backazimuth = op_lqt.get_backazimuth(sq_sensor)
        incidence = op_lqt.get_incidence(sq_sensor)
        assert abs(
            backazimuth - origin.azibazi_to(sq_sensor)[1]) < 1e-9

        database = squirrel.Database()
        self.addCleanup(dbm.close_database, database)
        sq = squirrel.Squirrel(database=database)
        sq.add(fn)
        s, traces = make_p_wave(backazimuth, incidence)
        sq.add_volatile_waveforms(traces)

        op_lqt.add_input(sq)
        check(op_lqt, s, backazimuth, incidence)

        # TRZ, with a radially polarized horizontal wave.
        def check_trz(op_trz, s, backazimuth):
            trs = {
                tr.channel[-1]: tr
                for tr in op_trz.get_waveforms(tmin=tmin, tmax=tmax)}

            assert sorted(trs.keys()) == ['R', 'T', 'Z']
            num.testing.assert_allclose(trs['R'].ydata, s, atol=1e-9)
            num.testing.assert_allclose(trs['T'].ydata, 0., atol=1e-9)

            channels = {
                channel.codes.channel[-1]: channel
                for channel in op_trz.get_channels()}

            def wrap(x):
                return (x + 180.) % 360. - 180.

            assert abs(wrap(
                channels['R'].azimuth - (backazimuth + 180.))) < 1e-9
            assert abs(wrap(
                channels['T'].azimuth - (backazimuth + 270.))) < 1e-9

        for op_trz in [
                squirrel.ToTRZ(backazimuth=30.),
                squirrel.ToTRZ(origin=origin)]:

            backazimuth = op_trz.get_backazimuth(sq_sensor)
            database = squirrel.Database()
            self.addCleanup(dbm.close_database, database)
            sq = squirrel.Squirrel(database=database)
            sq.add(fn)
            s, traces = make_p_wave(backazimuth, 90.)
            sq.add_volatile_waveforms(traces)
            op_trz.add_input(sq)
            check_trz(op_trz, s, backazimuth)

        # Sensor methods: backazimuth and azimuth (direction of propagation)
        # are equivalent, but only one of them may be given.
        m1 = sq_sensor.projection_to_trz(None, backazimuth=30.)[0]
        m2 = sq_sensor.projection_to_trz(None, azimuth=210.)[0]
        num.testing.assert_allclose(m1, m2, atol=1e-12)
        with self.assertRaises(ProjectionError):
            sq_sensor.projection_to_trz(None, azimuth=210., backazimuth=30.)

        with self.assertRaises(ProjectionError):
            sq_sensor.projection_to_trz(None)

    def test_operator_default_processing(self):
        from pyrocko.carpet import Carpet
        from pyrocko.model.codes import CodesNSLCE
        from pyrocko.squirrel.operators.base import CodesMapping

        tmin = util.str_to_time('2020-01-01 00:00:00')
        traces = [
            trace.Trace(
                'N', sta, '', 'Z', tmin=tmin, deltat=1.0,
                ydata=num.arange(100, dtype=float))
            for sta in ['A', 'B']]

        sq = squirrel.Squirrel(database=squirrel.Database())
        sq.add_volatile_waveforms(traces)

        # Operator relying on the default process_waveforms() and
        # process_carpets(), only renaming codes.
        op = squirrel.Operator(
            codes_projection=squirrel.CodesProjection(
                template='{i.network}.{i.station}.{i.location}.{i.channel}'
                         '.{i.extra}X'))
        op.add_input(sq)

        trs = op.get_waveforms(tmin=tmin, tmax=tmin+100.)
        assert sorted(tr.codes for tr in trs) == [
            CodesNSLCE('N', sta, '', 'Z', 'X') for sta in 'AB']

        for tr in trs:
            num.testing.assert_equal(tr.ydata, num.arange(100))

        assert all(
            tr.extra == ''
            for tr in sq.get_waveforms(tmin=tmin, tmax=tmin+100.))

        mapping = CodesMapping()
        mapping.in_codes = (CodesNSLCE('N', 'A', '', 'Z', ''),)
        mapping.out_codes = (CodesNSLCE('N', 'A', '', 'Z', 'X'),)

        carpet_in = Carpet(
            data=num.ones((3, 10)),
            codes=mapping.in_codes[0],
            tmin=tmin,
            deltat=1.0)

        carpets = op.process_carpets(
            [mapping], list(mapping.in_codes),
            {mapping.in_codes[0]: [carpet_in]})

        assert len(carpets) == 1
        assert carpets[0].codes == mapping.out_codes[0]
        assert carpet_in.codes == mapping.in_codes[0]
        assert carpets[0].data is carpet_in.data

    def test_multi_spectrogram(self):

        nsamples = 128*2
        deltat = 1.0
        tmin = util.str_to_time('1970-01-01 00:00:00')
        traces = [
            trace.Trace(
                'N', 'STA', '', 'Z',
                tmin=tmin,
                deltat=deltat,
                ydata=num.random.normal(size=nsamples))]

        # traces[0].ydata[nsamples//2-1 + 4] = 100.
        traces[0].ydata[nsamples//2 + 8] = 100.

        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        handle = sq.add_volatile_waveforms(traces)

        musop = squirrel.MultiSpectrogramOperator(
            quantity='counts',
            windowing=squirrel.Pow2Windowing(
                nblock=2**4,
                nlevels=2,
                weighting_exponent=4
            ),
        )

        musop.add_input(sq)

        nwindows = 1
        interpolation = 'cos'
        tinc = nsamples * deltat
        for iwindow in range(nwindows):
            group = musop.get_spectrogram_groups(
                codes=('N', 'STA', '', 'Z'),
                tmin=tmin+iwindow*tinc,
                tmax=tmin+(iwindow+1)*tinc)[0]

            # group.plot_construction(interpolation=interpolation)
            carpet = group.get_multi_spectrogram(interpolation=interpolation)
            print(carpet.summary)

        sq.remove(handle)

    def test_multi_spectrogram_stitching(self):
        deltat = 1.0
        tmin = util.str_to_time('1970-01-01 00:00:00')
        nsamples = 4096
        traces = [
            trace.Trace(
                'N', 'STA', '', 'Z',
                tmin=tmin,
                deltat=deltat,
                ydata=num.random.normal(size=nsamples))]

        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        handle = sq.add_volatile_waveforms(traces)

        windowing = squirrel.Pow2Windowing(
            nblock=2**4, nlevels=4, weighting_exponent=4)

        musop = squirrel.MultiSpectrogramOperator(
            quantity='counts', windowing=windowing)

        musop.add_input(sq)

        group = musop.get_spectrogram_groups(
            codes=('N', 'STA', '', 'Z'),
            tmin=tmin + 1024.,
            tmax=tmin + 3072.)[0]

        frequencies, weights = windowing.frequencies_and_weights(deltat)

        def merge(interpolation, min_weight=0.9):
            # Merged spectrogram without bias correction.
            _, mean_log, correction = group._merge(
                interpolation, min_weight)

            carpet = group.get_multi_spectrogram(
                interpolation=interpolation, min_weight=min_weight)

            alpha = windowing.get_bias_correction(interpolation)
            num.testing.assert_allclose(
                carpet.data, mean_log - alpha * correction, rtol=1e-12)

            carpet.data = mean_log
            return carpet

        for interpolation in ['cos', 'nearest_neighbor']:
            # Same value in all levels: the merged spectrogram has this value
            # everywhere, also where not all levels contribute. Zero
            # frequency has no estimate (NaN), it is skipped below.
            for level in group.levels:
                level.data[:, :] = 3.0

            carpet = merge(interpolation)
            assert not num.any(num.isfinite(carpet.data[0]))
            num.testing.assert_allclose(carpet.data[1:], 3.0, rtol=1e-12)

            # Deepest level without data in the first half: frequencies
            # where it has a large weight become NaN, the others keep the
            # value of the remaining levels.
            deepest = group.levels[-1]
            deepest.data[:, :deepest.nsamples // 2] = num.nan

            carpet = merge(interpolation)
            ifirst = 0
            weight_deepest = weights[-1] / num.sum(weights, axis=0)
            ok = num.isfinite(carpet.data[1:, ifirst])
            num.testing.assert_allclose(carpet.data[1:][ok], 3.0, rtol=1e-12)
            assert num.all(ok[weight_deepest[1:] < 0.1 - 1e-9])
            assert not num.any(ok[weight_deepest[1:] > 0.1 + 1e-9])
            assert num.all(num.isfinite(carpet.data[1:, -1]))

            # Strict mode: NaN wherever the deepest level contributes.
            carpet = merge(interpolation, min_weight=1.0)

            nf_deepest = windowing.nfrequencies
            assert not num.any(num.isfinite(carpet.data[:nf_deepest, ifirst]))
            assert num.all(num.isfinite(carpet.data[nf_deepest:, ifirst]))

        sq.remove(handle)

    def test_multi_spectrogram_unbiased(self):
        # With the calibrated bias correction, exp of the merged spectrogram
        # is an unbiased PSD estimate for white noise. Checked with noise
        # independent of the calibration.
        from pyrocko.squirrel.operators.spectrogram import simulate_merge

        for interpolation in ['cos', 'nearest_neighbor']:
            windowing = squirrel.Pow2Windowing(
                nblock=2**6, nlevels=3, weighting_exponent=4)

            alpha = windowing.get_bias_correction(interpolation)
            assert 0.3 < alpha < 1.0

            frequencies, mean_log, correction = simulate_merge(
                windowing, interpolation, nwindows=2048, seed=123)

            # The first two frequencies are cropped from the spectrograms
            # (see MultiSpectrogramOperator.get_carpets). At Nyquist
            # frequency, the one-sided PSD of white noise is half as large.
            fslice = slice(2, -1)
            ratio = num.mean(num.exp(mean_log[fslice]), axis=1)
            ratio_corrected = num.mean(
                num.exp(mean_log[fslice] - alpha * correction[fslice]),
                axis=1)

            # Without correction: geometric means, biased low.
            assert num.min(ratio) < 0.9
            assert abs(num.mean(ratio_corrected) - 1.0) < 0.02
            assert num.all(num.abs(ratio_corrected - 1.0) < 0.1)

    def test_multi_spectrogram_merge_options(self):
        deltat = 1.0
        windowing = squirrel.Pow2Windowing(
            nblock=2**6, nlevels=3, weighting_exponent=4)

        rstate = num.random.RandomState(2)
        nsamples = 2**18
        ydata = rstate.normal(size=nsamples)

        ratios = {}
        for merge_scale, bias_correction in [
                ('log', True), ('log', False), ('linear', True)]:

            musop = self._make_multi_spectrogram_operator(
                ydata, deltat, windowing)

            musop.merge_scale = merge_scale
            musop.bias_correction = bias_correction
            carpet, = musop.get_carpets(tmin=0., tmax=nsamples*deltat)

            # Without the Nyquist frequency, see
            # test_multi_spectrogram_unbiased.
            ratios[merge_scale, bias_correction] = num.nanmean(
                num.exp(carpet.data[:-1]), axis=1) / (2.0 * deltat)

        # Bias correction has no effect with linear scale.
        assert abs(num.mean(ratios['log', True]) - 1.0) < 0.03
        assert abs(num.mean(ratios['linear', True]) - 1.0) < 0.03
        assert num.min(ratios['log', False]) < 0.9
        assert num.all(ratios['log', False] <= ratios['log', True] + 1e-6)

    def test_multi_spectrogram_transient(self):
        # A strong transient must not show up in the merged spectrogram at
        # times only covered by the long windows of the deepest level.
        deltat = 1.0
        nblock = 2**6
        windowing = squirrel.Pow2Windowing(
            nblock=nblock, nlevels=4, weighting_exponent=4)

        rstate = num.random.RandomState(1)
        nsamples = 2**14
        ydata = rstate.normal(size=nsamples)
        ispike = nsamples // 2
        ydata[ispike] = 1e5

        for merge_scale in ['log', 'linear']:
            musop = self._make_multi_spectrogram_operator(
                ydata, deltat, windowing)

            musop.merge_scale = merge_scale
            carpet, = musop.get_carpets(tmin=0., tmax=nsamples*deltat)
            excess = self._transient_excess(
                carpet, windowing, deltat, nblock, ispike)

            if merge_scale == 'log':
                assert excess < 2.0
            else:
                # Smeared over the windows of the deepest level.
                assert excess > 2.0

    def _transient_excess(self, carpet, windowing, deltat, nblock, ispike):
        # Times not influenced by the windows of the second deepest level
        # containing the spike, but by those of the deepest level, compared
        # to times far away from the spike.
        times = carpet.times
        nblock_deep = nblock * 2**(windowing.nlevels-1)
        distance = num.abs(times - ispike * deltat)
        mask = (distance > 0.6 * nblock_deep) \
            & (distance < 0.95 * nblock_deep)

        assert num.any(mask)
        excess = num.nanmedian(carpet.data[:, mask], axis=1) \
            - num.nanmedian(carpet.data[:, distance > 2 * nblock_deep], axis=1)

        # Only frequencies where the deepest level has a small weight. The
        # first two frequencies are cropped from the carpet.
        _, weights = windowing.frequencies_and_weights(deltat)
        weight_deepest = (weights[-1] / num.sum(weights, axis=0))[2:]
        return num.max(excess[weight_deepest < 0.1])

    def _make_multi_spectrogram_operator(self, ydata, deltat, windowing):
        sq = squirrel.Squirrel()
        sq.add_volatile_waveforms([
            trace.Trace(
                'N', 'STA', '', 'Z', tmin=0., deltat=deltat, ydata=ydata)])

        musop = squirrel.MultiSpectrogramOperator(
            quantity='counts', windowing=windowing)

        musop.add_input(sq)
        return musop

    def test_multi_spectrogram_psd_welch(self):
        from scipy.signal import spectrogram

        # Single level: one-sided PSD, as with scipy's Welch-type spectrogram
        # with the same taper and detrending.
        deltat = 0.01
        nblock = 256
        rstate = num.random.RandomState(1)
        ydata = rstate.normal(size=nblock*40, scale=2.0)
        windowing = squirrel.Pow2Windowing(nblock=nblock, nlevels=1)
        musop = self._make_multi_spectrogram_operator(
            ydata, deltat, windowing)

        group = musop.get_spectrogram_groups(
            codes=('N', 'STA', '', 'Z'), tmin=0., tmax=ydata.size*deltat)[0]

        data = group.levels[0].data
        data = data[:, num.all(num.isfinite(data), axis=0)]

        taper = num.hanning(nblock)
        _, _, psd = spectrogram(
            ydata,
            fs=1.0/deltat,
            window=taper,
            nperseg=nblock,
            noverlap=nblock//2,
            detrend=lambda x: x - num.sum(
                x*taper, axis=-1, keepdims=True) / num.sum(taper),
            scaling='density',
            mode='psd')

        # The data end exactly with the last window: it must be included.
        assert data.shape == psd.shape

        # Zero frequency is skipped: near zero after detrending.
        num.testing.assert_allclose(
            num.exp(data[1:]), psd[1:], rtol=1e-5)

    def test_multi_spectrogram_gaps(self):
        # Windows are computed if and only if the data cover them
        # completely, also next to gaps and when a window ends with the last
        # sample of a trace.
        from pyrocko.squirrel.operators.spectrogram import make_block

        deltat = 0.01
        nblock = 256
        nsamples = nblock * 20
        rstate = num.random.RandomState(5)
        ydata = rstate.normal(size=nsamples)
        windowing = squirrel.Pow2Windowing(nblock=nblock, nlevels=1)

        # Gaps longer than maxgap (20 samples) of make_block. First: starts
        # at a window boundary. Second: ends 16 samples after the start of a
        # window, which must not be filled with data shifted in time.
        gaps = [(1024, 1100), (2560 - 40, 2560 + 16)]
        traces = []
        istart = 0
        for igap0, igap1 in gaps + [(nsamples, None)]:
            traces.append(trace.Trace(
                'N', 'STA', '', 'Z',
                tmin=istart*deltat,
                deltat=deltat,
                ydata=ydata[istart:igap0]))
            istart = igap1

        ydata_gaps = ydata.copy()
        for igap0, igap1 in gaps:
            ydata_gaps[igap0:igap1] = num.nan

        sq = squirrel.Squirrel()
        sq.add_volatile_waveforms(traces)
        musop = squirrel.MultiSpectrogramOperator(
            quantity='counts', windowing=windowing)
        musop.add_input(sq)

        tmax = nsamples * deltat
        level = musop.get_spectrogram_groups(
            codes=('N', 'STA', '', 'Z'), tmin=0., tmax=tmax)[0].levels[0]

        # Blocks are selected by their centers, which lie one time increment
        # after their starts.
        tinc0 = windowing.time_increment(deltat, 0)
        assert level.tmin >= 0.0
        assert level.tmin - tinc0 < tinc0
        iwindow0 = int(round(level.tmin / tinc0)) - 1
        ncomplete = 0
        for icol in range(level.nsamples):
            iwindow = iwindow0 + icol
            assert iwindow * tinc0 + tinc0 < tmax
            i0 = iwindow * nblock // 2
            samples = ydata_gaps[max(0, i0):i0+nblock]
            values = level.data[:, icol]
            if samples.size == nblock and num.all(num.isfinite(samples)):
                expected = make_block(0, windowing, samples)[0] \
                    + windowing.log_psd_normalization(deltat)

                num.testing.assert_allclose(values, expected, atol=1e-6)
                ncomplete += 1
            else:
                assert not num.any(num.isfinite(values)), iwindow

        # 39 windows fit into the data, 2 + 3 of them overlap the gaps.
        assert ncomplete == 34
        assert level.nsamples == 40

    def test_log_psd_to_band_rms(self):
        from pyrocko.squirrel.operators.spectrogram import \
            log_psd_to_band_rms, BandRMSError

        # Non-uniform frequencies, like merged spectrograms.
        f = num.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.1, 1.5, 1.9])
        psd = 3.0
        log_psd = num.full((f.size, 4), num.log(psd))

        # Flat PSD: RMS**2 = PSD * bandwidth, also with band limits between
        # and on the frequencies.
        for fmin, fmax in [(0.1, 1.9), (0.25, 1.2), (0.3, 0.5), (0.15, 0.18)]:
            num.testing.assert_allclose(
                log_psd_to_band_rms(f, log_psd, fmin, fmax),
                num.sqrt(psd * (fmax - fmin)), rtol=1e-12)

        # PSD linear in frequency, band limits on the frequencies:
        # trapezoidal rule is exact.
        log_psd_lin = num.log(f)[:, num.newaxis].repeat(2, axis=1)
        num.testing.assert_allclose(
            log_psd_to_band_rms(f, log_psd_lin, 0.2, 1.5),
            num.sqrt(0.5 * (1.5**2 - 0.2**2)), rtol=1e-12)

        # NaN only where needed: inside the band and at the neighbours of
        # the band limits.
        log_psd_nan = log_psd.copy()
        log_psd_nan[0, 0] = num.nan    # below band, not needed
        log_psd_nan[1, 1] = num.nan    # neighbour of fmin=0.25: needed
        log_psd_nan[4, 2] = num.nan    # inside band
        log_psd_nan[7, 3] = num.nan    # above band, not needed
        rms = log_psd_to_band_rms(f, log_psd_nan, 0.25, 1.2)
        assert num.array_equal(num.isnan(rms), [False, True, True, False])

        # Masked values count as NaN.
        log_psd_masked = num.ma.masked_array(log_psd, mask=False)
        log_psd_masked[4, 0] = num.ma.masked
        rms = log_psd_to_band_rms(f, log_psd_masked, 0.25, 1.2)
        assert num.array_equal(num.isnan(rms), [True, False, False, False])

        for fmin, fmax in [(0.05, 1.0), (0.2, 2.0), (1.0, 0.5)]:
            with self.assertRaises(BandRMSError):
                log_psd_to_band_rms(f, log_psd, fmin, fmax)

    def test_spectrogram_band_rms(self):
        deltat = 0.01
        sigma = 2.0
        nblock = 256
        rstate = num.random.RandomState(6)
        ydata = rstate.normal(size=nblock*200, scale=sigma)
        tmax = ydata.size * deltat

        # Gap in the middle, longer than a block.
        igap0, igap1 = nblock*100, nblock*103
        traces = [
            trace.Trace(
                'N', 'STA', '', 'Z', tmin=0., deltat=deltat,
                ydata=ydata[:igap0]),
            trace.Trace(
                'N', 'STA', '', 'Z', tmin=igap1*deltat, deltat=deltat,
                ydata=ydata[igap1:])]

        sq = squirrel.Squirrel()
        sq.add_volatile_waveforms(traces)

        musop = squirrel.MultiSpectrogramOperator(
            quantity='counts',
            windowing=squirrel.Pow2Windowing(nblock=nblock, nlevels=1))
        musop.add_input(sq)

        fmin, fmax = 2.0, 30.0
        rmsop = squirrel.SpectrogramBandRMS(
            frequency_min=fmin, frequency_max=fmax)
        rmsop.add_input(musop)

        codes_out = squirrel.CodesNSLCE('N.STA..Z.MS-RMS2-30')
        assert rmsop.get_codes('waveform') == [codes_out]
        assert rmsop.get_codes('carpet') == []

        # Time span and coverage through the chain are those of the input
        # waveforms.
        assert rmsop.get_time_span(['waveform']) \
            == sq.get_time_span(['waveform'])
        coverage, = rmsop.get_coverage('waveform')
        assert coverage.codes == codes_out
        assert coverage.kind_id == squirrel.model.WAVEFORM

        traces_rms = rmsop.get_waveforms(tmin=0., tmax=tmax)
        assert len(traces_rms) == 2
        for tr in traces_rms:
            assert tr.codes == codes_out
            assert tr.deltat == nblock // 2 * deltat
            assert num.all(num.isfinite(tr.ydata))

        # No values from windows overlapping the gap.
        tr1, tr2 = sorted(traces_rms, key=lambda tr: tr.tmin)
        assert tr1.tmax < igap0 * deltat
        assert tr2.tmin > igap1 * deltat - nblock * deltat

        # Same as direct integration of the spectrogram.
        carpet, = musop.get_carpets(tmin=0., tmax=tmax)
        for tr in traces_rms:
            i0 = int(round((tr.tmin - carpet.tmin) / carpet.deltat))
            num.testing.assert_allclose(
                tr.ydata,
                squirrel.log_psd_to_band_rms(
                    carpet.component_axes['frequency'],
                    carpet.data[:, i0:i0+tr.ydata.size].astype(float),
                    fmin, fmax),
                rtol=1e-12)

        # White noise: mean RMS**2 is PSD * bandwidth.
        rms_all = num.concatenate([tr.ydata for tr in traces_rms])
        num.testing.assert_allclose(
            num.mean(rms_all**2),
            2.0 * sigma**2 * deltat * (fmax - fmin),
            rtol=0.03)

        # Band name, codes selection and sample rate limits.
        rmsop2 = squirrel.SpectrogramBandRMS(
            frequency_min=fmin, frequency_max=fmax, band_name='hf')
        rmsop2.add_input(musop)
        assert rmsop2.get_codes('waveform') == [
            squirrel.CodesNSLCE('N.STA..Z.MS-RMShf')]
        assert len(rmsop2.get_waveforms(
            tmin=0., tmax=tmax, codes='*.*.*.*.MS-RMShf')) == 2
        assert rmsop2.get_waveforms(
            tmin=0., tmax=tmax, codes='*.*.*.*.MS-RMSxx') == []
        assert rmsop2.get_waveforms(
            tmin=0., tmax=tmax, sample_rate_max=0.5) == []

        # Band not covered by the spectrogram: no traces.
        rmsop3 = squirrel.SpectrogramBandRMS(
            frequency_min=0.01, frequency_max=1.0)
        rmsop3.add_input(musop)
        assert rmsop3.get_waveforms(tmin=0., tmax=tmax) == []

    def test_spectrogram_band_rms_stored(self):
        # From stored spectrograms: time span and coverage of the RMS
        # waveforms are those of the input carpets.
        from pyrocko.carpet import Carpet

        frequencies = num.linspace(0., 10., 11)
        carpet = Carpet(
            codes=squirrel.CodesNSLCE('N.STA..Z.MS'),
            tmin=1000.,
            deltat=10.,
            component_axes={'frequency': frequencies},
            data=num.full((frequencies.size, 100), num.log(2.0)))

        storage = squirrel.get_storage_scheme('rug-store-100')
        datadir = tempfile.mkdtemp(dir=self.tempdir)
        storage.set_base_path(datadir)
        storage.save_carpets(carpet)

        sq = squirrel.Squirrel(database=squirrel.Database())
        sq.add(datadir)

        rmsop = squirrel.SpectrogramBandRMS(
            frequency_min=1.0, frequency_max=9.0)
        rmsop.add_input(sq)

        tmin, tmax = rmsop.get_time_span(['waveform'])
        assert (tmin, tmax) == sq.get_time_span(['carpet'])

        coverages = rmsop.get_coverage('waveform')
        assert len(coverages) == 1
        assert coverages[0].kind_id == squirrel.model.WAVEFORM
        assert coverages[0].codes == squirrel.CodesNSLCE(
            'N.STA..Z.MS-RMS1-9')
        assert rmsop.get_coverage('channel') == []

        tr, = rmsop.get_waveforms(tmin=tmin, tmax=tmax)
        num.testing.assert_allclose(tr.ydata, 4.0, rtol=1e-6)
        assert tr.tmin == 1000.
        assert tr.deltat == 10.

    def test_mantra_process_waveforms(self):
        # squirrel mantra process stores the outlet's carpets and waveforms
        # window by window. The stored RMS waveforms join to the trace
        # produced by the operator chain in one go.
        from pyrocko import guts
        from pyrocko.squirrel.tool import cli

        deltat = 0.1
        tinc = 200.
        rstate = num.random.RandomState(11)
        tr = trace.Trace(
            'N', 'STA', '', 'Z', tmin=0., deltat=deltat,
            ydata=rstate.normal(size=int(round(4*tinc/deltat))))

        datadir = tempfile.mkdtemp(dir=self.tempdir)
        fn_data = os.path.join(datadir, 'data.mseed')
        io.save([tr], fn_data)

        windowing = squirrel.Pow2Windowing(nblock=64, nlevels=2)
        mantras = [
            squirrel.Mantra(
                name='rms',
                operators=[
                    squirrel.MultiSpectrogramOperator(
                        quantity='counts', windowing=windowing),
                    squirrel.SpectrogramBandRMS(
                        frequency_min=0.5, frequency_max=4.0)]),
            squirrel.Mantra(
                name='spec',
                operators=[
                    squirrel.MultiSpectrogramOperator(
                        quantity='counts', windowing=windowing)]),
            # Same output codes as "spec", unless kept apart with {o.mantra}.
            squirrel.Mantra(
                name='spec2',
                operators=[
                    squirrel.MultiSpectrogramOperator(
                        quantity='counts',
                        windowing=squirrel.Pow2Windowing(
                            nblock=32, nlevels=2),
                        codes_projection=squirrel.CodesProjection(
                            template='{i.network}.{i.station}.{i.location}.'
                                     '{i.channel}.{o.mantra}'))])]

        fn_mantras = os.path.join(datadir, 'mantras.yaml')
        guts.dump_all(mantras, filename=fn_mantras)

        def process(outdir, *options, tmin=0., tmax=4*tinc):
            cli.main([
                'mantra', 'process',
                '--loglevel', 'critical',
                '--mantra', fn_mantras,
                '--add', fn_data,
                '--tinc', '%g' % tinc,
                '--tmin', util.time_to_str(tmin),
                '--tmax', util.time_to_str(tmax),
                '--out', outdir] + list(options))

        src = squirrel.Squirrel(database=squirrel.Database())
        src.add(fn_data)
        musop = squirrel.MultiSpectrogramOperator(
            quantity='counts', windowing=windowing)
        musop.add_input(src)
        rmsop = squirrel.SpectrogramBandRMS(
            frequency_min=0.5, frequency_max=4.0)
        rmsop.add_input(musop)
        direct, = rmsop.get_waveforms(tmin=0., tmax=4*tinc)

        def check(outdir):
            sq = squirrel.Squirrel(database=squirrel.Database())
            sq.add(outdir)
            # Codes as given by the operators, extra codes are kept.
            assert sq.get_codes(kind='waveform') == [
                squirrel.CodesNSLCE('N.STA..Z.MS-RMS0p5-4')]
            assert sorted(sq.get_codes(kind='carpet')) == [
                squirrel.CodesNSLCE('N.STA..Z.MS'),
                squirrel.CodesNSLCE('N.STA..Z.spec2')]

            stored = sq.get_waveforms(
                codes='N.STA..Z.MS-RMS0p5-4', tmin=0., tmax=5*tinc,
                degap=False)
            joined = trace.degapper(
                sorted(stored, key=lambda tr: tr.tmin), maxgap=0, maxlap=0)
            assert len(joined) == 1
            assert abs(joined[0].tmin - direct.tmin) < 1e-6
            assert joined[0].ydata.size == direct.ydata.size
            num.testing.assert_allclose(
                joined[0].ydata, direct.ydata, rtol=1e-6)

        # All at once. Windows are appended to the files created in the run.
        outdir = os.path.join(self.tempdir, 'mantra-out')
        process(outdir)
        check(outdir)

        # Existing files are protected, unless --force, --append or --merge.
        with self.assertRaises(SystemExit):
            process(outdir)

        process(outdir, '--force')
        check(outdir)

        # Appending overlapping data is refused, merging it is fine.
        with self.assertRaises(SystemExit):
            process(outdir, '--append')

        process(outdir, '--merge')
        check(outdir)

        # In two parts, appending.
        outdir = os.path.join(self.tempdir, 'mantra-out-parts')
        process(outdir, tmax=2*tinc)
        process(outdir, '--append', tmin=2*tinc)
        check(outdir)

    def test_builtin_mantras(self):
        import argparse
        import contextlib
        import io as pyio
        from pyrocko import guts
        from pyrocko.squirrel.tool import cli
        from pyrocko.squirrel.tool.common import get_mantras_from_arguments
        from pyrocko.squirrel.mantra import MantraError
        from pyrocko.squirrel.service.server import Gate

        builtins = squirrel.get_builtin_mantras()
        assert len(builtins) >= 4
        sq = squirrel.Squirrel(database=squirrel.Database())
        for key, mantra in builtins.items():
            assert key == ':' + mantra.name
            assert mantra.comment
            # Usable as gate in squirrel service.
            Gate.from_mantra(mantra)
            mantra.setup(sq)
            assert set(mantra.outlet.kind_provides) & {'carpet', 'waveform'}

        # Fresh instances on each call.
        assert squirrel.get_builtin_mantras()[':hv'] is not builtins[':hv']
        assert squirrel.get_builtin_mantra('hv').name == 'hv'
        assert squirrel.get_builtin_mantra(':hv').name == 'hv'
        with self.assertRaises(MantraError):
            squirrel.get_builtin_mantra('nonexistent')

        def select(selection):
            args = argparse.Namespace(mantra_selection=selection)
            return [m.name for m in get_mantras_from_arguments(args)]

        assert select(':rms_*') == ['rms_anthropogenic', 'rms_microseism']
        assert select(':hv,spectrogram') == ['hv', 'spectrogram']
        for selection in [':', ':nonexistent']:
            with self.assertRaises(squirrel.ToolError):
                select(selection)

        def run(*args):
            out = pyio.StringIO()
            with contextlib.redirect_stdout(out):
                cli.main(['mantra'] + list(args) + ['--loglevel', 'error'])
            return out.getvalue()

        lines = run('list').splitlines()
        assert [
            line.split()[0] for line in lines if not line.startswith(' ')
        ] == sorted(builtins)
        # Not wrapped when not writing to a terminal.
        assert len(lines) == len(builtins)

        # Example output can be read back as mantra configuration.
        mantras = guts.load_all(string=run('show', ':rms_*', ':hv'))
        assert [m.name for m in mantras] == [
            'hv', 'rms_anthropogenic', 'rms_microseism']
        for mantra in mantras:
            assert mantra.dump() == builtins[':' + mantra.name].dump()

        # Names of built-ins must be given with the leading ':', as with
        # squirrel dataset.
        assert [line.split()[0] for line in run(
            'list', ':spectrogram*').splitlines()] == [
                ':spectrogram', ':spectrogram_network']

        for args in [('show', 'hv'), ('list', 'hv')]:
            with self.assertRaises(SystemExit):
                run(*args)

        # Hint at the missing ':'.
        from pyrocko.squirrel.tool.common import \
            builtin_names_no_match_error

        for patterns, hint in [
                (['hv', ':x'], "Did you mean ':hv'?"),
                (['hv', 'rms_*', 'x'], "Did you mean ':hv', ':rms_*'?"),
                (['x'], None),
                ([':x'], None)]:

            try:
                util.glob_filter(
                    patterns, list(builtins), raise_if_nomatch=True)
            except util.GlobFilterNoMatch as e:
                message = str(builtin_names_no_match_error(
                    e, patterns, builtins.keys()))

            if hint:
                assert message.endswith(hint)
            else:
                assert 'Did you mean' not in message

        fn = os.path.join(tempfile.mkdtemp(dir=self.tempdir), 'm.yaml')
        run('show', '--out', fn)
        args = argparse.Namespace(mantra_selection=fn + ':spectrogram')
        mantra, = get_mantras_from_arguments(args)
        assert mantra.dump() == builtins[':spectrogram'].dump()

    def test_split_mantra_selection(self):
        from pyrocko.squirrel.tool.common import split_mantra_selection

        for selection, expected in [
                ('m.yaml', ('m.yaml', None)),
                ('m.yaml:a,b*', ('m.yaml', ['a', 'b*'])),
                (':hv', ('', ['hv'])),
                (':hv,', ('', ['hv'])),
                (':', ('', [])),
                ('/tmp/m.yaml:a', ('/tmp/m.yaml', ['a'])),
                ('C:\\tmp\\m.yaml', ('C:\\tmp\\m.yaml', None)),
                ('C:/tmp/m.yaml', ('C:/tmp/m.yaml', None)),
                ('C:\\tmp\\m.yaml:a', ('C:\\tmp\\m.yaml', ['a']))]:

            assert split_mantra_selection(selection) == expected

        # Existing file names containing a colon are kept intact (not
        # possible on Windows).
        if not sys.platform.startswith('win'):
            fn = os.path.join(tempfile.mkdtemp(dir=self.tempdir), 'm:a')
            with open(fn, 'w'):
                pass

            assert split_mantra_selection(fn) == (fn, None)

    def test_format_name_comment_list(self):
        import contextlib
        import io as pyio
        from unittest import mock
        from pyrocko.squirrel.tool import cli
        from pyrocko.squirrel.tool.common import format_name_comment_list

        with mock.patch.dict(os.environ, {'COLUMNS': '60'}):
            text = format_name_comment_list([
                (':a', 'word ' * 20),
                (':no-comment', None),
                (':' + 'x' * 30, 'long name')], name_width=10, wrap=True)

        lines = text.splitlines()
        assert all(len(line) < 60 for line in lines)
        assert lines[0].startswith(':a' + ' ' * 9 + 'word')
        assert all(line.startswith(' ' * 11 + 'word') for line in lines[1:3])
        assert lines[-3:] == [
            ':no-comment', ':' + 'x' * 30, ' ' * 11 + 'long name']

        text = format_name_comment_list([
            (':a', 'word ' * 20),
            (':' + 'x' * 30, 'long name')], name_width=10, wrap=False)
        assert text.splitlines() == [
            ':a' + ' ' * 9 + ('word ' * 20).strip(),
            ':' + 'x' * 30 + ' long name']

        out = pyio.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(['dataset', 'list', ':events-*'])

        names = [
            line.split()[0] for line in out.getvalue().splitlines()
            if not line.startswith(' ')]
        assert names == sorted(names) and len(names) > 1
        assert all(name.startswith(':events-') for name in names)

    def test_builtin_rms_from_stored(self):
        from pyrocko.squirrel.tool import cli

        deltat = 0.1
        # Not at 0, which is the lower limit of the working time range on
        # Windows, treated as open limit by Squirrel.get_time_span.
        tmin = 1000.
        # Long enough for complete blocks of the coarsest spectrogram level,
        # which alone covers the lowest frequencies of the band.
        duration = 4000.
        rstate = num.random.RandomState(12)
        tr = trace.Trace(
            'N', 'STA', '', 'Z', tmin=tmin, deltat=deltat,
            ydata=rstate.normal(size=int(round(duration/deltat))))

        datadir = tempfile.mkdtemp(dir=self.tempdir)
        fn_data = os.path.join(datadir, 'data.mseed')
        io.save([tr], fn_data)

        # Spectrogram as the built-in, but without restitution.
        fn_mantra = os.path.join(datadir, 'spec.yaml')
        squirrel.Mantra(
            name='spec',
            operators=[squirrel.MultiSpectrogramOperator(
                quantity='counts')]).dump(filename=fn_mantra)

        outdir = os.path.join(self.tempdir, 'rms-from-stored')

        def process(mantra_selection, *paths):
            cli.main([
                'mantra', 'process',
                '--loglevel', 'critical',
                '--mantra', mantra_selection,
                '--add'] + list(paths) + [
                '--tinc', '500',
                '--out', outdir])

        # No carpets: must return without output, not iterate over the
        # whole working time range.
        process(':rms_microseism', fn_data)
        assert not os.path.exists(outdir)

        process(fn_mantra, fn_data)
        process(':rms_microseism', outdir)

        sq = squirrel.Squirrel(database=squirrel.Database())
        sq.add(outdir)
        assert sq.get_codes(kind='carpet') == [
            squirrel.CodesNSLCE('N.STA..Z.MS')]
        assert sq.get_codes(kind='waveform') == [
            squirrel.CodesNSLCE('N.STA..Z.MS-RMS0p1-1')]

        # Built-in RMS of white noise with unit variance: sqrt(2 * B * dt).
        rms, = sq.get_waveforms(
            codes='N.STA..Z.MS-RMS0p1-1', tmin=tmin+1500., tmax=tmin+2500.)
        expected = math.sqrt(2.0 * 0.9 * deltat)
        assert abs(num.mean(rms.ydata**2) / expected**2 - 1.0) < 0.2

    def test_storage_save_traces_snap(self):
        # Samples not aligned with the window boundaries are assigned to the
        # window containing them, with ceil snapping. YAFF files keep the
        # extra code.
        tr = trace.Trace(
            'N', 'STA', '', 'Z', extra='X', tmin=3., deltat=10.,
            ydata=num.arange(30, dtype=float))

        storage = squirrel.get_storage_scheme('yaff-store')
        assert storage.format == 'yaff'
        storage.layouts = [
            squirrel.StorageSchemeLayout(
                name='100s',
                time_increment=100.,
                path_template='%(network)s.%(station)s.%(location)s.'
                              '%(channel)s.%(extra)s.%(wmin)s')]

        datadir = tempfile.mkdtemp(dir=self.tempdir)
        storage.set_base_path(datadir)
        fns = storage.save_traces(
            tr, tmin=0., tmax=300., snap=(math.ceil, math.ceil))
        assert len(fns) == 3

        trs = sorted(
            (tr_ for fn in fns for tr_ in io.load(fn, format='yaff')),
            key=lambda tr_: tr_.tmin)

        assert [tr_.ydata.size for tr_ in trs] == [10, 10, 10]
        assert [tr_.tmin for tr_ in trs] == [3., 103., 203.]
        assert all(tr_.extra == 'X' for tr_ in trs)

    def test_multi_spectrogram_weights(self):
        # Levels other than the deepest get no weight below their third
        # frequency bin (zero frequency and leakage dominated first bin).
        deltat = 0.05
        windowing = squirrel.Pow2Windowing(nblock=64, nlevels=4)
        frequencies, weights = windowing.frequencies_and_weights(deltat)
        num.testing.assert_allclose(num.sum(weights, axis=0), 1.0)
        for ilevel in range(windowing.nlevels - 1):
            df = 1.0 / (deltat * windowing.nblock * 2**ilevel)
            below = frequencies < 2.0 * df * (1.0 - 1e-6)
            assert num.all(weights[ilevel, below] == 0.0)
            assert num.all(weights[ilevel, ~below] > 0.0)

        assert num.all(weights[-1] > 0.0)

    def test_multi_spectrogram_offset(self):
        # A constant offset must not change the spectrogram, neither in a
        # single level nor in the merged one.
        deltat = 0.01
        rstate = num.random.RandomState(7)
        ydata = rstate.normal(size=2**14, scale=2.0)
        windowing = squirrel.Pow2Windowing(nblock=64, nlevels=4)

        data = []
        for offset in [0.0, 1e6]:
            musop = self._make_multi_spectrogram_operator(
                ydata + offset, deltat, windowing)

            group = musop.get_spectrogram_groups(
                codes=('N', 'STA', '', 'Z'),
                tmin=0., tmax=ydata.size*deltat)[0]

            carpet = group.get_multi_spectrogram().crop(fslice=slice(2, None))
            data.append(
                [level.data[2:] for level in group.levels] + [carpet.data])

        for a, b in zip(*data):
            ok = num.isfinite(a)
            assert num.array_equal(ok, num.isfinite(b))
            num.testing.assert_allclose(a[ok], b[ok], atol=1e-3)

    def test_multi_spectrogram_psd_levels(self):
        # Multiple levels: the merged spectrogram of white noise is flat at
        # the expected PSD. The levels are merged on the PSD, not its
        # logarithm, which would bias the PSD low where levels overlap.
        deltat = 0.01
        sigma = 2.0
        rstate = num.random.RandomState(2)
        ydata = rstate.normal(size=2**16, scale=sigma)
        windowing = squirrel.Pow2Windowing(nblock=64, nlevels=4)
        musop = self._make_multi_spectrogram_operator(
            ydata, deltat, windowing)

        carpet, = musop.get_carpets(tmin=0., tmax=ydata.size*deltat)
        data = carpet.data.astype(float)
        data = data[:, num.all(num.isfinite(data), axis=0)]
        assert data.shape[1] > 100

        # Nyquist bin is skipped: it has fewer degrees of freedom.
        ratio = num.mean(num.exp(data[:-1]), axis=1) \
            / (2.0 * sigma**2 * deltat)

        assert abs(num.mean(ratio) - 1.0) < 0.04
        assert num.max(num.abs(ratio - 1.0)) < 0.2

        # Time span and coverage of the carpets are those of the input
        # waveforms.
        sq = musop.get_input()
        assert musop.get_time_span(['carpet']) \
            == sq.get_time_span(['waveform'])

        coverage, = musop.get_coverage('carpet')
        assert coverage.kind_id == squirrel.model.CARPET
        assert coverage.codes == squirrel.CodesNSLCE('N.STA..Z.MS')
        coverage_waveform, = sq.get_coverage('waveform')
        assert (coverage.tmin, coverage.tmax) \
            == (coverage_waveform.tmin, coverage_waveform.tmax)

    def test_nanlinmean(self):
        from pyrocko.squirrel.cascade import nanlinmean

        rstate = num.random.RandomState(3)
        x = rstate.normal(size=(3, 5, 8)) * 10. - 300.
        num.testing.assert_allclose(
            nanlinmean(x, axis=2),
            num.log(num.mean(num.exp(x), axis=2)),
            rtol=1e-12)

        # No underflow for values where exp(x) is zero in double precision.
        num.testing.assert_allclose(
            nanlinmean(num.full((2, 4), -1000.), axis=1), -1000., rtol=1e-12)

        x[0, 0, :4] = num.nan
        x[0, 1, :] = num.nan
        y = nanlinmean(x, axis=2)
        num.testing.assert_allclose(
            y[0, 0], nanlinmean(x[0, 0, 4:], axis=0), rtol=1e-12)
        assert num.isnan(y[0, 1])

        xm = num.ma.masked_array(x[1:], mask=num.zeros(x[1:].shape, bool))
        xm.mask[:, :, 2] = True
        num.testing.assert_allclose(
            num.ma.filled(nanlinmean(xm, axis=2), num.nan),
            nanlinmean(num.delete(x[1:], 2, axis=2), axis=2),
            rtol=1e-12)

    def test_cascade_methods_invalid_positions(self):
        # All reduction methods give NaNs and masks at the same positions.
        from pyrocko.carpet import Carpet
        from pyrocko.squirrel.cascade import g_method_functions

        def fold(data, mask, function):
            carpet = Carpet(
                tmin=0.,
                deltat=1.,
                component_axes={'frequency': num.arange(data.shape[0])},
                data=data.copy())

            if mask is not None:
                carpet.set_mask(mask)

            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                folded = carpet.fold(4., method=function)

            mask = folded.get_mask()
            return num.isnan(folded.data) & ~mask, mask

        data = num.arange(36, dtype=float).reshape((3, 12)) / 4.
        data[0, 0:2] = num.nan             # partially NaN block
        data[0, 4:8] = num.nan             # fully NaN block
        data[1, :] = num.nan               # fully NaN component

        mask = num.zeros(data.shape, dtype=bool)
        mask[:, 4:8] = True                # fully masked block
        mask[0, 0] = True                  # partially masked block
        mask[2, 8:10] = True
        mask[2, 0:2] = True
        data[2, 2:4] = num.nan             # masked and NaN

        for mask_ in [None, mask]:
            expected = fold(data, mask_, num.nanmean)
            for method, function in g_method_functions.items():
                for a, b in zip(fold(data, mask_, function), expected):
                    assert num.array_equal(a, b), (method, mask_ is None)

        # Infinite values: NaN like with nanmean, where a block contains
        # both -inf and inf.
        data = num.zeros((2, 12))
        data[0, 0] = num.inf
        data[0, 4] = -num.inf
        data[0, 8] = num.inf
        data[0, 9] = -num.inf
        data[1, 0:4] = -num.inf
        data[1, 4:8] = num.nan

        expected = fold(data, None, num.nanmean)
        assert num.array_equal(expected[0], [[0, 0, 1], [0, 1, 0]])
        for method, function in g_method_functions.items():
            for a, b in zip(fold(data, None, function), expected):
                assert num.array_equal(a, b), method

        # With masks, compare to linmean: numpy.nanmean on masked arrays
        # also masks infinite results.
        mask = num.zeros(data.shape, dtype=bool)
        mask[0, 9] = True                  # masked -inf: block not NaN
        mask[1, 0:4] = True
        expected = fold(data, mask, g_method_functions['linmean'])
        assert num.array_equal(expected[0], [[0, 0, 0], [0, 1, 0]])
        assert num.array_equal(expected[1], [[0, 0, 0], [1, 0, 0]])
        for method, function in g_method_functions.items():
            if method != 'mean':
                for a, b in zip(fold(data, mask, function), expected):
                    assert num.array_equal(a, b), method

    def test_cascade_linmean(self):
        from pyrocko.carpet import Carpet
        from pyrocko.squirrel.cascade import cascade

        nfold = 2
        nlevels = 2
        rstate = num.random.RandomState(4)
        data = rstate.normal(size=(3, 4000))
        codes = squirrel.CodesNSLCE('N.STA..Z.MS')
        carpet = Carpet(
            codes=codes,
            tmin=0.,
            deltat=1.,
            component_axes={'frequency': num.arange(3.)},
            data=data)

        storage = squirrel.get_storage_scheme('rug-store-100')
        dir_in = tempfile.mkdtemp(dir=self.tempdir)
        dir_out = tempfile.mkdtemp(dir=self.tempdir)
        storage.set_base_path(dir_in)
        storage.save_carpets(carpet)

        sq = squirrel.Squirrel(database=squirrel.Database())
        sq.add(dir_in)
        cascade(
            sq, nlevels=nlevels, storage_path=dir_out, nfold=nfold,
            methods=['mean', 'linmean'])

        sq_out = squirrel.Squirrel(database=squirrel.Database())
        sq_out.add(dir_out)

        nblock = nfold**nlevels
        blocks = data.reshape((3, -1, nblock))
        for method, expected in [
                ('mean', num.mean(blocks, axis=2)),
                ('linmean', num.log(num.mean(num.exp(blocks), axis=2)))]:

            carpets = sq_out.get_carpets(
                codes='N.STA..Z.MS-L%s%02i' % (method, nlevels-1))

            assert len(carpets) >= 1
            for folded in carpets:
                assert folded.deltat == nblock
                istart = int(round(folded.tmin / nblock))
                num.testing.assert_allclose(
                    folded.data,
                    expected[:, istart:istart+folded.nsamples],
                    rtol=1e-5, atol=1e-5)

        # With nsamples_limit, only the best resolution is returned, for all
        # methods. Limit admits levels 0 (2 s) and 1 (4 s), not the input.
        sq_out.add(dir_in)
        for method in ['mean', 'linmean']:
            carpets = sq_out.get_carpets(
                codes=['N.STA..Z.MS', 'N.STA..Z.MS-L%s??' % method],
                tmin=0.,
                tmax=4000.,
                nsamples_limit=2500,
                join=False)

            assert len(carpets) >= 1
            for carpet in carpets:
                assert carpet.codes.extra == 'MS-L%s00' % method, method

    def test_chopper_carpet(self):

        database = squirrel.Database()
        sq = squirrel.Squirrel(database=database)
        sq.add(common.test_data_file('grf-nuke-2017.mseed'))
        sq.add(common.test_data_file('grf-nuke-2017.stationxml'))

        op = sq.default_preparator(
            frequency_min=0.1,
            frequency_max=5.)

        tmin = util.str_to_time_fillup('2017-09-03')
        tmax = util.str_to_time_fillup('2017-09-03 02')

        storage = squirrel.get_storage_scheme('rug-store-10')
        datadir = tempfile.mkdtemp(dir=self.tempdir)
        storage.set_base_path(datadir)

        for batch in op.chopper_waveforms(
                tmin=tmin,
                tmax=tmax,
                tinc=3600., snap_window=True):

            carpet = batch.as_carpet()
            carpet.codes = squirrel.merge_codes(
                carpet.component_codes, 'replace_deep')
            storage.save(carpet)

        sq2 = squirrel.Squirrel(database=database)
        sq2.add(datadir)
        sq2.get_codes() == [squirrel.CodesNSLCE('GR.GR??..BH?.RvTenz')]

        for batch in op.chopper_waveforms(
                tmin=tmin,
                tmax=tmax,
                tinc=3600., snap_window=True):

            carpet = batch.as_carpet()
            carpet.codes = squirrel.merge_codes(
                carpet.component_codes, 'replace_deep')

            with self.assertRaises(io.FileSaveError):
                storage.save(carpet)


def do_chopper(params):
    ijob, datadir, nfiles, nsamples, tmin, (group_by, mult) = params

    sq = squirrel.Squirrel(datadir, persistent='bla')
    database = sq.get_database()
    try:
        sq.add(os.path.join(datadir, 'data'))

        ntr = 0
        for tr in sq.get_waveforms(uncut=True):
            ntr += 1
            assert tr.data_len() == nsamples

        assert ntr == nfiles

        trs = sq.get_waveforms(tmin=tmin+10, tmax=tmin+200)
        for tr in trs:
            assert num.all(tr.get_ydata() == num.ones(190))

        trs = sq.get_waveforms(tmin=tmin-100, tmax=tmin+100)
        for tr in trs:
            assert len(tr.get_ydata()) == 100

        codes = sq.get_codes(kind='waveform')

        s = 0
        tinc = 122.
        sq_tmin, sq_tmax = sq.get_time_span('waveform')
        nbatches = 0
        for batch in sq.chopper_waveforms(
                tmin=None,
                tmax=sq_tmax+1.,
                tinc=tinc,
                degap=False,
                codes=codes,
                group_by=group_by):

            for tr in batch.traces:
                s += num.sum(tr.ydata)

            nbatches += 1

        assert nbatches == int(math.ceil(nsamples * nfiles / tinc)) * mult

        assert int(round(s)) == nfiles*nsamples

    finally:
        del sq
        dbm.close_database(database)

    return ijob


if __name__ == '__main__':
    unittest.main()
