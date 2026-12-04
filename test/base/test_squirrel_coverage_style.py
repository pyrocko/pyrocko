import os
import shutil
import tempfile
import unittest

from pyrocko import squirrel
from pyrocko.squirrel.model import pack_rich, unpack_rich, \
    g_rich_coverage_kinds
from pyrocko.squirrel import coverage_style as cs

from .. import common


def rich(**states):
    return pack_rich([states.get(kind, 0) for kind in g_rich_coverage_kinds])


class CoverageStyleTestCase(unittest.TestCase):

    def test_kinds_order(self):
        assert g_rich_coverage_kinds == [
            'channel', 'response', 'waveform', 'waveform_promise', 'carpet']

    def test_style_names(self):
        for states, name in [
                ({}, None),
                (dict(channel=1), 'metadata'),
                (dict(channel=1, response=1), 'metadata'),
                (dict(waveform=1), 'waveform_no_metadata'),
                (dict(channel=1, waveform=1), 'waveform_no_response'),
                (dict(channel=1, response=1, waveform=1), 'waveform'),
                (dict(channel=1, waveform_promise=1), 'promise_no_response'),
                (dict(channel=1, response=1, waveform_promise=1), 'promise'),
                (dict(channel=1, response=1, waveform=1, waveform_promise=1),
                 'waveform'),
                (dict(carpet=1), 'carpet'),
                (dict(channel=1, response=1, carpet=1), 'carpet'),
                (dict(channel=1, response=1, waveform=2), 'duplicate'),
                (dict(waveform=2), 'duplicate'),
                (dict(carpet=2), 'duplicate'),
                (dict(channel=2, response=2, waveform=1), 'check'),
                (dict(channel=2, response=2, waveform=2), 'check'),
                (dict(response=1), 'check'),
                (dict(response=1, waveform=1), 'check'),
                (dict(channel=1, response=1, waveform_promise=2), 'check'),
                (dict(waveform=1, carpet=1), 'check'),
                (dict(waveform_promise=1, carpet=1), 'check'),
                (dict(carpet=2, waveform=1), 'check')]:

            assert cs.get_coverage_style_name(rich(**states)) == name, \
                states

    def test_known_values(self):
        # Values as seen in the coverage test dataset.
        for value, name in [
                (5, 'metadata'),
                (16, 'waveform_no_metadata'),
                (17, 'waveform_no_response'),
                (21, 'waveform'),
                (26, 'check'),
                (37, 'duplicate'),
                (69, 'promise'),
                (85, 'waveform'),
                (256, 'carpet'),
                (512, 'duplicate')]:

            assert cs.get_coverage_style_name(value) == name, value

    def test_undetermined(self):
        value = rich(channel=1, response=1, waveform=3)
        assert cs.is_undetermined(value)
        assert cs.get_coverage_style_name(value) == 'waveform'
        assert not cs.is_undetermined(rich(channel=1, waveform=2))

    def test_table(self):
        table = cs.get_coverage_style_table()
        n = 4**len(g_rich_coverage_kinds)
        assert len(table['value_styles']) == n
        assert len(table['value_undetermined']) == n
        assert table['value_styles'][0] is None
        assert set(table['value_styles']) - {None} \
            <= set(table['styles'].keys())

        for name, style in cs.g_coverage_styles.items():
            assert style.color_hex.startswith('#')
            assert table['styles'][name]['color'] == style.color_hex
            assert 0.0 < style.fill_opacity <= 1.0
            assert 0.0 < style.stroke_opacity <= 1.0

        # All styles are reachable.
        assert set(table['value_styles']) - {None} \
            == set(cs.g_coverage_styles.keys())

        style = cs.get_coverage_style(21)
        assert style.color == 'whale'
        assert cs.get_coverage_style(0) is None

    def test_iter_coverage_spans(self):
        from pyrocko.squirrel.model import Coverage

        w = rich(channel=1, response=1, waveform=1)
        m = rich(channel=1, response=1)
        u = rich(channel=1, response=1, waveform=3)

        def coverage(changes):
            return Coverage(
                kind_id=None, codes=('', 'STA', '', 'LHZ', ''),
                tmin=changes[0][0] if changes else 0.,
                tmax=changes[-1][0] if changes else 10.,
                deltat=None, changes=changes)

        spans = list(cs.iter_coverage_spans(coverage(
            [(0., m), (1., w), (2., w), (3., 0), (4., u), (5., m), (6., 0)])))

        assert spans == [
            (0., 1., 'metadata', False),
            (1., 3., 'waveform', False),
            (4., 5., 'waveform', True),
            (5., 6., 'metadata', False)]

        spans = list(cs.iter_coverage_spans(coverage(
            [(0., m), (1., w), (3., 0)]), tmin=0.5, tmax=2.))

        assert spans == [
            (0.5, 1., 'metadata', False),
            (1., 2., 'waveform', False)]

        assert list(cs.iter_coverage_spans(coverage(None))) == [
            (0., 10., None, True)]

    def make_squirrel(self):
        sq = squirrel.Squirrel(database=squirrel.Database())
        sq.add([
            common.test_data_file(fn) for fn in [
                'grf-nuke-2017.mseed', 'grf-nuke-2017.stationxml']])
        return sq

    def test_rich_coverage_kinds(self):
        sq = self.make_squirrel()

        def kinds_present(coverages):
            ikinds = set()
            for coverage in coverages:
                for _, value in coverage.changes:
                    for ikind, state in enumerate(
                            unpack_rich(value)[:len(g_rich_coverage_kinds)]):
                        if state:
                            ikinds.add(g_rich_coverage_kinds[ikind])
            return ikinds

        assert {'channel', 'response', 'waveform'} \
            <= kinds_present(sq.get_rich_coverage())

        coverages = sq.get_rich_coverage(kinds=['waveform'])
        assert coverages
        assert kinds_present(coverages) == {'waveform'}
        assert all(
            cs.get_coverage_style_name(value) in (
                None, 'waveform_no_metadata')
            for coverage in coverages
            for _, value in coverage.changes)

        assert sq.get_rich_coverage(kinds=['event']) == []

    def test_plot(self):
        common.matplotlib_use_agg()
        from pyrocko.plot import coverage as coverage_plot

        sq = self.make_squirrel()
        coverages = sq.get_rich_coverage()
        tempdir = tempfile.mkdtemp()
        try:
            fn = os.path.join(tempdir, 'coverage.png')
            coverage_plot.plot(coverages, filename=fn, title='Test')
            assert os.path.getsize(fn) > 0

            fn = os.path.join(tempdir, 'empty.png')
            coverage_plot.plot([], filename=fn)
            assert os.path.getsize(fn) > 0
        finally:
            shutil.rmtree(tempdir)


if __name__ == '__main__':
    unittest.main()
