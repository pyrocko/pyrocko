import unittest

from pyrocko.squirrel.model import pack_rich, g_rich_coverage_kinds
from pyrocko.squirrel import coverage_style as cs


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


if __name__ == '__main__':
    unittest.main()
