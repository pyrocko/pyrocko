import unittest
from .. import common
import tempfile
import os
import platform
import gc

import numpy as num

from pyrocko import util, model
from pyrocko.pile import make_pile
from pyrocko import config, trace

if common.have_gui():  # noqa
    from pyrocko.gui.qt_compat import qc, qw, qtest
    QTest = qtest.QTest

    from pyrocko.gui.snuffler.snuffler_app import SnufflerWindow
    from pyrocko.gui.snuffler import pile_viewer as pyrocko_pile_viewer
    from pyrocko.gui import util as gui_util
    from pyrocko.gui.snuffler import snuffling

    class DummySnuffling(snuffling.Snuffling):

        def setup(self):
            self.set_name('DummySnuffling')

        def call(self):
            figframe = self.figure_frame()
            ax = figframe.gca()
            ax.plot([0, 1], [0, 1])
            figframe.draw()

            self.enable_pile_changed_notifications()

            self.pixmap_frame()
            # try:
            #     self.web_frame()
            # except ImportError as e:
            #     raise unittest.SkipTest(str(e))

            self.get_pile()

    no_gui = False
else:
    no_gui = True


@common.require_gui
class SnufflerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        '''
        Create a reusable snuffler instance for all tests cases.
        '''
        super(SnufflerTest, cls).setUpClass()
        if no_gui:  # nosetests runs this even when class is has @skip
            return

        from pyrocko.gui import util as gui_util

        cls.app = gui_util.get_app()

        fpath = common.test_data_file('test2.mseed')
        cls.win = SnufflerWindow(pile=cls.make_pile(fpath), instant_close=True)
        cls.app.set_main_window(cls.win)
        cls.pile_viewer = cls.win.pile_viewer
        cls.viewer = cls.win.pile_viewer.viewer
        pv = cls.pile_viewer
        cls.main_control_defaults = dict(
            highpass_control=pv.highpass_control.get_value(),
            lowpass_control=pv.lowpass_control.get_value(),
            gain_control=pv.gain_control.get_value(),
            rot_control=pv.rot_control.get_value())

    @classmethod
    def make_pile(cls, fpath):
        return make_pile(fpath, show_progress=False)

    @classmethod
    def tearDownClass(cls):
        '''
        Quit snuffler.
        '''
        if no_gui:  # nosetests runs this even when class is has @skip
            return

        cls.app.closeAllWindows()
        del cls.win
        del cls.pile_viewer
        del cls.viewer
        gc.collect()

    def setUp(self):
        '''
        reset GUI
        '''
        for k, v in self.main_control_defaults.items():
            getattr(self.pile_viewer, k).set_value(v)

        self.initial_trange = self.viewer.get_time_range()
        self.viewer.set_tracks_range(
            [0, self.viewer.ntracks_shown_max])
        self.tempfiles = []

    def tearDown(self):
        self.clear_all_markers()
        for tempfn in self.tempfiles:
            os.remove(tempfn)

        self.viewer.set_time_range(*self.initial_trange)

    def get_tempfile(self):
        fh, tempfn = tempfile.mkstemp()
        os.close(fh)
        self.tempfiles.append(tempfn)
        return tempfn

    def write_to_input_line(self, text):
        '''emulate writing to inputline and press return'''
        pv = self.pile_viewer
        il = pv.inputline
        QTest.keyPress(pv, ':')
        QTest.keyClicks(il, text)
        QTest.keyPress(il, qc.Qt.Key.Key_Return)

    def clear_all_markers(self):
        pv = self.pile_viewer
        QTest.keyPress(pv, 'A', qc.Qt.KeyboardModifier.ShiftModifier, 10)
        QTest.keyPress(pv, qc.Qt.Key.Key_Backspace)
        self.assertEqual(len(pv.viewer.get_markers()), 0)

    def trigger_menu_item(self, qmenu, action_text, dialog=False):
        ''' trigger a QMenu QAction with action_text. '''

        for iaction, action in enumerate(qmenu.actions()):
            if action.text() == action_text:

                if dialog:
                    def closeDialog():
                        dlg = self.snuffler.activeModalWidget()
                        QTest.keyClick(dlg, qc.Qt.Key.Key_Escape)

                    qc.QTimer.singleShot(150, closeDialog)

                action.trigger()
                break

    def get_slider_position(self, slider):
        style = slider.style()
        opt = qw.QStyleOptionSlider()
        return style.subControlRect(
            qw.QStyle.ComplexControl.CC_Slider, opt,
            qw.QStyle.SubControl.SC_SliderHandle, slider)

    def drag_slider(self, slider):
        ''' Click *slider*, drag from one side to the other, release mouse
        button repeat to restore inital state'''
        position = self.get_slider_position(slider)
        QTest.mouseMove(slider, pos=position.topLeft())
        QTest.mousePress(slider, qc.Qt.MouseButton.LeftButton)
        QTest.mouseMove(slider, pos=position.bottomRight())
        QTest.mouseRelease(slider, qc.Qt.MouseButton.LeftButton)
        QTest.mousePress(slider, qc.Qt.MouseButton.LeftButton)
        QTest.mouseMove(slider, pos=position.topLeft())
        QTest.mouseRelease(slider, qc.Qt.MouseButton.LeftButton)

    def add_one_pick(self):
        '''Add a single pick to pile_viewer'''
        pv = self.pile_viewer
        QTest.mouseDClick(pv.viewer, qc.Qt.MouseButton.LeftButton)
        position_tl = pv.pos()
        geom = pv.frameGeometry()
        QTest.mouseMove(pv.viewer, pos=position_tl)
        QTest.mouseMove(pv.viewer, pos=(qc.QPoint(
            position_tl.x()+geom.x() // 2, position_tl.y()+geom.y() // 2)))

        # This should be done also by mouseDClick().
        QTest.mouseRelease(pv.viewer, qc.Qt.MouseButton.LeftButton)
        QTest.mouseClick(pv.viewer, qc.Qt.MouseButton.LeftButton)

    def test_main_control_sliders(self):
        self.drag_slider(self.pile_viewer.highpass_control.slider)
        self.drag_slider(self.pile_viewer.lowpass_control.slider)
        self.drag_slider(self.pile_viewer.gain_control.slider)
        self.drag_slider(self.pile_viewer.rot_control.slider)

    def test_blacklist_empty(self):
        viewer = self.viewer
        pattern = 'en.e3309.11.BHZ'
        try:
            # Channel of the test data file has data in the initial time
            # range.
            viewer.add_blacklist_pattern('empty')
            assert pattern not in viewer.blacklist
            viewer.clear_blacklist()

            # No data in this time range.
            tmin, tmax = self.initial_trange
            viewer.set_time_range(tmax + 3600., tmax + 7200.)
            viewer.add_blacklist_pattern('empty')
            assert pattern in viewer.blacklist

        finally:
            viewer.clear_blacklist()

    def test_inputline(self):
        initrange = self.viewer.shown_tracks_range

        self.write_to_input_line('hide W.X.Y.Z')
        self.write_to_input_line('unhide W.X.Y.Z')
        self.pile_viewer.update()

        self.write_to_input_line('hide *')
        self.pile_viewer.update()

        assert self.viewer.shown_tracks_range == (0, 1)
        self.write_to_input_line('unhide')

        assert self.viewer.shown_tracks_range == initrange

        self.write_to_input_line('markers')
        self.write_to_input_line('markers 4')
        self.write_to_input_line('markers all')

        # should error
        self.write_to_input_line('scaling 1000.')
        self.write_to_input_line('scaling -1000. 1000.')

        gotos = ['2015-01-01 00:00:00',
                 '2015-01-01 00:00',
                 '2015-01-01 00',
                 '2015-01-01',
                 '2015-01',
                 '2015']

        for gt in gotos:
            self.write_to_input_line('goto %s' % gt)

        # test some false input
        self.write_to_input_line('asdf')
        QTest.keyPress(self.pile_viewer.inputline, qc.Qt.Key.Key_Escape)

    def test_drawing_optimization(self):
        n = 505
        lats = num.random.uniform(-90., 90., n)
        lons = num.random.uniform(-180., 180., n)
        events = []
        for i, (lat, lon) in enumerate(zip(lats, lons)):
            events.append(
                model.Event(time=i, lat=lat, lon=lon, name='XXXX%s' % i))

        self.viewer.add_event(events[-1])
        assert len(self.viewer.markers) == 1
        self.viewer.add_events(events)
        assert len(self.viewer.markers) == n + 1

        self.viewer.set_time_range(-500., 5000)
        self.viewer.set_time_range(0., None)
        self.viewer.set_time_range(None, 0.)

    def test_follow(self):
        self.viewer.follow(10.)
        self.viewer.unfollow()

    def test_save_image(self):
        from pyrocko.gui.qt_compat import qsvg
        if qsvg is not None:
            tempfn_svg = self.get_tempfile() + '.svg'
            self.viewer.savesvg(fn=tempfn_svg)

        tempfn_png = self.get_tempfile() + '.png'
        self.viewer.savesvg(fn=tempfn_png)

    def test_read_events(self):
        event = model.Event()
        tempfn = self.get_tempfile()
        model.event.dump_events([event], tempfn)
        self.viewer.read_events(tempfn)

    def test_add_remove_stations(self):
        n = 10
        lats = num.random.uniform(-90., 90., n)
        lons = num.random.uniform(-180., 180., n)
        stations = [
            model.station.Station(network=str(i), station=str(i),
                                  lat=lat, lon=lon) for i, (lat, lon) in
            enumerate(zip(lats, lons))
        ]
        tempfn = self.get_tempfile()
        model.station.dump_stations(stations, tempfn)
        self.viewer.open_stations(fns=[tempfn])
        last = stations[-1]
        self.assertTrue(self.viewer.has_station(last))
        self.viewer.get_station((last.network, last.station))

        s = snuffling.Snuffling()
        s._viewer = self.viewer
        stations = s.get_stations()
        self.assertEqual(len(stations), len(set(map(id, stations))))

    def test_stations_from_squirrel(self):
        from pyrocko.io import stationxml
        from pyrocko.gui.util import EventMarker

        v = self.viewer

        # StationXML stations have location '*' in Squirrel, which is merged
        # with the stations derived from the channels.
        v.open_stations_xml(fns=[common.test_data_file('geeil.geofon.xml')])
        station = v.get_station(('GE', 'EIL'))
        self.assertEqual(station.nsl(), ('GE', 'EIL', ''))
        self.assertEqual(
            sorted(cha.name for cha in station.channels),
            ['BHE', 'BHN', 'BHZ'])

        s = snuffling.Snuffling()
        s._viewer = v
        stations = s.get_stations()
        self.assertEqual(len(stations), len(set(map(id, stations))))
        self.assertEqual(
            [st.nsl() for st in stations if st.nsl()[:2] == ('GE', 'EIL')],
            [('GE', 'EIL', '')])

        # Station moved: the epoch is selected by the active event's time,
        # or else by the time span of the waveforms.
        tmove = util.str_to_time('2008-01-01 00:00:00')
        self.assertTrue(v.get_data_time_span()[1] > tmove)

        for lat, tmin, tmax in [(10., None, tmove), (20., tmove, None)]:
            sx = stationxml.FDSNStationXML.from_pyrocko_stations([
                model.Station(
                    'XM', 'MOVE', '', lat=lat, lon=0.,
                    channels=[model.Channel('BHZ', azimuth=0., dip=-90.)])])

            for sta in sx.network_list[0].station_list:
                sta.start_date = tmin
                sta.end_date = tmax
                for cha in sta.channel_list:
                    cha.start_date = tmin
                    cha.end_date = tmax

            v.add_station_xmls([sx])

        def lat():
            return v.get_station(('XM', 'MOVE')).lat

        self.assertEqual(lat(), 20.)

        event = model.Event(
            lat=0., lon=10., time=util.str_to_time('2005-01-01 00:00:00'))
        marker = EventMarker(event)
        v.add_marker(marker)
        try:
            v.set_active_event_marker(marker)
            self.assertEqual(lat(), 10.)
            # Event relative data is set on the new station objects.
            self.assertAlmostEqual(
                v.get_station(('XM', 'MOVE')).dist_deg, 14.1, places=1)

        finally:
            v.deactivate_event_marker()

        self.assertEqual(lat(), 20.)

        # Stations added in memory take precedence and survive updates.
        v.add_stations([model.Station('XM', 'MOVE', '', lat=30., lon=0.)])
        self.assertEqual(lat(), 30.)
        v.update_stations(force=True)
        self.assertEqual(lat(), 30.)

    def test_catalog_events(self):
        v = self.viewer

        # Events far from the waveforms of the other tests.
        t0 = util.str_to_time('2030-01-01 00:00:00')
        events = [
            model.Event(
                lat=0., lon=0., time=t0 + i*10.,
                magnitude=float(i % 7), name='cat%i' % i)
            for i in range(250)]

        fn = self.get_tempfile()
        model.dump_events(events, fn)
        v.get_squirrel().add(fn, format='pyrocko_events')
        show_all = v.show_all
        try:
            # Keep the time range when the view is painted.
            v.show_all = False

            # Zoomed out: only the largest events are shown.
            v.set_time_range(t0 - 5., t0 + 2500.)
            evs, truncated = v.get_catalog_events()
            self.assertTrue(truncated)
            self.assertEqual(
                len(evs), pyrocko_pile_viewer.CATALOG_EVENTS_LIMIT)
            mags = [ev.magnitude for ev in evs]
            self.assertEqual(mags, sorted(mags, reverse=True))

            # Zoomed in: all events in the view.
            v.set_time_range(t0 - 5., t0 + 95.)
            evs, truncated = v.get_catalog_events()
            self.assertFalse(truncated)
            self.assertEqual(
                sorted(ev.name for ev in evs),
                sorted('cat%i' % i for i in range(10)))

            # Catalog events are not markers.
            self.assertEqual(
                [m for m in v.get_markers()
                 if isinstance(m, gui_util.EventMarker)], [])

            # Clicking an event turns it into a selected event marker,
            # which is no longer shown in the catalog layer.
            v.grab()
            ev = max(evs, key=lambda ev: ev.magnitude)
            x = int(round(v.time_projection(ev.time)))
            y = v.height() // 2
            self.assertIs(v.catalog_event_under_cursor(x), ev)
            QTest.mouseClick(
                v, qc.Qt.MouseButton.LeftButton, pos=qc.QPoint(x, y))

            markers = [
                m for m in v.get_markers()
                if isinstance(m, gui_util.EventMarker)]
            self.assertEqual(len(markers), 1)
            self.assertEqual(markers[0].get_event().name, ev.name)
            self.assertEqual(v.selected_markers(), markers)

            evs2, _ = v.get_catalog_events()
            self.assertEqual(len(evs2), 9)
            self.assertNotIn(ev.name, [e.name for e in evs2])

            # The promoted marker can be made the active event.
            v.set_event_marker_as_origin()
            self.assertIs(v.get_active_event(), markers[0].get_event())
            v.deactivate_event_marker()

            # Dragging the view does not promote events.
            ev = max(evs2, key=lambda ev: ev.magnitude)
            x = int(round(v.time_projection(ev.time)))
            QTest.mousePress(
                v, qc.Qt.MouseButton.LeftButton, pos=qc.QPoint(x, y))
            v.grab()
            state = v._catalog_state

            # Pan the view directly, as not all Qt versions turn
            # QTest.mouseMove into a drag.
            v.set_time_range(v.tmin - 10., v.tmax - 10.)

            # No new queries while dragging, but after the release.
            v.grab()
            self.assertEqual(v._catalog_state, state)
            QTest.mouseRelease(
                v, qc.Qt.MouseButton.LeftButton, pos=qc.QPoint(x + 50, y))
            v.grab()
            self.assertEqual(v._catalog_state[:2], (v.tmin, v.tmax))
            self.assertNotEqual(v._catalog_state, state)
            self.assertEqual(
                len([m for m in v.get_markers()
                     if isinstance(m, gui_util.EventMarker)]), 1)

            # The layer can be switched off.
            v.menuitem_showevents.setChecked(False)
            self.assertEqual(v.get_catalog_events(), ([], False))
            v.menuitem_showevents.setChecked(True)

        finally:
            v.show_all = show_all
            v.get_squirrel().remove(fn)

    def test_restitution(self):
        from pyrocko.io import stationxml

        v = self.viewer
        fpath = common.test_data_file('geeil.geofon.xml')
        v.open_stations_xml(fns=[fpath])

        nslc = ('GE', 'EIL', '', 'BHZ')
        sq = v.get_squirrel()
        cha = sq.get_channels(codes='.'.join(nslc))[0]
        tmin = cha.tmin + 86400.
        tmax = tmin + 3600.

        sx = stationxml.load_xml(filename=fpath)
        resp_classic = sx.get_pyrocko_response(nslc, timespan=(tmin, tmax))
        freqs = num.logspace(-3, num.log10(0.45 / cha.deltat), 20)

        resp = v.get_instrument_response(nslc, tmin, tmax)
        num.testing.assert_allclose(
            resp.evaluate(freqs), resp_classic.evaluate(freqs), rtol=1e-3)

        self.assertIsNone(
            v.get_instrument_response(('GE', 'XXX', '', 'BHZ'), tmin, tmax))

        # In-memory StationXML, as given to snuffle(station_xmls=...).
        sx.network_list[0].code = 'XY'
        v.add_station_xmls([sx])
        resp = v.get_instrument_response(('XY',) + nslc[1:], tmin, tmax)
        num.testing.assert_allclose(
            resp.evaluate(freqs), resp_classic.evaluate(freqs), rtol=1e-3)

        # Restitution in the display. The extra code must match: the
        # response, from StationXML, has an empty extra code.
        traces = [
            trace.Trace(
                *nslc, extra=extra, tmin=tmin, deltat=cha.deltat,
                ydata=num.random.normal(size=int(600. / cha.deltat)) * 1e6)
            for extra in ('', 'RMS')]

        self.assertIsNone(
            v.get_instrument_response(nslc, tmin, tmax, extra='RMS'))

        ticket = v.add_traces(traces)
        v.set_time_range(tmin + 100., tmin + 120.)
        try:
            v.menuitem_remove_resp.setChecked(True)
            for fft_filtering in (True, False):
                v.menuitem_fft_filtering.setChecked(fft_filtering)
                for tr in traces:
                    processed = v.prepare_cutout2(
                        v.tmin, v.tmax,
                        trace_selector=lambda x: x.nslc_id == nslc
                        and x.extra == tr.extra)

                    self.assertEqual(len(processed), 1)
                    ratio = num.max(num.abs(processed[0].ydata)) \
                        / num.max(num.abs(tr.ydata))

                    if tr.extra == '':
                        # Sensitivity is about 6e8 counts/(m/s).
                        self.assertTrue(1e-10 < ratio < 1e-7)
                    else:
                        self.assertTrue(0.1 < ratio < 10.)

        finally:
            v.menuitem_remove_resp.setChecked(False)
            v.menuitem_fft_filtering.setChecked(False)
            v.release_data([ticket])

    def test_markers(self):
        self.add_one_pick()
        pv = self.pile_viewer
        self.assertEqual(pv.viewer.get_active_event(), None)

        conf = config.config('snuffler')

        # test kinds and phases
        kinds = range(5)
        fkey_map = pyrocko_pile_viewer.fkey_map

        for k in kinds:
            for fkey, fkey_int in fkey_map.items():
                fkey_int += 1
                QTest.keyPress(pv, fkey)
                QTest.keyPress(pv, str(k))

                if fkey_int != 10:
                    want = conf.phase_key_mapping.get(
                        'F%s' % fkey_int, 'Undefined')
                else:
                    want = None
                m = pv.viewer.get_markers()[0]
                self.assertEqual(m.kind, k)
                if want:
                    self.assertEqual(m.get_phasename(), want)

    def test_load_waveforms(self):
        self.viewer.load('data', regex=r'\w+.mseed')
        self.assertFalse(self.viewer.get_pile().is_empty())

    def test_add_traces(self):
        trs = []
        for i in range(3):
            trs.append(
                trace.Trace(network=str(i), tmin=num.random.uniform(1),
                            ydata=num.random.random(100),
                            deltat=num.random.random())
            )
        self.viewer.add_traces(trs)

    def test_extra_codes(self):
        # Traces differing only in the extra code are shown in separate
        # tracks. Markers, which have no extra code, are mapped to the first
        # of them.
        viewer = self.viewer
        tmin = util.str_to_time('2020-01-01 00:00:00')
        trs = [
            trace.Trace(
                'XX', 'EXTRA', '', 'BHZ', extra=extra, tmin=tmin, deltat=1.0,
                ydata=num.random.random(100))
            for extra in ['', 'MS']]

        ticket = viewer.add_traces(trs)
        try:
            viewer.set_gathering()
            keys = [
                key for key in viewer.track_keys if key[:-1][-4:]
                == ('XX', 'EXTRA', '', 'BHZ')]

            assert sorted(key[-1] for key in keys) == ['', 'MS']
            for key in keys:
                itrack = viewer.key_to_row[key]
                pattern = viewer.track_patterns[itrack]
                assert tuple(pattern) == ('XX', 'EXTRA', '', 'BHZ', key[-1])

            itrack_plain = viewer.key_to_row[
                [key for key in keys if key[-1] == ''][0]]

            assert viewer.key_to_row_any_extra[keys[0][:-1]] == itrack_plain

            viewer.set_time_range(tmin, tmin + 100.)
            self.pile_viewer.update()
            gui_util.get_app().processEvents()

            def extras_shown():
                return sorted(
                    key[-1] for key in viewer.track_keys
                    if key[:-1][-4:] == ('XX', 'EXTRA', '', 'BHZ'))

            # Four-part patterns match whatever the extra code is, five-part
            # patterns include it.
            for command, expect in [
                    ('hide XX.EXTRA..BHZ', []),
                    ('hide XX.EXTRA..BHZ.MS', ['']),
                    ('hide e MS', ['']),
                    ('hide e ?*', ['']),
                    ('hide XX.EXTRA..BHZ.', ['MS']),
                    ('c BHZ', ['', 'MS']),
                    ('e MS', ['MS']),
                    ('n XX', ['', 'MS'])]:

                self.write_to_input_line(command)
                assert extras_shown() == expect, command
                if command.startswith('hide'):
                    self.write_to_input_line('unhide')
                else:
                    self.write_to_input_line(command.split()[0])

                assert extras_shown() == ['', 'MS']

        finally:
            viewer.release_data([ticket])
            viewer.clear_blacklist()
            viewer.set_quick_filter_patterns(None)
            viewer.set_gathering()

    def test_event_marker(self):
        pv = self.pile_viewer
        self.add_one_pick()

        # select all markers
        QTest.keyPress(pv, 'a', qc.Qt.KeyboardModifier.ShiftModifier, 100)

        # convert to EventMarker
        QTest.keyPress(pv, 'e')

        QTest.keyPress(pv, 'd')

        for m in pv.viewer.get_markers():
            self.assertTrue(isinstance(m, gui_util.EventMarker))

    def test_load_save_markers(self):
        nmarkers = 505
        times = list(map(util.to_time_float, num.arange(nmarkers)))
        markers = [gui_util.Marker(tmin=t, tmax=t,
                                   nslc_ids=[('*', '*', '*', '*'), ])
                   for t in times]

        tempfn = self.get_tempfile()
        tempfn_selected = self.get_tempfile()

        self.viewer.add_markers(markers)
        self.viewer.write_selected_markers(
            fn=tempfn_selected)
        self.viewer.write_markers(fn=tempfn)

        self.viewer.read_markers(fn=tempfn_selected)
        self.viewer.read_markers(fn=tempfn)

        for k in 'pnPN':
            QTest.keyPress(self.pile_viewer, k)

        self.viewer.go_to_time(-20., 20)
        self.pile_viewer.update()
        self.viewer.update()
        assert len(self.viewer.markers) != 0
        assert len(self.viewer.markers) == nmarkers * 2
        len_before = len(self.viewer.markers)
        self.viewer.remove_marker(
            self.viewer.markers[0])
        assert len(self.viewer.markers) == len_before-1
        self.viewer.remove_markers(self.viewer.markers)
        assert len(self.viewer.markers) == 0

    def test_actions(self):
        # Click through many menu option combinations that do not require
        # further interaction. Activate options in pairs of two.

        pv = self.pile_viewer
        tinit = pv.viewer.tmin
        tinitlen = pv.viewer.tmax - pv.viewer.tmin

        non_dialog_actions = [
            'Indivdual Scale',
            'Common Scale',
            'Common Scale per Station',
            'Common Scale per Component',
            'Scaling based on Minimum and Maximum',
            'Scaling based on Mean +- 2 x Std. Deviation',
            'Scaling based on Mean +- 4 x Std. Deviation',
            'Sort by Names',
            'Sort by Distance',
            'Sort by Azimuth',
            'Sort by Distance in 12 Azimuthal Blocks',
            'Sort by Backazimuth',
            '3D distances',
            'Subsort by Network, Station, Location, Channel',
            'Subsort by Network, Station, Channel, Location',
            'Subsort by Station, Network, Channel, Location',
            'Subsort by Location, Network, Station, Channel',
            'Subsort by Channel, Network, Station, Location',
            'Subsort by Network, Station, Channel (Grouped by Location)',
            'Subsort by Station, Network, Channel (Grouped by Location)',
        ]

        dialog_actions = [
            'Open waveform files...',
            'Open waveform directory...',
            'Open station files...',
            'Save markers...',
            'Save selected markers...',
            'Open marker file...',
            'Open event file...',
            'Save as SVG|PNG',
            ]

        options = [
            'Antialiasing',
            'Liberal Fetch Optimization',
            'Clip Traces',
            'Show Boxes',
            'Color Traces',
            'Show Scale Ranges',
            'Show Scale Axes',
            'Show Zero Lines',
            'Fix Scale Ranges',
            'Allow Downsampling',
            'Allow Degapping',
            'FFT Filtering',
            'Bandpass is Lowpass + Highpass',
            'Watch Files',
        ]

        # create an event marker and activate it
        self.add_one_pick()

        keys = list('mAhefrRh+-fgc?')
        keys.extend([qc.Qt.Key.Key_PageUp, qc.Qt.Key.Key_PageDown])

        def fire_key(x):
            QTest.keyPress(self.pile_viewer, key)

        for key in keys:
            QTest.qWait(100)
            fire_key(key)

        event = model.Event()
        markers = pv.viewer.get_markers()
        self.assertEqual(len(markers), 1)
        markers[0]._event = event

        pv.viewer.set_active_event(event)
        pv.viewer.set_event_marker_as_origin()

        right_click_menu = self.viewer.menu

        for action_text in dialog_actions:
            self.trigger_menu_item(right_click_menu, action_text, dialog=True)

        for action_text in non_dialog_actions:
            for oa in options:
                for ob in options:
                    self.trigger_menu_item(right_click_menu, action_text)
                    self.trigger_menu_item(right_click_menu, oa)
                    self.trigger_menu_item(right_click_menu, ob)

                options.remove(oa)

        self.viewer.go_to_event_by_name(event.name)
        self.viewer.go_to_time(tinit, tinitlen)

    @unittest.skipIf(
        platform.system() != 'Windows' and os.getuid() == 0,
        'does not like to run as root')
    def test_frames(self):
        frame_snuffling = DummySnuffling()

        self.viewer.add_snuffling(frame_snuffling)
        frame_snuffling.call()

        # close three opened frames
        QTest.keyPress(self.pile_viewer, 'd')
        QTest.keyPress(self.pile_viewer, 'd')
        QTest.keyPress(self.pile_viewer, 'd')


@common.require_gui
class SnufflerSquirrelTest(SnufflerTest):
    '''
    Same tests, with the data provided through a Squirrel.
    '''

    @classmethod
    def make_pile(cls, fpath):
        from pyrocko import squirrel
        sq = squirrel.Squirrel()
        sq.add(fpath)
        return sq.pile
