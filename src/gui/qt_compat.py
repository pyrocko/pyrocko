# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

'''
Qt binding selection and compatibility helpers.

Pyrocko's GUI applications work with PyQt6 (preferred) and PyQt5. The
binding is selected with the ``gui_toolkit`` setting in Pyrocko's config
(``auto``, ``qt6``, ``qt5``) or with the environment variable
``PYROCKO_GUI_TOOLKIT``, which takes precedence. With ``auto``, PyQt6 is
used when available, otherwise PyQt5. As an exception, ``auto`` prefers PyQt5
if both bindings are installed and PyQt6 lacks optional modules which are
available for PyQt5 (QtSvg, QtWebEngine) or VTK < 9.2 is installed, which does
not support PyQt6.

All GUI code should import the Qt modules from here (``qc``, ``qg``, ``qw``,
...) and use the helpers below where the two bindings differ.
'''

import os
import platform
import importlib
import importlib.util
import logging

from pyrocko import config

logger = logging.getLogger('pyrocko.gui.qt_compat')

# Needed by MacOS Big Sur
# https://stackoverflow.com/questions/64833558/apps-not-popping-up-on-macos-big-sur-11-0-1#_=
if platform.uname()[0] == 'Darwin':
    os.environ['QT_MAC_WANTS_LAYER'] = '1'

gui_toolkit = config.effective_gui_toolkit()

if gui_toolkit == 'qt4':
    raise Exception(
        'Pyrocko has dropped support for Qt4. The last release with Qt4 '
        'support was v2021.09.14.')


def _old_vtk_installed():
    # VTK < 9.2 does not support PyQt6.
    if importlib.util.find_spec('vtkmodules') is None:
        return False

    try:
        from vtkmodules.vtkCommonCore import vtkVersion
        return (vtkVersion.GetVTKMajorVersion(),
                vtkVersion.GetVTKMinorVersion()) < (9, 2)
    except Exception:
        return False


def _have_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ImportError:
        return False


def _optional_modules(binding):
    # Optional Qt modules, packaged separately on some systems (e.g. Debian).
    return set(
        name for name in ('QtSvg', 'QtWebEngineWidgets')
        if _have_module(binding + '.' + name))


def _prefer_pyqt5():
    # With both bindings installed, prefer PyQt5 if PyQt6 is incomplete or
    # does not work with the installed VTK.
    if not (_have_module('PyQt5') and _have_module('PyQt6')):
        return False

    if not _optional_modules('PyQt5') <= _optional_modules('PyQt6'):
        return True

    return _old_vtk_installed()


def _select_binding():
    candidates = {
        'qt6': ['PyQt6'],
        'qt5': ['PyQt5'],
        'auto': ['PyQt6', 'PyQt5']}.get(gui_toolkit)

    if gui_toolkit == 'auto' and _prefer_pyqt5():
        candidates = ['PyQt5', 'PyQt6']

    if candidates is None:
        raise Exception(
            'Invalid GUI toolkit choice: %s (choices: auto, qt6, qt5)'
            % gui_toolkit)

    errors = []
    for name in candidates:
        try:
            importlib.import_module(name + '.QtWidgets')
            return name
        except ImportError as e:
            errors.append('%s: %s' % (name, e))

    raise ImportError(
        'No usable Qt binding found (tried %s). Please install PyQt6 or '
        'PyQt5.\n  %s' % (', '.join(candidates), '\n  '.join(errors)))


qt_api = _select_binding()
qt6 = qt_api == 'PyQt6'


def _import(name):
    return importlib.import_module(qt_api + '.' + name)


PyQt = importlib.import_module(qt_api)
qc = _import('QtCore')
qg = _import('QtGui')
qw = _import('QtWidgets')
qn = _import('QtNetwork')

try:
    qsvg = _import('QtSvg')
except ImportError:
    # QtSvg is packaged separately on some systems
    qsvg = None

qprint = _import('QtPrintSupport')
sip = _import('sip')

try:
    qtest = _import('QtTest')
except ImportError:
    qtest = None

if qt6:
    QOpenGLWidget = _import('QtOpenGLWidgets').QOpenGLWidget
else:
    QOpenGLWidget = qw.QOpenGLWidget

PYQT_VERSION_STR = qc.PYQT_VERSION_STR
QT_VERSION_STR = qc.QT_VERSION_STR

# QAction, QActionGroup and QShortcut live in QtGui in Qt6, in QtWidgets in
# Qt5. Make them available from both qg and qw with both bindings (qw for
# compatibility with existing user snufflings).
for _name in ('QAction', 'QActionGroup', 'QShortcut'):
    if qt6:
        setattr(qw, _name, getattr(qg, _name))
    else:
        setattr(qg, _name, getattr(qw, _name))

import matplotlib  # noqa

try:
    from matplotlib.backends import backend_registry
    _mpl_backends = backend_registry.list_all()
except ImportError:
    _mpl_backends = matplotlib.rcsetup.all_backends

_qt_backend_available = 'qtagg' in [b.lower() for b in _mpl_backends]

if not _qt_backend_available:
    logger.warning(
        'Matplotlib QtAgg backend is not available. Snufflings drawing '
        'matplotlib figures may not work properly.')

if matplotlib.get_backend().find('Qt4') != -1:
    matplotlib.use('QtAgg')

# Application attribute has to be set for QWebView
qw.QApplication.setAttribute(
    qc.Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)


def getSaveFileName(*args, **kwargs):
    return qw.QFileDialog.getSaveFileName(*args, **kwargs)[0]


class QPixmapCache(qg.QPixmapCache):
    def cached(self, key):
        return self.find(key)


def get_em(painter):
    return painter.boundingRect(qc.QRectF(), 0, 'M').width()


def event_pos(event):
    '''
    Get position of a mouse or wheel event in widget coordinates (QPoint).
    '''
    if qt6:
        return event.position().toPoint()
    else:
        if isinstance(event, qg.QWheelEvent):
            return event.position().toPoint()
        return event.pos()


def event_global_pos(event):
    '''
    Get position of a mouse or wheel event in global coordinates (QPoint).
    '''
    if qt6:
        return event.globalPosition().toPoint()
    else:
        if isinstance(event, qg.QWheelEvent):
            return event.globalPosition().toPoint()
        return event.globalPos()


def touch_points(event):
    '''
    Get touch points of a touch event.
    '''
    if qt6:
        return event.points()
    else:
        return event.touchPoints()


def touch_point_pos(touch_point):
    '''
    Get position of a touch point (QPointF).
    '''
    if qt6:
        return touch_point.position()
    else:
        return touch_point.pos()


def touch_point_start_pos(touch_point):
    '''
    Get start position of a touch point (QPointF).
    '''
    if qt6:
        return touch_point.pressPosition()
    else:
        return touch_point.startPos()


def add_action(menu, *args):
    '''
    Add action to a menu or widget: ``add_action(menu, [icon,] text, slot[,
    shortcut])``.

    The argument order of ``QMenu.addAction`` differs between PyQt5 (slot
    before shortcut) and PyQt6 (shortcut before slot).
    '''
    if args and isinstance(args[0], qg.QIcon):
        icon, args = args[:1], args[1:]
    else:
        icon = ()

    text, slot = args[:2]
    if len(args) == 2:
        return menu.addAction(*icon, text, slot)

    shortcut, = args[2:]
    if qt6:
        return menu.addAction(*icon, text, shortcut, slot)
    else:
        return menu.addAction(*icon, text, slot, shortcut)


def get_web_view_class():
    '''
    Get the QWebEngineView class (raises ImportError if not available).
    '''
    mod = _import('QtWebEngineWidgets')
    return mod.QWebEngineView
