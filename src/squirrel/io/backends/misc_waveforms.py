# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

'''
Squirrel IO adaptor for further waveform formats supported by
:py:mod:`pyrocko.io`.

Covers formats without a dedicated Squirrel IO adaptor: ``segy``,
``seisan`` (also ``seisan.l`` and ``seisan.b``), ``kan``, ``gse1``,
``gse2``, ``gcf``, ``suds``, ``css`` and ``hdf5_idas``. Only ``gse1``,
``gse2``, ``gcf`` and ``suds`` can be detected automatically, the others
must be given explicitly.

The files are indexed by reading only their headers. Accessing any of the
traces of a file loads the complete file.
'''

from pyrocko.io.io_common import get_stats, touch, FileLoadError  # noqa
from ... import model


g_formats = [
    'segy', 'seisan', 'seisan.l', 'seisan.b', 'kan', 'gse1', 'gse2', 'gcf',
    'suds', 'css', 'hdf5_idas']


def provided_formats():
    return list(g_formats)


def detect(first512):
    from pyrocko.io import gse1, gse2, gcf, suds, hdf5_idas

    for mod, format in [
            (gse1, 'gse1'),
            (gse2, 'gse2'),
            (gcf, 'gcf'),
            (suds, 'suds'),
            (hdf5_idas, 'hdf5_idas')]:

        if mod.detect(first512):
            return format

    return None


def iload(format, file_path, segment, content):
    assert format in g_formats

    from pyrocko import io

    load_data = 'waveform' in content

    try:
        for itr, tr in enumerate(io.iload(
                file_path, format=format, getdata=load_data)):

            nsamples = int(round((tr.tmax - tr.tmin) / tr.deltat)) + 1

            nut = model.make_waveform_nut(
                file_segment=0,
                file_element=itr,
                codes=tr.codes,
                tmin=tr.tmin,
                tmax=tr.tmin + tr.deltat * nsamples,
                deltat=tr.deltat)

            if load_data:
                nut.content = tr

            yield nut

    except FileLoadError:
        raise

    except Exception as e:
        # Readers of these formats may fail with arbitrary errors on
        # unexpected input. Let Squirrel skip the file instead of aborting.
        raise FileLoadError(
            'Failed to read %s file %s: %s' % (format, file_path, str(e)))
