# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------
'''
File IO module for the YAFF traces format.

The extra code of a trace is stored in an optional record entry, only if it
is not empty, so that files of traces without extra code can still be read by
older versions of Pyrocko.
'''

import os
from struct import unpack

from pyrocko.file import (File, numtype2type, NoDataAvailable,
                          size_record_header, FileError)
from pyrocko import trace
from pyrocko.util import ensuredirs
from .io_common import FileLoadError, FileSaveError

record_formats = {

    'trace': {
        'network': 'string',
        'station': 'string',
        'location': 'string',
        'channel': 'string',
        'extra': 'string',
        'tmin': 'time_string',
        'tmax': 'time_string',
        'deltat': 'f8',
        'ydata': ('@i2', '@i4', '@i8', '@i2', '@i4', '@i8',  '@f4', '@f8'),
    },
}

optional_entries = {
    'trace': {'extra'},
}


def extract(tr, format):
    d = {}
    for k in format.keys():
        d[k] = getattr(tr, k)
    return d


class TracesFileIO(File):

    def __init__(self, file):
        File.__init__(
            self, file,
            type_label='YAFF',
            version='0000',
            record_formats=record_formats,
            optional_entries=optional_entries)

    def get_type(self, key, value):
        return numtype2type[value.dtype.type]

    def from_dict(self, d):
        if d.get('extra') is None:
            d['extra'] = ''

        return trace.Trace(**d)

    def to_dict(self, tr):
        d = extract(tr, record_formats['trace'])
        if not d['extra']:
            d['extra'] = None

        return d

    def load(self, load_data=True):
        position = self._f.tell()
        offset = position
        while True:
            try:
                r = self.next_record()
                offset = position

                if r.type == 'trace':
                    exclude = None
                    if not load_data:
                        exclude = ('ydata',)

                    d = r.unpack(exclude=exclude)
                    tr = self.from_dict(d)
                    tr.meta = {
                        'offset': offset,
                    }

                    yield tr

                position += r.size_record

            except NoDataAvailable:
                break

    def save(self, traces):
        for tr in traces:
            r = self.add_record('trace', make_hash=True)
            r.pack(self.to_dict(tr))
            r.close()


def iload(filename, load_data=True, offset=0, nsegments=0):
    f = None
    tf = None
    try:
        f = open(filename, 'rb')
        f.seek(offset, os.SEEK_SET)
        tf = TracesFileIO(f)
        isegment = 0
        for tr in tf.load(load_data=load_data):
            yield tr
            isegment += 1
            if isegment == nsegments:
                break

    except (OSError, FileError) as e:
        raise FileLoadError(e)

    finally:
        if tf is not None:
            tf.close()
        if f is not None:
            f.close()


def save(traces, filename_template, additional={}, max_open_files=10,
         overwrite=True):

    fns = set()
    open_files = {}

    def close_files():
        while open_files:
            open_files.popitem()[1].close()

    for tr in traces:
        fn = tr.fill_template(filename_template, **additional)

        if fn not in open_files:
            if len(open_files) >= max_open_files:
                close_files()

            if fn not in fns:
                if not overwrite and os.path.exists(fn):
                    raise FileSaveError('file exists: %s' % fn)

                ensuredirs(fn)

            open_files[fn] = open(fn, ['wb', 'ab'][fn in fns])
            fns.add(fn)

        tf = TracesFileIO(open_files[fn])
        tf.save([tr])
        tf.close()

    close_files()

    return list(fns)


def detect(first512):

    if len(first512) < size_record_header:
        return False

    label, version, size_record, size_payload, hash, type = unpack(
        '>4s4sQQ20s20s', first512[:size_record_header])

    if label == b'YAFF' and version == b'0000' and type.strip() == b'trace':
        return True

    return False
