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
from collections import defaultdict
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
         overwrite=True, append=False, check_append=False,
         check_append_merge=False, check_append_hook=None,
         check_overlaps=True):

    '''
    Save traces to YAFF file(s).

    See :py:func:`pyrocko.io.save` for the meaning of the arguments.
    Appending, overlap checks and merging work as with Mini-SEED. Merging
    rewrites the file. ``max_open_files`` is accepted for backward
    compatibility and ignored.
    '''

    # Logic for overwrite, append, check_append_hook(fn) as in
    # pyrocko.io.mseed.save.

    if not append:
        check_append = False
        check_append_hook = None

    fn_tr = defaultdict(list)
    for tr in traces:
        fn = tr.fill_template(filename_template, **additional)
        if fn not in fn_tr and os.path.exists(fn):
            if not append or (
                    check_append_hook and not check_append_hook(fn)):

                if not overwrite:
                    raise FileSaveError('File exists: %s' % fn)

                os.unlink(fn)

        fn_tr[fn].append(tr)

    for fn, traces_thisfile in fn_tr.items():
        if check_overlaps:
            try:
                trace.check_overlaps(
                    traces_thisfile,
                    message='Traces to be stored have overlaps.\n  File: %s'
                    % fn)

            except trace.OverlappingTraces as e:
                raise FileSaveError(str(e)) from e

        append_ = append

        if check_append and os.path.exists(fn):
            traces_infile = list(iload(fn, load_data=False))
            try:
                trace.check_overlaps(
                    traces_thisfile,
                    traces_infile,
                    message='Trace to be stored would overlap with '
                            'trace already stored in file.\n  File: %s'
                    % fn)

            except trace.OverlappingTraces as e:
                if check_append_merge:
                    traces_merge = list(iload(fn, load_data=True))
                    traces_merge.extend(tr.copy() for tr in traces_thisfile)
                    traces_thisfile = trace.degapper(
                        sorted(traces_merge, key=lambda tr: tr.full_id))

                    append_ = False

                else:
                    raise FileSaveError(str(e)) from e

        traces_thisfile.sort(key=lambda tr: tr.full_id)

        ensuredirs(fn)
        try:
            with open(fn, 'ab' if append_ else 'wb') as f:
                tf = TracesFileIO(f)
                tf.save(traces_thisfile)
                tf.close()

        except OSError as e:
            raise FileSaveError(
                str(e) + " (while storing traces to file '%s')" % fn)

    return list(fn_tr.keys())


def detect(first512):

    if len(first512) < size_record_header:
        return False

    label, version, size_record, size_payload, hash, type = unpack(
        '>4s4sQQ20s20s', first512[:size_record_header])

    if label == b'YAFF' and version == b'0000' and type.strip() == b'trace':
        return True

    return False
