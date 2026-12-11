# http://pyrocko.org - GPLv3
#
# The Pyrocko Developers, 21st Century
# ---|P------/S----------~Lg----------

'''
Processing pipeline configuration and wiring.

A :py:class:`Mantra` describes a chain (or, more generally, connected
graph) of :py:class:`~pyrocko.squirrel.operators.base.BaseOperator`
instances to be connected on top of a
:py:class:`~pyrocko.squirrel.base.Squirrel`. Mantra configurations are
Guts-serializable YAML, typically loaded via ``--mantra PATH[:PATTERN,...]``
in :app:`squirrel mantra` and other CLI tools, or constructed
programmatically and connected with :py:meth:`Mantra.setup`.

A few ready-to-use mantras are built in (see :py:func:`get_builtin_mantras`).
They are selected with ``--mantra :PATTERN,...``, and listed and printed as
examples with :app:`squirrel mantra list` and :app:`squirrel mantra example`.
'''

from pyrocko import util
from pyrocko.guts import Object, String, List

from .error import SquirrelError
from .operators.base import BaseOperator

guts_prefix = 'squirrel'


class MantraError(SquirrelError):
    '''
    Raised on errors while planning or connecting a :py:class:`Mantra`'s
    operator graph, e.g. duplicate operator names, references to
    undefined operators, or unused operators.
    '''


class Mantra(Object):
    '''
    Represents a connected graph of processing operators.
    '''

    name = String.T(
        default='untitled',
        help='Name of this mantra, used e.g. to select it via '
             '``--mantra PATH:PATTERN`` and as a namespacing element in '
             'derived data codes.')
    comment = String.T(
        optional=True,
        help='Description of the mantra, for display purposes.')
    operators = List.T(
        BaseOperator.T(),
        help='Operators forming the processing graph, in connection '
             'order (see :py:meth:`setup`).')

    def _raise_error(self, message):
        raise MantraError(f'{message} (Mantra {self.name})')

    def _plan_connections(self, squirrel):
        '''
        Work out which operator feeds which, without actually connecting
        them yet (see :py:meth:`setup`).

        Operators are chained implicitly, in list order: an operator with
        no ``input_names`` set takes the previous operator (or the
        squirrel, for the first one) as its sole input. An operator with
        ``input_names`` set instead takes each of the so-named,
        already-defined earlier operators as inputs (fan-in), by name.
        Every named provider (the squirrel, or an operator) must be
        consumed by something — either by a later operator, or by being
        the last operator in the list (the graph's outlet) — otherwise
        this is flagged as an error.

        :param squirrel:
            The squirrel instance to serve as the graph's root input.
        :type squirrel:
            :py:class:`~pyrocko.squirrel.base.Squirrel`

        :returns:
            ``(connections, outlet)``, where ``connections`` is a list of
            ``(operator, input)`` pairs, in an order suitable for feeding
            to successive :py:meth:`~pyrocko.squirrel.operators.base.\
BaseOperator.add_input` calls, and ``outlet`` is the final operator (or
            the squirrel itself, if there are no operators).
        :rtype:
            :py:class:`tuple`

        :raises MantraError:
            If an operator name is duplicated, an ``input_names`` entry
            refers to an undefined (or not-yet-defined) operator, or an
            operator's output is not consumed by anything.
        '''
        if not self.operators:
            return [], squirrel

        previous_name, previous_operator = ('squirrel', squirrel)
        by_name = {'squirrel': squirrel}
        used = set()
        connections = []
        for ioperator, operator in enumerate(self.operators):

            name = operator.name or f'operator_{ioperator}'

            if name in by_name:
                self._raise_error(f'Duplicate operator name: {name}')

            by_name[name] = operator

            if not operator.input_names:
                connections.append((operator, previous_operator))
                used.add(previous_name)

            else:
                for input_name in operator.input_names:
                    if input_name not in by_name:
                        self._raise_error(
                            f'Operator "{name}" requires input '
                            f'from yet undefined operator "{input_name}".')

                    used.add(input_name)
                    connections.append((operator, by_name[input_name]))

            previous_name, previous_operator = (name, operator)

        used.add(previous_name)

        unused = sorted(set(by_name) - used)

        if unused:
            self._raise_error(
                'Unused provider%s: %s' % (
                    util.plural_s(unused), ', '.join(unused)))

        return connections, previous_operator

    def setup(self, squirrel):
        '''
        Connect operators into a processing graph on top of a squirrel.

        :param squirrel:
            The squirrel instance to serve as the graph's root input.
        :type squirrel:
            :py:class:`~pyrocko.squirrel.base.Squirrel`

        After this call, ``outlet`` holds the graph's final
        operator (or ``squirrel`` itself, if this mantra has no
        operators), ready to be queried like a squirrel (e.g.
        ``mantra.outlet.get_waveforms(...)``).
        '''

        connections, outlet = self._plan_connections(squirrel)

        self.outlet = outlet

        for operator in self.operators:
            operator.set_mantra(self)

        for operator, input in connections:
            operator.add_input(input)

    def describe(self):
        '''
        Get textual description of the processing graph.

        :rtype:
            str

        Requires :py:meth:`setup` to have been called first.
        '''

        lines = []
        lines.append(f'Mantra: {self.name}\n  operators:')
        for operator in self.operators:
            lines.extend(
                f'    {line}'
                for line in operator.describe().splitlines())

        return '\n'.join(lines)


def make_builtin_mantras():
    '''
    Build the dict of built-in, ready-to-use example mantras, keyed by their
    ``':<name>'`` id.
    '''

    from .operators.base import CarpetHOverV, CarpetSum, CodesProjection, \
        Restitution, ToENZ
    from .operators.spectrogram import \
        MultiSpectrogramOperator, SpectrogramBandRMS

    def spectrogram():
        return MultiSpectrogramOperator(name='spec', quantity='velocity')

    mantras = []

    # Typical sampling rates: HH 100 Hz, BH 20 Hz, LH 1 Hz. Restitution
    # requires the taper to end below Nyquist, so the upper taper corner is
    # set to Nyquist.
    for band, frequency_min, frequency_max, frequency_nyquist in [
            ('HH', 0.1, 40.0, 50.0),
            ('BH', 0.01, 8.0, 10.0),
            ('LH', 0.001, 0.4, 0.5)]:

        rest = Restitution(
            name='rest',
            quantity='velocity',
            frequency_min=frequency_min,
            frequency_max=frequency_max,
            frequency_taper_max=frequency_nyquist)

        rest.codes_projection = CodesProjection(
            template=rest.codes_projection.template,
            include=['*.*.*.%s?.*' % band])

        mantras.append(Mantra(
            name='preparator_%s' % band.lower(),
            comment='Restitution to ground velocity in %g - %g Hz and '
                    'rotation to ENZ, for %s channels (%g Hz sampling).' % (
                        frequency_min, frequency_max, band,
                        2.0 * frequency_nyquist),
            operators=[rest, ToENZ(name='enz')]))

    mantras.extend([
        Mantra(
            name='spectrogram',
            comment='Spectrogram, log of the ground velocity PSD '
                    '[(m/s)**2/Hz], from response-corrected waveforms.',
            operators=[spectrogram()]),
        Mantra(
            name='spectrogram_network',
            comment='Network-average spectrogram, mean of the log ground '
                    'velocity PSDs of all stations of a network, per channel '
                    '(geometric mean of the PSDs).',
            operators=[
                spectrogram(),
                CarpetSum(
                    name='avg',
                    normalize=True,
                    nan_aware=True,
                    codes_projection=CodesProjection(
                        template='{i.network}.AVG..{i.channel}.{i.extra}'))]),
        Mantra(
            name='hv',
            comment='Horizontal-to-vertical spectral ratio spectrogram, log '
                    'of the H/V velocity power ratio.',
            operators=[spectrogram(), CarpetHOverV(name='hv')]),
    ])

    for name, frequency_min, frequency_max, what in [
            ('rms_microseism', 0.1, 1.0, 'secondary microseism'),
            ('rms_anthropogenic', 4.0, 14.0, 'anthropogenic noise')]:

        rms = SpectrogramBandRMS(
            name='rms',
            frequency_min=frequency_min,
            frequency_max=frequency_max)

        # Only spectrogram carpets, not e.g. stored H/V carpets.
        rms.codes_projection = CodesProjection(
            template=rms.codes_projection.template,
            include=['*.*.*.*.*MS'])

        mantras.append(Mantra(
            name=name,
            comment='Ground velocity RMS [m/s] in %g - %g Hz (%s), from '
                    'stored spectrograms.' % (
                        frequency_min, frequency_max, what),
            operators=[rms]))

    return dict((':' + mantra.name, mantra) for mantra in mantras)


def get_builtin_mantras():
    '''
    Get the dict of built-in, ready-to-use example mantras, keyed by their
    ``':<name>'`` id.

    Fresh instances are returned on each call, so that they can be set up
    independently.

    :rtype:
        :py:class:`dict` of :py:class:`Mantra`
    '''
    return make_builtin_mantras()


def get_builtin_mantra(name):
    '''
    Get a built-in mantra by name.

    :param name:
        Name of the mantra, with or without leading ``':'``.
    :type name:
        str

    :rtype:
        :py:class:`Mantra`

    :raises MantraError:
        If no built-in mantra with the given name exists.
    '''
    mantras = get_builtin_mantras()
    key = name if name.startswith(':') else ':' + name
    try:
        return mantras[key]
    except KeyError:
        raise MantraError(
            'No built-in mantra named "%s". Available: %s' % (
                name, ', '.join(sorted(mantras)))) from None


__all__ = [
    'Mantra',
    'MantraError',
    'get_builtin_mantras',
    'get_builtin_mantra',
]
