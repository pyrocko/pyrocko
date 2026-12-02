const { ref, shallowRef, computed, watch } = Vue

import { strToTime, timeToStr, tomorrow } from './common.js'

import { squirrelConnection } from './connection.js'
import { loadCoverageStyles } from './coverage_style.js'

const TIME_MIN = strToTime('1900-01-01 00:00:00')
const TIME_MAX = tomorrow() + 5 * 365 * 24 * 60 * 60

// Number of context events (largest events in the current time window).
const CONTEXT_EVENTS_LIMIT = 100
const RE_2COMMA = new RegExp('([^,]+),([^,]+),', 'g')

// Runs `fn` for the latest of possibly many arguments passed to the
// returned function, allowing at most one call to `fn` to be in flight
// at a time. A call that arrives while one is already running just
// replaces the single pending argument (the queue is depth 1, latest
// wins) instead of piling up; whichever argument is current the moment
// the running call finishes is the only one run next. This is what
// keeps fast repeated calls (e.g. from mouse movement, or from a user
// panning quickly), or a slow round trip, from turning into a pile of
// concurrent or stale requests.
//
// With `debounceMs` set, a fresh call made while idle waits that long
// for the input to settle before the first `fn` call of a burst fires
// (it keeps getting pushed back by further calls); once a call is
// running, further updates take effect immediately, without waiting
// out the debounce again -- there is no benefit in delaying a value
// that is already just waiting for its turn.
//
// Errors from `fn` are logged and do not stop the runner.
const makeLatestWinsRunner = (fn, { debounceMs = 0 } = {}) => {
    let running = false
    let hasWanted = false
    let wanted
    let debounceTimeoutId = null

    const runLoop = async () => {
        running = true
        while (hasWanted) {
            const arg = wanted
            hasWanted = false
            wanted = undefined
            try {
                await fn(arg)
            } catch (error) {
                console.log(error)
            }
        }
        running = false
    }

    return (arg) => {
        wanted = arg
        hasWanted = true

        if (running) {
            return
        }

        if (debounceTimeoutId !== null) {
            clearTimeout(debounceTimeoutId)
        }
        debounceTimeoutId = setTimeout(() => {
            debounceTimeoutId = null
            runLoop()
        }, debounceMs)
    }
}

// Sensor and channel codes are dotted NET.STA.LOC.CHA[.EXTRA] strings;
// comparing just the NET.STA.LOC prefix is enough to tell whether a
// sensor belongs to a track currently shown in the timeline,
// regardless of which channel/component it is.
const stationKey = (codes) => codes.split('.').slice(0, 3).join('.')

export const squirrelGate = (gate_id) => {
    const codes = shallowRef([])
    const channels = shallowRef([])
    const sensors = shallowRef([])
    const responses = shallowRef([])
    const timeSpans = shallowRef({
        waveform: null,
        channel: null,
        response: null,
        carpet: null,
    })

    const contextInfos = shallowRef([])

    const connection = squirrelConnection()

    const gateRequest = (method, data) => {
        return connection.value.request('gate/' + gate_id + '/' + method, data)
    }

    const fetchCodes = async () => {
        const codes = new Set()
        for (const kind of ['waveform', 'channel', 'response', 'carpet']) {
            for (const c of await gateRequest('get_codes', {
                kind: kind,
            })) {
                codes.add(c)
            }
        }
        return Array.from(codes)
    }

    const fetchChannels = async () => {
        return gateRequest('get_channels')
    }

    const fetchSensors = async () => {
        const sensors = await gateRequest('get_sensors')
        for (const sensor of sensors) {
            sensor.markerKey = [sensor.codes, sensor.lat, sensor.lon].join(
                '+++'
            )
            sensor.tmin = sensor.tmin != null ? strToTime(sensor.tmin) : null
            sensor.tmax = sensor.tmax != null ? strToTime(sensor.tmax) : null
        }
        return sensors
    }

    //const fetchResponses = async () => {
    //    return gateRequest('get_responses')
    //}

    const fetchTimeSpans = async () => {
        const newTimeSpans = {}
        for (const kind of ['waveform', 'channel', 'response', 'carpet']) {
            const span = await gateRequest('get_time_span', { kind: kind })
            span.tmin = span.tmin != null ? strToTime(span.tmin) : null
            span.tmax =
                span.tmax != null
                    ? Math.min(strToTime(span.tmax), tomorrow())
                    : null
            newTimeSpans[kind] = span
        }
        return newTimeSpans
    }

    const update = async () => {
        codes.value = await fetchCodes()
        timeSpans.value = await fetchTimeSpans()
        channels.value = await fetchChannels()
        sensors.value = await fetchSensors()
        //responses.value = await fetchResponses()
    }

    const fetchContextInfos = async (request) => {
        return await gateRequest('get_context', request)
    }

    const updateContext = makeLatestWinsRunner(async (request) => {
        contextInfos.value = await fetchContextInfos(request)
    })

    return {
        id: gate_id,
        codes,
        timeSpans,
        channels,
        sensors,
        responses,
        update,
        updateContext,
        contextInfos,
    }
}

// Blocks hold the data of a time span from all gates. `getGateIds` returns the
// ids of the gates to be queried.
export const squirrelBlock = (block, getGateIds) => {
    const counter = ref(0)
    const my = { ...block }
    const connection = squirrelConnection()
    let lastTouched = -1
    let coverages = null
    let waveviews = null
    let carpets = null
    let oldCarpets = []

    // Queries all gates and concatenates their results. Each result item is
    // tagged with the id of the gate it came from.
    const requestAllGates = async (method, params) => {
        const results = await Promise.all(
            getGateIds().map(async (gateId) => {
                const items = await connection.value.request(
                    'gate/' + gateId + '/' + method,
                    params
                )
                for (const item of items) {
                    item.gate = gateId
                }
                return items
            })
        )
        return results.flat()
    }

    const fetchCoverage = async () => {
        await loadCoverageStyles(connection.value.request)
        const coverages = await requestAllGates('get_rich_coverage', {
            tmin: timeToStr(my.timeMin),
            tmax: timeToStr(my.timeMax),
        })

        for (const coverage of coverages) {
            coverage.id = [
                coverage.gate,
                coverage.kind,
                coverage.tmin,
                coverage.tmax,
                coverage.codes,
            ].join('+++')
            coverage.tmin = strToTime(coverage.tmin)
            coverage.tmax = strToTime(coverage.tmax)
        }
        return coverages
    }

    const fetchWaveviews = async (params) => {
        const waveviews = await requestAllGates('get_waveviews', {
            tmin: timeToStr(my.timeMin),
            tmax: timeToStr(my.timeMax),
            codes: params.codes,
            fmin: params.ymin,
            fmax: params.ymax,
            nx: params.nx,
            ny: params.ny,
        })
        for (const waveview of waveviews) {
            waveview.id = [
                waveview.gate,
                waveview.kind,
                waveview.tmin,
                waveview.tmax,
                waveview.codes,
                waveview.fmin,
                waveview.fmax,
            ].join('+++')
            waveview.tmin = strToTime(waveview.tmin)
            waveview.tmax = strToTime(waveview.tmax)

            const data_uint8 = Uint8Array.fromBase64(
                waveview.polygon_data_base64
            )
            const data_float32 = new Float32Array(data_uint8.buffer)
            waveview.points_string = data_float32
                .join(',')
                .replaceAll(RE_2COMMA, '$1,$2 ')
        }
        return waveviews
    }

    const fetchCarpets = async (params) => {
        const carpets = await requestAllGates('get_carpets', {
            tmin: timeToStr(my.timeMin),
            tmax: timeToStr(my.timeMax),
            ...params,
        })
        for (const carpet of carpets) {
            carpet.id = [
                carpet.gate,
                carpet.tmin,
                carpet.tmax,
                carpet.ymin,
                carpet.ymax,
                carpet.shape[0],
                carpet.shape[1],
                carpet.codes,
                carpet.overview_method,
            ].join('+++')
            carpet.zombie1 = false
            carpet.tmin = strToTime(carpet.tmin)
            carpet.tmax = strToTime(carpet.tmax)
        }
        return carpets
    }

    my.key = () => my.iScale + ',' + my.iTime

    my.cleanup = () => {
        const now = Date.now()
        oldCarpets = oldCarpets.filter(
            (carpet) => carpet.zombie1Timestamp > now - 1000
        )
    }

    // Runs one fetch cycle for this block. Concurrency (making sure only
    // one such cycle is ever in flight, and that a burst of calls
    // collapses to just the latest one) is the caller's responsibility
    // -- see the shared scheduler in `setupGates`.
    my.fetch = async (params) => {
        if (getGateIds().length === 0) {
            // Gates not yet known. Fetching is triggered again when they
            // are added.
            return
        }
        if (coverages === null) {
            coverages = await fetchCoverage()
        }
        waveviews = await fetchWaveviews(params)
        const newCarpets = await fetchCarpets(params)
        for (const carpet of carpets || []) {
            carpet.zombie1 = true
            carpet.zombie1Timestamp = Date.now()
            oldCarpets.push(carpet)
        }
        carpets = newCarpets
        setTimeout(my.cleanup, 1100)

        counter.value++
    }

    my.touch = (counter) => {
        lastTouched = counter
    }

    my.getLastTouched = () => {
        return lastTouched
    }

    my.getCoverages = () => {
        return coverages || []
    }

    my.getWaveviews = () => {
        return waveviews || []
    }

    my.getCarpets = () => {
        return (carpets || []).concat(oldCarpets || [])
    }

    my.overlaps = (tmin, tmax) => {
        return my.timeMin < tmax && my.timeMax > tmin
    }

    my.ready = () => {
        return coverages !== null && carpets !== null && waveviews !== null
    }

    my.unwatch = null

    my.destroy = () => {
        if (my.unwatch !== null) {
            my.unwatch()
        }
        my.unwatch = null
    }

    my.counter = counter

    my.active = false
    my.activeChanged = 0

    my.setActive = (active) => {
        if (my.active != active) {
            my.active = active
            my.activeChanged = Date.now()
        }
    }

    my.durationSinceChange = () => {
        return Date.now() - my.activeChanged
    }

    my.isActiveOrZombie = () => {
        return my.active || my.durationSinceChange() < 1000
    }

    return my
}

export const setupGates = () => {
    // A shallowRef: gate objects are kept as-is (not deep-reactive
    // proxies), so every Ref-typed field on a gate must be read through
    // its own `.value` -- see `flattenGates` below.
    const gates = shallowRef([])
    const connection = squirrelConnection()
    const timeMin = ref(TIME_MIN)
    const timeMax = ref(TIME_MAX)
    const hover = shallowRef(null)
    const imageHeight = ref(100)
    const imageWidth = ref(100)
    const codesVisible = shallowRef(null)
    const yMin = ref(null)
    const yMax = ref(null)
    const overviewMethod = ref('mean')
    // Nobody can see context info (the inspector panel in the right
    // drawer) while it's closed, so there is no point spending a
    // request on it every time the mouse moves. Whoever owns that UI
    // reports its visibility here.
    const contextEnabled = ref(false)
    const blockFactor = 2
    const resolutionFactor = 1.0
    const blocks = new Map()
    let counter = ref(0)
    let initialTimeSpanSet = false
    let _relevantBlocks = []

    const makeTimeBlock = (tmin, tmax) => {
        const iscale = Math.ceil(Math.log2(blockFactor * (tmax - tmin)))
        const tstep = Math.pow(2, iscale)
        const itime = Math.round((tmin + tmax) / tstep)
        return squirrelBlock(
            {
                iScale: iscale,
                iTime: itime,
                timeStep: tstep,
                timeMin: (itime - 1) * tstep * 0.5,
                timeMax: (itime + 1) * tstep * 0.5,
            },
            () => gates.value.map((gate) => gate.id)
        )
    }

    const dropOldBlocks = () => {
        const kDelete = Array.from(blocks.values())
            .toSorted((a, b) => b.getLastTouched() - a.getLastTouched())
            .slice(5)
            .map((block) => block.key())

        for (const k of kDelete) {
            blocks.delete(k)
        }
    }

    // Across all blocks of this gate, allow only one fetch cycle
    // (coverage + waveviews + carpets) to be in flight at a time, with
    // a short leading debounce so a block only briefly passed through
    // while panning quickly doesn't get fetched at all. This is what
    // keeps a fast click-and-drag pan, or a slow server, from spawning
    // a burst of concurrent requests: whichever block/params were
    // current the moment the in-flight cycle completes are the only
    // ones fetched next, and everything visited only fleetingly in
    // between is skipped for good.
    const scheduleBlockFetch = makeLatestWinsRunner(
        async ({ block, params }) => {
            if (!blocks.has(block.key())) {
                // Superseded and evicted before its turn came up.
                return
            }
            await block.fetch(params)
        },
        { debounceMs: 100 }
    )

    const updateBlocks = () => {
        const sorted = Array.from(blocks.values()).toSorted(
            (a, b) => b.getLastTouched() - a.getLastTouched()
        )

        if (sorted.length == 0) {
            return
        }

        const kNewest = sorted[0].key()

        for (const k of blocks.keys()) {
            if (k == kNewest) {
                scheduleBlockFetch({
                    block: blocks.get(k),
                    params: {
                        ymin: yMin.value,
                        ymax: yMax.value,
                        nx: imageWidth.value,
                        ny: imageHeight.value,
                        codes: codesVisible.value,
                        overview_method: overviewMethod.value,
                    },
                })
            } else {
                blocks.delete(k)
            }
        }
    }

    watch(
        [
            yMin,
            yMax,
            imageWidth,
            imageHeight,
            codesVisible,
            overviewMethod,
            () => gates.value.length,
        ],
        updateBlocks
    )

    const update = () => {
        const block = makeTimeBlock(timeMin.value, timeMax.value)
        const k = block.key()
        if (!blocks.has(k)) {
            blocks.set(k, block)
            watch(block.counter, () => counter.value++)
            scheduleBlockFetch({
                block,
                params: {
                    ymin: yMin.value,
                    ymax: yMax.value,
                    nx: blockFactor * imageWidth.value * resolutionFactor,
                    ny: imageHeight.value,
                    codes: codesVisible.value,
                    overview_method: overviewMethod.value,
                },
            })
        }
        blocks.get(k).touch(counter.value)
        counter.value++
        dropOldBlocks()
    }

    const setTimeSpan = (tmin, tmax) => {
        timeMin.value = Math.max(tmin, TIME_MIN)
        timeMax.value = Math.min(tmax, TIME_MAX)
        update()
    }

    const setHover = (t) => {
        hover.value = t
    }

    const setImageWidth = (nx) => {
        imageWidth.value = Math.max(1, Math.round(nx))
    }

    const setImageHeight = (ny) => {
        imageHeight.value = Math.max(1, Math.round(ny))
    }

    const setCodesVisible = (codes) => {
        codesVisible.value = codes
    }

    const setContextEnabled = (enabled) => {
        contextEnabled.value = enabled
    }

    const makePageMove = (amount) => {
        return () => {
            const tmin = timeMin.value
            const tmax = timeMax.value
            const dt = tmax - tmin
            setTimeSpan(tmin + amount * dt, tmax + amount * dt)
        }
    }

    const halfPageForward = makePageMove(0.5)
    const halfPageBackward = makePageMove(-0.5)
    const pageForward = makePageMove(1)
    const pageBackward = makePageMove(-1)

    const addGate = (gateId) => {
        const gate = squirrelGate(gateId)
        // Replace, don't mutate, the array: `gates` is a shallowRef, so
        // an in-place push() here would go unnoticed by watchers and
        // computeds depending on `gates.value`.
        gates.value = [...gates.value, gate]
        gate.update()
    }

    // Adds the gates provided by the server.
    const loadGates = async () => {
        const infos = await connection.value.request('info/gates')
        const known = new Set(gates.value.map((gate) => gate.id))
        for (const info of infos) {
            if (!known.has(info.name)) {
                addGate(info.name)
            }
        }
    }

    const getRelevantBlocks = () => {
        const relevant = Array.from(blocks.values())
            .toSorted((a, b) => b.getLastTouched() - a.getLastTouched())
            .filter(
                (block) =>
                    block.overlaps(timeMin.value, timeMax.value) &&
                    block.ready()
            )
        if (
            relevant.length > 0 &&
            (_relevantBlocks.length == 0 || relevant[0] !== _relevantBlocks[0])
        ) {
            const i = _relevantBlocks.indexOf(relevant[0])
            if (i > -1) {
                _relevantBlocks.splice(i, 1)
            }
            _relevantBlocks.unshift(relevant[0])
            if (_relevantBlocks.length > 4) {
                _relevantBlocks.length = 4
            }
        }
        _relevantBlocks.forEach((block, iblock) =>
            block.setActive(iblock == 0))
        _relevantBlocks = _relevantBlocks.filter((block) =>
            block.isActiveOrZombie())

        return _relevantBlocks
    }

    const getCoverages = () => {
        return getRelevantBlocks()
            .slice(0, 1)
            .flatMap((block) => block.getCoverages())
    }

    const getWaveviews = () => {
        return getRelevantBlocks()
            .slice(0, 1)
            .flatMap((block) => block.getWaveviews())
    }

    const getCarpets = () => {
        const carpets = []
        for (const block of getRelevantBlocks()) {
            for (const carpet of block.getCarpets()) {
                carpet.zombie = !block.active || carpet.zombie1
                carpets.push(carpet)
            }
        }
        return carpets
    }

    const getDataRanges = () => {
        const ranges = new Map()
        Map.groupBy(getCarpets(), (carpet) => carpet.codes).forEach(
            (carpets, codes) => {
                ranges.set(codes, [
                    yMin.value !== null
                        ? yMin.value
                        : Math.min(...carpets.map((carpet) => carpet.ymin)),
                    yMax.value !== null
                        ? yMax.value
                        : Math.max(...carpets.map((carpet) => carpet.ymax)),
                ])
            }
        )
        return ranges
    }

    const getDataScales = () => {
        const scales = new Map()
        for (const carpet of getCarpets()) {
            const scale = carpet.yscale
            scales.set(
                carpet.codes,
                scale == (scales.get(carpet.codes) ?? scale) ? scale : 'lin'
            )
        }
        return scales
    }

    // Collects and flattens one field across all gates. `pick` returns
    // the value to read from a single gate, e.g. `(gate) =>
    // gate.sensors.value`.
    const flattenGates = (pick) => gates.value.flatMap(pick)

    const channels = computed(() =>
        flattenGates((gate) => gate.channels.value))

    const sensors = computed(() =>
        flattenGates((gate) => gate.sensors.value))

    // Deduplicated "virtual stations": one entry per unique
    // (codes, lat, lon) combination, with every contributing Sensor
    // record (e.g. distinct metadata epochs) attached for inspection.
    // Only depends on `sensors`, which changes rarely (an actual data
    // refresh) -- never on the time window, so panning/zooming leaves
    // this computed untouched instead of forcing station identities
    // to be rebuilt on every frame of a drag.
    const stations = computed(() => {
        const byKey = new Map()
        for (const sensor of sensors.value) {
            if (!byKey.has(sensor.markerKey)) {
                byKey.set(sensor.markerKey, {
                    key: sensor.markerKey,
                    codes: sensor.codes,
                    lat: sensor.lat,
                    lon: sensor.lon,
                    sensors: [],
                })
            }
            byKey.get(sensor.markerKey).sensors.push(sensor)
        }
        return Array.from(byKey.values())
    })

    // Keys of the stations currently shown in the timeline: their
    // channel code is scrolled into view *and* at least one
    // contributing sensor's operating time span overlaps the time
    // window on screen. Recomputed on every pan/zoom, but cheaply --
    // no rebuilding of `stations` itself, just a pass over the
    // already-grouped list.
    const visibleStationKeys = computed(() => {
        const visibleCodes = new Set((codesVisible.value ?? []).map(stationKey))
        const keys = new Set()
        for (const station of stations.value) {
            const visible = station.sensors.some(
                (sensor) =>
                    visibleCodes.has(stationKey(sensor.codes)) &&
                    (sensor.tmin === null || sensor.tmin < timeMax.value) &&
                    (sensor.tmax === null || sensor.tmax > timeMin.value)
            )
            if (visible) {
                keys.add(station.key)
            }
        }
        return keys
    })

    const codes = computed(() =>
        Array.from(new Set(flattenGates((gate) => gate.codes.value))))

    //responses
    const responses = computed(() => {
        const responses = []
        for (const gate of gates.value) {
            for (const r of gate.responses) {
                responses.push(r)
            }
        }
        return responses
    })

    const timeSpans = computed(() => {
        const spans = {
            channel: null,
            response: null,
            waveform: null,
            carpet: null,
        }
        for (const gate of gates.value) {
            for (const kind of ['channel', 'response', 'waveform', 'carpet']) {
                const span = gate.timeSpans.value[kind]
                if (span != null && span.tmin != null && span.tmax != null) {
                    if (spans[kind] === null) {
                        spans[kind] = span
                    } else {
                        const [tmin1, tmax1] = [
                            spans[kind].tmin,
                            spans[kind].tmax,
                        ]
                        const [tmin2, tmax2] = [span.tmin, span.tmax]
                        spans[kind] = {
                            tmin: Math.min(tmin1, tmin2),
                            tmax: Math.max(tmax1, tmax2),
                        }
                    }
                }
            }
        }
        return spans
    })

    const contextInfos = computed(() =>
        flattenGates((gate) => gate.contextInfos.value))

    // Context events: the largest events in the current time window. They
    // come from all event sources of the service, not from the individual
    // gates, and are shared between timeline and map.
    const contextEvents = shallowRef([])

    const updateContextEvents = makeLatestWinsRunner(
        async ([tmin, tmax]) => {
            const events = await connection.value.request(
                'raw/get_largest_events',
                {
                    tmin: timeToStr(tmin),
                    tmax: timeToStr(tmax),
                    limit: CONTEXT_EVENTS_LIMIT,
                }
            )
            for (const ev of events) {
                ev.time = strToTime(ev.time)
            }
            contextEvents.value = events
        },
        { debounceMs: 300 }
    )

    watch([timeMin, timeMax], updateContextEvents, { immediate: true })

    // Context events of the same group (e.g. one earthquake reported by
    // several catalogs) combined, largest magnitude first. Events without
    // group form groups of their own.
    const contextEventGroups = computed(() => {
        const groups = Array.from(
            Map.groupBy(
                contextEvents.value,
                (ev) => ev.extras?.group_id ?? Symbol()
            ).values()
        )
        for (const group of groups) {
            group.sort(
                (a, b) =>
                    (b.magnitude ?? -Infinity) - (a.magnitude ?? -Infinity)
            )
        }
        return groups
    })

    watch(timeSpans, () => {
        if (!initialTimeSpanSet) {
            let tmin = null
            let tmax = null
            for (const kind of ['carpet', 'waveform']) {
                const span = timeSpans.value[kind]
                if (span != null) {
                    tmin = tmin === null ? span.tmin : Math.min(tmin, span.tmin)
                    tmax = tmax === null ? span.tmax : Math.max(tmax, span.tmax)
                }
            }
            if (tmin !== null) {
                const duration = tmax - tmin
                setTimeSpan(tmin - duration * 0.025, tmax + duration * 0.025)
                initialTimeSpanSet = true
            }
        }
    })

    const contextRequest = () => {
        return {
            time: hover.value !== null ? timeToStr(hover.value.time) : null,
            tmin: timeToStr(timeMin.value),
            tmax: timeToStr(timeMax.value),
            codes:
                hover.value !== null && hover.value.track !== null
                    ? hover.value.track.codes
                    : [],
            codes_visible: codesVisible.value,
            fmin: yMin.value,
            fmax: yMax.value,
        }
    }

    watch([hover, timeMin, timeMax, yMin, yMax, contextEnabled], () => {
        if (!contextEnabled.value) {
            return
        }
        for (const gate of gates.value) {
            gate.updateContext(contextRequest())
        }
    })

    update()

    return {
        timeMin,
        timeMax,
        hover,
        yMin,
        yMax,
        overviewMethod,
        counter,
        setTimeSpan,
        setHover,
        setImageWidth,
        setImageHeight,
        setCodesVisible,
        setContextEnabled,
        pageForward,
        pageBackward,
        halfPageForward,
        halfPageBackward,
        addGate,
        loadGates,
        codes,
        codesVisible,
        channels,
        sensors,
        stations,
        visibleStationKeys,
        responses,
        timeSpans,
        getCoverages,
        getWaveviews,
        getCarpets,
        getDataRanges,
        getDataScales,
        contextInfos,
        contextEvents,
        contextEventGroups,
    }
}

let gates = null

export const squirrelGates = () => {
    if (gates === null) {
        gates = setupGates()
    }
    return gates
}
