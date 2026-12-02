// Coverage colour scheme, as defined in pyrocko.squirrel.coverage_style
// and served by the info/coverage_styles request. The table maps every
// rich coverage value to a style (or null if nothing is covered).

let table = null
let loading = null

export const loadCoverageStyles = (request) => {
    if (loading === null) {
        loading = request('info/coverage_styles')
            .then((result) => {
                table = {
                    styles: result.value_styles.map((name) =>
                        name === null ? null : result.styles[name]
                    ),
                    undetermined: result.value_undetermined,
                }
            })
            .catch((error) => {
                // Allow retry with the next request.
                loading = null
                throw error
            })
    }
    return loading
}

// Style of a rich coverage value: {label, color, color_name, fill_opacity,
// stroke_opacity}, or null if nothing is covered or the styles are not
// loaded yet.
export const coverageStyle = (value) => table?.styles[value] ?? null

// Whether the coverage state of any content kind is undetermined (e.g. when
// the query limit was hit).
export const coverageUndetermined = (value) =>
    table?.undetermined[value] ?? false
