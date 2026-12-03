[← Back to main docs](index.md)

# Outlier Comparison

Stormlog can already tell you that a rank drifted, a window grew a hidden gap,
a session hit an OOM, or a collector degraded. Outlier comparison answers the
next question: **what makes this subset different from the rest?** You pick a
selection and a baseline, and Stormlog ranks the telemetry fields whose
distributions differ most between them.

```bash
stormlog query compare rank ./live_sink --rank 3
stormlog query compare window ./live_sink --session run-42 \
  --time-start-ns 1715500000000000000 --time-end-ns 1715500060000000000
stormlog query compare session ./runs --session run-oom --baseline-session run-ok
stormlog query compare fingerprint ./live_sink --fingerprint-id issue:3f2a...
```

The idea follows Honeycomb's
[BubbleUp](https://docs.honeycomb.io/investigate/analyze/identify-outliers),
which compares a selection with everything outside it, field by field.
Honeycomb does not publish its scoring, so the ranking below is Stormlog's own.

## Selection And Baseline

Comparison always reads raw telemetry events (`TelemetryEvent` v4) through the
[query layer](query_layer.md). Rollup sidecars are not used, because they keep
peaks and counts, not the value distributions a comparison needs.

| Scope | Selection | Baseline |
| --- | --- | --- |
| `rank` | events of `--rank` | events of every other rank; `--session` and `--job-id` narrow both |
| `window` | events of `--session` in `[--time-start-ns, --time-end-ns)` | the rest of that session; `--rank` narrows both |
| `session` | events of `--session` | events of each `--baseline-session`, or of every other loaded session; `--job-id` narrows both |
| `fingerprint` | events behind one grouped issue from `stormlog query issues` | other events of the same session within `--window-ns` (default 60 s) of an issue hit |

Each scope takes only the selection flags in its row, plus `--job-id`, which
narrows every scope. A selection flag the scope does not use, such as `--rank`
in session scope or `--window-ns` outside fingerprint scope, is a usage error
(exit 2) rather than a filter that is silently ignored. The result's
`criteria` echo only what was applied: the selection flags given, the
neighbor window in fingerprint scope, and the tuning.

### Events Behind An Issue

Most issue hits are telemetry events themselves (an alert, an OOM error
event, a degraded sample), and fingerprint scope selects exactly those
events. An OOM issue found from a flight-recorder bundle is different: the
bundle is stamped with the time it was written, which no event shares, and
it names no rank. For such a hit Stormlog selects:

1. the events the bundle captured (its `events.json`), when the loaded
   telemetry holds them; the bundle records the session, rank and timestamp
   of each, so they match exactly;
2. otherwise the events of the bundle's session in the `--window-ns` before
   the bundle was written, up to one second after its `created_at_utc`,
   which is kept to the whole second.

The baseline is the other events of the session within `--window-ns` of the
first and last selected event of each hit. A hit that matches no event at
all, such as a bundle whose session has no telemetry nearby, is counted in a
warning: `N of M issue hits matched no telemetry event`.

`--window-ns` sets both the span before a bundle and the baseline's reach.
When a session's only events lie in that span, they are all selected and
the baseline is empty; the warning says so. A `--window-ns` shorter than
the events before the dump shortens the span and leaves the earlier events
as the baseline; one that still covers them all selects them all again.

In Python, the same comparison is `QueryStore.compare`:

```python
import stormlog.query

store = stormlog.query.open(["./live_sink"])
result = store.compare(stormlog.query.ComparisonFilter(scope="rank", rank=3))
for row in result.fields[:5]:
    print(row.field, round(row.score, 3), row.confidence)
```

`stormlog.outliers.compare_events(selection, baseline, scope=...)` runs the
same ranking over any two event lists you already hold; the TUI uses it.

## How Fields Are Ranked

Every field gets a score from 0 (same distribution) to 1 (no overlap), so
categorical and numeric fields rank on one scale.

- **Categorical fields** score the total variation distance between the two
  value distributions, `0.5 * sum(|p_selection(v) - p_baseline(v)|)`. An event
  without the field counts as the value `(missing)`. The result lists the
  values whose share changed most, with both shares.
- **Numeric fields** score the two-sample Kolmogorov-Smirnov statistic: the
  largest gap between the two empirical distribution functions of the values
  present. When a field is missing far more often on one side, the change in
  missing ratio is used instead, so a counter that disappears under a degraded
  collector still ranks. The result lists the median and p95 of each side.
  A value that is not a finite number (`inf`, `-inf` or `nan`, which a
  collector can write into metadata) counts as missing, since it has no place
  on the distribution and would otherwise decide the KS statistic alone.

Both scores are rank-based or share-based, so a few huge values cannot
dominate them, and neither needs the data to follow any distribution.

Scores are effect sizes, **not significance tests**. Telemetry samples arrive
as an autocorrelated time series: consecutive samples of one rank are not
independent draws, which every chi-square or KS p-value assumes. With that
assumption broken, a long session makes every difference look significant and
a short one hides real ones. Stormlog ranks by how large a difference is and
states how much data supports it.

## Eligible Fields

| Kind | Fields |
| --- | --- |
| Categorical | `event_type`, `collector`, `backend`, `severity`, `is_alert`, `collector_health_status`, `collector_last_error_stem`, `is_degraded_collector`, `context`, `host`, `device_id`, `rank`, `local_rank`, `world_size` |
| Numeric | `allocator_allocated_bytes`, `allocator_reserved_bytes`, `allocator_active_bytes`, `allocator_inactive_bytes`, `allocator_change_bytes`, `device_used_bytes`, `device_free_bytes`, `hidden_gap_bytes`, `allocator_gap_bytes`, `utilization_ratio`, `fragmentation_ratio`, `allocator_cache_ratio`, `collector_consecutive_failures` |

`backend` and `severity` use the same normalization as
[issue fingerprints](issue_fingerprinting.md). Free text is reduced to a stable
form before values are counted, with the same rules: it is lowercased and
every number and hex token is replaced by `<num>` or `<hex>`. `context` keeps
the rest of the message, so `High fragmentation: 40.1%` and
`High fragmentation: 38.7%` both count as `high fragmentation: <num>`.
`collector_last_error_stem` is the collector's last error reduced further to
its stem, the text before the first colon or line break. `hidden_gap_bytes` is `device_used_bytes - allocator_reserved_bytes`,
as in the rollups and the hidden-gap summary; the ratio fields come from
`stormlog.derived_fields`.

Identifiers are never compared: `session_id`, `job_id`, `pid`, `timestamp_ns`
and record ids are unique by design and would only add noise.

Rank and session scopes compare different processes, so the fields that are
fixed for a process and say where it ran (`host`, `device_id`, `rank`,
`local_rank` and `world_size`) differ between the sides by construction: with
one rank per host, `host` alone would score 1.0. These placement fields are
not ranked in those scopes; each side's group summary lists their distinct
values instead (`hosts`, `device_ids`, `ranks`, `local_ranks`,
`world_sizes`), and the table output and the TUI print them, so a session that
ran on another host stays visible. `backend` and `collector` are set once
per process too, by the tracker that recorded it, but they say how memory was
measured rather than where, and a side measured by another backend or a
fallback collector reads every counter differently, so they stay ranked. Only
these named fields are left out: a behaviour field that happens to split the
sides perfectly, such as `collector_health_status` degraded on every selected
event and on no baseline event, still ranks. Window and fingerprint scopes
compare events of the same session, where placement rarely varies, so they
rank it.

`--field` (repeatable) restricts a comparison to chosen fields; a
requested field the selection is defined by is left out with a warning.

In fingerprint scope, the issue's kind and fingerprint dimensions are the
same on every hit, so the fields they determine would score about 1.0
without explaining anything. Those fields are left out:

| Issue kind | Dimension | Fields left out |
| --- | --- | --- |
| `alert` | (the kind itself) | `is_alert` |
| `alert` | `event_type` | `event_type` |
| `alert` | `severity` | `severity` |
| `alert` | `collector` | `collector`, `is_degraded_collector` |
| `alert` | `backend` | `backend` |
| `alert` | `category` (derived from the alert text) | `context` |
| `collector_degradation` | `collector` | `collector`, `is_degraded_collector` |
| `collector_degradation` | `backend` | `backend` |
| `collector_degradation` | `health_status` | `collector_health_status` |
| `collector_degradation` | `error_stem` | `collector_last_error_stem` |
| `collector_degradation` | `partial_fields` | each listed counter, and the derived fields it leaves missing |
| `oom` | `backend` | `backend` |
| `oom` | `reason` | none: the reason is not an eligible field |
| `oom` | (every hit is an OOM error event; none is a bundle) | `event_type`, `is_alert`, `severity`, `context` |
| `hidden_memory_anomaly` | `collector` | `collector`, `is_degraded_collector` |
| `hidden_memory_anomaly` | `backend` | `backend` |
| `hidden_memory_anomaly` | `classification`, `severity`, `phase` | none: they describe the finding, not a field of its events |

An OOM issue found from OOM error events has those events as its hits:
each is an `error` event carrying the out-of-memory message, so its event
type, alert flag, severity and message are the same on every hit. A hit
from a flight-recorder bundle stands for the ordinary samples before the
dump, where those fields still vary, so an issue with at least one bundle
hit keeps them. That is the usual case: when the tracker dumps a bundle it
also writes an OOM error event with the same reason and backend, so the
issue has both kinds of hit, and its selection is mostly the bundle's
samples with the error event among them. The four fields are left out only
when every hit is an error event, for example when no bundle was dumped or
the bundles are not among the inputs.

`is_degraded_collector` follows from the collector name. A counter a
degraded collector reports as partial is missing on the issue's events by
definition, so its missing ratio would only restate the issue. A derived
field that cannot be computed without it is left out too:
`hidden_gap_bytes` when `device_used_bytes` or `allocator_reserved_bytes`
is partial, `allocator_gap_bytes` and `allocator_cache_ratio` when
`allocator_allocated_bytes` or `allocator_reserved_bytes` is, and
`fragmentation_ratio` when `allocator_inactive_bytes` or
`allocator_reserved_bytes` is. `utilization_ratio` divides
`allocator_allocated_bytes`, or `device_used_bytes` when allocated is not
available, by `device_total_bytes`, so it is left out only when
`device_total_bytes` is partial or both of the others are; with just one of
them partial it is still computed, and compared. Every result lists what it
left out in `excluded_fields`, and the table output prints it under the
side sizes.

## Reading The Output

Rank 3 of a four-rank run whose collector degraded for 80% of the run and
dropped the device counter while degraded, with reserved memory about 3 GB
higher than the other ranks:

```text
$ stormlog query compare rank ./live_sink --rank 3 --limit 10
Selection: 300 events; baseline: 900 events
Selection ran on: host host-1; device_id 1; rank 3; local_rank 1; world_size 4
Baseline ran on: host host-0, host-1; device_id 0, 1; rank 0, 1, 2; local_rank 0, 1; world_size 4
Not compared (defines the selection): host, device_id, rank, local_rank, world_size
Field                           Kind         Score  Confidence  Difference                 Missing    Reasons
------------------------------  -----------  -----  ----------  -------------------------  ---------  -------
allocator_allocated_bytes       numeric      0.800  high        median 6.33 GB vs 4.47 GB  0% vs 0%
allocator_cache_ratio           numeric      0.800  high        median 0.244 vs 0.2        0% vs 0%
allocator_gap_bytes             numeric      0.800  high        median 2.05 GB vs 1.12 GB  0% vs 0%
allocator_reserved_bytes        numeric      0.800  high        median 8.38 GB vs 5.59 GB  0% vs 0%
collector_consecutive_failures  numeric      0.800  high        median 3 vs 0              0% vs 0%
collector_health_status         categorical  0.800  high        degraded: 80% vs 0%        0% vs 0%
device_used_bytes               numeric      0.800  high        missing 80% vs 0%          80% vs 0%
fragmentation_ratio             numeric      0.800  high        median 0.0333 vs 0.05      0% vs 0%
hidden_gap_bytes                numeric      0.800  high        missing 80% vs 0%          80% vs 0%
utilization_ratio               numeric      0.800  high        median 0.425 vs 0.3        0% vs 0%
```

The header lines say where each side ran, so a rank or session that ran on
another host or device stays visible without being ranked, and which fields
were left out because they define the selection.

`device_used_bytes` and `hidden_gap_bytes` rank through their missing
ratio: the degraded collector dropped the device counter, so the values that
remain match the other ranks. The Difference column says what earned each
numeric score: the medians when the values differ more than the missing
ratios, the missing ratios when those differ more, and both, medians first,
when the two are equal. In `--json`, `statistic` is the Kolmogorov-Smirnov
statistic over present values, so a `score` above it means the missing
ratios set the score.

`--json` prints the full result: the `criteria` that produced it, the
sessions, placement and time span of each side, every ranked field with its value
shares or quantiles, the skipped fields, the `excluded_fields` the scope or
issue left out, and warnings. The payload carries
`"format": "stormlog.outlier_comparison"` and `"schema_version": 1`.

## Failure Modes

**Tiny or heavily filtered baseline.** A comparison still runs, but when
either side has fewer than `--min-events` events (default 30), every field is
marked `low` confidence with `small_selection` or `small_baseline`, and a
warning says so. A numeric field present in fewer than `--min-events` rows on
either side gets `sparse_field`. An empty side yields no fields and a warning,
not an error, as with other empty queries; the warning names the filter that
matched nothing, such as `no events have rank 7` or
`no events in session run-42`. Widen the window, drop a filter, or
use session scope with more baseline sessions to raise support.

**Sparse data.** Fields absent from both sides are listed under `skipped` as
`no_data`, and fields with one value everywhere as `constant`, so the ranking
only shows fields that can separate the two sets.

**High-cardinality values.** A categorical field with more than
`--max-values` distinct values (default 50) is skipped as `high_cardinality`
instead of being scored: with that many values almost every value is rare on
both sides, and the distance between two scatters of rare values measures
sampling noise more than a real difference. Free text (`context` and the
collector's last error) has its numbers and hex replaced before counting for
the same reason, so a message that embeds a measurement is one value, not one
per measurement.

**Degraded sessions.** A degraded collector usually drops counters rather
than reporting wrong ones. Missing values stay visible (as `(missing)` for
categorical fields and through the missing ratio for numeric ones), so a
degraded rank surfaces through `collector_health_status`,
`is_degraded_collector` and the missing ratios of the counters it lost,
instead of silently comparing only the samples that survived.

**Clock skew.** Window and fingerprint scopes use producer timestamps. Stormlog
does not rewrite cross-host clocks; see [Correlation](correlation.md).

## Connection To Issues And Summaries

- **Issues.** Fingerprint scope takes a `fingerprint_id` from
  `stormlog query issues` and compares the issue's hits with the events around
  them, which answers "what is different when this issue fires?".
- **Sessions and summaries.** `stormlog query summary` and
  `stormlog query sessions` point at the rank, session or window worth
  comparing; the comparison result names the sessions, ranks and time span on
  each side, so you can pivot to `stormlog query events` or
  `stormlog query correlate` with the same identifiers.

## TUI

In the Diagnostics tab, load live telemetry or artifacts, select a rank row,
and press `Compare Rank`. The comparison table ranks the fields that separate
that rank from the other ranks shown, with the same Difference and Missing
columns as the table output, and the log reports both sides' sizes, the top
field and any low-confidence warning. A comparison that ranks no fields says
so in the table, with its warnings, and a comparison that fails shows the
error there and in the log. The rank filter limits the
baseline to the ranks it keeps.
