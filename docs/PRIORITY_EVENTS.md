# Priority Event Protocol

- Large moves: separate pump and dump targets, starting at the target session
  open and ending at the 1D/3D/5D close. Magnitude must exceed 4%/8%/12%.
- Reversal: a strict 5-before / 5-after close extremum anywhere in the target
  session and the following two days. The entire window must be confirmed.
- Major trends: 7D/14D signed moves exceeding 8%/12%, with absolute log
  displacement at least 50% of the total absolute log-price path.
- Missing/invalid candles leave a label unknown. Daily UP/DOWN/SIDEWAY scoring
  does not depend on these labels. Outcomes cannot change a frozen probability.

Monthly walk-forward starts in January 2024. The base rate and regularized
logistic candidates (technical-only, index + Astro, fusion) use separate
training, probability calibration and selection periods. Gaps expand with
label duration. The last label candle must be known by target minus two
calendar sessions. Strict publication cutoffs apply to explicit timestamps;
prepublished assumptions for untimestamped index/Astro data remain visible.
Only verified ETF inputs may enter fusion.

The lowest validation Brier candidate is selected, including no-skill base
rate. A threshold is set before each test period only when a high-probability
validation slice has at least eight alerts, three hits, and a one-sided Wilson
precision bound above prevalence, with a 15% validation alert budget (rounded
up). This is a conservative screening heuristic, not a significance claim for
overlapping windows. Live alerts also require at least 12 historically
triggered, non-overlapping OOS windows and a precision lower bound above that
sample's prevalence. Candidates without evidence publish as research-only.
The baseline does not raise alerts. Published candidates
get scored after the full outcome window
and 03:00 UTC. After 20 matured non-overlapping live windows, scores influence
selection with a validation prior of 100 observations and a cap of 60 recent
live windows. Keep historical and published metrics separate. Counts and
precision refer to target windows, not unique underlying market events.

Daily CI runs at 03:20 UTC with 05:47 and 08:47 backup attempts, skipping
redundant scheduled runs after successful publication. GitHub scheduling is
best-effort. The health endpoint flags overdue grades and does not flag the
latest UTC close as missing before the 03:00 evaluation gate.

Calendar capacity remains 8 SIDEWAY / 4 NO CALL per month. Missing rows are
not NO CALL decisions. Quotas never authorize execution; any directional
decision overruled by the SIDEWAY cap is FLAT. The existing immutable daily
ledger and legacy large-move/pattern reports are preserved.

Release validation: run Python tests, build the latest artifact, run
`research/verify_artifact.py`, typecheck/lint/build Next.js, then verify the
public health endpoint and event artifact after the Git-linked deployment.
