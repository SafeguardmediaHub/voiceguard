# Dashboard: "What to retrain" advisor — design

Status: approved 2026-11-28.

## Why
After a stress-test round the user must choose the Kaggle notebook's `TRAIN` switch
(`["wav2vec"]`, `["aasist"]`, both) or decide retraining won't help. Per-clip guidance
exists (`hard_case_guidance`) but nothing aggregates misses into a decision.

## Goals / non-goals / anti-goals
Goal: for a scope (all / one set / one channel), classify every hard case by cause, count
them, and give one plain recommendation mapped to `TRAIN`, with links to the clips.
Non-goal: starting training; changing thresholds. Anti-goal: a confident recommendation
from too little evidence (< 20 hard cases → "not enough evidence").

## Approaches
- Diagnose in the Kaggle notebook — the scores already exist on the dashboard; rejected.
- **Server aggregation endpoint + dashboard panel** — chosen.

## Design
Data: latest completed batch per source (same rule as `weak_spots`); scope filters by
`parse_source`. Model scores are percentages; "says fake" = score ≥ 50.

`classify_miss(label, result)` for hard cases only:
- fake missed: `cascade.stage2_chunks == 0` → `stage1`; Wav2Vec2 missing → `incomplete`;
  w2v ≥ 50 → `fusion`; else AASIST or RawNet3 ≥ 50 → `w2v_missed`; else `all_missed`.
- real flagged: stage2_chunks == 0 → `stage1`; missing w2v → `incomplete`; w2v ≥ 50 →
  `w2v_false_alarm`; AASIST ≥ 50 → `aasist_false_alarm`; else `fusion`.

Cause → TRAIN: `w2v_missed`, `all_missed`, `fusion`, `w2v_false_alarm` → wav2vec;
`aasist_false_alarm` → aasist; `stage1`, `incomplete` → none.

Recommendation: total < 20 → not enough evidence. Else if `stage1` ≥ 50% → don't retrain
yet; review LCNN screener threshold. Else primary = retrainable target with most cases;
if the other target has ≥ 25% of hard cases, mention it as a second, separate run.
`all_missed` ≥ 30% adds "collect more examples of this attack".

Endpoint `GET /admin/evaluations/api/retrain-advice?set=&channel=` →
`{"scope", "scored", "hard_cases", "fake_misses", "real_false_positives",
"causes": [{"cause","title","count","share","train","explanation","clips":[≤50 {sample_id,batch_id,original_name,source}]}],
"recommendation": {"train": list|None, "text": str}}`; causes sorted by count desc, zeros omitted.

UI: card "What to retrain" below the weak-spot grid: Set and Channel selects (from the
weak-spot data), recommendation box, cause table (count, share bar, explanation, TRAIN),
each cause expandable to its clips; clicking a clip opens its batch.
