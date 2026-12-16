# lemmespiralforyou study data

De-identified survey scores and heart rate from the nine participants in the lemmespiralforyou study. Six used the app (treatment) and three saw a content page (control). Everyone answered the decentering questions before and after the session. The other questionnaires were asked once, after the session.

Participants are labeled P1 to P9. The folder contains no names, initials, invite codes, dates, clock times, or anything participants wrote. Times are in seconds from the start of each person's session.

## Files

| File | One row per |
|---|---|
| `scores.csv` | participant |
| `heart_rate_by_stage.csv` | participant and stage of the session |
| `heart_rate_by_second.csv` | participant and second of the heart rate recording |

## Survey measures

| Measure | Columns | Scale |
|---|---|---|
| Decentering (Experiences Questionnaire, decentering subscale) | `decentering_pre`, `decentering_post`, `decentering_change` | sum of 11 items, each 1 to 5, so 11 to 55 |
| Reflection (R2T2) | `r2t2_reflection_mean`, `r2t2_reflection_sum` | 3 items, each 1 to 5 |
| Rumination (R2T2) | `r2t2_rumination_mean`, `r2t2_rumination_sum` | 3 items, each 1 to 5. Higher means the app made rumination worse. |
| Self-focused thinking (R2T2) | `r2t2_thinking_mean`, `r2t2_thinking_sum` | 3 items, each 1 to 5 |
| Insight (TSRI) | `tsri_insight_mean`, `tsri_insight_sum` | 3 items, each 1 to 7 |

Individual answers are in `pre_EQ1` to `pre_EQ11`, `post_EQ1` to `post_EQ11`, `post_REF1` to `post_REF3`, `post_RUM1` to `post_RUM3`, `post_THK1` to `post_THK3`, and `post_INS1` to `post_INS3`. Change is after minus before.

## Heart rate

Heart rate was recorded with an optical armband (COOSPO HW807) about once a second, along with the time between beats.

- **Before** is the 3 minutes before the session started. It is not a resting baseline, because people were settling in, reading, and typing.
- **Confirmed** readings are those within 10 bpm of the rate implied by the beats received in the same 5 seconds, and at least 45 bpm. Means use confirmed readings only. `mean_bpm_unfiltered` uses every reading of at least 45 bpm.
- **Stage times are estimated.** Spiral, Heal, Content page, Questions, and Waiting were reconstructed from the session log, because these sessions ran before the app recorded when each screen appeared. Before and Whole session are exact. `mean_bpm_low` and `mean_bpm_high` give the range of a stage's mean under other reasonable timing estimates.
- **`linked_by`** shows how the recording was matched to the participant: `code` means it was saved under their study code, and `time` means it was saved without one and matched by session time. Each `time` match was the only recording covering that session.
- **Heart rate variability is exploratory.** RMSSD (`rmssd_ms_exploratory` and the `hrv_rmssd_ms_*` columns) only compares beats that followed one another directly. The armband missed many beats, so `rmssd_differences` and `hrv_differences_*` give the number of differences each value is based on.

### `heart_rate_by_stage.csv`

`stage`, `timing` (exact or estimated), `start_s` and `end_s` (seconds from session start), `samples`, `confirmed_samples`, `mean_bpm`, `mean_bpm_low`, `mean_bpm_high`, `change_from_before` (bpm), `mean_bpm_unfiltered`, `rmssd_ms_exploratory`, `rmssd_differences`.

### `heart_rate_by_second.csv`

`seconds_from_begin` (negative is before the session), `stage_estimated`, `bpm` (0 means no skin contact), `confirmed` (1 or 0), `rr_ms` (times between beats received that second, in milliseconds, separated by spaces). Rows marked "Outside session" fall outside the Before window and the session.

## Limits

- The sample is small: six treatment and three control participants.
- Assignment was not fully random. Five of the nine sessions had a preset condition, including all three control sessions.
- Participants could see their earlier decentering answers while answering again.
