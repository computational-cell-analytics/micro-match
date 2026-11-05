# Weekend job monitor (2026-10-30 → 2026-11-02)

Plan: /user/mfreita/u32848/.claude/plans/for-the-weekend-i-async-swan.md
Loop: cron job 3c07b848, every 2 h at :07 (session-only).
Rules: technical fixes only, no experiment changes (OOM/NaN → report only); max 2 resubmissions per config; fixes left uncommitted.

## Job-ID map
Columns: config | train job | train state at last check | eval job | train retries | eval retries | notes

| config | train | train state | eval | train retries | eval retries | notes |
|---|---|---|---|---|---|---|
| cremi-fix_match | 16928848 | PENDING | 16928920 | 0 | 0 | |
| cremi-fix_match_dinov3 | 16928849 | PENDING | 16928921 | 0 | 0 | |
| cremi-fix_match_microsam2 | 16928850 | PENDING | 16928922 | 0 | 0 | |
| cremi-fix_match_microsam_em | 16928851 | PENDING | 16928923 | 0 | 0 | |
| cremi-fix_match_microsam_lm | 16928852 | PENDING | 16928924 | 0 | 0 | |
| cremi-fix_match_sam | 16928853 | PENDING | 16928925 | 0 | 0 | |
| cremi-fix_match_sam2 | 16928854 | PENDING | 16928926 | 0 | 0 | |
| cremi-mean_teacher | 16928855 | PENDING | 16928927 | 0 | 0 | |
| cremi-mean_teacher_dinov3 | 16928856 | PENDING | 16928933 | 0 | 0 | |
| cremi-mean_teacher_microsam2 | 16928857 | PENDING | 16928935 | 0 | 0 | |
| cremi-mean_teacher_microsam_em | 16928858 | PENDING | 16928936 | 0 | 0 | |
| cremi-mean_teacher_microsam_lm | 16928859 | PENDING | 16928937 | 0 | 0 | |
| cremi-mean_teacher_sam | 16928860 | PENDING | 16928938 | 0 | 0 | |
| cremi-mean_teacher_sam2 | 16928861 | PENDING | 16928940 | 0 | 0 | |
| cremi-microsam2 | 16927671 | COMPLETED | 16927728 | 0 | 0 | |
| cremi-sam2 | 16927669 | COMPLETED | 16927719 | 0 | 0 | |
| cremi-uni_matchv2_dinov3 | 16928862 | PENDING | 16928941 | 0 | 0 | |
| cremi-uni_matchv2_microsam2 | 16928863 | PENDING | 16928943 | 0 | 0 | |
| cremi-uni_matchv2_microsam_em | 16928864 | PENDING | 16928945 | 0 | 0 | |
| cremi-uni_matchv2_microsam_lm | 16928865 | PENDING | 16928946 | 0 | 0 | |
| cremi-uni_matchv2_sam | 16928866 | PENDING | 16928947 | 0 | 0 | |
| cremi-uni_matchv2_sam2 | 16928867 | PENDING | 16928948 | 0 | 0 | |
| mito_em-fix_match | 16928868 | PENDING | 16928949 | 0 | 0 | |
| mito_em-fix_match_dinov3 | 16928869 | PENDING | 16928950 | 0 | 0 | |
| mito_em-fix_match_microsam2 | 16928870 | PENDING | 16928951 | 0 | 0 | |
| mito_em-fix_match_microsam_em | 16928871 | PENDING | 16928952 | 0 | 0 | |
| mito_em-fix_match_microsam_lm | 16928872 | PENDING | 16928955 | 0 | 0 | |
| mito_em-fix_match_sam | 16928873 | PENDING | 16928956 | 0 | 0 | |
| mito_em-fix_match_sam2 | 16928874 | PENDING | 16928957 | 0 | 0 | |
| mito_em-mean_teacher | 16928875 | PENDING | 16928958 | 0 | 0 | |
| mito_em-mean_teacher_dinov3 | 16928876 | PENDING | 16928959 | 0 | 0 | |
| mito_em-mean_teacher_microsam2 | 16928877 | PENDING | 16928960 | 0 | 0 | |
| mito_em-mean_teacher_microsam_em | 16928878 | PENDING | 16928963 | 0 | 0 | |
| mito_em-mean_teacher_microsam_lm | 16928879 | PENDING | 16928964 | 0 | 0 | |
| mito_em-mean_teacher_sam | 16928880 | PENDING | 16928965 | 0 | 0 | |
| mito_em-mean_teacher_sam2 | 16928881 | PENDING | 16928968 | 0 | 0 | |
| mito_em-microsam2 | 16927673 | COMPLETED | 16927730 | 0 | 0 | |
| mito_em-sam2 | 16927672 | COMPLETED | 16927729 | 0 | 0 | |
| mito_em-uni_matchv2_dinov3 | 16928882 | PENDING | 16928969 | 0 | 0 | |
| mito_em-uni_matchv2_microsam2 | 16928886 | PENDING | 16928970 | 0 | 0 | |
| mito_em-uni_matchv2_microsam_em | 16928887 | PENDING | 16928971 | 0 | 0 | |
| mito_em-uni_matchv2_microsam_lm | 16928888 | PENDING | 16928973 | 0 | 0 | |
| mito_em-uni_matchv2_sam | 16928889 | PENDING | 16928975 | 0 | 0 | |
| mito_em-uni_matchv2_sam2 | 16928890 | PENDING | 16928976 | 0 | 0 | |
| seymour-fix_match | 16928891 | PENDING | 16928977 | 0 | 0 | |
| seymour-fix_match_dinov3 | 16928892 | PENDING | 16928978 | 0 | 0 | |
| seymour-fix_match_microsam2 | 16928893 | PENDING | 16928979 | 0 | 0 | |
| seymour-fix_match_microsam_em | 16928894 | PENDING | 16928980 | 0 | 0 | |
| seymour-fix_match_microsam_lm | 16928895 | PENDING | 16928981 | 0 | 0 | |
| seymour-fix_match_sam | 16928896 | PENDING | 16928982 | 0 | 0 | |
| seymour-fix_match_sam2 | 16928897 | PENDING | 16928983 | 0 | 0 | |
| seymour-mean_teacher | 16928898 | PENDING | 16928984 | 0 | 0 | |
| seymour-mean_teacher_dinov3 | 16928899 | PENDING | 16928986 | 0 | 0 | |
| seymour-mean_teacher_microsam2 | 16928900 | PENDING | 16928987 | 0 | 0 | |
| seymour-mean_teacher_microsam_em | 16928901 | PENDING | 16928988 | 0 | 0 | |
| seymour-mean_teacher_microsam_lm | 16928902 | PENDING | 16928989 | 0 | 0 | |
| seymour-mean_teacher_sam | 16928903 | PENDING | 16928990 | 0 | 0 | |
| seymour-mean_teacher_sam2 | 16928904 | PENDING | 16928991 | 0 | 0 | |
| seymour-microsam2 | 16927675 | COMPLETED | 16927732 | 0 | 0 | |
| seymour-sam2 | 16927674 | COMPLETED | 16927731 | 0 | 0 | |
| seymour-uni_matchv2_dinov3 | 16928906 | PENDING | 16928995 | 0 | 0 | |
| seymour-uni_matchv2_microsam2 | 16928907 | PENDING | 16928996 | 0 | 0 | |
| seymour-uni_matchv2_microsam_em | 16928908 | PENDING | 16928997 | 0 | 0 | |
| seymour-uni_matchv2_microsam_lm | 16928909 | PENDING | 16928998 | 0 | 0 | |
| seymour-uni_matchv2_sam | 16928910 | PENDING | 16928999 | 0 | 0 | |
| seymour-uni_matchv2_sam2 | 16928911 | PENDING | 16929000 | 0 | 0 | |

## Code / config fixes (uncommitted)
_none yet_

## Gave up / needs your attention
_none yet_

## Check log

### 2026-10-30 14:55 — initial check
- 66 trainings tracked (3 running on ggpu183: cremi-sam2, cremi-microsam2, mito_em-sam2; rest pending), 66 evals waiting on afterok dependency.
- No tracked job has ended yet. All eval dependencies point at the current training IDs.
- Actions: none.

### 2026-10-30 16:21
- Status: 4 trainings running (cremi-sam2 52%, cremi-microsam2 43%, mito_em-sam2 38%, mito_em-microsam2 31%; all ~1.1–1.3 s/it, no errors in logs), 62 trainings pending, 66 evals waiting on dependency.
- No tracked job ended since the last check.
- Actions: none.

### 2026-10-30 18:21
- Status: 4 trainings running, all healthy (no errors, ~1.05–1.1 s/it): cremi-sam2 98% (~3 min left), cremi-microsam2 89%, mito_em-sam2 82%, mito_em-microsam2 78%. 62 trainings pending, 66 evals waiting on dependency.
- No tracked job ended since the last check (total runtime ~4.2 h per 10k iterations, slightly more than the first estimate).
- Observation (no action): cremi-sam2 best validation metric has stayed at 0.730027 since ~epoch 56 of 409 — early best checkpoint, may be worth a look on Monday.
- Actions: none.

### 2026-10-30 20:21
- Finished since last check: cremi-sam2 (16927669, 4:17 h), cremi-microsam2 (16927671, 4:19 h), mito_em-sam2 (16927672, 4:26 h), mito_em-microsam2 (16927673, 4:17 h) — all COMPLETED 0:0, no errors in logs, best.pt + latest.pt present in output_dir/checkpoints/<model_name>/.
- Their evals (16927719, 16927728, 16927729, 16927730) had their dependencies released and are now waiting in the queue.
- Status: 0 running, 66 pending in queue (62 trainings + 4 evals), 62 evals waiting on dependency. Remaining trainings are not yet scheduled (cluster busy).
- Actions: none needed.

### 2026-10-30 22:21
- No tracked job ended since the last check.
- Status: 1 running (seymour-sam2 16927674 on ggpu187, 12%, ~1.17 s/it, no errors), 65 pending in queue (61 trainings + 4 released evals), 62 evals waiting on dependency. Queue is moving slowly.
- Actions: none.

### 2026-10-31 00:21
- No tracked job ended since the last check.
- Status: 2 running, both healthy (seymour-sam2 16927674 55%, seymour-microsam2 16927675 32%; ~1.17 s/it, no errors), 64 pending in queue (60 trainings + 4 released evals), 62 evals waiting on dependency.
- Actions: none.

### 2026-10-31 02:21
- No tracked job ended since the last check.
- Status: 2 running, both healthy (seymour-sam2 98% ~4 min left, seymour-microsam2 75%; no errors), 64 pending in queue (60 trainings + 4 released evals), 62 evals waiting on dependency. Seymour runs take ~4.7 h per 10k iterations (validation overhead).
- Note: the 4 released evals (cremi/mito_em sam2/microsam2) have now been waiting in the queue for ~7 h, as have all semi-supervised trainings on kisski-h100 — queue congestion, not a job problem.
- Actions: none.

### 2026-10-31 04:21
- Finished since last check: seymour-sam2 (16927674, 4:42 h) and seymour-microsam2 (16927675, 4:41 h) — COMPLETED 0:0, no errors, best.pt + latest.pt present.
- All 6 supervised SAM2/microSAM2 trainings are now done; their 6 evals (16927719, 16927728–16927732) are released and waiting in the kisski queue.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency. Partition backlog: 274 pending jobs on kisski, 203 on kisski-h100; Slurm gives no start-time estimate yet.
- Observation (no action): time from job start until the last best.pt update (run length ~4.3–4.7 h): seymour-sam2 ~8 min, seymour-microsam2 ~6 min, cremi-sam2 ~30 min, cremi-microsam2 ~36 min, mito_em-microsam2 ~1.5 h, mito_em-sam2 ~2.3 h. For seymour and cremi the validation metric stopped improving very early — possible overfitting or a validation-set issue, worth checking on Monday before trusting those evals.
- Actions: none.

### 2026-10-31 06:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 SAM2/microSAM2 evals), 60 evals waiting on dependency.
- Actions: none.

### 2026-10-31 08:21
- No tracked job ended or started since the last check (nothing of ours has run since 03:32).
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency.
- Checked the cause: plain queue congestion. kisski: 40 running / 268 pending; kisski-h100: 7 running / 194 pending (1 node draining). Our jobs' priority ~113k vs. max ~146k on kisski-h100. Pending reason is WaitingInQueue — no account/limit problem.
- Actions: none.

### 2026-10-31 10:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency. Still queue congestion (WaitingInQueue).
- Actions: none.

### 2026-10-31 12:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-10-31 14:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency.
- Queue keeps growing: kisski 39 running / 330 pending, kisski-h100 9 running / 239 pending. Jobs of others are being scheduled, so the scheduler is working — our jobs just haven't reached the front yet.
- Actions: none.

### 2026-10-31 16:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-10-31 18:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-10-31 20:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-10-31 22:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 00:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 02:21
- No tracked job ended or started since the last check (nothing of ours has run for ~23 h).
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Re-checked the cause: still queue congestion. kisski 56 running / 298 pending, kisski-h100 10 running / 193 pending. No reservation/maintenance on the kisski ggpu nodes. Our max priority rose slightly (~114.5k vs. ~146k top on kisski-h100).
- Actions: none.

### 2026-11-01 04:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 06:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 08:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 10:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 12:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 14:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 16:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 18:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 20:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-01 22:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-02 00:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-02 02:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-02 04:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-02 06:21
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue).
- Actions: none.

### 2026-11-02 08:21 — final check
- No tracked job ended or started since the last check.
- Status: 0 running, 66 pending in queue (60 semi-supervised trainings + 6 evals), 60 evals waiting on dependency (WaitingInQueue). kisski 46 running / 337 pending, kisski-h100 11 running / 196 pending. Our top priority now ~117k (was ~113k on Saturday).
- Actions: monitoring loop stopped (cron job 3c07b848 deleted).

## Final summary (2026-11-02 08:21)

| | done | waiting in queue | waiting on dependency | failed |
|---|---|---|---|---|
| Supervised SAM2/microSAM2 trainings (6) | 6 | 0 | – | 0 |
| Semi-supervised trainings (60) | 0 | 60 | – | 0 |
| Evals for SAM2/microSAM2 (6) | 0 | 6 | 0 | 0 |
| Evals for semi-supervised (60) | 0 | 0 | 60 | 0 |

- **Completed:** cremi/mito_em/seymour × sam2/microsam2 trainings, all exit 0:0 in 4.3–4.7 h, best.pt + latest.pt present.
- **Failures / resubmissions:** none. No code or config changes were made (`git status` shows only this report file).
- **Gave up:** none.
- **Blocker:** queue congestion only. Nothing of ours has run since 2026-10-31 03:32; all pending jobs are WaitingInQueue with no limit/reservation issue. The afterok chain is intact (every eval depends on its current training ID), so the evals will start on their own once trainings finish.
- **Worth checking (experiment, not technical):** for seymour and cremi SAM2/microSAM2 the last best.pt update happened 6–36 min into ~4.5 h runs (mito_em: 1.5–2.3 h). Validation stopped improving very early — check for overfitting or a validation-set issue before trusting those evals.
- **Possible next steps (your call):** the semi-supervised jobs each request a full day on kisski-h100 (only ~11 jobs running there at a time). If the runs need less than 24 h, a shorter `--time` can help the scheduler backfill them earlier. The 6 released evals request 4 h on kisski and have also been waiting since Friday/Saturday.
