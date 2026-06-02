
### Iteration 1: Baseline generator prompt (baseline_v2) + baseline judge (baseline_v0)
- **Date:** 2026-06-02
- **Phase:** baseline
- **Change:** Baseline generator prompt (baseline_v2) + baseline judge (baseline_v0)
- **Result:** failure_rate=0.483
- **Decision:** Gate FAIL — 31/60 survivors (need ≥50), distribution failed (appliance_repair 16.1%, below 18% floor). Dedup removed 26/60 items (43%). 8B model clusters on 'how' questions.

### Iteration 2: Scaled to 100 items (20/cat) to increase survivor count
- **Date:** 2026-06-02
- **Phase:** baseline
- **Change:** Scaled to 100 items (20/cat) to increase survivor count
- **Hypothesis:** More raw items would produce ≥50 survivors after dedup
- **Result:** failure_rate=0.636
- **Decision:** Gate FAIL — 36/99 survivors, 60 deduped (61%). Scaling alone insufficient; CategoryQuestionTypeDedup (max_per_group=3) too aggressive for 8B model's 'how' question bias. Applied A+B+D fix (Decision 25): items/cat 20→30, max_per_group 3→5, diversity prompt hint → baseline_v3.
