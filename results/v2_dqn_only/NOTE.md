# v2 (DQN-only) results - preserved, superseded

Produced on 2026-12-21 with episode seeds 20000-20499 and matched attacker schedules, BEFORE the PPO models
existed. Kept unchanged for comparison. Known issues fixed in later versions (see results/final once produced):

* Switching 15-step window: the switch at step 46 only has 5 steps left but was averaged together with the
  full 15-step windows of the switches at steps 16 and 31.
* RESULTS.md section 1: the SD shown for the DQN is over all 1,500 model-episode runs, while the CI next to it is
  computed from the 500 seed-averaged episodes (different populations).
* RESULTS.md section 5a: the Holm family was described as "the rows marked with a p-value"; it actually
  contained 56 tests (4 metrics x 2 windows x 7 agents).
* Computed with numpy 2.5.5 / pandas 3.1.2 / torch 2.16.0 (see evaluation/manifest.json), not the pinned versions.
