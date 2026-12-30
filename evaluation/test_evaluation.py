"""
test_evaluation.py - tests of the evaluation component (baselines, matched attacker,
statistics, switching windows, training-budget check, model discovery, PPO import,
consistency of experiment outputs). The environment itself is tested in test_env.py.

    python -m unittest evaluation.test_evaluation -v
"""
import os
import tempfile
import unittest
from collections import Counter

import numpy as np

from .baselines import (AlertResponderPolicy, PatchAllPolicy, PatchExposedPolicy, ReactivePatchPolicy,
                        RandomPolicy, make_baselines, patch)
from config import EnvConfig
from cyber_env import CyberSecurityEnv
import json
import shutil

import pandas as pd

from .check_consistency import check_results
from .evaluate import (DQN_PATTERN, PPO_PATTERN, Agent, ModelDiscoveryError, discover_models, holm,
                       exact_differences, load_agents, paired_test, paired_tests, run_episode, summarize,
                       training_budget_status, wilcoxon_p, write_manifest)
from levels import make_config
from .matched_attacker import make_matched_env, make_schedule, switch_steps, without_switch_at
from .switching_experiment import WINDOWS, part_a_b, summarize_effects, window_slice


def trace(env, policy, seed, schedule=None):
    rewards, strategies = [], []
    run_episode(env, policy, seed, schedule=schedule,
                step_callback=lambda s, a, r, info, o: (rewards.append(r), strategies.append(info["attacker_strategy"])))
    return rewards, strategies


class _ObsOnly:
    """Wraps a policy and asserts it is only ever given a 26-float observation in [0, 1]."""
    def __init__(self, inner, test):
        self.inner, self.test = inner, test
    def reset(self, seed=None):
        self.inner.reset(seed)
    def act(self, obs):
        self.test.assertEqual(np.asarray(obs).shape, (26,))
        self.test.assertTrue(np.all((obs >= 0) & (obs <= 1)))
        a = self.inner.act(obs)
        self.test.assertIn(a, range(16))
        return a


class TestBaselines(unittest.TestCase):
    def test_six_baselines(self):
        self.assertEqual(list(make_baselines()), ["Random", "No-op", "Patch-all", "Patch-exposed",
                                                  "Reactive-patch", "Alert-responder"])

    def test_only_observation_used_and_valid_actions(self):
        for level in ("easy", "hard", "switching"):
            env = make_matched_env(make_config(level))
            for pol in make_baselines().values():
                run_episode(env, _ObsOnly(pol, self), seed=3)

    def test_scripted_sequences(self):
        env = make_matched_env(make_config("easy"))
        for pol, expected in ((PatchAllPolicy(), [patch(h) for h in ("PC1", "PC2", "PC3", "PC4", "Server")]),
                              (PatchExposedPolicy(), [patch("PC1"), patch("PC3")])):
            actions = []
            run_episode(env, pol, 0, step_callback=lambda s, a, r, i, o: actions.append(a))
            self.assertEqual(actions[:len(expected)], expected)
            self.assertTrue(all(a == 0 for a in actions[len(expected):]))

    def test_reactive_patch_rule(self):
        obs = np.zeros(26, dtype=np.float32)
        self.assertEqual(ReactivePatchPolicy().act(obs), 0)
        obs[5 * 1 + 1] = 1.0                     # PC2 vulnerable
        obs[5 * 4 + 1] = 1.0                     # Server vulnerable
        self.assertEqual(ReactivePatchPolicy().act(obs), patch("PC2"))

    def test_alert_responder(self):
        obs = np.zeros(26, dtype=np.float32)
        self.assertEqual(AlertResponderPolicy().act(obs), 0)
        obs[5 * 3 + 0] = 1.0                     # fresh alert on PC4 (not vulnerable)
        obs[5 * 4 + 1] = 1.0                     # its neighbour Server is vulnerable
        self.assertEqual(AlertResponderPolicy().act(obs), patch("Server"))

    def test_random_reproducible_per_episode(self):
        a, b = RandomPolicy(), RandomPolicy()
        a.reset(7); b.reset(7)
        obs = np.zeros(26, dtype=np.float32)
        self.assertEqual([a.act(obs) for _ in range(20)], [b.act(obs) for _ in range(20)])


class TestMatchedAttacker(unittest.TestCase):
    def test_fixed_levels_identical_to_original_env(self):
        for level in ("easy", "medium", "hard"):
            for pol in (ReactivePatchPolicy(), RandomPolicy()):
                for seed in (0, 5, 20_001):
                    orig = trace(CyberSecurityEnv(config=make_config(level)), pol, seed)
                    matched = trace(make_matched_env(make_config(level)), pol, seed)
                    self.assertEqual(orig, matched)

    def test_same_schedule_for_every_agent(self):
        cfg = make_config("switching")
        for seed in range(10):
            seqs = {name: trace(make_matched_env(make_config("switching")), pol, seed)[1]
                    for name, pol in make_baselines().items()}
            self.assertEqual(len(set(map(tuple, seqs.values()))), 1)
            self.assertEqual(seqs["No-op"], make_schedule(cfg, seed))

    def test_original_env_schedules_can_differ(self):
        """Documents the shared-RNG issue: with the ORIGINAL env the same seed can give
        different attacker schedules to different policies."""
        differ = 0
        for seed in range(30):
            s1 = trace(CyberSecurityEnv(config=make_config("switching")), ReactivePatchPolicy(), seed)[1]
            s2 = trace(CyberSecurityEnv(config=make_config("switching")), make_baselines()["No-op"], seed)[1]
            differ += s1 != s2
        self.assertGreater(differ, 0)

    def test_schedule_rules(self):
        cfg = make_config("switching")
        starts, moves = Counter(), 0
        for seed in range(2000):
            sch = make_schedule(cfg, seed)
            self.assertEqual(switch_steps(sch), [16, 31, 46])        # always switches, never to itself
            starts[sch[0]] += 1
        for name in cfg.strategy_pool:                               # uniform start (4 x ~500)
            self.assertTrue(400 < starts[name] < 600, starts)
        self.assertEqual(set(make_schedule(make_config("hard"), 1)), {"noisy"})
        self.assertEqual(len(switch_steps(make_schedule(EnvConfig(attacker_mode="switching", switch_interval=50), 3))), 0)

    def test_matched_control_identical_before_switch(self):
        cfg = make_config("switching")
        for seed in range(5):
            sch = make_schedule(cfg, seed)
            for s in switch_steps(sch):
                ctl = without_switch_at(sch, s)
                self.assertEqual(ctl[:s - 1], sch[:s - 1])
                self.assertTrue(all(x == sch[s - 2] for x in ctl[s - 1:]))
                for pol in (ReactivePatchPolicy(), make_baselines()["No-op"]):
                    r_sw = trace(make_matched_env(make_config("switching")), pol, seed, sch)[0]
                    r_ct = trace(make_matched_env(make_config("switching")), pol, seed, ctl)[0]
                    self.assertEqual(r_sw[:s - 1], r_ct[:s - 1])


class TestStatistics(unittest.TestCase):
    def test_identical_arrays_not_significant(self):      # v1 fallback bug: reported p = 0
        res = paired_test([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
        self.assertEqual(res["p_ttest"], 1.0)
        self.assertEqual(res["diff_mean"], 0.0)

    def test_constant_difference(self):
        self.assertEqual(paired_test([2.0, 3.0, 4.0], [1.0, 2.0, 3.0])["p_ttest"], 0.0)

    def test_matches_scipy(self):
        from scipy import stats
        rng = np.random.default_rng(0)
        a, b = rng.normal(0, 1, 200), rng.normal(0.2, 1, 200)
        self.assertAlmostEqual(paired_test(a, b)["p_ttest"], stats.ttest_rel(a, b).pvalue, places=12)

    def test_normal_fallback(self):
        from . import evaluate
        saved = evaluate._scipy_stats
        try:
            evaluate._scipy_stats = None
            rng = np.random.default_rng(1)
            a, b = rng.normal(0, 1, 400), rng.normal(0.3, 1, 400)
            res = evaluate.paired_test(a, b)
            from scipy import stats
            self.assertAlmostEqual(res["p_ttest"], stats.ttest_rel(a, b).pvalue, delta=0.002)
            self.assertIn("normal approximation", res["method"])
            self.assertEqual(evaluate.paired_test([1.0, 1.0], [1.0, 1.0])["p_ttest"], 1.0)
        finally:
            evaluate._scipy_stats = saved

    def test_wilcoxon_float_ties_regression(self):
        """Averages of 3 integer rewards: equal differences must be ranked as ties (and zero
        differences dropped) although their floating-point values differ in the last bits."""
        from scipy import stats
        rng = np.random.default_rng(1)
        a = rng.integers(-60, 0, size=(400, 3)).mean(axis=1)       # seed-averaged agent A
        b = rng.integers(-60, 0, size=(400, 3)).mean(axis=1)
        d = a - b
        exact = np.round(d * 3).astype(int)
        self.assertGreater(len(np.unique(np.abs(d))), len(np.unique(np.abs(exact))))   # float breaks ties
        np.testing.assert_array_equal(exact_differences(d), exact)
        self.assertEqual(wilcoxon_p(d), float(stats.wilcoxon(exact).pvalue))
        self.assertEqual(paired_test(a, b)["p_wilcoxon"], float(stats.wilcoxon(exact).pvalue))
        self.assertNotEqual(float(stats.wilcoxon(d).pvalue), float(stats.wilcoxon(exact).pvalue))  # old code path

    def test_float_zero_differences_are_identical(self):
        a = np.array([0.1 + 0.2] * 5)        # 0.30000000000000004
        b = np.array([0.3] * 5)
        self.assertEqual(paired_test(a, b)["method"], "identical")
        self.assertEqual(paired_test(a, b)["p_wilcoxon"], 1.0)

    def test_non_rational_differences_fall_back(self):
        d = np.random.default_rng(2).normal(size=50)
        self.assertIsNone(exact_differences(d))
        from scipy import stats
        self.assertEqual(wilcoxon_p(d), float(stats.wilcoxon(d).pvalue))

    def test_holm(self):
        adj = holm([0.01, 0.04, 0.03, np.nan])
        np.testing.assert_allclose(adj[:3], [0.03, 0.06, 0.06])
        self.assertTrue(np.isnan(adj[3]))


class TestModelDiscovery(unittest.TestCase):
    def _folder(self, names):
        d = tempfile.mkdtemp()
        for n in names:
            open(os.path.join(d, n), "wb").close()
        return d

    def test_dqn_final_models_found(self):
        from .evaluate import DQN_DIR
        found = discover_models(DQN_DIR, DQN_PATTERN)
        self.assertEqual(sorted(found), [42, 123, 456])

    def test_ppo_valid(self):
        d = self._folder([f"ppo_mix_seed_{s}.zip" for s in (42, 123, 456)])
        self.assertEqual(sorted(discover_models(d, PPO_PATTERN)), [42, 123, 456])

    def test_rejects_checkpoint(self):
        d = self._folder([f"ppo_mix_seed_{s}.zip" for s in (42, 123, 456)] + ["ppo_mix_seed_42_100000_steps.zip"])
        with self.assertRaises(ModelDiscoveryError):
            discover_models(d, PPO_PATTERN)

    def test_rejects_missing_seed(self):
        d = self._folder(["ppo_mix_seed_42.zip", "ppo_mix_seed_123.zip"])
        with self.assertRaises(ModelDiscoveryError):
            discover_models(d, PPO_PATTERN)

    def test_rejects_duplicate_seed(self):
        d = self._folder([f"ppo_mix_seed_{s}.zip" for s in (42, 123, 456)] + ["ppo_mix_seed_042.zip"])
        with self.assertRaises(ModelDiscoveryError):
            discover_models(d, PPO_PATTERN)

    def test_ppo_training_script_imports(self):
        import train_ppo  # noqa: F401  (the mixed_env import used to fail from the repo root)
        from mixed_trainingFiles.mixed_env import MixedDifficultyEnv
        self.assertEqual(MixedDifficultyEnv().observation_space.shape, (26,))


class TestSwitchWindows(unittest.TestCase):
    def test_window_boundaries(self):
        self.assertEqual(window_slice(16, 15, 50), slice(15, 30))      # steps 16..30
        self.assertEqual(window_slice(31, 15, 50), slice(30, 45))      # steps 31..45
        self.assertIsNone(window_slice(46, 15, 50))                    # only 5 steps left
        self.assertEqual(window_slice(46, 5, 50), slice(45, 50))       # exactly fits
        self.assertIsNone(window_slice(47, 5, 50))
        self.assertEqual(window_slice(1, 50, 50), slice(0, 50))
        self.assertIsNone(window_slice(1, 51, 50))

    def test_complete_windows_never_cross_next_switch(self):
        cfg = make_config("switching")
        for seed in range(20):
            steps = switch_steps(make_schedule(cfg, seed))
            for i, s in enumerate(steps):
                for w in WINDOWS:
                    sl = window_slice(s, w, cfg.max_episode_steps)
                    if sl is None:
                        continue
                    self.assertEqual(sl.stop - sl.start, w)
                    if i + 1 < len(steps):
                        self.assertLessEqual(sl.stop, steps[i + 1] - 1)

    def test_incomplete_windows_excluded_from_effects(self):
        agent = Agent("Reactive-patch", "baseline", "-", ReactivePatchPolicy())
        ep, _, _ = part_a_b([agent], [0, 1])
        self.assertEqual(sorted(ep.switch_step.unique()), [16, 31, 46])
        self.assertTrue(ep[ep.switch_step == 46].reward_w15_effect.isna().all())
        self.assertTrue(ep[ep.switch_step < 46].reward_w15_effect.notna().all())
        self.assertTrue(ep.reward_w5_effect.notna().all())
        eff = summarize_effects(ep)
        pooled = eff[(eff.switch == "all") & (eff.train_seed == "all")]
        self.assertEqual(set(pooled[pooled.window == 15].switch_steps_used), {"16 31"})
        self.assertEqual(set(pooled[pooled.window == 5].switch_steps_used), {"16 31 46"})
        self.assertTrue(eff[(eff.switch == "46") & (eff.window == 15)].empty)
        # one Holm family per metric, over agents x windows
        for m, g in pooled.groupby("metric"):
            self.assertEqual(set(g.holm_family_size), {len(g)})
            self.assertTrue(g.holm_family.str.contains(m).all())


class TestBudgetAndStatsColumns(unittest.TestCase):
    def test_budget_status(self):
        self.assertTrue(training_budget_status(1_000_000, 1_000_000, 1).startswith("matched"))
        ppo = training_budget_status(1_001_472, 1_000_000, 2048)               # 489 rollouts of 2048
        self.assertTrue(ppo.startswith("matched") and "489 complete rollouts" in ppo)
        self.assertTrue(training_budget_status(1_002_048, 1_000_000, 2048).startswith("NOT"))
        self.assertTrue(training_budget_status(1_001_472, 1_000_000, 1).startswith("NOT"))   # DQN must be exact
        self.assertTrue(training_budget_status(999_424, 1_000_000, 2048).startswith("NOT"))

    def test_no_ppo_option(self):
        agents = load_agents(include_baselines=False, include_ppo=False, verbose=False)
        self.assertEqual({a.family for a in agents}, {"DQN"})
        with self.assertRaises(ModelDiscoveryError):
            load_agents(include_baselines=False, include_ppo=False, require_ppo=True, verbose=False)

    def _toy(self):
        rng = np.random.default_rng(0)
        rows = []
        for e in range(30):
            rows.append({"level": "easy", "agent": "B", "family": "baseline", "train_seed": "-",
                         "episode_seed": e, "reward": rng.normal()})
            for k, s in enumerate(("42", "123", "456")):
                rows.append({"level": "easy", "agent": "DQN", "family": "DQN", "train_seed": s,
                             "episode_seed": e, "reward": rng.normal() + k})
        return pd.DataFrame(rows)

    def test_sd_populations(self):
        df = self._toy()
        p = summarize(df, ["level"]).query("row_type == 'pooled'").iloc[0]
        per_ep = df[df.agent == "DQN"].groupby("episode_seed").reward.mean()
        self.assertAlmostEqual(p.sd_runs, df[df.agent == "DQN"].reward.std(ddof=1))
        self.assertAlmostEqual(p.sd_episodes, per_ep.std(ddof=1))
        from .evaluate import ci95_half
        self.assertAlmostEqual(p.episode_ci95, ci95_half(per_ep))          # CI from the same population as sd_episodes

    def test_holm_family_columns(self):
        sig = paired_tests(self._toy(), ["level"])
        for fam, g in sig.groupby("family_test"):
            self.assertEqual(set(g.holm_family_size), {len(g)})
            self.assertEqual(g.holm_family.nunique(), 1)


class TestConsistencyCheck(unittest.TestCase):
    """check_results() on a tiny synthetic results folder, then with one inconsistency at a time."""
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.agents = [Agent("Random", "baseline", "-", None, {}),
                       Agent("DQN", "DQN", "42", None, {"file": "m.zip", "md5": "abc", "num_timesteps": 1_000_000})]
        self.seeds = [7, 8]
        for exp, files in {"evaluation": ["episodes.csv"],
                           "switching": ["switch_effects_episodes.csv", "single_strategy_episodes.csv",
                                         "interval_episodes.csv"],
                           "behavior": ["diagnostic_intervention_episodes.csv"]}.items():
            os.makedirs(os.path.join(self.root, exp))
            ags = [a for a in self.agents if exp != "behavior" or a.family != "baseline"]
            write_manifest(os.path.join(self.root, exp, "manifest.json"), ags, self.seeds, {"experiment": exp})
            for f in files:
                pd.DataFrame([{"agent": a.name + (" [diagnostic]" if exp == "behavior" else ""), "family": a.family,
                               "train_seed": a.train_seed, "episode_seed": s} for a in ags for s in self.seeds]
                             ).to_csv(os.path.join(self.root, exp, f), index=False)

    def _edit_manifest(self, exp, fn):
        path = os.path.join(self.root, exp, "manifest.json")
        with open(path) as f:
            m = json.load(f)
        fn(m)
        with open(path, "w") as f:
            json.dump(m, f)

    def test_consistent(self):
        self.assertEqual(check_results(self.root)[0], [])

    def test_detects_different_model(self):
        self._edit_manifest("switching", lambda m: m["agents"][1].update(md5="zzz"))
        self.assertTrue(any("switching" in p for p in check_results(self.root)[0]))

    def test_detects_different_seeds(self):
        self._edit_manifest("behavior", lambda m: m["episode_seeds"].update(first=0))
        self.assertTrue(check_results(self.root)[0])

    def test_detects_different_packages(self):
        self._edit_manifest("switching", lambda m: m["packages"].update(numpy="0.0"))
        self.assertTrue(any("packages" in p for p in check_results(self.root)[0]))

    def test_detects_csv_seed_mismatch(self):
        path = os.path.join(self.root, "switching", "interval_episodes.csv")
        df = pd.read_csv(path)
        df.loc[0, "episode_seed"] = 999
        df.to_csv(path, index=False)
        self.assertTrue(any("interval_episodes" in p for p in check_results(self.root)[0]))

    def test_detects_missing_output(self):
        os.remove(os.path.join(self.root, "behavior", "manifest.json"))
        self.assertTrue(check_results(self.root)[0])


if __name__ == "__main__":
    unittest.main()
