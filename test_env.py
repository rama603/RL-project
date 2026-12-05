"""Unit tests for Member 1's environment. Run:  python -m unittest test_env -v"""
import unittest
from dataclasses import replace

import numpy as np

from config import ATTACKER_PROFILES, EnvConfig, HOST_NAMES, N_ACTIONS, OBS_SIZE
from cyber_env import CyberSecurityEnv
from network_model import decode_action

SURE = replace(ATTACKER_PROFILES["baseline"], name="sure", ext_success_prob=1.0,
               lat_success_prob=1.0, detection_prob=1.0)
IDX = {n: i for i, n in enumerate(HOST_NAMES)}


def make_env(**cfg):
    cfg.setdefault("false_positive_prob", 0.0)
    cfg.setdefault("new_vulnerability_prob", 0.0)
    env = CyberSecurityEnv(config=EnvConfig(**cfg))
    env.reset(seed=0)
    for c in env.network.computers.values():
        c.vulnerable = True
    return env


class TestEnv(unittest.TestCase):
    def test_spaces_and_shapes(self):
        env = make_env()
        obs, info = env.reset(seed=1)
        self.assertEqual(obs.shape, (OBS_SIZE,))
        self.assertEqual(env.action_space.n, N_ACTIONS)
        self.assertTrue(env.observation_space.contains(obs))

    def test_action_decoding(self):
        self.assertEqual(decode_action(0), ("monitor", None))
        self.assertEqual(decode_action(1), ("block", "PC1"))
        self.assertEqual(decode_action(10), ("patch", "Server"))
        self.assertEqual(decode_action(11), ("isolate", "PC1"))
        self.assertEqual(decode_action(15), ("isolate", "Server"))
        with self.assertRaises(ValueError):
            decode_action(16)

    def test_compromise_is_hidden(self):
        env = make_env()
        before = env._obs().copy()
        env.network.computers["PC2"].compromised = True
        np.testing.assert_array_equal(before, env._obs())

    def test_block_stops_attack_in_same_step(self):
        env = make_env(); env.attacker.profile = SURE
        env.step(1); env.step(3)            # block PC1 then PC3 (the two exposed hosts)
        # PC1 block (2 steps) covers step 1 and 2; PC3 only blocked from step 2
        self.assertFalse(env.network.computers["PC1"].compromised)

    def test_block_expires_after_two_steps(self):
        env = make_env(); env.attacker.profile = replace(SURE, attack_rate=0.0)
        env.step(1)
        self.assertTrue(env.network.computers["PC1"].blocked)
        env.step(0)
        self.assertFalse(env.network.computers["PC1"].blocked)

    def test_block_does_not_remove_service(self):
        env = make_env(); env.step(1)
        self.assertTrue(env.network.computers["PC1"].service_available)

    def test_patch_removes_vulnerability_but_not_compromise(self):
        env = make_env(); env.attacker.profile = replace(SURE, attack_rate=0.0)
        env.network.computers["PC2"].compromised = True
        env.step(7)                          # patch PC2
        pc2 = env.network.computers["PC2"]
        self.assertFalse(pc2.vulnerable)
        self.assertTrue(pc2.compromised)

    def test_isolate_disconnects_but_does_not_clean(self):
        env = make_env(); env.attacker.profile = replace(SURE, attack_rate=0.0)
        env.network.computers["PC2"].compromised = True
        _, r, *_ = env.step(12)              # isolate PC2
        pc2 = env.network.computers["PC2"]
        self.assertTrue(pc2.isolated and pc2.compromised)
        self.assertFalse(pc2.service_available)
        # PC2 is isolated, so it cannot spread to PC1/PC3/PC4
        for _ in range(5):
            env.step(0)
        for n in ("PC1", "PC3", "PC4", "Server"):
            self.assertFalse(env.network.computers[n].compromised, n)

    def test_isolated_host_cannot_be_attacked(self):
        env = make_env(); env.attacker.profile = SURE
        env.step(11); env.step(13)           # isolate PC1 and PC3 (both exposed)
        self.assertFalse(env.network.computers["PC1"].compromised)

    def test_no_chain_compromise_in_one_step(self):
        env = make_env(); env.attacker.profile = replace(SURE, target_policy="toward_server")
        env.step(0)                          # one step only
        self.assertLessEqual(sum(env.network.true_compromised()), 2)
        self.assertFalse(env.network.computers["PC4"].compromised)

    def test_server_only_reachable_through_chain(self):
        env = make_env(); env.attacker.profile = SURE
        env.network.computers["Server"].vulnerable = True
        for _ in range(3):
            env.step(0)
        self.assertFalse(env.network.computers["Server"].compromised)  # needs PC->PC2->PC4->Server

    def test_detection_and_false_positive(self):
        env = make_env(); env.attacker.profile = SURE
        obs, *_ = env.step(0)
        exposed_alert = max(obs[IDX["PC1"] * 5], obs[IDX["PC3"] * 5])
        self.assertEqual(exposed_alert, 1.0)  # detection_prob = 1
        env = make_env(false_positive_prob=1.0); env.attacker.profile = replace(SURE, attack_rate=0.0)
        obs, *_ = env.step(0)
        self.assertTrue(all(obs[IDX[n] * 5] == 1.0 for n in HOST_NAMES))

    def test_reward_formula(self):
        env = make_env(); env.attacker.profile = replace(SURE, attack_rate=0.0, lat_success_prob=0.0)
        env.network.computers["Server"].compromised = True
        env.network.computers["PC1"].compromised = True
        _, r, _, _, info = env.step(12)      # isolate PC2 -> cost 3, 1 unavailable
        D, C, U = 4.0, 3.0, 1
        self.assertEqual(info["security_damage"], D)
        self.assertEqual(r, -(10 * D + 2 * C + 4 * U))

    def test_truncation_not_termination(self):
        env = make_env()
        for t in range(50):
            _, _, term, trunc, _ = env.step(0)
            self.assertFalse(term)
            self.assertEqual(trunc, t == 49)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_reproducible_with_seed(self):
        def run(seed):
            env = CyberSecurityEnv(); env.reset(seed=seed)
            out = []
            for a in [0, 1, 7, 0, 12, 0, 3, 0] * 5:
                o, r, *_ = env.step(a); out.append((o.tolist(), r))
            return out
        self.assertEqual(run(7), run(7))
        self.assertNotEqual(run(7), run(8))

    def test_initial_vulnerabilities_vary_by_seed(self):
        vs = set()
        for s in range(20):
            e = CyberSecurityEnv(); o, _ = e.reset(seed=s)
            vs.add(tuple(o[[1, 6, 11, 16, 21]]))
        self.assertGreater(len(vs), 1)

    def test_attacker_modes(self):
        env = CyberSecurityEnv(config=EnvConfig(attacker_mode="switching", switch_interval=5))
        env.reset(seed=3); seen = []
        for _ in range(50):
            _, _, _, _, info = env.step(0); seen.append(info["attacker_strategy"])
        self.assertGreater(len(set(seen)), 1)
        self.assertEqual(len(set(seen[:5])), 1)       # constant inside an interval
        env = CyberSecurityEnv(config=EnvConfig(attacker_mode="random_per_episode"))
        names = {env.reset(seed=s)[1]["attacker_strategy"] for s in range(30)}
        self.assertGreater(len(names), 1)

    def test_random_rollouts_stay_valid(self):
        for mode in ("fixed", "random_per_episode", "switching"):
            env = CyberSecurityEnv(config=EnvConfig(attacker_mode=mode))
            for s in range(10):
                obs, _ = env.reset(seed=s); done = False
                while not done:
                    obs, r, te, tr, _ = env.step(env.action_space.sample())
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertLessEqual(r, 0.0)
                    done = te or tr

    def test_gymnasium_check_env(self):
        try:
            from stable_baselines3.common.env_checker import check_env
        except ImportError:
            self.skipTest("stable-baselines3 not installed")
        check_env(CyberSecurityEnv(), warn=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
