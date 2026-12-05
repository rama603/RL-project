from config import EnvConfig

def make_config(level: str) -> EnvConfig:
    """Return a fresh EnvConfig for a difficulty level: easy, medium or hard."""
    if level == "switching":  # attacker changes strategy every 15 steps
        return EnvConfig(attacker_mode="switching")
    if level == "easy":      # the setting you already trained on
        return EnvConfig()
    if level == "medium":    # vulnerabilities reappear quickly
        return EnvConfig(new_vulnerability_prob=0.20)
    if level == "hard":      # everything starts vulnerable, faster/noisier attacker
        return EnvConfig(initial_vulnerable_prob=1.0,
                         new_vulnerability_prob=0.20,
                         attacker_strategy="noisy")
    raise ValueError(f"Unknown level: {level}")
