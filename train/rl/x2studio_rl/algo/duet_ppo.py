"""RSL-RL PPO with an update-based, resumable entropy schedule for X2-Duet-v0."""

from rsl_rl.algorithms import PPO


class DuetPPO(PPO):
    def __init__(
        self, *args, entropy_hold_updates: int, entropy_end_update: int, entropy_final: float, **kwargs
    ):
        super().__init__(*args, **kwargs)
        if not 0 <= entropy_hold_updates < entropy_end_update:
            raise ValueError("Expected 0 <= entropy_hold_updates < entropy_end_update")
        self._initial_entropy = self.entropy_coef
        self._final_entropy = entropy_final
        self._hold = entropy_hold_updates
        self._end = entropy_end_update
        self._completed_updates = 0

    def entropy_at(self, update: int) -> float:
        """Coefficient for the given one-based PPO update."""
        if update <= self._hold:
            return self._initial_entropy
        if update >= self._end:
            return self._final_entropy
        fraction = (update - self._hold) / (self._end - self._hold)
        return self._initial_entropy + fraction * (self._final_entropy - self._initial_entropy)

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        self.entropy_coef = self.entropy_at(self._completed_updates + 1)
        losses, stats = super().update()
        self._completed_updates += 1
        stats["Optimizer/entropy_coef"] = self.entropy_coef
        return losses, stats

    def save(self) -> dict:
        return {**super().save(), "duet_completed_updates": self._completed_updates}

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        if resume:
            # RSL-RL stores the zero-based index of the last completed iteration.
            self._completed_updates = loaded_dict.get("duet_completed_updates", loaded_dict.get("iter", -1) + 1)
        return resume
