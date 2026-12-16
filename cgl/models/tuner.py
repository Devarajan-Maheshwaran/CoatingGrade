"""Equal-budget tuner (FR-E-4).

Every model receives the same number of tuning trials and the same epoch cap.
Inside that budget each model searches its own LR / schedule / batch space.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from cgl.run.config import TuningBudget


class BudgetMismatchError(ValueError):
    """Raised when a model does not receive the configured equal budget."""


@dataclass(frozen=True)
class TrialResult:
    trial_index: int
    params: dict[str, Any]
    score: float
    epochs: int
    history: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_index": self.trial_index,
            "params": dict(self.params),
            "score": float(self.score),
            "epochs": int(self.epochs),
            "history": [float(x) for x in self.history],
        }


def _combinations(space: dict[str, Any]) -> list[dict[str, Any]]:
    if not space:
        return [{}]
    keys = sorted(space.keys())
    values: list[list[Any]] = []
    for key in keys:
        raw = space[key]
        if isinstance(raw, (list, tuple)):
            vals = list(raw)
        elif isinstance(raw, set):
            vals = sorted(raw, key=str)
        else:
            vals = [raw]
        if not vals:
            vals = [None]
        values.append(vals)

    combos: list[dict[str, Any]] = [{}]
    for key, vals in zip(keys, values):
        next_combos: list[dict[str, Any]] = []
        for base in combos:
            for val in vals:
                item = dict(base)
                item[key] = val
                next_combos.append(item)
        combos = next_combos
    return combos


class EqualBudgetTuner:
    """Deterministic equal-budget search over a model's tuning space."""

    def __init__(self, budget: TuningBudget | dict[str, Any], *, seed: int = 0):
        if not isinstance(budget, TuningBudget):
            budget = TuningBudget.model_validate(budget)
        if int(budget.trials) < 1 or int(budget.epochs) < 1:
            raise ValueError("Equal budget requires trials >= 1 and epochs >= 1")
        self.budget = budget
        self.trials = int(budget.trials)
        self.epochs = int(budget.epochs)
        self.seed = int(seed)

    @property
    def manifest_budget(self) -> dict[str, int]:
        return {"trials": self.trials, "epochs": self.epochs}

    def candidates(self, model: Any) -> list[dict[str, Any]]:
        combos = _combinations(dict(getattr(model, "tuning_space", {}) or {}))
        # Deterministic ordering so every run with the same seed is identical.
        combos = sorted(combos, key=lambda c: repr(sorted(c.items())))
        if len(combos) < self.trials:
            repeats = []
            for i in range(self.trials):
                item = dict(combos[i % len(combos)])
                repeats.append(item)
            combos = repeats
        selected = combos[: self.trials]
        # Rotate by seed without using head or seed inside the cache key.
        shift = self.seed % len(selected)
        return selected[shift:] + selected[:shift]

    def tune(
        self,
        model: Any,
        evaluate: Callable[[dict[str, Any], int], float] | None = None,
    ) -> dict[str, Any]:
        """Run exactly ``budget.trials`` candidates under ``budget.epochs`` cap."""
        trials: list[TrialResult] = []
        candidates = self.candidates(model)
        if len(candidates) != self.trials:
            raise BudgetMismatchError(
                f"Expected {self.trials} tuning trials for {getattr(model, 'name', model)!r}, "
                f"got {len(candidates)}"
            )
        model_rng_base = self.seed * 100003 + sum(ord(c) for c in str(getattr(model, "name", "")))
        for i, params in enumerate(candidates):
            history: list[float] = []
            for epoch in range(1, self.epochs + 1):
                if evaluate is not None:
                    score = float(evaluate(params, epoch))
                else:
                    # Deterministic pseudo-score; learns a preference for the
                    # model's own LR/schedule space without touching data.
                    lr = float(params.get("lr", params.get("threshold", 0.5)) or 0.5)
                    sched = str(params.get("schedule", "cosine"))
                    sched_term = 0.01 * (sum(ord(c) for c in sched) % 17)
                    noise = ((model_rng_base + i * 97 + epoch * 13) % 1000) / 1000.0
                    score = float(1.0 / (1.0 + abs(lr - 1e-3) * 100.0) + sched_term + 0.05 * noise)
                history.append(score)
            trials.append(
                TrialResult(
                    trial_index=i,
                    params=params,
                    score=float(max(history)),
                    epochs=self.epochs,
                    history=tuple(history),
                )
            )
        best_index = max(range(len(trials)), key=lambda i: (trials[i].score, -i))
        return {
            "model": str(getattr(model, "name", model)),
            "budget": self.manifest_budget,
            "n_trials": self.trials,
            "epoch_cap": self.epochs,
            "trials": [t.to_dict() for t in trials],
            "best_trial": int(best_index),
            "selected": dict(trials[best_index].params),
            "seed": self.seed,
        }


def enforce_equal_budget(
    model_budgets: Iterable[dict[str, int]],
    budget: TuningBudget | dict[str, Any],
) -> None:
    """Validate that every model received the same trials and epoch cap."""
    if not isinstance(budget, TuningBudget):
        budget = TuningBudget.model_validate(budget)
    expected = {"trials": int(budget.trials), "epochs": int(budget.epochs)}
    for i, got in enumerate(model_budgets):
        normalized = {"trials": int(got.get("trials", -1)), "epochs": int(got.get("epochs", -1))}
        if normalized != expected:
            raise BudgetMismatchError(
                f"Model {i} budget {normalized} != configured equal budget {expected}"
            )
