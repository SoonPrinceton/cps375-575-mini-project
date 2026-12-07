"""Thread-safe token-price reservations for a bounded GRPO experiment.

Reserve a conservative TokenUsage bound BEFORE submitting an API request.
Settle immediately after its response; an ambiguous failure settles with None
and keeps the complete bound charged. Amounts are estimates at the supplied
prices, not reconciliation against the provider's delayed invoice.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
import math
import operator
import os
from pathlib import Path
import tempfile
import threading
from typing import Literal

from tinker_cookbook.utils.cost_estimation import TokenUsage

Phase = Literal["training", "evaluation"]
_FIELDS = ("sampled", "prefill_cached", "prefill_uncached", "trained")
_RATE_FIELDS = (
    "prefill_usd_per_million", "cached_prefill_usd_per_million",
    "sample_usd_per_million", "train_usd_per_million",
)
_EPS = 1e-9


class BudgetExceededError(RuntimeError):
    """The request was rejected before submission."""


class ReservationOverrunError(RuntimeError):
    """Actual usage exceeded its bound; the expense is recorded and new work halts."""


class BudgetPersistenceError(RuntimeError):
    """The ledger could not be persisted; new work must not be submitted."""


def _usage(value: TokenUsage | dict) -> TokenUsage:
    data = value if isinstance(value, dict) else {k: getattr(value, k) for k in _FIELDS}
    if set(data) != set(_FIELDS):
        raise ValueError("TokenUsage must contain exactly the four billed token kinds")
    normalized = {}
    for key in _FIELDS:
        if isinstance(data[key], bool):
            raise ValueError("Token counts must be nonnegative integers")
        try:
            count = operator.index(data[key])
        except TypeError as exc:
            raise ValueError("Token counts must be nonnegative integers") from exc
        if count < 0:
            raise ValueError("Token counts must be nonnegative integers")
        normalized[key] = int(count)
    return TokenUsage(**normalized)


class BudgetLedger:
    """Reserve both phase and total capacity, including every pending request.

    ``snapshot()['estimated_usd']`` includes settled charges AND all pending
    worst-case reservations. ``settled_estimated_usd`` excludes pending work.
    Training reservations obey both caps; evaluation obeys only the total cap.
    Consequently training_cap=38,total_cap=50 preserves at least $12 for eval
    while training is being scheduled. Evaluation can use any unused balance.

    A supplied existing path is resumed, never reset. Caps and rates must match.
    One instance is safe across threads; concurrent processes must not write the
    same ledger path. A known overrun is recorded before raising, and freezes
    new reservations. Settling other in-flight calls remains allowed.

    Known settled rows older than the latest 256 are compacted into canonical
    per-phase token counters. Pending and ambiguous rows are never compacted.
    ``reservation_count`` counts all calls; ``reservations`` contains the
    active/recent records. Archived reservation IDs must not be settled again.
    """

    def __init__(self, rates, training_cap_usd: float, total_cap_usd: float,
                 path: str | Path | None = None):
        self.rates = rates
        self.training_cap_usd = float(training_cap_usd)
        self.total_cap_usd = float(total_cap_usd)
        if not (math.isfinite(self.training_cap_usd)
                and math.isfinite(self.total_cap_usd)
                and 0 <= self.training_cap_usd <= self.total_cap_usd
                and self.total_cap_usd > 0):
            raise ValueError("Require finite 0 <= training cap <= positive total cap")
        if rates is None:
            raise ValueError("Complete model pricing is required")
        self._prices = {key: float(getattr(rates, key)) for key in _RATE_FIELDS}
        if not all(math.isfinite(x) and x >= 0 for x in self._prices.values()):
            raise ValueError("Prices must be finite and nonnegative")
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._reservations: dict[str, dict] = {}
        self._archived_usage = {"training": TokenUsage(), "evaluation": TokenUsage()}
        self._archived_settled_count = 0
        self._next_id = 1
        self._halted = False
        self._halt_reason: str | None = None
        if self.path is not None and self.path.exists():
            self._restore()
        else:
            self._persist_locked()

    def _cost(self, usage: TokenUsage) -> float:
        cost = float(self.rates.estimate_usd(usage))
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("Invalid token-price estimate")
        return cost

    @staticmethod
    def _phase(phase: str) -> Phase:
        if phase not in ("training", "evaluation"):
            raise ValueError("phase must be 'training' or 'evaluation'")
        return phase

    def _snapshot_locked(self) -> dict:
        pending = TokenUsage()
        settled = self._archived_usage["training"] + self._archived_usage["evaluation"]
        by_phase = dict(self._archived_usage)
        pending_by_phase = {"training": 0.0, "evaluation": 0.0}
        settled_by_phase = {phase: self._cost(value) for phase, value in self._archived_usage.items()}
        pending_rows = {}
        for key, row in self._reservations.items():
            if row["status"] == "pending":
                value = _usage(row["reserved_usage"])
                pending += value
                pending_by_phase[row["phase"]] += self._cost(value)
                pending_rows[key] = row
            else:
                value = _usage(row["charged_usage"])
                settled += value
                settled_by_phase[row["phase"]] += self._cost(value)
            by_phase[row["phase"]] += value
        return {
            "schema_version": 1,
            "training_cap_usd": self.training_cap_usd,
            "total_cap_usd": self.total_cap_usd,
            "prices": self._prices,
            "estimated_usd": self._cost(pending + settled),
            "training_estimated_usd": self._cost(by_phase["training"]),
            "evaluation_estimated_usd": self._cost(by_phase["evaluation"]),
            "settled_estimated_usd": self._cost(settled),
            "pending_reserved_usd": self._cost(pending),
            "settled_by_phase_usd": settled_by_phase,
            "pending_by_phase_usd": pending_by_phase,
            "usage": asdict(pending + settled),
            "settled_usage": asdict(settled),
            "pending_usage": asdict(pending),
            "training_usage": asdict(by_phase["training"]),
            "evaluation_usage": asdict(by_phase["evaluation"]),
            "pending_count": len(pending_rows),
            "reservation_count": self._next_id - 1,
            "settled_count": self._next_id - 1 - len(pending_rows),
            "archived_settled_count": self._archived_settled_count,
            "archived_settled_usage": {phase: asdict(value) for phase, value in self._archived_usage.items()},
            "pending": pending_rows,
            "reservations": self._reservations,
            "next_id": self._next_id,
            "halted": self._halted,
            "halt_reason": self._halt_reason,
        }

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._snapshot_locked())

    def _allowed_locked(self, usage: TokenUsage, phase: Phase) -> bool:
        state = self._snapshot_locked()
        amount = self._cost(usage)
        return (not self._halted
                and state["estimated_usd"] + amount <= self.total_cap_usd + _EPS
                and (phase == "evaluation"
                     or state["training_estimated_usd"] + amount
                     <= self.training_cap_usd + _EPS))

    def can_reserve(self, usage: TokenUsage, phase: Phase = "training") -> bool:
        value, phase = _usage(usage), self._phase(phase)
        with self._lock:
            return self._allowed_locked(value, phase)

    def reserve(self, usage: TokenUsage, phase: Phase = "training") -> str:
        value, phase = _usage(usage), self._phase(phase)
        with self._lock:
            if not self._allowed_locked(value, phase):
                raise BudgetExceededError(
                    f"Cannot reserve ${self._cost(value):.6f} for {phase}; "
                    "phase/total capacity is exhausted or the ledger is halted"
                )
            key = f"r{self._next_id:09d}"
            self._next_id += 1
            self._reservations[key] = {
                "phase": phase, "status": "pending",
                "reserved_usage": asdict(value), "reserved_usd": self._cost(value),
            }
            self._persist_locked()
            return key

    def settle(self, reservation_id: str, actual_usage: TokenUsage | None = None) -> dict:
        actual = _usage(actual_usage) if actual_usage is not None else None
        with self._lock:
            row = self._reservations[reservation_id]
            if row["status"] == "settled" and row["actual_known"]:
                if actual is not None and asdict(actual) != row["charged_usage"]:
                    raise ValueError("Reservation already settled with different known usage")
                self._persist_locked()
                return copy.deepcopy(row)
            charged = actual if actual is not None else _usage(row["reserved_usage"])
            row.update(status="settled", actual_known=actual is not None,
                       charged_usage=asdict(charged), charged_usd=self._cost(charged))
            overrun = row["charged_usd"] > row["reserved_usd"] + _EPS
            if overrun:
                self._halted = True
                self._halt_reason = f"Actual usage exceeded reservation {reservation_id}"
                row["overrun_usd"] = row["charged_usd"] - row["reserved_usd"]
            self._compact_locked(keep=reservation_id)
            self._persist_locked()
            if overrun:
                raise ReservationOverrunError(self._halt_reason)
            return copy.deepcopy(row)

    def _compact_locked(self, keep: str):
        known = [key for key, row in self._reservations.items()
                 if row["status"] == "settled" and row["actual_known"]]
        excess = len(known) - 256
        for key in known:
            if excess <= 0:
                break
            if key == keep:
                continue
            row = self._reservations.pop(key)
            self._archived_usage[row["phase"]] += _usage(row["charged_usage"])
            self._archived_settled_count += 1
            excess -= 1

    def _persist_locked(self):
        if self.path is None:
            return
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                    dir=self.path.parent, prefix=f".{self.path.name}.",
                    suffix=".tmp", delete=False) as handle:
                temporary = handle.name
                json.dump(self._snapshot_locked(), handle, indent=2, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        except Exception as exc:
            self._halted = True
            self._halt_reason = "Budget ledger persistence failed"
            raise BudgetPersistenceError(self._halt_reason) from exc
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)

    def _restore(self):
        state = json.loads(self.path.read_text())
        if (state.get("schema_version") != 1
                or state.get("training_cap_usd") != self.training_cap_usd
                or state.get("total_cap_usd") != self.total_cap_usd
                or state.get("prices") != self._prices):
            raise ValueError("Existing ledger schema, caps or pricing do not match")
        rows = state["reservations"]
        for row in rows.values():
            self._phase(row["phase"])
            reserved = _usage(row["reserved_usage"])
            if abs(self._cost(reserved) - row["reserved_usd"]) > _EPS:
                raise ValueError("Existing reservation cost is inconsistent")
            if row["status"] == "settled":
                charged = _usage(row["charged_usage"])
                if abs(self._cost(charged) - row["charged_usd"]) > _EPS:
                    raise ValueError("Existing settlement cost is inconsistent")
            elif row["status"] != "pending":
                raise ValueError("Unknown reservation state")
        self._reservations = rows
        archived = state.get("archived_settled_usage", {})
        self._archived_usage = {phase: _usage(archived.get(phase, asdict(TokenUsage())))
                                for phase in ("training", "evaluation")}
        self._archived_settled_count = int(state.get("archived_settled_count", 0))
        self._next_id = int(state["next_id"])
        if (self._archived_settled_count < 0
                or self._next_id != self._archived_settled_count + len(rows) + 1):
            raise ValueError("Existing ledger reservation counts are inconsistent")
        self._halted = bool(state["halted"])
        self._halt_reason = state["halt_reason"]
        # Derived totals in the JSON are never trusted to release capacity.
        restored = self._snapshot_locked()
        if (restored["estimated_usd"] > self.total_cap_usd + _EPS
                or restored["training_estimated_usd"] > self.training_cap_usd + _EPS):
            self._halted = True
            self._halt_reason = self._halt_reason or "Resumed usage exceeds a budget cap"
