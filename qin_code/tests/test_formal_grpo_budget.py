from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from formal_grpo_budget import (
    BudgetExceededError, BudgetLedger, BudgetPersistenceError, ReservationOverrunError,
)
from tinker_cookbook.utils.cost_estimation import TokenCostRates, TokenUsage


class BudgetLedgerTests(unittest.TestCase):
    def setUp(self):
        # $1 for a million tokens of any uncached/sample/train kind.
        self.rates = TokenCostRates(1.0, 0.2, 1.0, 1.0)

    def usage(self, dollars):
        return TokenUsage(sampled=int(dollars * 1_000_000))

    def test_all_pending_requests_consume_capacity(self):
        ledger = BudgetLedger(self.rates, 38, 50)
        first = ledger.reserve(self.usage(20))
        ledger.reserve(self.usage(18))
        self.assertFalse(ledger.can_reserve(self.usage(1)))
        with self.assertRaises(BudgetExceededError):
            ledger.reserve(self.usage(1))
        self.assertEqual(ledger.snapshot()['pending_count'], 2)
        ledger.settle(first, self.usage(10))
        self.assertTrue(ledger.can_reserve(self.usage(10)))
        self.assertEqual(ledger.snapshot()['estimated_usd'], 28)

    def test_training_reserves_twelve_dollars_for_evaluation(self):
        ledger = BudgetLedger(self.rates, 38, 50)
        ledger.reserve(self.usage(38))
        ledger.reserve(self.usage(12), phase='evaluation')
        self.assertEqual(ledger.snapshot()['estimated_usd'], 50)
        self.assertFalse(ledger.can_reserve(self.usage(0.01), phase='evaluation'))
        self.assertEqual(ledger.snapshot()['training_estimated_usd'], 38)
        self.assertEqual(ledger.snapshot()['evaluation_estimated_usd'], 12)

    def test_evaluation_pending_also_limits_training_by_total(self):
        ledger = BudgetLedger(self.rates, 38, 50)
        ledger.reserve(self.usage(20), phase='evaluation')
        self.assertFalse(ledger.can_reserve(self.usage(31)))
        self.assertTrue(ledger.can_reserve(self.usage(30)))

    def test_ambiguous_failure_keeps_bound_then_allows_known_refinement(self):
        ledger = BudgetLedger(self.rates, 38, 50)
        key = ledger.reserve(self.usage(8))
        ledger.settle(key)
        self.assertEqual(ledger.snapshot()['settled_estimated_usd'], 8)
        self.assertEqual(ledger.snapshot()['pending_count'], 0)
        ledger.settle(key, self.usage(3))
        ledger.settle(key)  # Cleanup cannot replace known data with a bound.
        ledger.settle(key, self.usage(3))
        self.assertEqual(ledger.snapshot()['estimated_usd'], 3)
        with self.assertRaises(ValueError):
            ledger.settle(key, self.usage(4))

    def test_cached_actual_tokens_can_replace_uncached_reservation(self):
        ledger = BudgetLedger(self.rates, 38, 50)
        key = ledger.reserve(TokenUsage(prefill_uncached=1_000_000))
        ledger.settle(key, TokenUsage(prefill_cached=1_000_000))
        self.assertAlmostEqual(ledger.snapshot()['estimated_usd'], 0.2)
        self.assertEqual(ledger.snapshot()['usage']['prefill_cached'], 1_000_000)

    def test_overrun_is_recorded_and_halts_new_work(self):
        ledger = BudgetLedger(self.rates, 38, 50)
        key = ledger.reserve(self.usage(2))
        other = ledger.reserve(self.usage(1))
        with self.assertRaises(ReservationOverrunError):
            ledger.settle(key, self.usage(3))
        self.assertEqual(ledger.snapshot()['estimated_usd'], 4)
        self.assertTrue(ledger.snapshot()['halted'])
        self.assertFalse(ledger.can_reserve(self.usage(1)))
        ledger.settle(other)  # In-flight calls can still be accounted for.
        self.assertEqual(ledger.snapshot()['settled_estimated_usd'], 4)

    def test_atomic_persistence_and_resume_preserve_pending_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ledger.json'
            ledger = BudgetLedger(self.rates, 38, 50, path)
            first = ledger.reserve(self.usage(7))
            second = ledger.reserve(self.usage(5), phase='evaluation')
            ledger.settle(first, self.usage(3))
            restored = BudgetLedger(self.rates, 38, 50, path)
            self.assertEqual(restored.snapshot()['estimated_usd'], 8)
            self.assertEqual(restored.snapshot()['pending_count'], 1)
            restored.settle(second)
            self.assertEqual(json.loads(path.read_text())['estimated_usd'], 8)
            self.assertEqual(list(Path(directory).glob('*.tmp')), [])
            with self.assertRaises(ValueError):
                BudgetLedger(self.rates, 39, 50, path)

    def test_persistence_failure_fails_closed_before_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = BudgetLedger(self.rates, 38, 50, Path(directory)/'ledger.json')
            with patch('formal_grpo_budget.os.replace', side_effect=OSError('disk unavailable')):
                with self.assertRaises(BudgetPersistenceError):
                    ledger.reserve(self.usage(1))
            self.assertTrue(ledger.snapshot()['halted'])
            self.assertFalse(ledger.can_reserve(self.usage(1)))

    def test_concurrent_reservations_cannot_overbook_training(self):
        ledger = BudgetLedger(self.rates, 38, 50)

        def attempt(_):
            try:
                return ledger.reserve(self.usage(1))
            except BudgetExceededError:
                return None

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(attempt, range(100)))
        self.assertEqual(len([x for x in results if x]), 38)
        self.assertEqual(ledger.snapshot()['estimated_usd'], 38)

    def test_rejects_invalid_usage_and_prices(self):
        ledger = BudgetLedger(self.rates, 38, 50)
        for value in [-1, 1.5, True, float('nan')]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                ledger.reserve(TokenUsage(sampled=value))
        with self.assertRaises(ValueError):
            ledger.reserve(TokenUsage(), phase='unknown')
        for rates in [None, TokenCostRates(float('nan'), 0, 0, 0), TokenCostRates(-1, 0, 0, 0)]:
            with self.assertRaises(ValueError):
                BudgetLedger(rates, 38, 50)

    def test_snapshot_is_detached_from_internal_state(self):
        ledger = BudgetLedger(self.rates, 38, 50)
        key = ledger.reserve(self.usage(2))
        snapshot = ledger.snapshot()
        snapshot['reservations'][key]['reserved_usage']['sampled'] = 0
        self.assertEqual(ledger.snapshot()['estimated_usd'], 2)

    def test_compaction_keeps_phase_totals_and_never_evicts_ambiguous_calls(self):
        ledger = BudgetLedger(self.rates, 38, 50)
        ambiguous = ledger.reserve(self.usage(1))
        ledger.settle(ambiguous)
        pending = ledger.reserve(self.usage(2), phase='evaluation')
        for _ in range(300):
            key = ledger.reserve(self.usage(0.01))
            ledger.settle(key, self.usage(0.01))
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot['reservation_count'], 302)
        self.assertEqual(snapshot['archived_settled_count'], 44)
        self.assertEqual(snapshot['pending_count'], 1)
        self.assertIn(ambiguous, snapshot['reservations'])
        self.assertIn(pending, snapshot['reservations'])
        self.assertAlmostEqual(snapshot['training_estimated_usd'], 4)
        self.assertAlmostEqual(snapshot['evaluation_estimated_usd'], 2)
        self.assertAlmostEqual(snapshot['estimated_usd'], 6)
        ledger.settle(ambiguous, self.usage(0.5))
        self.assertAlmostEqual(ledger.snapshot()['estimated_usd'], 5.5)

    def test_compacted_ledger_resume_preserves_all_charges(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'budget.json'
            ledger = BudgetLedger(self.rates, 38, 50, path)
            # Compact in memory, then exercise the same persisted format.
            ledger.path = None
            for _ in range(280):
                key = ledger.reserve(self.usage(0.01), phase='evaluation')
                ledger.settle(key, self.usage(0.01))
            ledger.path = path
            ledger._persist_locked()
            restored = BudgetLedger(self.rates, 38, 50, path)
            self.assertAlmostEqual(restored.snapshot()['estimated_usd'], 2.8)
            self.assertEqual(restored.snapshot()['archived_settled_count'], 24)
            self.assertEqual(restored.snapshot()['reservation_count'], 280)


if __name__ == '__main__':
    unittest.main()
