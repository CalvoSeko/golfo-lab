"""Tests for leak-free stratified panel locking and cumulative exclusion."""

from pathlib import Path
import tempfile
import unittest

from golfo_lab.lock import load_digests, lock_panels, systematic_stratified_sample, verify_lock


def _make_candidates(prefix: str, count_per_cell: int = 12):
    items = []
    idx = 0
    for lang in ("es", "ca", "gl", "eu"):
        for src in ("web", "wiki"):
            for i in range(count_per_cell):
                items.append(
                    {
                        "digest": f"{prefix}-{lang}-{src}-{i:03d}",
                        "lang": lang,
                        "source": src,
                        "nbytes": 1000 + i * 10,
                        "tokens": 250 + i,
                        "order": idx,
                    }
                )
                idx += 1
    return items


class LockTests(unittest.TestCase):
    def test_deterministic_two_round_cumulative_exclusion(self):
        pool_a = _make_candidates("a", 10)
        pool_b = _make_candidates("b", 10)
        train_overlap = [pool_a[0]["digest"], pool_b[0]["digest"]]

        with tempfile.TemporaryDirectory() as tmp:
            r1_dir = Path(tmp) / "round-01"
            r1 = lock_panels(
                {"a": pool_a, "b": pool_b},
                strata_keys=("lang", "source"),
                quota=2,
                train_digests=train_overlap,
                order_key="order",
                out_dir=r1_dir,
            )
            self.assertEqual(len(r1.expected), 32)
            self.assertEqual(r1.dropped_from_training, 2)
            self.assertEqual(r1.panel_counts, {"a": 16, "b": 16})
            selected_r1 = {row["digest"] for row in r1.expected}
            self.assertTrue(selected_r1.isdisjoint(train_overlap))

            # Repeat with identical inputs verifies immutability cleanly.
            r1_repeat = lock_panels(
                {"a": pool_a, "b": pool_b},
                strata_keys=("lang", "source"),
                quota=2,
                train_digests=train_overlap,
                order_key="order",
                out_dir=r1_dir,
            )
            self.assertEqual(r1.expected_sha256, r1_repeat.expected_sha256)

            # Mutating quota in the same sealed directory is refused.
            with self.assertRaises(ValueError):
                lock_panels(
                    {"a": pool_a, "b": pool_b},
                    strata_keys=("lang", "source"),
                    quota=3,
                    train_digests=train_overlap,
                    order_key="order",
                    out_dir=r1_dir,
                )

            # Round 2 loads round 1's excluded + expected and gets 32 completely fresh docs.
            prior_r2 = load_digests([r1_dir / "excluded.json", r1_dir / "expected.json"])
            self.assertEqual(len(prior_r2), 32)

            r2_dir = Path(tmp) / "round-02"
            r2 = lock_panels(
                {"a": pool_a, "b": pool_b},
                strata_keys=("lang", "source"),
                quota=2,
                prior_excluded=prior_r2,
                expected_prior_count=32,
                train_digests=train_overlap,
                order_key="order",
                out_dir=r2_dir,
            )
            selected_r2 = {row["digest"] for row in r2.expected}
            self.assertEqual(len(selected_r2), 32)
            self.assertTrue(selected_r2.isdisjoint(selected_r1))
            self.assertTrue(selected_r2.isdisjoint(train_overlap))

            summary = verify_lock(
                r2_dir / "expected.json",
                r2_dir / "excluded.json",
                strata_keys=("lang", "source"),
                expected_count=32,
                expected_prior_count=32,
            )
            self.assertEqual(summary["next_excluded_count"], 64)
            self.assertEqual(summary["strata_counts"]["es/web"], 4)

    def test_rejects_leakage_and_short_stratum(self):
        items = _make_candidates("x", 2)
        with self.assertRaises(ValueError):
            systematic_stratified_sample(items, strata_keys=("lang", "source"), quota=3)

        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "expected.json"
            exc = Path(tmp) / "excluded.json"
            exp.write_text('[{"digest": "dup", "lang": "es"}]\n', encoding="utf-8")
            exc.write_text('["dup"]\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Leakage"):
                verify_lock(exp, exc)


if __name__ == "__main__":
    unittest.main()
