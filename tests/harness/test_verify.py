"""Tests for allowlist archive import, transactional writes, and score recomputation."""

import io
import json
import math
from pathlib import Path
import tarfile
import tempfile
import unittest

from golfo_lab.hashutil import sha256_bytes
from golfo_lab.verify import (
    ImportPolicy,
    commit_verified_files,
    import_archive,
    read_verified_archive,
    verify_probe_checks,
    verify_scored_rows,
)


def _make_tar(path: Path, members: dict[str, bytes]) -> str:
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return sha256_bytes(path.read_bytes())


class VerifyTests(unittest.TestCase):
    def test_allowlist_and_recomputation_and_immutability(self):
        weights = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
        expected_meta = [
            {"digest": f"d-{lang}", "lang": lang, "source": "web", "nbytes": 100}
            for lang in weights
        ]
        rows = [
            {**meta, "base_full": 100.0 * math.log(2.0), "cand_full": 90.0 * math.log(2.0)}
            for meta in expected_meta
        ]
        scores_payload = {
            "rows": rows,
            "base": {"weighted_bpb": 1.0, "by_language": {l: 1.0 for l in weights}},
            "cand": {"weighted_bpb": 0.9, "by_language": {l: 0.9 for l in weights}},
            "checks": {
                "base": {"causal": 0.0, "norm": 0.0, "batch": 0.0},
                "cand": {"causal": 1e-5, "norm": 1e-6, "batch": 1e-6, "changed": 0.01},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp_path = root / "expected.json"
            exc_path = root / "excluded.json"
            exp_path.write_text(json.dumps(expected_meta), encoding="utf-8")
            exc_path.write_text(json.dumps(["prior-001"]), encoding="utf-8")

            arc = root / "complete.tar"
            arc_sha = _make_tar(
                arc,
                {
                    "scores.json": json.dumps(scores_payload).encode("utf-8"),
                    "environment.json": b'{"gpu": "test"}\n',
                },
            )
            policy = ImportPolicy(allowed_files=frozenset({"scores.json", "environment.json"}))
            dest = root / "measured"
            res = import_archive(
                arc,
                dest,
                policy,
                expected_sha256=arc_sha,
                scores_file="scores.json",
                expected_metadata_path=exp_path,
                excluded_path=exc_path,
                arms=("base", "cand"),
                group_weights=weights,
                arm_column_suffix="_full",
                check_probes=True,
            )
            self.assertAlmostEqual(res["recomputed"]["cand"]["weighted"], 0.9, places=10)
            self.assertEqual(sorted(res["written_files"]), ["environment.json", "scores.json"])

            # Repeating identical import succeeds idempotently.
            res2 = import_archive(arc, dest, policy, expected_sha256=arc_sha)
            self.assertEqual(res2["written_files"], [])

            # Tampering with summary score fails before committing to a fresh dir.
            bad_payload = dict(scores_payload, cand={"weighted_bpb": 0.5, "by_language": {l: 0.5 for l in weights}})
            bad_arc = root / "bad.tar"
            _make_tar(bad_arc, {"scores.json": json.dumps(bad_payload).encode("utf-8")})
            fresh_dest = root / "never_written"
            with self.assertRaisesRegex(ValueError, "Recomputed weighted score mismatch"):
                import_archive(
                    bad_arc,
                    fresh_dest,
                    policy,
                    scores_file="scores.json",
                    expected_metadata_path=exp_path,
                    excluded_path=exc_path,
                    arms=("base", "cand"),
                    group_weights=weights,
                    arm_column_suffix="_full",
                )
            self.assertFalse(fresh_dest.exists())

    def test_rejects_unexpected_file_and_symlink_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arc = root / "extra.tar"
            _make_tar(arc, {"scores.json": b"{}", "evil.sh": b"rm -rf /"})
            policy = ImportPolicy(allowed_files=frozenset({"scores.json"}))
            with self.assertRaisesRegex(ValueError, "allowlist"):
                read_verified_archive(arc, policy)

            # Symlink rejection
            sym_arc = root / "sym.tar"
            with tarfile.open(sym_arc, "w") as tf:
                ti = tarfile.TarInfo("scores.json")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "/etc/passwd"
                tf.addfile(ti)
            with self.assertRaisesRegex(ValueError, "Non-regular"):
                read_verified_archive(sym_arc, policy)

            # Overwrite protection + append-only log exception
            dest = root / "dest"
            commit_verified_files(dest, {"run.log": b"line1\n", "data.json": b"{}"})
            commit_verified_files(dest, {"run.log": b"line1\nline2\n"}, append_only_files=("run.log",))
            self.assertEqual((dest / "run.log").read_bytes(), b"line1\nline2\n")
            with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                commit_verified_files(dest, {"data.json": b'{"changed": 1}'})

    def test_probe_bounds_and_leakage_rejection(self):
        with self.assertRaisesRegex(ValueError, "Probe 'causal' failed"):
            verify_probe_checks({"cand": {"causal": 0.01, "norm": 0.0, "batch": 0.0}})
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_probe_checks(
                {"cand": {"causal": 0.0, "norm": 0.0, "batch": 0.0, "changed": 0.0}},
                min_changed_for=("cand",),
            )

        meta = [{"digest": "leaked", "lang": "es", "nbytes": 10}]
        rows = [{"digest": "leaked", "lang": "es", "nbytes": 10, "a": 1.0}]
        with self.assertRaisesRegex(ValueError, "overlaps excluded"):
            verify_scored_rows(rows, meta, arms=("a",), group_weights={"es": 1.0}, prior_excluded={"leaked"})


if __name__ == "__main__":
    unittest.main()
