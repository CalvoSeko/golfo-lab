"""Tests for AST dependency closure, exam firewall, and deterministic bundling."""

from pathlib import Path
import tarfile
import tempfile
import unittest

from golfo_lab.hashutil import sha256_bytes
from golfo_lab.pack import (
    collect_bundle,
    find_local_dependencies,
    pack_bundle,
    verify_bundle,
    write_bundle,
)


class PackTests(unittest.TestCase):
    def test_ast_dependency_closure_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "mypkg"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "entry.py").write_text(
                "from .helper import run\n"
                "def lazy():\n"
                "    import mypkg.leaf\n"
                "    return run() + mypkg.leaf.VALUE\n",
                encoding="utf-8",
            )
            (pkg / "helper.py").write_text(
                "from mypkg import shared\n"
                "def run():\n"
                "    return shared.X\n",
                encoding="utf-8",
            )
            (pkg / "shared.py").write_text("X = 1\n", encoding="utf-8")
            (pkg / "leaf.py").write_text("VALUE = 2\n", encoding="utf-8")
            (pkg / "unused.py").write_text("UNUSED = 99\n", encoding="utf-8")

            files = collect_bundle(
                root,
                entry_modules=("entry",),
                package_prefix="mypkg",
                inline_files={"run.sh": b"#!/usr/bin/env bash\r\necho ok\r\n"},
            )
            self.assertEqual(
                sorted(files.keys()),
                [
                    "mypkg/__init__.py",
                    "mypkg/entry.py",
                    "mypkg/helper.py",
                    "mypkg/leaf.py",
                    "mypkg/shared.py",
                    "run.sh",
                ],
            )
            self.assertNotIn(b"\r\n", files["run.sh"])

            arc1, man1 = pack_bundle(files)
            arc2, man2 = pack_bundle(files)
            self.assertEqual(arc1, arc2)
            self.assertEqual(man1, man2)

            out = root / "out"
            info = write_bundle(out, files)
            checked = verify_bundle(
                out / "input.tar.gz",
                expected_sha256=info["archive_sha256"],
                forbidden_prefixes=("evals/",),
            )
            self.assertEqual(checked["file_count"], 6)

    def test_exam_firewall_and_pinned_hash_and_syntax_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_file = root / "evals" / "secret.jsonl"
            eval_file.parent.mkdir()
            eval_file.write_text('{"text": "heldout"}\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Forbidden"):
                collect_bundle(
                    root,
                    extra_files={"evals/secret.jsonl": eval_file},
                    forbidden_prefixes=("evals/",),
                )

            good = root / "cfg.json"
            good.write_text('{"ok": true}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                collect_bundle(
                    root,
                    extra_files={"cfg.json": good},
                    pinned_hashes={"cfg.json": "0" * 64},
                )

            with self.assertRaises(SyntaxError):
                collect_bundle(root, inline_files={"broken.py": b"def nope(:\n"})

    def test_verify_bundle_catches_tampering_and_traversal(self):
        files = {"ok.py": b"x = 1\n"}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            info = write_bundle(out, files)
            bundle = out / "input.tar.gz"
            self.assertEqual(sha256_bytes(bundle.read_bytes()), info["archive_sha256"])

            # Craft a tampered archive where content disagrees with inputs.sha256.
            tampered = out / "tampered.tar"
            with tarfile.open(tampered, "w") as tf:
                for name, data in (("ok.py", b"x = 2\n"), ("inputs.sha256", (out / "inputs.sha256").read_bytes())):
                    ti = tarfile.TarInfo(name)
                    ti.size = len(data)
                    import io
                    tf.addfile(ti, io.BytesIO(data))
            with self.assertRaisesRegex(ValueError, "Member digest mismatch"):
                verify_bundle(tampered)

            # Craft a traversal archive.
            evil = out / "evil.tar"
            with tarfile.open(evil, "w") as tf:
                ti = tarfile.TarInfo("../escape.txt")
                ti.size = 2
                import io
                tf.addfile(ti, io.BytesIO(b"no"))
            with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
                verify_bundle(evil)

    def test_find_local_dependencies_relative_and_absolute(self):
        deps = find_local_dependencies(
            b"from .a import foo\nfrom pkg.b import bar\nimport pkg.c\n",
            "pkg",
            current_module="entry",
        )
        self.assertEqual(deps, ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
