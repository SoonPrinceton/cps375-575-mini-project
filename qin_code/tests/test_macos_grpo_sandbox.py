"""Pure safety checks plus explicitly opt-in trusted Seatbelt integration."""

import asyncio
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from macos_grpo_sandbox import (
    BOOTSTRAP,
    SandboxUnavailable,
    hardened_local_sandbox,
    sandbox_profile,
    scrubbed_environment,
    smoke_test,
    validate_directory,
)


class SandboxConfigurationTests(unittest.TestCase):
    def test_environment_is_exactly_allowlisted(self):
        with patch.dict(os.environ, {"SYNTHETIC_SECRET": "must not inherit", "PYTHONPATH": "/bad"}):
            env = scrubbed_environment(Path("/synthetic"))
        self.assertEqual(set(env), {"HOME", "TMPDIR", "PATH", "LANG", "LC_ALL"})
        self.assertEqual(env["HOME"], "/synthetic")
        self.assertEqual(env["TMPDIR"], "/synthetic")

    def test_cwd_stays_inside_unique_sample_directory(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            (root / "uploads").mkdir()
            self.assertEqual(validate_directory(root), (root, root))
            self.assertEqual(validate_directory(root, "uploads"), (root, root / "uploads"))
            with self.assertRaises(SandboxUnavailable):
                validate_directory(root, "..")
            with self.assertRaises(SandboxUnavailable):
                validate_directory(root, Path.cwd())

    def test_symlink_cwd_cannot_escape_sample_directory(self):
        with tempfile.TemporaryDirectory() as name, tempfile.TemporaryDirectory() as outside:
            (Path(name) / "escape").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(SandboxUnavailable):
                validate_directory(name, "escape")

    def test_project_is_not_accepted_as_a_sandbox_directory(self):
        with self.assertRaises(SandboxUnavailable):
            validate_directory(Path.cwd())

    def test_profile_is_deny_default_with_no_process_or_network_allow(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = sandbox_profile(directory)
        self.assertIn("(deny default)", profile)
        self.assertNotIn("(allow process-exec", profile)
        self.assertNotIn("(allow process-fork", profile)
        self.assertNotIn("(allow network", profile)
        self.assertNotIn("(allow mach-", profile)
        self.assertIn("(require-not (subpath", profile)
        self.assertIn("site-packages", profile)
        self.assertIn("(allow signal (target self))", profile)

    def test_bootstrap_applies_seatbelt_before_compiling_candidate(self):
        self.assertLess(BOOTSTRAP.index("library.sandbox_init(request"), BOOTSTRAP.index('compile(request["source"]'))
        self.assertIn("resource.RLIMIT_CPU", BOOTSTRAP)
        self.assertIn("resource.RLIMIT_FSIZE", BOOTSTRAP)
        self.assertIn("resource.RLIMIT_CORE", BOOTSTRAP)


@unittest.skipUnless(os.environ.get("RUN_MACOS_SANDBOX_SMOKE") == "1",
                     "trusted Seatbelt probes require an explicitly unsandboxed invocation")
class TrustedSeatbeltIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_trusted_isolation_probes(self):
        result = await smoke_test()
        self.assertEqual(result["smoke_tests"], "passed")
        self.assertTrue(result["no_unrestricted_fallback"])

    async def test_narrow_patch_supports_uploads_and_restores_original(self):
        from inspect_ai.util._sandbox.local import LocalSandboxEnvironment

        original = LocalSandboxEnvironment.exec
        async with hardened_local_sandbox(max_parallel=2) as evidence:
            self.assertEqual(evidence["parallel_processes"], 2)
            self.assertIsNot(LocalSandboxEnvironment.exec, original)
            sample = LocalSandboxEnvironment()
            try:
                await sample.write_file("uploaded.txt", "synthetic input")
                Path(sample.directory.name, "nested").mkdir()
                result = await sample.exec([
                    "python", "-c", "from pathlib import Path; assert Path('../uploaded.txt').read_text() == 'synthetic input'"
                ], cwd="nested", timeout=5)
                self.assertTrue(result.success, result.stderr)
                with self.assertRaises(SandboxUnavailable):
                    await sample.exec(["sh", "-c", "true"])
                with self.assertRaises(SandboxUnavailable):
                    await sample.exec(["python", "-c", "pass"], env={"PYTHONPATH": "/bad"})
            finally:
                sample.directory.cleanup()
        self.assertIs(LocalSandboxEnvironment.exec, original)

    async def test_context_restores_patch_after_exception(self):
        from inspect_ai.util._sandbox.local import LocalSandboxEnvironment

        original = LocalSandboxEnvironment.exec
        with self.assertRaisesRegex(RuntimeError, "synthetic context exception"):
            async with hardened_local_sandbox():
                raise RuntimeError("synthetic context exception")
        self.assertIs(LocalSandboxEnvironment.exec, original)


if __name__ == "__main__":
    unittest.main()
