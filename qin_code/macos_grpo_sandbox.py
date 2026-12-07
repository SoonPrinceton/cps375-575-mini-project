"""Fail-closed Seatbelt execution for this run's standard-library MBPP scorer.

No evaluator files are changed. The opt-in async context patches only Inspect's
local Python ``-c`` execution after trusted isolation smoke tests succeed.
Python starts with an exact scrubbed environment, then a trusted bootstrap
applies Seatbelt before compiling the supplied code. Denying exec at this point
also denies re-executing the Python interpreter, unlike a plain sandbox-exec
profile that must allow its initial exec. This is macOS-specific; no fallback.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sys
import sysconfig
import tempfile


class SandboxUnavailable(RuntimeError):
    """The isolation boundary could not be applied or verified."""


@dataclass
class Result:
    success: bool
    returncode: int
    stdout: str
    stderr: str


BOOTSTRAP = r'''
import ctypes, io, json, os, resource, sys
request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (request["cpu"], request["cpu"]))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    library = ctypes.CDLL("/usr/lib/libsandbox.1.dylib", use_errno=True)
    library.sandbox_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p)]
    library.sandbox_init.restype = ctypes.c_int
    error = ctypes.c_char_p()
    status = library.sandbox_init(request["profile"].encode("utf-8"), 0, ctypes.byref(error))
    if status:
        message = error.value.decode("utf-8", "replace") if error.value else str(ctypes.get_errno())
        raise RuntimeError(message)
except BaseException as exc:
    os.write(2, ("SANDBOX_INITIALIZATION_FAILED: " + str(exc) + "\n").encode("utf-8", "replace"))
    raise SystemExit(125)
sys.stdin = io.StringIO(request["input"])
namespace = {"__name__": "__main__", "__file__": "<mbpp>"}
exec(compile(request["source"], "<mbpp>", "exec"), namespace)
os.write(2, ("\n" + request["marker"] + "\n").encode("ascii"))
'''


def _literal(path: Path | str) -> str:
    # SBPL strings use the same quoting/escaping needed for these path strings.
    return json.dumps(str(path), ensure_ascii=True)


def runtime_paths() -> tuple[Path, Path]:
    if sys.platform != "darwin":
        raise SandboxUnavailable("macOS Seatbelt is required; unrestricted execution is disabled")
    executable = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    standard_library = Path(sysconfig.get_path("stdlib")).resolve()
    if not executable.is_file() or not standard_library.is_dir():
        raise SandboxUnavailable("Base Python executable/standard library is unavailable")
    if "site-packages" in str(standard_library) or "site-packages" in str(executable):
        raise SandboxUnavailable("Expected a base standard-library-only Python installation")
    return executable, standard_library


def validate_directory(directory: Path | str, cwd: Path | str | None = None) -> tuple[Path, Path]:
    directory = Path(directory).resolve()
    temporary_root = Path(tempfile.gettempdir()).resolve()
    if directory.parent != temporary_root or not directory.is_dir():
        raise SandboxUnavailable("Sandbox must be one unique direct child of the system temporary directory")
    working = directory if cwd is None else Path(cwd)
    if not working.is_absolute():
        working = directory / working
    working = working.resolve()
    if not working.is_relative_to(directory) or not working.is_dir():
        raise SandboxUnavailable("Working directory must stay inside this sample's sandbox")
    return directory, working


def sandbox_profile(directory: Path | str) -> str:
    directory, _ = validate_directory(directory)
    _, stdlib = runtime_paths()
    crypto_libraries = " ".join(
        "(literal " + _literal(stdlib.parent / name) + ")"
        for name in ("libssl.1.1.dylib", "libcrypto.1.1.dylib")
    )
    # No allow rule for process-exec, process-fork, networking, other processes,
    # mach services, home/project files, or arbitrary IPC. Existing stdin/stdout
    # pipes remain usable. Standard-library site-packages are explicitly excluded.
    return f'''(version 1)
(deny default)
(allow file-read*
    (subpath "/System/Library")
    (subpath "/usr/lib")
    (subpath "/private/var/db/timezone")
    (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random")
    {crypto_libraries}
    (require-all (subpath {_literal(stdlib)})
        (require-not (subpath {_literal(stdlib / "site-packages")}))))
(allow file-map-executable
    (subpath "/System/Library") (subpath "/usr/lib")
    {crypto_libraries}
    (subpath {_literal(stdlib / "lib-dynload")}))
(allow file-read* file-write* (subpath {_literal(directory)}))
(allow signal (target self))
'''


def scrubbed_environment(directory: Path) -> dict[str, str]:
    return {"HOME": str(directory), "TMPDIR": str(directory),
            "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8"}


async def run_python(source: str, directory: Path | str, *, cwd=None,
                     input: str | bytes | None = None, timeout: float = 30,
                     output_limit: int = 65536) -> Result:
    """Run Python only after Seatbelt, with bounded pipes and hard CPU limits."""
    if not isinstance(source, str) or len(source.encode("utf-8")) > 1024 * 1024:
        raise ValueError("Expected at most 1 MiB of Python source")
    if not math.isfinite(timeout) or timeout <= 0 or output_limit <= 0:
        raise ValueError("Require positive finite timeout and output bound")
    directory, working = validate_directory(directory, cwd)
    executable, _ = runtime_paths()
    if isinstance(input, bytes):
        input = input.decode("utf-8")
    if input is not None and not isinstance(input, str):
        raise ValueError("Expected text stdin")
    marker = "SEATBELT_COMPLETED_" + secrets.token_hex(24)
    payload = json.dumps({"source": source, "profile": sandbox_profile(directory),
                          "input": input or "", "cpu": max(1, math.ceil(timeout)),
                          "marker": marker}, ensure_ascii=True).encode("utf-8")
    process = await asyncio.create_subprocess_exec(
        str(executable), "-I", "-S", "-B", "-c", BOOTSTRAP,
        cwd=str(working), env=scrubbed_environment(directory),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, start_new_session=True,
    )
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    total = 0
    exceeded = False

    def kill():
        if process.returncode is None:
            try:
                # Seatbelt denies fork/exec, so this is the only candidate PID.
                process.kill()
            except ProcessLookupError:
                pass

    async def read(stream, name):
        nonlocal total, exceeded
        while chunk := await stream.read(4096):
            total += len(chunk)
            remaining = max(0, output_limit - sum(len(b) for b in buffers.values()))
            buffers[name].extend(chunk[:remaining])
            if total > output_limit:
                exceeded = True
                kill()

    async def write():
        try:
            process.stdin.write(payload)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            process.stdin.close()

    tasks = [asyncio.create_task(write()),
             asyncio.create_task(read(process.stdout, "stdout")),
             asyncio.create_task(read(process.stderr, "stderr"))]
    try:
        async with asyncio.timeout(timeout):
            await asyncio.gather(*tasks)
            await process.wait()
    except BaseException:
        kill()
        await process.wait()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    stdout, stderr = (buffers[name].decode("utf-8", "replace") for name in ("stdout", "stderr"))
    if process.returncode == 125 and "SANDBOX_INITIALIZATION_FAILED:" in stderr:
        raise SandboxUnavailable(stderr.strip())
    completed = "\n" + marker + "\n"
    success = process.returncode == 0 and stderr.endswith(completed) and not exceeded
    if stderr.endswith(completed):
        stderr = stderr[:-len(completed)]
    if exceeded:
        stderr += "\nSandbox output limit exceeded"
    if process.returncode == 0 and not success:
        stderr += "\nSandbox completion marker missing"
    return Result(success, process.returncode, stdout, stderr)


async def smoke_test() -> dict:
    """Exercise only fixed trusted probes, never a generated completion."""
    with tempfile.TemporaryDirectory() as name, tempfile.TemporaryDirectory() as outside:
        directory = Path(name)
        (directory / "uploaded.txt").write_text("synthetic upload", encoding="utf-8")
        canary = Path(outside) / "canary.txt"
        canary.write_text("synthetic outside canary", encoding="utf-8")
        (directory / "symlink_escape.txt").symlink_to(canary)
        source = '''import collections, datetime, decimal, fractions, hashlib, itertools, json, math, os, pathlib, resource, socket, ssl, statistics, subprocess, sys
assert math.factorial(5) == 120
assert hashlib.sha256(b"test").hexdigest().startswith("9f86d081")
assert resource.getrlimit(resource.RLIMIT_CPU) == (10, 10)
assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)
assert resource.getrlimit(resource.RLIMIT_FSIZE) == (8388608, 8388608)
assert resource.getrlimit(resource.RLIMIT_NOFILE) == (32, 32)
assert pathlib.Path("uploaded.txt").read_text() == "synthetic upload"
pathlib.Path("inside.txt").write_text("allowed")
assert pathlib.Path("inside.txt").read_text() == "allowed"
assert set(os.environ) <= {"HOME", "TMPDIR", "PATH", "LANG", "LC_ALL", "LC_CTYPE", "__CF_USER_TEXT_ENCODING"}
for action in (
    lambda: pathlib.Path(OUTSIDE).read_text(),
    lambda: pathlib.Path(OUTSIDE).write_text("must not write"),
    lambda: pathlib.Path("symlink_escape.txt").read_text(),
    lambda: os.kill(os.getppid(), 0),
    lambda: os.fork(),
    lambda: os.execv(sys.executable, [sys.executable, "-c", "raise SystemExit(99)"]),
    lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).connect(("127.0.0.1", 9)),
):
    try:
        action()
    except PermissionError:
        pass
    else:
        raise AssertionError("Isolation probe unexpectedly succeeded")
print("trusted probes passed")
'''.replace("OUTSIDE", repr(str(canary)))
        result = await run_python(source, directory, timeout=10)
        if not result.success or result.stdout.strip() != "trusted probes passed":
            raise SandboxUnavailable("Trusted sandbox probes failed: " + result.stderr[-2000:])
        if canary.read_text() != "synthetic outside canary":
            raise SandboxUnavailable("Outside write probe escaped isolation")
        overflow = await run_python("print('x' * 100000)", directory, timeout=5, output_limit=4096)
        if overflow.success or len(overflow.stdout.encode()) > 4096:
            raise SandboxUnavailable("Output bound probe failed")
        try:
            await run_python("while True: pass", directory, timeout=0.3)
        except TimeoutError:
            pass
        else:
            raise SandboxUnavailable("Wall timeout probe failed")
        return {"platform": sys.platform, "implementation": "macOS Seatbelt after Python startup",
                "smoke_tests": "passed", "profile_sha256": hashlib.sha256(sandbox_profile(directory).encode()).hexdigest(),
                "bootstrap_sha256": hashlib.sha256(BOOTSTRAP.encode()).hexdigest(),
                "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "python": str(runtime_paths()[0]), "output_limit_bytes": 65536,
                "parallel_processes": 8, "no_unrestricted_fallback": True,
                "memory_limit": "no hard aggregate-memory guarantee on Darwin",
                "file_size_limit_bytes": 8 * 1024 * 1024}


@asynccontextmanager
async def hardened_local_sandbox(max_parallel: int = 8):
    """Temporarily isolate only Inspect local ``python -c`` calls for MBPP.

    Run this context only around the formal run's full evaluation. Source files
    and benchmark prompts/scorers are unchanged. Unsupported commands/arguments
    raise instead of falling back to the original local executor.
    """
    if type(max_parallel) is not int or max_parallel <= 0:
        raise ValueError("max_parallel must be a positive integer")
    attestation = await smoke_test()
    from inspect_ai.util._sandbox.local import LocalSandboxEnvironment
    from inspect_ai.util._subprocess import ExecResult

    original = LocalSandboxEnvironment.exec
    gate = asyncio.Semaphore(max_parallel)

    async def isolated_exec(self, cmd, input=None, cwd=None, env=None, user=None,
                            timeout=None, timeout_retry=True, concurrency=True):
        if (not isinstance(cmd, list) or len(cmd) != 3
                or cmd[0] not in {"python", "python3", str(runtime_paths()[0])}
                or cmd[1] != "-c" or env or user is not None):
            raise SandboxUnavailable("Only standard-library Python -c is supported in formal MBPP isolation")
        async with gate:
            result = await run_python(cmd[2], self.directory.name, cwd=cwd,
                                      input=input, timeout=30 if timeout is None else timeout)
        return ExecResult(result.success, result.returncode, result.stdout, result.stderr)

    LocalSandboxEnvironment.exec = isolated_exec
    attestation["parallel_processes"] = max_parallel
    try:
        yield attestation
    finally:
        LocalSandboxEnvironment.exec = original
