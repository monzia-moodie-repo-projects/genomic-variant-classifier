"""A child process's WHOLE output, kept in files and reported by its head and its tail (CHILD-OUTPUT-TAIL-1, set ct, 2026-12-10).

THE DEFECT. 28 assertions in 13 test files reported only the last 300 to 3,000 characters of a child process's output
(`done.stderr[-2000:]`). Python's fault handler prints the crashing frame FIRST ("Current thread ... (most recent call first)"),
so on 2026-12-09 a crashed child pytest (WIN-WMI-QUERY-CRASH-1) was reported without the frame it crashed in, and the output was
gone with the test's process. Now every such report writes both streams IN FULL to two new files and names them, with their
sizes and SHA-256, and shows the first and the last EDGE characters of each.

WHERE THE FILES GO. Under the folder given (a test's tmp_path), or a new folder under GVC_CHILD_OUTPUT_DIR when that is set,
or else a new folder from tempfile -- which, in a test session, the repository root's conftest.py has pointed inside pytest's base
temporary directory, so the files are kept with the run's other temporary files and removed with them. Used by the root conftest.py's child_pytest and child_output_report fixtures and by test
helpers that have no fixture (a module-level probe). Standard library only; no logging configuration.

THE LAUNCH IDENTITY (CHILD-PROCESS-IDENTITY-1, set ct revision 4, owner ruling CR-51, 2026-12-11). subprocess.run() returns no
process id, so on 2026-12-11 a child that died of 0xC000070A (WIN-WMI-QUERY-CRASH-1) could be matched to the Windows event
records only by its time. run() starts the child with Popen and records, BEFORE the child can fail: the parent's process id, the
child's process id and its creation time as the operating system keeps it (Windows: GetProcessTimes on the handle Popen holds;
Linux: the start time in /proc), the interpreter file named and whether it is a venv launcher, and the UTC instants. MEASURED
(2026-12-11, the owner's machine): a venv's python.exe is a launcher that starts the base interpreter as ITS child, so the
crashing process named in a Windows event is the base python.exe, not the process id recorded here -- the record therefore keeps
the launcher's creation time, which bounds the base interpreter's start from below. The exit status is kept as the native code
and, on Windows, as the unsigned 32-bit status (0xC000070A, not -1073740022). Each run writes <stem>.identity.json beside the
two streams; the streams are written as the exact bytes the child wrote.

Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
from pathlib import Path

logger = logging.getLogger(__name__)

#: Characters of each stream's head, and of its tail, shown in a report; the files always hold everything.
EDGE = 1500
#: An absolute folder for the output of children saved with no folder of their own (library code such as the source-absence
#: census): the validation installer points it into its evidence folder, so the record outlives the temporary root (CR-51).
EVIDENCE_VARIABLE = "GVC_CHILD_OUTPUT_DIR"


def _stream(label: str, name: str, text: str, path: Path) -> str:
    data = text.encode("utf-8", "surrogateescape")
    head = "{} {} -- complete in {} ({} characters, sha256 {})".format(label, name, path, len(text), hashlib.sha256(data).hexdigest())
    if len(text) <= 2 * EDGE:
        return head + ":\n" + text
    return "{}:\n{}\n[... {} characters not shown here; the file holds them ...]\n{}".format(
        head, text[:EDGE], len(text) - 2 * EDGE, text[-EDGE:])


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "surrogateescape")
    return str(value)


class ChildRun:
    """A finished child process: its argv, exit status, both streams (text) and the files holding them in full."""

    def __init__(self, label, args, returncode, stdout, stderr, stdout_path, stderr_path, junit_path=None):
        self.label, self.args, self.returncode = label, list(args) if isinstance(args, (list, tuple)) else args, returncode
        self.stdout, self.stderr = _text(stdout), _text(stderr)
        self.stdout_path, self.stderr_path, self.junit_path = stdout_path, stderr_path, junit_path
        self.raw_stdout = stdout if isinstance(stdout, bytes) else None
        self.raw_stderr = stderr if isinstance(stderr, bytes) else None
        self.identity, self.identity_path = None, None

    def report(self) -> str:
        """For an assertion message: the exit status, the argv, the launch identity (run() only) and each stream's file, size,
        digest, head and tail."""
        status = _exit_status(self.returncode)
        exit_text = "{}{}".format(self.returncode, " ({})".format(status["ntstatus"]) if "ntstatus" in status else "")
        identity = [] if self.identity is None else ["{}: process {} (parent {}), created {}; started {}; returned {}; identity {}".format(
            self.label, self.identity["child_pid"], self.identity["parent_pid"], self.identity["child_creation"].get("created"),
            self.identity["started_utc"], self.identity.get("returned_utc"), self.identity_path)]
        return "\n".join(["{}: exit {}; argv {}".format(self.label, exit_text, self.args)] + identity + [
                          _stream(self.label, "stdout", self.stdout, self.stdout_path),
                          _stream(self.label, "stderr", self.stderr, self.stderr_path)])

    def outcomes(self) -> dict:
        """{"CLASSNAME::NAME": outcome} from a child pytest's JUnit report, as pytest writes them (classname is the dotted module
        path, with the class if any): passed, failed, skipped, xfailed, 'error at setup', 'error at teardown' or error. MEASURED
        (pytest 9.0.3): a test that passes and then errors in teardown is ONE testcase holding an <error> whose message begins
        "failed on teardown with" (the suite's tests= attribute counts it twice). A name recorded twice is refused."""
        if self.junit_path is None:
            raise AssertionError("{} was run without a JUnit report".format(self.label))
        if not Path(self.junit_path).is_file():
            raise AssertionError("{} wrote no JUnit report at {}\n{}".format(self.label, self.junit_path, self.report()))
        found: dict = {}
        for case in ET.parse(self.junit_path).getroot().iter("testcase"):
            node = "{}::{}".format(case.get("classname", ""), case.get("name"))
            kinds = [child.tag for child in case]
            errors = [child.get("message") or "" for child in case if child.tag == "error"]
            if "failure" in kinds:
                outcome = "failed"
            elif errors:
                when = [w for w in ("setup", "teardown") if errors[0].startswith("failed on {} with".format(w))]
                outcome = "error at " + when[0] if when else "error"
            elif "skipped" in kinds:
                outcome = "xfailed" if any(c.get("type") == "pytest.xfail" for c in case if c.tag == "skipped") else "skipped"
            else:
                outcome = "passed"
            if node in found:
                raise AssertionError("{}: the JUnit report records {} twice\n{}".format(self.label, node, self.report()))
            found[node] = outcome
        return found


def save(folder, label: str, args, returncode, stdout, stderr, junit_path=None) -> ChildRun:
    """Write both streams in full to two NEW files under `folder`/child-output (or a new temporary folder) and return the run."""
    if folder is not None:
        base = Path(folder) / "child-output"
    else:                                           # a new folder: under GVC_CHILD_OUTPUT_DIR when set (an attempt's evidence
        root = os.environ.get(EVIDENCE_VARIABLE)    # folder, which survives its temporary root), else under tempfile's
        if root and not Path(root).is_absolute():
            raise ValueError("{} must name an absolute folder, not {!r}".format(EVIDENCE_VARIABLE, root))
        if root:
            Path(root).mkdir(parents=True, exist_ok=True)
        base = Path(tempfile.mkdtemp(prefix="gvc-child-output-", dir=root or None))
    base.mkdir(parents=True, exist_ok=True)
    stem = "{}-{}".format(len(list(base.glob("*.stdout.txt"))) + 1, "".join(c if c.isalnum() or c in "-_" else "_" for c in label))
    paths = []
    for suffix, text in (("stdout", stdout), ("stderr", stderr)):
        path = base / "{}.{}.txt".format(stem, suffix)
        if isinstance(text, bytes):                     # the child's own bytes, unchanged (CR-51)
            with path.open("xb") as handle:
                handle.write(text)
        else:
            with path.open("x", encoding="utf-8", errors="surrogateescape", newline="") as handle:
                handle.write(_text(text))
        paths.append(path)
    return ChildRun(label, args, returncode, stdout, stderr, paths[0], paths[1], junit_path)


def _creation_time(proc) -> dict:
    """The child's creation time as the operating system records it, read while this process still holds the child (a Windows
    handle, or an unreaped Linux process), so a reused process id cannot answer; or the reason it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            times = [wintypes.FILETIME() for _ in range(4)]
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            kernel32.GetProcessTimes.restype = wintypes.BOOL
            if not kernel32.GetProcessTimes(wintypes.HANDLE(int(proc._handle)), *(ctypes.byref(t) for t in times)):
                return {"created": None, "reason": "GetProcessTimes failed: error {}".format(ctypes.get_last_error())}
            ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime          # 100 ns since 1601-01-01 UTC
            seconds = ticks / 10_000_000 - 11_644_473_600
            return {"created": datetime.fromtimestamp(seconds, timezone.utc).isoformat(), "filetime": ticks,
                    "source": "GetProcessTimes"}
        stat = Path("/proc/{}/stat".format(proc.pid))
        if stat.is_file():
            fields = stat.read_text(encoding="ascii").rsplit(")", 1)[1].split()
            boot = next(int(line.split()[1]) for line in Path("/proc/stat").read_text(encoding="ascii").splitlines()
                        if line.startswith("btime "))
            ticks = int(fields[19])                                                   # field 22: start time, clock ticks
            seconds = boot + ticks / os.sysconf("SC_CLK_TCK")
            return {"created": datetime.fromtimestamp(seconds, timezone.utc).isoformat(), "clock_ticks": ticks,
                    "source": "/proc/PID/stat"}
        return {"created": None, "reason": "no creation-time source on this platform"}
    except Exception as exc:                                                          # recorded, never fatal: identity is evidence
        return {"created": None, "reason": "{}: {}".format(type(exc).__name__, exc)}


def _exit_status(code) -> dict:
    if code is None:
        return {"code": None}
    status = {"code": code}
    if os.name == "nt":
        status["ntstatus"] = "0x{:08X}".format(code & 0xFFFFFFFF)
    elif code < 0:
        status["signal"] = -code
    return status


def _executable(path) -> dict:
    found = {"named": str(path), "resolved": None, "base_executable": getattr(sys, "_base_executable", None),
             "venv_launcher": None}
    try:
        resolved = Path(path).resolve(strict=True)
        found["resolved"] = str(resolved)
        if Path(sys.executable).resolve() == resolved:
            base = getattr(sys, "_base_executable", None)
            found["venv_launcher"] = bool(os.name == "nt" and base and Path(base).resolve() != resolved)
    except (OSError, RuntimeError) as exc:
        found["reason"] = "{}: {}".format(type(exc).__name__, exc)
    return found


#: The first bytes of the WMI containment runner's announcement line (deps/wmi_containment.py, --announce).
ANNOUNCEMENT_PREFIX = b"WMI containment active:"


def run(folder, label: str, args, *, cwd, env=None, timeout, input=None, announcement=None) -> ChildRun:
    """Start ONE child with Popen, record its identity before it can fail, wait at most `timeout` seconds, and write both streams
    (bytes, as the child wrote them) and <stem>.identity.json under `folder`/child-output (save()'s rule). Returns the ChildRun,
    whose .identity is that record. `announcement`: the exact line a contained child must write to stderr once (bytes), or None
    for a child that must write none -- recorded as observed, never judged here (the caller judges). On a timeout the child is killed, whatever it wrote is kept, and TimeoutExpired is raised with
    the report as its output: never a pass."""
    argv = [str(a) for a in args]
    started = datetime.now(timezone.utc)
    proc = subprocess.Popen(argv, cwd=str(cwd), env=env, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    identity = {"schema": "gvc.child-launch-identity/1", "label": label, "parent_pid": os.getpid(), "child_pid": proc.pid,
                "started_utc": started.isoformat(), "child_creation": _creation_time(proc), "executable": _executable(argv[0]),
                "argv": argv, "cwd": str(cwd), "timeout_s": timeout}
    timed_out = False
    try:
        stdout, stderr = proc.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        stdout, stderr = proc.communicate()
    identity["returned_utc"] = datetime.now(timezone.utc).isoformat()
    identity["timed_out"] = timed_out
    identity["exit"] = _exit_status(None if timed_out else proc.returncode)
    child = save(folder, label + ("-timeout" if timed_out else ""), argv, None if timed_out else proc.returncode, stdout, stderr)
    child.identity = identity
    identity["stdout"] = {"path": str(child.stdout_path), "bytes": len(stdout), "sha256": hashlib.sha256(stdout).hexdigest()}
    identity["stderr"] = {"path": str(child.stderr_path), "bytes": len(stderr), "sha256": hashlib.sha256(stderr).hexdigest()}
    announced = [line for line in stderr.splitlines() if line.startswith(ANNOUNCEMENT_PREFIX)]
    identity["activation"] = {"expected": None if announcement is None else announcement.decode("ascii"),
                              "observed": [line.decode("ascii", "replace") for line in announced],
                              "route": "contained" if announcement is not None else "native"}
    path = Path(str(child.stdout_path)[:-len(".stdout.txt")] + ".identity.json")
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(identity, indent=1, sort_keys=True) + "\n")
    child.identity_path = path
    if timed_out:
        raise subprocess.TimeoutExpired(argv, timeout, output=child.report())
    return child


def report(completed, label: str = "child", folder=None) -> str:
    """The report of a finished subprocess.CompletedProcess (text or bytes streams), its streams kept in full first."""
    return save(folder, label, completed.args, completed.returncode, completed.stdout, completed.stderr).report()
