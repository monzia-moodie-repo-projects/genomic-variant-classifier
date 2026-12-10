"""A child process's WHOLE output, kept in files and reported by its head and its tail (CHILD-OUTPUT-TAIL-1, set ct, 2026-12-10).

THE DEFECT. 28 assertions in 13 test files reported only the last 300 to 3,000 characters of a child process's output
(`done.stderr[-2000:]`). Python's fault handler prints the crashing frame FIRST ("Current thread ... (most recent call first)"),
so on 2026-12-09 a crashed child pytest (WIN-WMI-QUERY-CRASH-1) was reported without the frame it crashed in, and the output was
gone with the test's process. Now every such report writes both streams IN FULL to two new files and names them, with their
sizes and SHA-256, and shows the first and the last EDGE characters of each.

WHERE THE FILES GO. Under the folder given (a test's tmp_path), or a new folder from tempfile -- which, in a test session, the
repository root's conftest.py has pointed inside pytest's base temporary directory, so the files are kept with the run's other
temporary files and removed with them. Used by the root conftest.py's child_pytest and child_output_report fixtures and by test
helpers that have no fixture (a module-level probe). Standard library only; no logging configuration.

Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import logging
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

logger = logging.getLogger(__name__)

#: Characters of each stream's head, and of its tail, shown in a report; the files always hold everything.
EDGE = 1500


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

    def report(self) -> str:
        """For an assertion message: the exit status, the argv, and each stream's file, size, digest, head and tail."""
        return "\n".join(["{}: exit {}; argv {}".format(self.label, self.returncode, self.args),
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
    base = Path(folder) / "child-output" if folder is not None else Path(tempfile.mkdtemp(prefix="gvc-child-output-"))
    base.mkdir(parents=True, exist_ok=True)
    stem = "{}-{}".format(len(list(base.glob("*.stdout.txt"))) + 1, "".join(c if c.isalnum() or c in "-_" else "_" for c in label))
    paths = []
    for suffix, text in (("stdout", stdout), ("stderr", stderr)):
        path = base / "{}.{}.txt".format(stem, suffix)
        with path.open("x", encoding="utf-8", errors="surrogateescape", newline="") as handle:
            handle.write(_text(text))
        paths.append(path)
    return ChildRun(label, args, returncode, stdout, stderr, paths[0], paths[1], junit_path)


def report(completed, label: str = "child", folder=None) -> str:
    """The report of a finished subprocess.CompletedProcess (text or bytes streams), its streams kept in full first."""
    return save(folder, label, completed.args, completed.returncode, completed.stdout, completed.stderr).report()
