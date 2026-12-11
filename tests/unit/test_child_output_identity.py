"""child_output.run(): a child's launch identity, recorded before it can fail, and its exact bytes (CHILD-PROCESS-IDENTITY-1, set
ct revision 4, owner ruling CR-51, 2026-12-11).

On 2026-12-11 the negative-control child of the drift suite died with 0xC000070A (WIN-WMI-QUERY-CRASH-1) and left nothing to tie it
to the Windows event records but its time: subprocess.run() returns no process id. These tests start real children (through
deps/wmi_containment.verification_child_argv, so a contained session contains them too) and check what is recorded.
Author: Monzia Moodie
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
from datetime import datetime

import pytest

from genomic_variant_classifier.deps import wmi_containment as wc
from genomic_variant_classifier.repository_hygiene import child_output

logger = logging.getLogger(__name__)

WRITES = "import sys; sys.stdout.buffer.write(b'first\\r\\nlast\\xff\\r\\n'); sys.stderr.buffer.write(b'\\x80\\r\\n'); raise SystemExit(7)"


def test_the_identity_is_recorded_and_the_streams_are_the_childs_exact_bytes(tmp_path):
    argv, expected = wc.verification_child_argv("-c", WRITES)
    run = child_output.run(tmp_path, "identity", argv, cwd=tmp_path, timeout=120, announcement=expected)
    assert run.returncode == 7
    assert run.stdout_path.read_bytes() == b"first\r\nlast\xff\r\n" == run.raw_stdout
    assert run.raw_stderr.endswith(b"\x80\r\n") and run.stderr_path.read_bytes() == run.raw_stderr
    identity = json.loads(run.identity_path.read_text(encoding="utf-8"))
    assert identity == run.identity
    assert identity["schema"] == "gvc.child-launch-identity/1" and identity["parent_pid"] == os.getpid()
    assert isinstance(identity["child_pid"], int) and identity["child_pid"] != os.getpid()
    assert identity["argv"] == [str(a) for a in argv] and identity["timed_out"] is False
    assert identity["exit"]["code"] == 7
    started, returned = (datetime.fromisoformat(identity[k]) for k in ("started_utc", "returned_utc"))
    assert started <= returned
    created = identity["child_creation"]
    if os.name == "nt" or os.path.isfile("/proc/stat"):            # the two sources this module reads
        assert created["created"] is not None, created
        # The creation time is the operating system's, at its own resolution (Linux: clock ticks, usually 10 ms).
        assert abs((datetime.fromisoformat(created["created"]) - started).total_seconds()) < 5, (created, started)
    assert identity["stdout"]["bytes"] == len(run.raw_stdout) and identity["stderr"]["bytes"] == len(run.raw_stderr)
    assert identity["activation"]["route"] == ("contained" if expected is not None else "native")
    assert identity["executable"]["named"] == str(argv[0])
    assert "process {} (parent {})".format(identity["child_pid"], os.getpid()) in run.report()


def test_a_windows_status_is_kept_unsigned_as_the_event_log_writes_it(monkeypatch):
    monkeypatch.setattr(child_output.os, "name", "nt")
    assert child_output._exit_status(-1073740022) == {"code": -1073740022, "ntstatus": "0xC000070A"}
    assert child_output._exit_status(3221227274) == {"code": 3221227274, "ntstatus": "0xC000070A"}
    monkeypatch.setattr(child_output.os, "name", "posix")
    assert child_output._exit_status(-11) == {"code": -11, "signal": 11}
    assert child_output._exit_status(None) == {"code": None}


def test_a_child_past_its_timeout_is_killed_kept_and_never_a_pass(tmp_path):
    code = "import sys, time; sys.stdout.write('before the wait\\n'); sys.stdout.flush(); time.sleep(120)"
    argv, expected = wc.verification_child_argv("-c", code)
    with pytest.raises(subprocess.TimeoutExpired) as stop:
        child_output.run(tmp_path, "sleeper", argv, cwd=tmp_path, timeout=5, announcement=expected)
    assert "sleeper-timeout: exit None" in stop.value.output
    [identity_path] = (tmp_path / "child-output").glob("*.identity.json")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    assert identity["timed_out"] is True and identity["exit"] == {"code": None}
    [stdout] = (tmp_path / "child-output").glob("*sleeper-timeout.stdout.txt")
    assert stdout.read_bytes().replace(b"\r\n", b"\n") == b"before the wait\n"


def test_output_saved_without_a_folder_goes_under_the_evidence_folder_when_one_is_named(tmp_path, monkeypatch):
    monkeypatch.setenv(child_output.EVIDENCE_VARIABLE, str(tmp_path / "evidence"))
    run = child_output.save(None, "library child", ["x"], 0, b"out", b"")
    assert run.stdout_path.parent.parent == tmp_path / "evidence" and run.stdout_path.read_bytes() == b"out"
    monkeypatch.setenv(child_output.EVIDENCE_VARIABLE, "relative/folder")
    with pytest.raises(ValueError, match="absolute"):
        child_output.save(None, "library child", ["x"], 0, b"", b"")


def test_text_streams_are_still_written_as_before(tmp_path):
    run = child_output.save(tmp_path, "text", ["x"], 0, "café\n", "")
    assert run.stdout_path.read_bytes() == "café\n".encode("utf-8") and run.raw_stdout is None and run.identity is None
