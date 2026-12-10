"""scripts/install_locked_profile.py since 2026-12-10 (set ct): the interpreter preflight that refuses a wrong interpreter before
anything is created (CR-27, ENVIRONMENT-TARGET-PREFLIGHT-1), the exclusive reservation of the folder, and pip from its VERIFIED
wheel -- never the base interpreter's bundled pip (CR-4). The whole installation (network, about a minute) was run in the
development sandbox on 2026-12-10 and is run on Windows by the V1 block of set ct; these tests cover each decision offline.
Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import os
import sys
from pathlib import Path

import pytest

from genomic_variant_classifier.deps.profiles import LEGACY_WMI_CONTAINMENT, PIP, RUNTIME_PLATFORM, TARGETS

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def installer():
    spec = importlib.util.spec_from_file_location("_install_locked_profile_ct", ROOT / "scripts" / "install_locked_profile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _facts(**change):
    base = {"implementation_name": "cpython", "os_name": "posix", "sys_platform": "linux", "sysconfig_platform": "linux-x86_64",
            "pointer_bits": 64, "gil_disabled_build": False, "python_full_version": "3.12.3", "executable": "/usr/bin/python3.12"}
    return dict(base, **change)


# --- the preflight (CR-27) -------------------------------------------------------------------------------------------------------
def test_this_interpreter_passes_the_preflight_of_its_own_target(installer):
    facts = installer.runtime_preflight()
    target = "windows-3.12" if os.name == "nt" else "linux-{}.{}".format(*sys.version_info[:2])
    assert installer.preflight_refusals(facts, target) == [], facts


@pytest.mark.parametrize("change, target, words", [
    ({"python_full_version": "3.14.11"}, "linux-3.12", "outside the target's policy ==3.12.*"),
    ({"python_full_version": "3.11.17"}, "linux-3.12", "outside the target's policy"),
    ({"implementation_name": "pypy"}, "linux-3.12", "implementation_name"),
    ({"gil_disabled_build": True}, "linux-3.12", "free-threaded"),
    ({"pointer_bits": 32}, "linux-3.12", "pointer width"),
    ({"sysconfig_platform": "linux-aarch64"}, "linux-3.12", "sysconfig platform"),
    ({}, "windows-3.12", "os_name"),
    ({"os_name": "nt", "sys_platform": "win32", "sysconfig_platform": "win-arm64", "python_full_version": "3.12.10"}, "windows-3.12",
     "sysconfig platform: the target needs 'win-amd64'"),
])
def test_a_wrong_interpreter_is_named_by_each_difference(installer, change, target, words):
    found = installer.preflight_refusals(_facts(**change), target)
    assert any(words in line for line in found), found


def test_the_windows_target_accepts_exactly_the_owners_interpreter(installer):
    owner = _facts(os_name="nt", sys_platform="win32", sysconfig_platform="win-amd64", python_full_version="3.12.10")
    assert installer.preflight_refusals(owner, "windows-3.12") == []
    assert RUNTIME_PLATFORM == {"linux-3.11": "linux-x86_64", "linux-3.12": "linux-x86_64", "windows-3.12": "win-amd64"}
    assert set(RUNTIME_PLATFORM) == set(TARGETS) and LEGACY_WMI_CONTAINMENT == ("windows-3.12",)


def test_a_wrong_interpreter_is_refused_before_anything_exists(installer, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(installer, "runtime_preflight", lambda: _facts(python_full_version="3.14.11"))
    target = tmp_path / "env"
    assert installer.main(["--profile", "drift", "--target", "linux-3.12", "--venv", str(target)]) == 2
    out = capsys.readouterr().out
    assert "REFUSED: this interpreter cannot build a linux-3.12 environment" in out and "3.14.11" in out
    assert not target.exists() and list(tmp_path.iterdir()) == []


def test_the_reservation_is_exclusive(installer, tmp_path, capsys, monkeypatch):
    """Another installer creating the folder between the existence check and the reservation: this one stops, creating nothing."""
    target = tmp_path / "env"
    real = installer.preflight_refusals

    def racing(facts, name):
        target.mkdir()                                              # the other installer wins here
        return real(facts, name)

    monkeypatch.setattr(installer, "preflight_refusals", racing)
    monkeypatch.setattr(installer, "runtime_preflight", lambda: _facts(python_full_version="{}.{}.3".format(*sys.version_info[:2]),
                                                                        sys_platform="linux", os_name="posix"))
    assert installer.main(["--profile", "drift", "--target", "linux-{}.{}".format(*sys.version_info[:2]), "--venv", str(target)]) == 2
    assert "created by someone else" in capsys.readouterr().out and list(target.iterdir()) == []


# --- pip from its verified wheel (CR-4) -------------------------------------------------------------------------------------------
def test_the_record_hashes_are_read_exactly(installer):
    record = installer.pip_record((ROOT / "requirements-generator-toolchain.txt").read_text(encoding="utf-8"))
    assert installer.record_hashes(record) == {"6c36ae7da8695be67e3cd9f7d87919667ced53f57ce2ede75d89b5912ed2bc4c",
                                                "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13"}
    with pytest.raises(ValueError, match="lists no SHA-256"):
        installer.record_hashes("pip==26.3 \\\n    --hash=md5:00\n")


def test_a_given_wheel_is_verified_before_use_and_copied_byte_for_byte(installer, tmp_path):
    wheel = tmp_path / "in" / installer.PIP_WHEEL
    wheel.parent.mkdir()
    wheel.write_bytes(b"planted wheel bytes")
    digest = hashlib.sha256(b"planted wheel bytes").hexdigest()
    out = tmp_path / "out"
    out.mkdir()
    path, seen, where = installer.acquire_pip_wheel({digest}, out, wheel)
    assert seen == digest and path.read_bytes() == b"planted wheel bytes" and "given file" in where
    other = tmp_path / "out2"
    other.mkdir()
    with pytest.raises(RuntimeError, match="does not list"):
        installer.acquire_pip_wheel({"0" * 64}, other, wheel)
    assert list(other.iterdir()) == []                              # nothing written from an unverified wheel
    misnamed = tmp_path / "in" / "pip.whl"
    misnamed.write_bytes(b"planted wheel bytes")
    with pytest.raises(RuntimeError, match="must be an existing file named"):
        installer.acquire_pip_wheel({digest}, other, misnamed)


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def test_a_fetched_wheel_must_be_listed_by_the_index_and_by_the_record(installer, tmp_path, monkeypatch):
    data = b"index wheel bytes"
    digest = hashlib.sha256(data).hexdigest()
    catalog = {"urls": [{"filename": installer.PIP_WHEEL, "digests": {"sha256": digest}, "url": "https://files.invalid/pip.whl"},
                        {"filename": "pip-{}.tar.gz".format(PIP[1]), "digests": {"sha256": "1" * 64}, "url": "x"}]}
    requested = []

    def fake_urlopen(url, timeout):
        requested.append(url)
        return _Response(json.dumps(catalog).encode() if url == installer.PIP_INDEX_JSON else data)

    monkeypatch.setattr(installer.urllib.request, "urlopen", fake_urlopen)
    path, seen, where = installer.acquire_pip_wheel({digest}, tmp_path)
    assert requested == [installer.PIP_INDEX_JSON, "https://files.invalid/pip.whl"] and seen == digest and path.read_bytes() == data
    catalog["urls"][0]["digests"]["sha256"] = "2" * 64               # the index lists a digest the record does not
    (tmp_path / "again").mkdir()
    with pytest.raises(RuntimeError, match="the record lists"):
        installer.acquire_pip_wheel({digest}, tmp_path / "again")


def test_the_installer_never_runs_the_bundled_pip_and_runs_every_pip_under_the_policy():
    """Read from the program itself: the environment is created --without-pip, so no pip exists in it until the verified wheel
    installs one, and each of its five pip commands (bootstrap, version, configuration, lock, project) is built by
    deps/pip_isolation.py; the base interpreter is never asked to run `-m pip`."""
    source = (ROOT / "scripts" / "install_locked_profile.py").read_text(encoding="utf-8")
    assert '"venv", "--without-pip"' in source
    assert source.count("pip_isolation.pip_command(") == 5 and '"-m", "pip"' not in source
    # ... and each of the five is contained on the legacy Windows runtime (pip_containment is None everywhere else); the three
    # whose output goes to the console announce it, the two whose output is judged (--version, config list) do not.
    assert source.count("contained=pip_containment") == 5 and "pip_containment = (runner, args.target) if contained else None" in source
    assert source.count("announce=bool(pip_containment)") == 3
    assert "pip_isolation.pip_environment()" in source and "dict(os.environ" not in source


def test_no_workflow_installs_anything_unhashed():
    """Every `pip install` a workflow runs carries --require-hashes or is a --dry-run (a resolution check that installs nothing);
    environments are otherwise built by scripts/install_locked_profile.py. Until set ct, data_freshness.yml upgraded pip to the
    newest release and installed the project with freshly resolved dependencies, and teardown_abort_diagnostic.yml ran the
    pytest job's retired unhashed steps (8 such lines in the two files, measured 2026-12-10)."""
    import yaml

    found = []
    for workflow in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        document = yaml.safe_load(workflow.read_text(encoding="utf-8"))
        for job in document["jobs"].values():
            for step in job.get("steps", []):
                for line in (step.get("run") or "").splitlines():
                    code = line.split("#", 1)[0]
                    if "pip install" in code and "--require-hashes" not in code and "--dry-run" not in code:
                        found.append("{}: {}".format(workflow.name, line.strip()))
    assert found == [], found


def test_the_callers_connection_retries_and_timeout_travel_as_flags(installer):
    """Under --isolated pip ignores PIP_RETRIES and PIP_DEFAULT_TIMEOUT, which every workflow that installs a profile sets; the
    installer passes them as --retries and --timeout, says when they are absent, and refuses a value that is not a number."""
    assert installer.transport_flags({"PIP_RETRIES": "5", "PIP_DEFAULT_TIMEOUT": " 60 "}) == (
        ["--retries", "5", "--timeout", "60"], "--retries 5 (from PIP_RETRIES); --timeout 60 (from PIP_DEFAULT_TIMEOUT)")
    assert installer.transport_flags({}) == ([], "--retries unset: pip's default; --timeout unset: pip's default")
    with pytest.raises(ValueError, match="PIP_DEFAULT_TIMEOUT is 'sixty'"):
        installer.transport_flags({"PIP_DEFAULT_TIMEOUT": "sixty"})


def test_a_malformed_retry_setting_is_refused_before_anything_exists(installer, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("PIP_RETRIES", "five")
    target = tmp_path / "env"
    assert installer.main(["--profile", "drift", "--target", "linux-3.12", "--venv", str(target)]) == 2
    assert "PIP_RETRIES is 'five'" in capsys.readouterr().out and not target.exists()
