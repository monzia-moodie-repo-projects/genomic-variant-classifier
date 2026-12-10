"""deps/pip_isolation.py: every pip this project runs to build or observe a locked environment ignores the caller's pip and Python
variables and EVERY pip configuration file -- global, user, site and PIP_CONFIG_FILE (CR-4, CR-14; owner ruling 2026-12-10,
section 20). The configuration test runs the environment's own pip against a planted site file and planted variables, offline.
Author: Monzia Moodie
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import venv
from pathlib import Path

import pip
import pytest

from genomic_variant_classifier.deps import pip_isolation as pi

logger = logging.getLogger(__name__)


def test_the_environment_is_allow_listed_and_carries_the_null_configuration():
    parent = {"PATH": "/bin", "HOME": "/home/x", "PIP_INDEX_URL": "http://127.0.0.1:9/simple", "PIP_TARGET": "/trap",
              "PIP_CONFIG_FILE": "/etc/pip.conf", "PYTHONPATH": "/planted", "PYTHONSTARTUP": "/planted.py", "GVC_ANYTHING": "x",
              "HTTPS_PROXY": "http://user:secret@proxy.invalid:8080", "SSL_CERT_FILE": "/ca.pem", "COVERAGE_PROCESS_START": "x"}
    env = pi.pip_environment(parent)
    assert env["PIP_CONFIG_FILE"] == os.devnull
    assert {k for k in env} == {"PATH", "HOME", "HTTPS_PROXY", "SSL_CERT_FILE", "PIP_CONFIG_FILE"}
    assert pi.transport_settings(env) == {"HTTPS_PROXY": "http://***@proxy.invalid:8080", "SSL_CERT_FILE": "/ca.pem"}


@pytest.mark.parametrize("name", ["PIP_INDEX_URL", "pip_target", "PYTHONPATH", "PythonHome"])
def test_no_pip_or_python_variable_can_be_injected_through_the_policy(name):
    with pytest.raises(ValueError, match="may not be given"):
        pi.pip_environment({}, {name: "x"})


def test_the_command_is_isolated_and_may_run_from_a_wheel():
    assert pi.pip_command("/v/bin/python", "check") == ["/v/bin/python", "-I", "-m", "pip", "--isolated",
                                                         "--disable-pip-version-check", "--no-input", "check"]
    assert pi.pip_command("py", "--version", wheel=Path("w") / "pip-26.3-py3-none-any.whl")[:3] == [
        "py", "-I", str(Path("w") / "pip-26.3-py3-none-any.whl") + os.sep + "pip"]


def test_a_contained_pip_runs_through_the_containment_runner_with_the_same_options():
    """On the legacy Windows runtime the installer and the observation start every pip through deps/wmi_containment.py's runner:
    the same interpreter, -I, the same general options and arguments; the bootstrap's verified wheel travels as --path."""
    runner = Path("src") / "wmi_containment.py"
    assert pi.pip_command("py", "check", contained=(runner, "windows-3.12")) == [
        "py", "-I", str(runner), "run", "--target", "windows-3.12", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "--no-input", "check"]
    wheel = Path("w") / "pip-26.3-py3-none-any.whl"
    assert pi.pip_command("py", "install", "x", wheel=wheel, contained=(runner, "windows-3.12")) == [
        "py", "-I", str(runner), "run", "--target", "windows-3.12", "--path", str(wheel), "-m", "pip", "--isolated",
        "--disable-pip-version-check", "--no-input", "install", "x"]
    assert pi.pip_command("py", "install", "x", wheel=wheel, contained=(runner, "windows-3.12"), announce=True)[3:9] == [
        "run", "--target", "windows-3.12", "--announce", "--path", str(wheel)]
    with pytest.raises(ValueError, match="only to a contained pip"):
        pi.pip_command("py", "check", announce=True)


def test_a_site_file_a_user_file_and_pip_variables_change_nothing_under_the_policy(tmp_path):
    """A NEW environment without pip, its SITE file naming a bogus index; a USER file and PIP_* variables doing the same; pip run
    from the test environment's own pip package. Plain `--isolated` still reads the site file (measured 2026-12-08, pip 26.3);
    the policy reads nothing."""
    target = tmp_path / "v"
    venv.EnvBuilder(with_pip=False).create(target)
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    (target / ("pip.ini" if os.name == "nt" else "pip.conf")).write_text("[global]\nindex-url = http://127.0.0.1:9/site\n",
                                                                         encoding="utf-8")
    home = tmp_path / "home"
    (home / ".config" / "pip").mkdir(parents=True)
    (home / ".config" / "pip" / "pip.conf").write_text("[global]\nindex-url = http://127.0.0.1:9/user\n", encoding="utf-8")
    hostile = dict(os.environ, HOME=str(home), PIP_INDEX_URL="http://127.0.0.1:9/variable", PIP_TARGET=str(tmp_path / "trap"))
    hostile.pop("PIP_CONFIG_FILE", None)
    package = Path(pip.__file__).resolve().parent                     # this environment's pip, run as a directory by the new one
    plain = subprocess.run([str(python), "-I", str(package), "--isolated", "config", "list"], env=hostile, capture_output=True,
                           text=True, timeout=300)
    assert plain.returncode == 0 and "127.0.0.1:9/site" in plain.stdout, plain.stdout + plain.stderr    # the measured exposure
    command = pi.pip_command(python, "config", "list")
    command[2:4] = [str(package)]                                     # run the same pip package, under the policy
    policed = subprocess.run(command, env=pi.pip_environment(hostile), capture_output=True, text=True, timeout=300)
    assert policed.returncode == 0 and policed.stdout == "" and policed.stderr == "", policed.stdout + policed.stderr
    assert not (tmp_path / "trap").exists()
