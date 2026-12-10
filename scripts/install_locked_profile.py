"""Install one dependency profile EXACTLY from its lock into a NEW virtual environment, then prove the result IS the lock.

    python scripts/install_locked_profile.py --profile drift --target linux-3.12 --venv /path/to/NEW_ENV [--pip-wheel WHEEL]

ONE procedure for every place a locked profile is installed -- the 'pytest' and 'drift monitor' jobs, the monthly drift monitor and
a person's own machine -- so they cannot drift apart (DEPENDENCY-PROFILES-1, DRIFT-PROFILE-LOCK). Standard library only: it runs on
the BASE interpreter, before any environment exists. In order, each step refusing on failure:

    0. REFUSED BEFORE ANYTHING IS CREATED (exit 2): a target the profile has no lock for; an existing --venv or observation (an
       existing environment is never modified); a missing input; a malformed pip record; a caller's PIP_RESUME_RETRIES other than
       the declared budget (deps/profiles.py RESUME_RETRIES, CI-PIP-RESUME-BYPASS-1); and -- since 2026-12-10 (CR-27,
       ENVIRONMENT-TARGET-PREFLIGHT-1) -- an interpreter that is not the target's: implementation, os.name, sys.platform,
       sysconfig.get_platform(), pointer width, a free-threaded build, and the target's Python policy, all read WITHOUT
       platform.uname() (which reaches WMI on Windows with Python 3.12.10, WIN-WMI-QUERY-CRASH-1). Until then a Python 3.14 could
       build a 'windows-3.12' environment and fail only after the downloads;
    1. the folder RESERVED by one exclusive creation (os.mkdir), then `python -m venv --without-pip` into it: two installers given
       the same folder cannot both proceed (the check and the creation were separate steps until 2026-12-10);
    2. pip FROM ITS VERIFIED WHEEL (CR-4): the toolchain record's pip wheel -- given by --pip-wheel, or fetched by the standard
       library from the Python Package Index's JSON for that release -- must have a SHA-256 the record lists BEFORE anything runs
       from it; that wheel then installs itself, offline (--no-index --find-links, --require-hashes). The pip bundled with the base
       interpreter never runs (it was pip 25.0.1 on the owner's machine, which knows no --resume-retries). The installed pip's
       version must equal the record's, and `pip config list` must print nothing (the null configuration's self-test, CR-14);
    3. the target's lock, with --require-hashes --no-deps --no-cache-dir --resume-retries RESUME_RETRIES and the profile's own
       flags (deps/profiles.py): --only-binary=:all: for drift, --build-constraint build-constraints-train-test.txt for train-test;
       the caller's connection retries and timeout (PIP_RETRIES, PIP_DEFAULT_TIMEOUT -- which the workflows set) travel as
       --retries and --timeout, because pip ignores every PIP_* variable under --isolated; a value that is not a whole number
       is refused before anything is created;
    4. this project, editable, with --no-deps --no-build-isolation (its build backend is the locked setuptools);
    5. an observation of the new environment (deps/environment_observation.py, run by the NEW interpreter with -I -B);
    6. the environment contract (scripts/check_dependency_profiles.py --environment), run by the NEW interpreter: inventory,
       dependency closure, Requires-Python on the lock's AND the actual interpreter (CR-26), target, pip check and the profile's
       forbidden distributions.
EVERY pip runs as deps/pip_isolation.py says: `python -I -m pip --isolated`, PIP_CONFIG_FILE set to the null device, and an
allow-listed environment (no PIP_* or PYTHON* variable of the caller, no global, user or site configuration file can change what
is installed); the transport variables it passes are printed. Every step after the environment's creation -- each pip (the
bootstrap from the verified wheel included), the observation and the check -- runs under the WMI containment
(deps/wmi_containment.py) on the targets deps/profiles.py names in LEGACY_WMI_CONTAINMENT, when this interpreter is inside the
containment's approved scope (the containment's runner checks that scope again in each new process). The five steps whose
output goes to the console announce the containment there, one line each; the two whose output is judged (pip --version and
pip config list) do not.

Exit 0: installed and proven. Exit 1: a step failed (the output says which; the reserved folder and whatever was built in it stay,
as evidence, and a new run needs a new folder). Exit 2: refused before anything was created.
The observation is written next to the environment as NEW_ENV.observation.json and kept: it is the evidence of what was installed.

Author: Monzia Moodie
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import struct
import subprocess
import sys
import sysconfig
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The declaration is imported from the checkout by the BASE interpreter: without this, that import leaves __pycache__ folders in the
# checkout (measured 2026-11-02 in an emulation of the drift job: deps/__pycache__ with two .pyc files).
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from genomic_variant_classifier.deps import pip_isolation, wmi_containment  # noqa: E402
from genomic_variant_classifier.deps.profiles import (  # noqa: E402
    LEGACY_WMI_CONTAINMENT, PIP, POINTER_BITS, POLICY, PROFILES, RESUME_RETRIES, RUNTIME_PLATFORM, TARGETS, TOOLCHAIN_LOCK,
)

logger = logging.getLogger(__name__)

PIP_WHEEL = "{}-{}-py3-none-any.whl".format(*PIP)
PIP_INDEX_JSON = "https://pypi.org/pypi/{}/{}/json".format(*PIP)
DOWNLOAD_TIMEOUT_SECONDS = 120


def pip_record(toolchain_text: str) -> str:
    """The pip record of the toolchain lock: its pin line and every continuation line after it, exactly as written."""
    lines = toolchain_text.splitlines()
    head = "{}=={} \\".format(*PIP)
    starts = [i for i, line in enumerate(lines) if line == head]
    if len(starts) != 1:
        raise ValueError("{} must hold exactly one line {!r}; found {}".format(TOOLCHAIN_LOCK, head, len(starts)))
    record = [lines[starts[0]]]
    for line in lines[starts[0] + 1:]:
        record.append(line)
        if not line.endswith("\\"):
            break
    if not all(r.strip().startswith("--hash=sha256:") for r in record[1:]) or len(record) < 2:
        raise ValueError("the pip record of {} is not a pin followed only by hashes: {}".format(TOOLCHAIN_LOCK, record))
    return "\n".join(record) + "\n"


def record_hashes(record: str) -> set:
    """The SHA-256 digests a pip record lists (lower-case hexadecimal), or ValueError."""
    found = set(re.findall(r"--hash=sha256:([0-9a-f]{64})\b", record))
    if not found:
        raise ValueError("the pip record lists no SHA-256: {!r}".format(record))
    return found


def runtime_preflight() -> dict:
    """This interpreter's build, read WITHOUT platform.uname() (CR-27): nothing here can reach WMI."""
    v = sys.version_info
    full = "{}.{}.{}".format(v.major, v.minor, v.micro) + ("" if v.releaselevel == "final" else v.releaselevel[0] + str(v.serial))
    return {"implementation_name": sys.implementation.name, "os_name": os.name, "sys_platform": sys.platform,
            "sysconfig_platform": sysconfig.get_platform(), "pointer_bits": 8 * struct.calcsize("P"),
            "gil_disabled_build": bool(sysconfig.get_config_var("Py_GIL_DISABLED")), "python_full_version": full,
            "executable": sys.executable}


def preflight_refusals(facts: dict, target: str) -> list:
    """Every way this interpreter is not the declared target's (deps/profiles.py TARGETS, RUNTIME_PLATFORM, POLICY)."""
    want = TARGETS[target]
    found = ["{}: the target needs {!r}, this interpreter is {!r}".format(k, want[k], facts[k])
             for k in ("implementation_name", "os_name", "sys_platform") if facts[k] != want[k]]
    if facts["sysconfig_platform"] != RUNTIME_PLATFORM[target]:
        found.append("sysconfig platform: the target needs {!r}, this interpreter is {!r}".format(RUNTIME_PLATFORM[target],
                                                                                                facts["sysconfig_platform"]))
    if facts["pointer_bits"] != POINTER_BITS:
        found.append("pointer width: the target needs {} bits, this interpreter has {}".format(POINTER_BITS, facts["pointer_bits"]))
    if facts["gil_disabled_build"]:
        found.append("a free-threaded build: the target needs the conventional build")
    policy = re.fullmatch(r"==(\d+)\.(\d+)\.\*", POLICY[target])
    if policy is None:
        found.append("the target's Python policy {!r} is not of the form ==X.Y.* this standard-library check can judge".format(
            POLICY[target]))
    elif facts["python_full_version"].split(".")[:2] != [policy.group(1), policy.group(2)] or not re.fullmatch(
            r"\d+\.\d+\.\d+", facts["python_full_version"]):
        found.append("Python {} is outside the target's policy {}".format(facts["python_full_version"], POLICY[target]))
    return found


def acquire_pip_wheel(hashes: set, folder: Path, given=None) -> tuple:
    """(path, sha256, where) of the toolchain record's pip wheel, verified BEFORE it is used: the file given, or one fetched by the
    standard library from the Python Package Index's JSON for that release (its listed digest must also be one of the record's)."""
    if given is not None:
        given = Path(given)
        if given.name != PIP_WHEEL or not given.is_file():
            raise RuntimeError("--pip-wheel must be an existing file named {}: {}".format(PIP_WHEEL, given))
        data, where = given.read_bytes(), "given file {}".format(given)
    else:
        with urllib.request.urlopen(PIP_INDEX_JSON, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            catalog = json.loads(response.read().decode("utf-8"))
        rows = [r for r in catalog.get("urls", []) if r.get("filename") == PIP_WHEEL]
        if len(rows) != 1 or rows[0].get("digests", {}).get("sha256") not in hashes:
            raise RuntimeError("the index lists {} {} time(s), with SHA-256 {}; the record lists {}".format(
                PIP_WHEEL, len(rows), [r.get("digests", {}).get("sha256") for r in rows], sorted(hashes)))
        with urllib.request.urlopen(rows[0]["url"], timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            data = response.read()
        where = "fetched from {}".format(rows[0]["url"])
    digest = hashlib.sha256(data).hexdigest()
    if digest not in hashes:
        raise RuntimeError("{} ({}) has SHA-256 {}, which the toolchain record does not list ({})".format(
            PIP_WHEEL, where, digest, sorted(hashes)))
    path = folder / PIP_WHEEL
    with path.open("xb") as handle:
        handle.write(data)
    return path, digest, where


def transport_flags(environ) -> tuple:
    """(--retries N --timeout S flags, description) from the caller's PIP_RETRIES and PIP_DEFAULT_TIMEOUT, or ValueError. Under
    --isolated pip ignores both variables, which the workflows set for every download (ci.yml, since run 30178381817); they
    travel as flags instead, so the policy the caller declared still applies. Absent: pip's own defaults, said so."""
    flags, said = [], []
    for variable, option in (("PIP_RETRIES", "--retries"), ("PIP_DEFAULT_TIMEOUT", "--timeout")):
        value = environ.get(variable)
        if value is None:
            said.append("{} unset: pip's default".format(option))
            continue
        if not re.fullmatch(r"\d+", value.strip()):
            raise ValueError("{} is {!r}, not a whole number".format(variable, value))
        flags += [option, value.strip()]
        said.append("{} {} (from {})".format(option, value.strip(), variable))
    return flags, "; ".join(said)


def _run(step: str, command: list, env: dict) -> None:
    print("--- {}: {}".format(step, " ".join(str(c) for c in command)), flush=True)
    done = subprocess.run([str(c) for c in command], env=env)
    if done.returncode != 0:
        raise RuntimeError("{} failed with exit {}".format(step, done.returncode))


def _captured(command: list, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in command], env=env, capture_output=True, text=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, choices=sorted(PROFILES))
    ap.add_argument("--target", required=True, choices=sorted(TARGETS))
    ap.add_argument("--venv", required=True, type=Path, help="a NEW folder for the environment")
    ap.add_argument("--pip-wheel", type=Path, help="the toolchain record's pip wheel, already downloaded (verified before use)")
    args = ap.parse_args(argv)
    p = PROFILES[args.profile]
    venv = args.venv.resolve()
    observation = venv.parent / (venv.name + ".observation.json")
    if args.target not in p.targets:
        print("REFUSED: profile {} has no lock for target {}; its targets are {}".format(p.name, args.target, list(p.targets)))
        return 2
    for path in (venv, observation):
        if path.exists():
            print("REFUSED: {} already exists; an existing environment is never modified".format(path))
            return 2
    lock = ROOT / p.lock_for(args.target)
    build = ["--build-constraint", ROOT / p.build_constraints] if p.build_constraints else []
    for needed in (lock, ROOT / TOOLCHAIN_LOCK, *build[1:]):
        if not needed.is_file():
            print("REFUSED: {} is missing".format(needed))
            return 2
    try:
        record = pip_record((ROOT / TOOLCHAIN_LOCK).read_text(encoding="utf-8"))
        hashes = record_hashes(record)
    except ValueError as exc:
        print("REFUSED: {}".format(exc))
        return 2
    try:
        transport, transport_said = transport_flags(os.environ)
    except ValueError as exc:
        print("REFUSED: {}".format(exc))
        return 2
    caller = os.environ.get("PIP_RESUME_RETRIES")
    if caller is not None and caller.strip() != str(RESUME_RETRIES):
        print("REFUSED: PIP_RESUME_RETRIES is {!r} in this environment; the declared policy is {} (deps/profiles.py "
              "RESUME_RETRIES, CI-PIP-RESUME-BYPASS-1)".format(caller, RESUME_RETRIES))
        return 2
    facts = runtime_preflight()
    print("interpreter preflight (no platform.uname()): {}".format(json.dumps(facts, sort_keys=True)))
    refusals = preflight_refusals(facts, args.target)
    if refusals:
        print("REFUSED: this interpreter cannot build a {} environment (nothing was created):\n  {}".format(
            args.target, "\n  ".join(refusals)))
        return 2
    contained = args.target in LEGACY_WMI_CONTAINMENT and not wmi_containment.scope_refusals(wmi_containment.runtime_facts())
    env = pip_isolation.pip_environment()
    print("pip policy: {} with PIP_CONFIG_FILE={} and an allow-listed environment; transport variables passed: {}".format(
        " ".join(pip_isolation.GENERAL_OPTIONS), os.devnull, pip_isolation.transport_settings(env) or "none"))
    print("download policy: --resume-retries {} (resumption of a cut-short download; deps/profiles.py RESUME_RETRIES); {} "
          "(connection retries and timeout, as given by the caller)".format(RESUME_RETRIES, transport_said))
    print("profile {}, target {}, lock {} (sha256 {})".format(p.name, args.target, lock.name, hashlib.sha256(lock.read_bytes()).hexdigest()))
    print("base interpreter {} ({}); WMI containment for every pip, the observation and the check: {}".format(
        sys.executable, sys.version.split()[0], "ON ({})".format(wmi_containment.PROFILE) if contained else "off (not applicable)"))
    try:
        venv.mkdir(parents=False, exist_ok=False)          # THE reservation: exclusive; a second installer stops here
    except FileExistsError:
        print("REFUSED: {} was created by someone else between the check and the reservation; nothing was created".format(venv))
        return 2
    except OSError as exc:
        print("REFUSED: {} could not be reserved ({}); nothing was created".format(venv, exc))
        return 2
    print("reserved {}".format(venv))
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    runner = Path(wmi_containment.__file__).resolve()
    contained_prefix = [python, "-I", "-B", runner, "run", "--target", args.target, "--announce"] if contained else None
    pip_containment = (runner, args.target) if contained else None
    try:
        _run("1/6 virtual environment, without pip", [sys.executable, "-I", "-m", "venv", "--without-pip", venv], env)
        with tempfile.TemporaryDirectory(prefix="gvc-pip-wheel-") as folder:
            wheel, digest, where = acquire_pip_wheel(hashes, Path(folder), args.pip_wheel)
            print("--- 2/6 pip wheel {} sha256 {} ({}), listed by the toolchain record".format(wheel.name, digest, where))
            record_file = Path(folder) / "gvc-pip-record.txt"
            record_file.write_text(record, encoding="ascii", newline="\n")
            _run("2/6 pip from its verified wheel, offline",
                 pip_isolation.pip_command(python, "install", "--no-index", "--find-links", folder, "--require-hashes", "--no-deps",
                                           "--no-cache-dir", "-r", record_file, wheel=wheel, contained=pip_containment,
                                           announce=bool(pip_containment)), env)
        installed = _captured(pip_isolation.pip_command(python, "--version", contained=pip_containment), env)
        print("--- 2/6 installed: {}".format(installed.stdout.strip() or installed.stderr.strip()))
        words = installed.stdout.split()
        if installed.returncode != 0 or len(words) < 2 or words[0] != "pip" or words[1] != PIP[1]:
            raise RuntimeError("2/6 the installed pip is not {}=={} (exit {}): {!r}".format(
                PIP[0], PIP[1], installed.returncode, installed.stdout.strip() or installed.stderr.strip()))
        configured = _captured(pip_isolation.pip_command(python, "config", "list", contained=pip_containment), env)
        print("--- 2/6 pip config list (must print nothing): exit {}, {!r}".format(configured.returncode, configured.stdout))
        if configured.returncode != 0 or configured.stdout.strip() or configured.stderr.strip():
            raise RuntimeError("2/6 the null configuration does not hold: pip config list exit {}, stdout {!r}, stderr {!r}".format(
                configured.returncode, configured.stdout, configured.stderr))
        _run("3/6 the lock", pip_isolation.pip_command(python, "install", "--resume-retries", RESUME_RETRIES, *transport,
                                                       "--require-hashes", "--no-deps", "--no-cache-dir", *p.install_flags, *build,
                                                       "-r", lock, contained=pip_containment, announce=bool(pip_containment)), env)
        _run("4/6 the project, editable", pip_isolation.pip_command(python, "install", "--resume-retries", RESUME_RETRIES, *transport,
                                                                    "--no-deps", "--no-build-isolation", "--no-cache-dir", "-e", ROOT,
                                                                    contained=pip_containment, announce=bool(pip_containment)),
             env)
        observe = ["-m", "genomic_variant_classifier.deps.environment_observation", observation]
        _run("5/6 observation", (contained_prefix if contained else [python, "-I", "-B"]) + observe, env)
        digest = hashlib.sha256(observation.read_bytes()).hexdigest()
        check = [ROOT / "scripts" / "check_dependency_profiles.py", "--environment", observation, "--profile", p.name, "--target",
                 args.target, "--observation-sha256", digest, "--root", ROOT]
        _run("6/6 the environment IS the lock", (contained_prefix + ["--script"] if contained else [python, "-I", "-B"]) + check, env)
    except (RuntimeError, OSError, ValueError) as exc:
        print("FAILED: {}".format(exc))
        return 1
    print("INSTALLED AND PROVEN: {} ({} on {}); observation {} sha256 {}".format(venv, p.name, args.target, observation, digest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
