"""Contain the Windows Management Instrumentation (WMI) query of Python 3.12.10 on Windows, in one process, by explicit policy.

WIN-WMI-QUERY-CRASH-1 (2026-11-27, again 2026-12-09): a child pytest of Python 3.12.10 died in ntdll.dll with 0xC000070A about
20 seconds after a cancelled WMI query from the same process. CPython 3.12.10's PC/_wmimodule.cpp lets its worker thread use the
caller's stack structure after the caller's timeout returns; the repair (python/cpython GH-130727, merged 2025-05-20) copies the
whole structure, in 3.13 and 3.14.0 onwards, never in 3.12. The owner's ruling of 2026-12-10 (Part III, sections 6 to 9; successor
ruling CR-29) approved a CONTAINMENT, not a repair: replace platform._wmi_query -- the one function through which platform.py
reaches the native query -- with a function raising OSError, which every Windows caller in platform.py already catches before it
falls back to sys.getwindowsversion(), the `ver` command and the PROCESSOR_* environment variables. Nothing is invented: those
fallbacks are CPython's own.

SCOPE, refused outside it (ContainmentRefused):
    * CPython, os.name 'nt', sys.version_info exactly (3, 12, 10, 'final', 0);
    * platform.py and the _wmi extension byte-identical to the APPROVED pins below (SHA-256), measured independently of the
      interpreter being checked -- never computed from it and then trusted;
    * a fresh process: platform's caches (_uname_cache, _platform_cache) still empty, the query not already replaced.
Activation is per process and lasts until the process ends (the processor field of a cached uname is resolved LATER, by its own
query, and win32_ver() is never cached, so a context that restored the native query would re-expose them). It never touches the
WMI service, the Python installation, a .pth file, crash diagnostics or any scientific run: it is used only by the explicit
launch policy of deps/profiles.py (LEGACY_WMI_CONTAINMENT) -- the legacy Windows test runtime, the environment observation and
the environment check -- and a child pytest of a contained session is launched contained too (conftest.py: child_pytest_command,
and the guard that refuses an uncontained child carrying GVC_WMI_CONTAINMENT).

WHAT IT DOES NOT CONTAIN, stated: a direct call to _wmi.exec_query (none in this repository; V1 searches both candidate
environments for one), a query made during interpreter start-up before this runs (V1 records every executable .pth line), and the
processes a contained process starts with another launcher (pip's build subprocesses among them). Every pip the installer and the
environment observation start on the legacy runtime is itself started through `run` (deps/pip_isolation.py, `contained`): pip's
user agent and `pip check` read the host's platform facts.

USE, by file path -- standard library only, so it runs before this project is installed and imports nothing of it:
    python [-I] -B .../deps/wmi_containment.py run --target windows-3.12 [--announce] -m MODULE [ARG ...]
    python [-I] -B .../deps/wmi_containment.py run --target windows-3.12 [--announce] --script SCRIPT.py [ARG ...]
    python [-I] .../deps/wmi_containment.py run --target windows-3.12 [--announce] -c CODE [ARG ...]
        command-string context for reviewed verification children (no __main__.__file__, argv[0] == -c).
    python -I .../deps/wmi_containment.py run --target windows-3.12 [--announce] --path WHEEL.whl -m pip [ARG ...]
        verify the scope, activate, check the effective platform facts against the declared target, then run MODULE as
        `python -m MODULE` would (sys.path[0] is the working directory unless -I/-P made the path safe), or SCRIPT as
        `python SCRIPT` would (sys.path[0] is the script's folder unless the path is safe). --path puts one existing wheel file
        first on the path, as `python WHEEL.whl/pip` does for the installer's pip bootstrap (that wheel is verified by its
        SHA-256 before the installer starts this). --announce prints ONE line to standard error once the containment is
        active ("WMI containment active: PROFILE target T platform.py SHA _wmi SHA"), for the console a person reads; without
        it nothing is added to the module's output, so a child whose output a test or a check judges is started without it.
    python -I -B .../deps/wmi_containment.py observe native|contained NEW_OUTPUT.json
        the platform facts with the native query (a DIAGNOSTIC that can reach WMI) or contained, for the V1 qualification.
    python -I -B .../deps/wmi_containment.py compare-markers NATIVE.json CONTAINED.json OBSERVATION.json [...] NEW_OUTPUT.json
        every requirement marker of the given environment observations, under every extra they declare, evaluated on the native
        and on the contained marker environment: the acceptance property of ruling section 9 is that NONE changes.
Exit 0: done (for `run`, the module's own exit status). Exit 2: refused. Exit 3: a measurement could not be completed.

Author: Monzia Moodie
"""
from __future__ import annotations

import faulthandler
import hashlib
import importlib.util
import json
import logging
import os
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = "gvc.wmi-containment/1"
PROFILE = "legacy-windows-cpython-3.12.10"
#: Inherited by every child process of a contained process; a child pytest that finds it and is NOT contained stops (conftest.py).
ENVIRONMENT_VARIABLE = "GVC_WMI_CONTAINMENT"
#: The marker of the replacement function, read through the platform module so that every copy of this module (imported, or run
#: as __main__ by file path) sees the same state.
_MARK = "_gvc_wmi_containment"

#: The runtimes the containment may be activated in, with their approved pins. MEASURED 2026-12-10 on the owner's installation
#: (C:\\Users\\monzi\\AppData\\Local\\Programs\\Python\\Python312, read through the device bridge with sha256sum, not by this
#: interpreter): Lib\\platform.py 44,747 bytes, CRLF line endings, byte-identical after CRLF -> LF to CPython's tag v3.12.10
#: Lib/platform.py (43,388 bytes, SHA-256 f5ff83f15c841792be42709a6710dc8d7a9f72791c1ae4cad719b1fb0abe0a05); DLLs\\_wmi.pyd
#: 40,304 bytes. The V1 block of set ct measures both again with Windows' own hashing and records the extension's Authenticode
#: signature; the owner approves them by reviewing the pull request that carries this table.
APPROVED_RUNTIMES = {
    (3, 12, 10): {"platform.py": "2ba439e96bd5962b3c1f3569b5ac6dc37fbf4920fca2cfd447140de14dbb81b3",
                  "_wmi": "a980f1e7a29842bd946863fc2693fbeb555a9dc0f9e1630dfed9a2fcdef3ece2"},
}
#: The facts of the target the activated process must still report (deps/profiles.py TARGETS): with the fallback, the machine
#: comes from PROCESSOR_ARCHITEW6432 / PROCESSOR_ARCHITECTURE, so an environment without them would report '' (refused).
CHECKED_TARGET_FIELDS = ("os_name", "platform_machine", "platform_system", "platform_python_implementation", "implementation_name",
                         "sys_platform", "python_version")


class ContainmentRefused(RuntimeError):
    """The containment cannot be activated here: outside its scope, wrong pins, or a platform state it cannot vouch for."""


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_facts(platform_module=None) -> dict:
    """What decides the scope, read from this process: implementation, os.name, the version, and the two files' digests."""
    import platform as default_platform

    module = platform_module if platform_module is not None else default_platform
    wmi = sys.modules.get("_wmi")                       # platform.py imports it at its own import, on Windows only
    wmi_path = getattr(wmi, "__file__", None)
    module_path = getattr(module, "__file__", None)
    return {"implementation": sys.implementation.name, "os_name": os.name, "version_info": list(sys.version_info[:5]),
            "executable": sys.executable, "platform_py": module_path,
            "platform_py_sha256": _sha256(module_path) if module_path and Path(module_path).is_file() else None,
            "wmi": wmi_path, "wmi_sha256": _sha256(wmi_path) if wmi_path and Path(wmi_path).is_file() else None}


def scope_refusals(facts: dict, approved: dict | None = None) -> list:
    """Every reason the containment may not be activated with these facts; empty when it may."""
    approved = APPROVED_RUNTIMES if approved is None else approved
    found = []
    if facts.get("implementation") != "cpython":
        found.append("implementation {!r} is not cpython".format(facts.get("implementation")))
    if facts.get("os_name") != "nt":
        found.append("os.name {!r} is not 'nt'".format(facts.get("os_name")))
    version = tuple(facts.get("version_info") or ())
    pins = approved.get(version[:3]) if version[3:] == ("final", 0) else None
    if pins is None:
        found.append("Python {} is not an approved runtime ({})".format(
            ".".join(str(v) for v in version), ", ".join(".".join(map(str, v)) + " final" for v in sorted(approved))))
    else:
        for key, fact in (("platform.py", "platform_py_sha256"), ("_wmi", "wmi_sha256")):
            if facts.get(fact) != pins[key]:
                found.append("{} has SHA-256 {}, not the approved {}".format(key, facts.get(fact), pins[key]))
    return found


def state(platform_module=None):
    """The containment's state in this process (a dict), or None when the native query is in place."""
    import platform as default_platform

    module = platform_module if platform_module is not None else default_platform
    return getattr(getattr(module, "_wmi_query", None), _MARK, None)


def is_active(platform_module=None) -> bool:
    return state(platform_module) is not None


def activate(target: str, *, platform_module=None, facts: dict | None = None, approved: dict | None = None) -> dict:
    """Replace platform._wmi_query for the rest of this process, after every check; return the state (also kept on the function).

    `platform_module`, `facts` and `approved` exist for the tests, which exercise the mechanism on a stand-in module; the launcher
    and the observation pass none of them."""
    import platform as default_platform

    module = platform_module if platform_module is not None else default_platform
    facts = runtime_facts(module) if facts is None else facts
    refusals = scope_refusals(facts, approved)
    if refusals:
        raise ContainmentRefused("WMI containment refused outside its approved runtime: " + "; ".join(refusals))
    original = getattr(module, "_wmi_query", None)
    if not callable(original):
        raise ContainmentRefused("platform has no callable _wmi_query: not the platform.py this containment was qualified for")
    if getattr(original, _MARK, None) is not None:
        raise ContainmentRefused("the WMI containment is already active in this process")
    if not hasattr(module, "_uname_cache") or not isinstance(getattr(module, "_platform_cache", None), dict):
        raise ContainmentRefused("platform has no _uname_cache/_platform_cache: not the platform.py this containment was qualified for")
    if module._uname_cache is not None or module._platform_cache:
        raise ContainmentRefused("platform facts were already computed in this process (cached before the containment): "
                                 "start a fresh process with the containment first")
    record = {"schema": SCHEMA, "profile": PROFILE, "target": target, "fallback_calls": 0, "queries": [],
              "activated_utc": datetime.now(timezone.utc).isoformat(), "facts": facts}

    def unavailable_wmi(*args, **kwargs):
        record["fallback_calls"] += 1
        if len(record["queries"]) < 50:
            record["queries"].append([str(a) for a in args])
        raise OSError("WMI unavailable under the approved legacy Windows runtime containment ({}, WIN-WMI-QUERY-CRASH-1)".format(PROFILE))

    setattr(unavailable_wmi, _MARK, record)
    module._wmi_query = unavailable_wmi
    logger.info("WMI containment active (%s, target %s)", PROFILE, target)
    return record


def marker_environment(platform_module=None) -> dict:
    """The PEP 508 marker variables, computed as deps/environment_observation.py computes them (the same eleven fields)."""
    import platform as default_platform

    module = platform_module if platform_module is not None else default_platform
    iv = sys.implementation.version
    implementation_version = "{}.{}.{}".format(iv.major, iv.minor, iv.micro)
    if iv.releaselevel != "final":
        implementation_version += iv.releaselevel[0] + str(iv.serial)
    return {"implementation_name": sys.implementation.name, "implementation_version": implementation_version, "os_name": os.name,
            "platform_machine": module.machine(), "platform_release": module.release(), "platform_system": module.system(),
            "platform_version": module.version(), "platform_python_implementation": module.python_implementation(),
            "python_full_version": module.python_version(), "python_version": ".".join(module.python_version_tuple()[:2]),
            "sys_platform": sys.platform}


def effective_target_refusals(target_fields: dict, observed: dict) -> list:
    """The checked target fields the activated process does not report as declared (the architecture among them)."""
    return ["{}: declared {!r}, reported {!r}".format(f, target_fields.get(f), observed.get(f))
            for f in CHECKED_TARGET_FIELDS if observed.get(f) != target_fields.get(f)]


def _declared_targets() -> dict:
    """deps/profiles.py's TARGETS, loaded from the file beside this one (standard library only, nothing of the project imported)."""
    path = Path(__file__).resolve().with_name("profiles.py")
    name = "_gvc_declared_profiles"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module              # dataclasses resolves the module's string annotations through sys.modules
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module.TARGETS


def platform_facts(platform_module=None) -> dict:
    """Everything platform.py reports that the containment can change: the marker fields, uname with its processor, win32_ver()
    and platform(). In native mode on Windows each of these can reach WMI (win32_ver() on every call)."""
    import platform as default_platform

    module = platform_module if platform_module is not None else default_platform
    u = module.uname()
    return {"marker_environment": marker_environment(module),
            "uname": {"system": u.system, "node_present": bool(u.node), "release": u.release, "version": u.version,
                      "machine": u.machine, "processor": u.processor},
            "win32_ver": list(module.win32_ver()) if os.name == "nt" else None, "platform": module.platform()}


def _write_new(path: Path, document: dict) -> str:
    text = json.dumps(document, indent=1, ensure_ascii=True, sort_keys=True) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def marker_decision_changes(observations: list, native: dict, contained: dict) -> dict:
    """Every requirement marker in the observations (each distribution's Requires-Dist), under '' and every extra the environment
    declares, evaluated on both marker environments. packaging is imported here, by the interpreter doing the comparison, which
    must be contained or not Windows 3.12.10: packaging 26.0's Marker.evaluate reads the host's platform facts first."""
    from packaging.requirements import Requirement

    texts, extras = set(), {""}
    for doc in observations:
        for row in doc["distributions"]:
            texts.update(row.get("requires_dist") or [])
            extras.update(str(e).lower().replace("_", "-").replace(".", "-") for e in row.get("provides_extra") or [])
    changes, evaluated = [], 0
    for text in sorted(texts):
        marker = Requirement(text).marker
        if marker is None:
            continue
        for extra in sorted(extras):
            evaluated += 1
            a = marker.evaluate(dict(native, extra=extra))
            b = marker.evaluate(dict(contained, extra=extra))
            if a != b:
                changes.append({"requirement": text, "extra": extra, "native": a, "contained": b})
    return {"requirements": len(texts), "extras": len(extras), "evaluations": evaluated, "changes": changes,
            "unchanged": not changes}


def _activate_for_cli(target: str) -> dict:
    refusals = scope_refusals(runtime_facts())
    if refusals:                            # before anything else is read or loaded
        raise ContainmentRefused("WMI containment refused outside its approved runtime: " + "; ".join(refusals))
    targets = _declared_targets()
    if target not in targets:
        raise ContainmentRefused("unknown target {!r}; deps/profiles.py declares {}".format(target, sorted(targets)))
    record = activate(target)
    refusals = effective_target_refusals(targets[target], marker_environment())
    if refusals:
        raise ContainmentRefused("the contained process does not report the declared target {}: {}".format(target, "; ".join(refusals)))
    os.environ[ENVIRONMENT_VARIABLE] = "{};target={}".format(PROFILE, target)
    return record


def _legacy_runtime() -> bool:
    return (os.name == "nt" and sys.implementation.name == "cpython"
            and tuple(sys.version_info[:5]) == (3, 12, 10, "final", 0))


def verification_child_argv(kind: str, payload: str, *arguments: str,
                            interpreter_flags=(), announce: bool = False,
                            require_legacy: bool = True) -> tuple[list[str], bytes | None]:
    """Route a same-interpreter verification child; never infer activation from inherited environment text.

    This bounded interface is for reviewed call sites, not arbitrary CLI parsing.
    It preserves the caller's reviewed flags and leaves env/cwd/timeout to the caller.
    Deliberate native diagnostics must use their explicitly reviewed native route.
    require_legacy=False preserves a non-validation caller's existing native route;
    it never exempts a process that inherits the containment marker.
    """
    if kind not in ("-c", "-m", "--script") or not isinstance(payload, str):
        raise ValueError("unsupported verification child entry")
    if kind != "-c" and not payload:
        raise ValueError("empty verification child entry")
    if type(announce) is not bool or type(require_legacy) is not bool or not all(isinstance(a, str) for a in arguments):
        raise ValueError("invalid verification child arguments")
    # Expand this grammar only for actual reviewed consumers. -W consumes one token.
    flags = list(interpreter_flags)
    i = 0
    while i < len(flags):
        if flags[i] in ("-B", "-I", "-P", "-u", "-E", "-s"):
            i += 1
        elif flags[i] == "-W" and i + 1 < len(flags) and isinstance(flags[i+1], str):
            i += 2
        else:
            raise ValueError("unreviewed verification child interpreter flag")
    active = state()
    marker = os.environ.get(ENVIRONMENT_VARIABLE)
    legacy = _legacy_runtime()
    if active is None:
        if marker is not None or (legacy and require_legacy):
            raise ContainmentRefused("verification child requested without required live containment")
        entry = [payload] if kind == "--script" else [kind, payload]
        return [sys.executable, *flags, *entry, *arguments], None
    # This is an execution request, not an attestation. The child's own runner
    # independently checks the runtime pins, fresh state, and effective target.
    target = active["target"]
    if not legacy or target != "windows-3.12" or marker != f"{PROFILE};target={target}":
        raise ContainmentRefused("verification child parent state is inconsistent")
    argv = [sys.executable, *flags, str(Path(__file__).resolve()), "run", "--target", target]
    expected = None
    if announce:
        argv.append("--announce")
        expected = _announcement(active, target).encode("ascii")
    return [*argv, kind, payload, *arguments], expected


#: What the runner itself reads from its environment on Windows: with WMI unavailable, platform.py reports the machine from these
#: (CPython 3.12.10 Lib/platform.py, _get_machine_win32), and without either the effective-target check REFUSES ('' is not AMD64).
RUNNER_ENVIRONMENT = ("PROCESSOR_ARCHITEW6432", "PROCESSOR_ARCHITECTURE")


def verification_child_environment(env):
    """The environment for a verification child started with verification_child_argv(): `env` itself on the native route (or when
    the child inherits this process's environment, env None); on the contained route, a copy with RUNNER_ENVIRONMENT's variables
    taken from this process where `env` lacks them -- so a test that hands its child a reduced environment (only PATH and
    PYTHONPATH, say) is not refused by the runner for a reason that has nothing to do with what the child measures."""
    if env is None or state() is None:
        return env
    child = dict(env)
    for name in RUNNER_ENVIRONMENT:
        if name in os.environ and name not in child:
            child[name] = os.environ[name]
    return child


def _announcement(record: dict, target: str) -> str:
    return "WMI containment active: {} target {} platform.py {} _wmi {}".format(
        PROFILE, target, record["facts"]["platform_py_sha256"], record["facts"]["wmi_sha256"])


def verification_announcement_ok(stderr: bytes, expected: bytes | None) -> bool:
    """An exact line once, or no announcement on a native route. Not a terminal verdict."""
    lines = [line for line in stderr.splitlines() if line.startswith(b"WMI containment active:")]
    return lines == ([] if expected is None else [expected])


def _dispatch_command_string(code: str, arguments: list[str]) -> None:
    """Recreate the relevant CPython -c context, in this fresh CLI process.

    In particular there is no __main__.__file__: python-dotenv uses this fact.
    Do not pretend sys.orig_argv, startup imports or traceback frames are native.
    """
    import builtins
    import importlib.machinery
    import types

    # Only remove the launcher entry that script invocation inserted, not a
    # second equal path explicitly supplied by PYTHONPATH. -I/-P insert none.
    if not sys.flags.safe_path:
        here = Path(__file__).resolve().parent
        if not sys.path or Path(sys.path[0]).resolve() != here:
            raise ContainmentRefused("unexpected launcher import path for -c")
        sys.path[0] = ""
    sys.argv[:] = ["-c", *arguments]
    module = types.ModuleType("__main__")
    module.__loader__ = importlib.machinery.BuiltinImporter
    module.__dict__["__builtins__"] = builtins
    sys.modules["__main__"] = module
    # Never inherit this launcher's __future__ annotations compiler flag.
    exec(compile(code + "\n", "<string>", "exec", dont_inherit=True), module.__dict__)


def _run(argv: list) -> int:
    usage = ("REFUSED: run --target TARGET [--announce] [--path WHEEL.whl] -m MODULE [ARG ...] | "
             "run --target TARGET [--announce] --script SCRIPT [ARG ...] | "
             "run --target TARGET [--announce] -c CODE [ARG ...]")
    if len(argv) < 4 or argv[0] != "--target":
        print(usage, file=sys.stderr)
        return 2
    target, rest, entry, announce = argv[1], argv[2:], None, False
    if rest[0] == "--announce":
        announce, rest = True, rest[1:]
    if rest and rest[0] == "--path":
        if len(rest) < 4 or rest[2] != "-m":
            print(usage, file=sys.stderr)
            return 2
        entry, rest = Path(rest[1]), rest[2:]
        if not (entry.is_absolute() and entry.is_file() and entry.suffix == ".whl"):
            print("REFUSED: --path must name an existing wheel file by its absolute path: {}".format(entry), file=sys.stderr)
            return 2
    if len(rest) < 2 or rest[0] not in ("-m", "--script", "-c"):
        print(usage, file=sys.stderr)
        return 2
    kind, name, arguments = rest[0], rest[1], rest[2:]
    if kind == "--script" and not Path(name).is_file():
        print("REFUSED: no script {}".format(name), file=sys.stderr)
        return 2
    try:
        record = _activate_for_cli(target)
    except ContainmentRefused as exc:
        print("REFUSED: {}".format(exc), file=sys.stderr)
        return 2
    if announce:
        print(_announcement(record, target), file=sys.stderr, flush=True)
    # As `python -m MODULE` or `python SCRIPT` would: the working directory (or the script's folder) first on the path, unless the
    # interpreter's path is safe (-I or -P); this file's own folder never.
    if kind != "-c":
        here = str(Path(__file__).resolve().parent)
        sys.path[:] = [p for p in sys.path if p and str(Path(p).resolve()) != here]
        if not sys.flags.safe_path:
            sys.path.insert(0, os.getcwd() if kind == "-m" else str(Path(name).resolve().parent))
        if entry is not None:
            sys.path.insert(0, str(entry))
        sys.argv[:] = [name] + arguments
    try:
        if kind == "-c":
            _dispatch_command_string(name, arguments)
        elif kind == "-m":
            runpy.run_module(name, run_name="__main__", alter_sys=True)
        else:
            runpy.run_path(name, run_name="__main__")
    except SystemExit as stop:
        code = stop.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr)
        return 1
    return 0


def main(argv: list) -> int:
    if not argv:
        print("REFUSED: give run, observe or compare-markers", file=sys.stderr)
        return 2
    command, rest = argv[0], argv[1:]
    if command == "run":
        return _run(rest)
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        print("REFUSED: run this interpreter with -I -B for {}".format(command), file=sys.stderr)
        return 2
    if command == "observe":
        if len(rest) != 2 or rest[0] not in ("native", "contained") or not Path(rest[1]).is_absolute() or Path(rest[1]).exists():
            print("REFUSED: observe native|contained NEW_ABSOLUTE_OUTPUT.json", file=sys.stderr)
            return 2
        faulthandler.enable()
        try:
            record = _activate_for_cli("windows-3.12") if rest[0] == "contained" else None
            facts = platform_facts()
        except ContainmentRefused as exc:
            print("REFUSED: {}".format(exc), file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 -- reported with its type, never swallowed
            print("FAILED: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
            return 3
        document = {"schema": SCHEMA + "#observation", "author": "Monzia Moodie", "mode": rest[0],
                    "observed_utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime_facts(), "containment": record,
                    "facts": facts}
        print("observation {} ({}) sha256 {}".format(rest[1], rest[0], _write_new(Path(rest[1]), document)))
        return 0
    if command == "compare-markers":
        if len(rest) < 4 or not Path(rest[-1]).is_absolute() or Path(rest[-1]).exists():
            print("REFUSED: compare-markers NATIVE.json CONTAINED.json OBSERVATION.json [...] NEW_ABSOLUTE_OUTPUT.json", file=sys.stderr)
            return 2
        try:
            if os.name == "nt" and sys.version_info[:3] == (3, 12, 10):
                _activate_for_cli("windows-3.12")           # packaging reads the host's facts: never natively here
            native, contained = (json.loads(Path(p).read_text(encoding="utf-8")) for p in rest[:2])
            if (native.get("mode"), contained.get("mode")) != ("native", "contained"):
                raise ContainmentRefused("the first observation must be native and the second contained")
            observations = [json.loads(Path(p).read_text(encoding="utf-8")) for p in rest[2:-1]]
            result = marker_decision_changes(observations, native["facts"]["marker_environment"],
                                             contained["facts"]["marker_environment"])
        except ContainmentRefused as exc:
            print("REFUSED: {}".format(exc), file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001
            print("FAILED: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
            return 3
        inputs = {p: _sha256(p) for p in rest[:-1]}
        document = {"schema": SCHEMA + "#marker-comparison", "author": "Monzia Moodie", "inputs": inputs, "result": result,
                    "marker_environments_identical": native["facts"]["marker_environment"] == contained["facts"]["marker_environment"]}
        print("marker comparison {} sha256 {}: {} requirement(s), {} extra(s), {} evaluation(s), {} change(s)".format(
            rest[-1], _write_new(Path(rest[-1]), document), result["requirements"], result["extras"], result["evaluations"],
            len(result["changes"])))
        return 0 if result["unchanged"] else 1
    print("REFUSED: unknown command {!r}".format(command), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
