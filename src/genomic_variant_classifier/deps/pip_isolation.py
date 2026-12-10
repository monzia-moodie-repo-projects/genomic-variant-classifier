"""ONE policy for every pip this project runs to build or observe a locked environment: isolated, configuration-free, with an
allow-listed environment (CR-4 and CR-14; owner ruling of 2026-12-10, section 20: "Explicit null configuration and controlled
subprocess environment", and "Apply the same configuration policy to the observing subprocesses").

MEASURED (pip 26.3, its wheel verified against requirements-generator-toolchain.txt, 2026-12-08 and 2026-12-10):
    * `python -I` isolates Python, not pip: PIP_TARGET, PIP_INDEX_URL and a PIP_CONFIG_FILE all redirected an install;
    * pip's `--isolated` ignores PIP_* variables and the USER configuration file, but STILL reads PIP_CONFIG_FILE, the GLOBAL file
      (on Windows C:\\ProgramData\\pip\\pip.ini) and the SITE file inside the environment: a site file naming a bogus index made a
      dry run look there;
    * `--isolated` with PIP_CONFIG_FILE set to the null device: `pip config list` prints nothing, and no channel redirected;
    * under `--isolated`, PIP_RESUME_RETRIES and PIP_CERT are ignored: the resumption budget must travel as `--resume-retries`.
So every pip runs as `python -I -m pip --isolated ...` (or from a verified wheel), in an environment built from an ALLOW LIST
(default deny) plus PIP_CONFIG_FILE=os.devnull. Nothing named PIP_* or PYTHON* from the caller reaches it. The transport settings a
network may need (proxy variables, a certificate bundle) pass by name and are reported by the caller, never silently.

Standard library only: the installer imports it with the BASE interpreter, the environment observation with the observed one.

Author: Monzia Moodie
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

#: What a process needs on any platform to start, find programs and write temporary files.
COMMON_VARIABLES = ("PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "USER", "LOGNAME")
#: What Windows needs: system folders (cryptography and sockets need SYSTEMROOT), the command interpreter (pip's builds, and
#: platform.py's `ver` fallback under the WMI containment), the user's folders, and the PROCESSOR_* variables from which
#: platform.py derives the machine when WMI is not used (deps/wmi_containment.py). Windows variable names are case-insensitive;
#: os.environ holds them in upper case there.
WINDOWS_VARIABLES = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "USERPROFILE", "USERNAME", "HOMEDRIVE", "HOMEPATH",
                     "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "COMMONPROGRAMFILES", "OS",
                     "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "PROCESSOR_ARCHITEW6432", "PROCESSOR_IDENTIFIER",
                     "PROCESSOR_LEVEL", "PROCESSOR_REVISION")
#: The network's transport settings, passed by name and reported by the caller (pip honours the standard proxy variables).
TRANSPORT_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy",
                       "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE")
ALLOWED_VARIABLES = COMMON_VARIABLES + WINDOWS_VARIABLES + TRANSPORT_VARIABLES
#: Every pip invocation's own options, before its command.
GENERAL_OPTIONS = ("--isolated", "--disable-pip-version-check", "--no-input")


def pip_environment(parent=None, extra=None) -> dict:
    """The allow-listed variables of `parent` (os.environ by default) that exist, `extra` (never PIP_* or PYTHON*), and the null
    configuration file. Keys are compared case-insensitively on Windows, as Windows does."""
    parent = dict(os.environ if parent is None else parent)
    wanted = {name.upper() if os.name == "nt" else name for name in ALLOWED_VARIABLES}
    env = {k: v for k, v in parent.items() if (k.upper() if os.name == "nt" else k) in wanted}
    for key, value in (extra or {}).items():
        if key.upper().startswith(("PIP_", "PYTHON")):
            raise ValueError("the pip policy may not be given a pip or Python variable: {}".format(key))
        env[key] = value
    env["PIP_CONFIG_FILE"] = os.devnull
    return env


def transport_settings(env: dict) -> dict:
    """The transport variables an environment carries, for the caller to REPORT (credentials in a proxy URL are masked)."""
    shown = {}
    for name in TRANSPORT_VARIABLES:
        value = env.get(name)
        if value is None:
            continue
        if "@" in value and "://" in value:
            scheme, rest = value.split("://", 1)
            value = "{}://***@{}".format(scheme, rest.rsplit("@", 1)[1])
        shown[name] = value
    return shown


def pip_command(python, *arguments, wheel=None, contained=None, announce=False) -> list:
    """`python -I -m pip --isolated --disable-pip-version-check --no-input ARGUMENTS`, or pip run FROM a verified wheel file.

    `contained` -- (the path of deps/wmi_containment.py, the target) -- starts the same pip through the WMI containment's runner
    (`python -I RUNNER run --target T [--announce] [--path WHEEL] -m pip ...`), on the legacy Windows runtime only (the caller
    decides, from deps/profiles.py LEGACY_WMI_CONTAINMENT and the runtime's scope); the runner refuses anywhere else.
    `announce` (contained only) adds the runner's one line on standard error: for a pip whose output goes to a console, never
    for one whose output is judged."""
    if announce and contained is None:
        raise ValueError("announce applies only to a contained pip")
    if contained is not None:
        runner_file, target = contained
        entry = ["--path", str(wheel)] if wheel is not None else []
        runner = [str(runner_file), "run", "--target", str(target), *(["--announce"] if announce else []), *entry, "-m", "pip"]
    else:
        runner = [str(wheel) + os.sep + "pip"] if wheel is not None else ["-m", "pip"]
    return [str(python), "-I", *runner, *GENERAL_OPTIONS, *[str(a) for a in arguments]]
