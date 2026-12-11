"""The WMI containment runner's command-string mode and the verification-child route (set ct revision 4, owner rulings CR-48 to
CR-51, 2026-12-11; the owner's reference test, adopted with two repository adaptations: a module logger, and the child-pytest
flags built rather than written as a literal argv).

The simulated launcher is only a temporary test fixture: it is the runner's own source with activation replaced, so the command-
string path is exercised on every platform. Real scope checks remain untouched in the runner. No native WMI query is requested.
Author: Monzia Moodie
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import subprocess
import sys

import pytest

from genomic_variant_classifier.deps import wmi_containment as wc
from genomic_variant_classifier.repository_hygiene import child_output

logger = logging.getLogger(__name__)

SENTINEL = 'WMI containment active: legacy-windows-cpython-3.12.10 target windows-3.12 platform.py p _wmi w'
CODE = '''import __main__, json, os, sys
import importlib.machinery
from pathlib import Path
def f(x: int): pass
print(json.dumps({"argv": sys.argv, "path0": sys.path[0], "cwd": os.getcwd(),
                  "main_is_self": vars(__main__) is globals(),
                  "file": hasattr(__main__, "__file__"),
                  "cached": hasattr(__main__, "__cached__"),
                  "package": __main__.__package__, "spec": __main__.__spec__ is None,
                  "loader": __main__.__loader__ is importlib.machinery.BuiltinImporter,
                  "builtin": type(__builtins__).__name__,
                  "annotation": f.__annotations__["x"] is int,
                  "safe_path": sys.flags.safe_path, "isolated": sys.flags.isolated,
                  "warnoptions": sys.warnoptions}))
raise SystemExit(int(sys.argv[-1]))
'''


def simulated_runner(folder: Path) -> Path:
    raw = Path(wc.__file__).read_text(encoding='utf-8')
    anchor = '\nif __name__ == "__main__":\n'
    assert raw.count(anchor) == 1
    # Deliberately avoid any Windows query. Everything except activation is the
    # actual source of the candidate launcher, including its CLI and -c path.
    raw = raw.replace(anchor, '\n_activate_for_cli = lambda target: {"facts": {"platform_py_sha256": "p", "wmi_sha256": "w"}}\n' + anchor)
    out = folder / 'simulated_runner.py'
    out.write_text(raw, encoding='utf-8', newline='\n')
    return out


@pytest.mark.parametrize('flags', [(), ('-B', '-W', 'always'), ('-I', '-B'), ('-P',)])
@pytest.mark.parametrize('code', [0, 7])
def test_command_string_observations_match_native(tmp_path, flags, code):
    runner = simulated_runner(tmp_path)
    cwd = tmp_path / 'directory with spaces'
    cwd.mkdir()
    args = ['one argument', '', '\u03b1', str(code)]
    native = subprocess.run([sys.executable, *flags, '-c', CODE, *args], cwd=cwd, capture_output=True, timeout=60)
    contained = subprocess.run([sys.executable, *flags, str(runner), 'run', '--target', 'windows-3.12', '--announce', '-c', CODE, *args],
                               cwd=cwd, capture_output=True, timeout=60)
    assert native.returncode == contained.returncode == code, (native.stderr, contained.stderr)
    assert contained.stdout == native.stdout, (native.stdout, contained.stdout)
    assert native.stderr == b'' and contained.stderr.splitlines() == [SENTINEL.encode()]
    seen = json.loads(contained.stdout)
    assert seen['argv'] == ['-c', *args] and not seen['file'] and not seen['cached']
    assert seen['main_is_self'] and seen['annotation'] and seen['spec'] and seen['loader']


def test_command_string_preserves_explicit_repeated_launcher_directory(tmp_path):
    runner = simulated_runner(tmp_path)
    cwd = tmp_path / 'work'
    cwd.mkdir()
    # Distinguish the initial entry from a user-supplied identical entry.
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    code = 'import json,sys; print(json.dumps(sys.path))'
    native = subprocess.run([sys.executable, '-c', code], cwd=cwd, env=env, capture_output=True, timeout=60)
    wrapped = subprocess.run([sys.executable, str(runner), 'run', '--target', 'windows-3.12', '-c', code],
                             cwd=cwd, env=env, capture_output=True, timeout=60)
    assert native.returncode == wrapped.returncode == 0
    assert native.stdout == wrapped.stdout and native.stderr == wrapped.stderr == b''


def test_command_payload_is_not_run_on_scope_refusal_or_is_really_contained(tmp_path):
    p = tmp_path / 'ran'
    payload = ('import platform, pathlib; '
               'assert getattr(getattr(platform,"_wmi_query",None),"_gvc_wmi_containment",None) is not None; '
               f'pathlib.Path({str(p)!r}).write_bytes(b"ran")')
    argv = [sys.executable, '-B', str(Path(wc.__file__).resolve()), 'run', '--target', 'windows-3.12', '--announce', '-c', payload]
    child = subprocess.run(argv, cwd=tmp_path, capture_output=True, timeout=60)
    if wc._legacy_runtime():
        assert child.returncode == 0 and p.read_bytes() == b'ran', child.stderr
        expected = wc._announcement(wc.state(), 'windows-3.12').encode('ascii')
        assert wc.verification_announcement_ok(child.stderr, expected)
    else:
        assert child.returncode == 2 and b'REFUSED:' in child.stderr and not p.exists()


def test_child_route_checks_live_state_not_inherited_marker(monkeypatch):
    monkeypatch.setattr(wc, '_legacy_runtime', lambda: False)
    monkeypatch.setattr(wc, 'state', lambda: None)
    monkeypatch.delenv(wc.ENVIRONMENT_VARIABLE, raising=False)
    argv, expected = wc.verification_child_argv('-c', 'pass', 'x', interpreter_flags=('-W','always'))
    assert argv == [sys.executable, '-W', 'always', '-c', 'pass', 'x'] and expected is None
    monkeypatch.setenv(wc.ENVIRONMENT_VARIABLE, wc.PROFILE+';target=windows-3.12')
    with pytest.raises(wc.ContainmentRefused, match='without required live'):
        wc.verification_child_argv('-c', 'pass')
    monkeypatch.setattr(wc, '_legacy_runtime', lambda: True)
    monkeypatch.delenv(wc.ENVIRONMENT_VARIABLE)
    with pytest.raises(wc.ContainmentRefused):
        wc.verification_child_argv('-c', 'pass')
    # A nonvalidation caller may keep its separately authorized native route.
    assert wc.verification_child_argv('-c','pass', require_legacy=False)[1] is None


def test_child_route_preserves_flags_and_derives_expected_announcement(monkeypatch):
    target = 'windows-3.12'
    record = {'target': target, 'facts': {'platform_py_sha256': 'p', 'wmi_sha256': 'w'}}
    monkeypatch.setattr(wc, '_legacy_runtime', lambda: True)
    monkeypatch.setattr(wc, 'state', lambda: record)
    monkeypatch.setenv(wc.ENVIRONMENT_VARIABLE, wc.PROFILE+';target='+target)
    argv, expected = wc.verification_child_argv('-c','pass','--script', interpreter_flags=('-B','-W','always'), announce=True)
    assert argv == [sys.executable, '-B','-W','always', str(Path(wc.__file__).resolve()), 'run','--target',target,'--announce','-c','pass','--script']
    assert expected == SENTINEL.encode()
    assert wc.verification_announcement_ok(expected+b'\r\n',expected)
    assert not wc.verification_announcement_ok(b'',expected)
    assert not wc.verification_announcement_ok(expected+b'\n'+expected,expected)
    assert not wc.verification_announcement_ok(expected+b' altered\n',expected)
    assert not wc.verification_announcement_ok(expected+b'\n',None)
    assert wc.verification_announcement_ok(b'ordinary stderr\n',None)
    monkeypatch.setenv(wc.ENVIRONMENT_VARIABLE, 'wrong')
    with pytest.raises(wc.ContainmentRefused, match='inconsistent'):
        wc.verification_child_argv('-c','pass')


# '-m pytest' is built, not written as a literal argv: tests/unit/test_child_process_launch.py counts literal child-pytest argvs.
@pytest.mark.parametrize('flags', [tuple('-m pytest'.split()), ('-c', 'pass'), ('-W',), ('--',)])
def test_child_route_refuses_unreviewed_flags(flags):
    with pytest.raises(ValueError, match='unreviewed'):
        wc.verification_child_argv('-c','pass', interpreter_flags=flags)


def test_child_output_preserves_the_original_binary_bytes(tmp_path):
    data = b'first\r\nlast\xff\r\n'
    r = child_output.save(tmp_path, 'binary-check', ['fixture'], 7, data, b'\x80\r\n')
    assert r.stdout_path.read_bytes() == data
    assert r.stderr_path.read_bytes() == b'\x80\r\n'


def test_a_reduced_child_environment_keeps_the_runners_own_variables_only_on_the_contained_route(monkeypatch):
    """The runner reports the machine from PROCESSOR_ARCHITEW6432 / PROCESSOR_ARCHITECTURE when WMI is unavailable, and refuses
    without them: a contained child given {PATH, PYTHONPATH} only would be refused on Windows for a reason unrelated to its test."""
    reduced = {'PATH': '', 'PYTHONPATH': 'src'}
    monkeypatch.setenv('PROCESSOR_ARCHITECTURE', 'AMD64')
    monkeypatch.delenv('PROCESSOR_ARCHITEW6432', raising=False)
    monkeypatch.setattr(wc, 'state', lambda: None)
    assert wc.verification_child_environment(reduced) is reduced                      # native route: untouched
    assert wc.verification_child_environment(None) is None
    monkeypatch.setattr(wc, 'state', lambda: {'target': 'windows-3.12'})
    child = wc.verification_child_environment(reduced)
    assert child == dict(reduced, PROCESSOR_ARCHITECTURE='AMD64') and reduced == {'PATH': '', 'PYTHONPATH': 'src'}
    assert wc.verification_child_environment(dict(reduced, PROCESSOR_ARCHITECTURE='x86'))['PROCESSOR_ARCHITECTURE'] == 'x86'
    assert wc.verification_child_environment(None) is None                            # inherited: nothing to add
