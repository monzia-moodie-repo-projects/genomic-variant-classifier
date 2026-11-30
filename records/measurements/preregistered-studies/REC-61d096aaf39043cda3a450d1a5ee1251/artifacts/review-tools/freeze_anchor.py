"""Offline RFC 3161 request preparation and receipt verification. No network calls."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

SHA = re.compile(r"[0-9a-f]{64}\Z")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if not SHA.fullmatch(expected) or digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def run(exe, *args):
    result = subprocess.run([exe, *map(str, args)], capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def write_new(path, data):
    with path.open("xb") as f:
        f.write(data)


def prepare(exe, bundle, expected, query):
    check(bundle, expected)
    # Do not use -no_nonce. OpenSSL generates a fresh nonce by default.
    data = run(exe, "ts", "-query", "-digest", expected, "-sha256", "-cert")
    write_new(query, data)
    return {"bundle_sha256": expected, "request_sha256": digest(query)}


def verify(exe, bundle, expected, query, request_pin, reply, root, root_pin, intermediate=None):
    check(bundle, expected)
    check(query, request_pin)
    check(root, root_pin)
    trust = ["-CAfile", root]
    if intermediate is not None:
        trust.extend(["-untrusted", intermediate])
    # The first check binds the issuer response to the nonce-bearing request.
    # The second independently binds the signed imprint to these actual bytes.
    for target in (["-queryfile", query], ["-data", bundle]):
        run(exe, "ts", "-verify", *target, "-in", reply, *trust)
    return {"bundle_sha256": expected, "request_sha256": request_pin,
            "response_sha256": digest(reply), "root_sha256": root_pin,
            "intermediate_sha256": digest(intermediate) if intermediate else None,
            "openssl": run(exe,"version").decode().strip(),
            "token_details": run(exe,"ts","-reply","-in",reply,"-text").decode()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--openssl", default="openssl")
    modes = cli.add_subparsers(dest="mode", required=True)
    prepare_parser = modes.add_parser("prepare")
    verify_parser = modes.add_parser("verify")
    for p in (prepare_parser, verify_parser):
        p.add_argument("bundle", type=Path)
        p.add_argument("bundle_sha256")
        p.add_argument("query", type=Path)
    verify_parser.add_argument("query_sha256")
    verify_parser.add_argument("reply", type=Path)
    verify_parser.add_argument("trust_root", type=Path)
    verify_parser.add_argument("trust_root_sha256")
    verify_parser.add_argument("--intermediate", type=Path)
    args = cli.parse_args()
    common = (args.openssl, args.bundle, args.bundle_sha256, args.query)
    if args.mode == "prepare":
        result = prepare(*common)
    else:
        result = verify(*common, args.query_sha256, args.reply, args.trust_root,
                        args.trust_root_sha256, args.intermediate)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
