"""The standard-library RFC 3161 (Request for Comments 3161) verifier, on the two committed study tokens and on their mutations.

A verifier is only evidence if it REFUSES what it must refuse. The positive cases are the F0 and F1 tokens of study
GVC-SHADOW-RUN15-0606 as committed in the evidence record; the negative controls flip bits in the reply, the request, the data
and the root, re-encode a length in non-minimal DER (Distinguished Encoding Rules), append trailing bytes, and swap the requests
of the two freezes. MEASURED 2026-11-30 before commit, with a one-bit flip at EVERY byte of the F0 request, root, data and
reply: every flip was refused except inside the reply's embedded copy of the root (bytes 2111-4146), which the verifier never
trusts -- the record test requires that copy to equal the published root. A strided subset of that sweep runs here.

Where OpenSSL (Open Secure Sockets Layer) is installed, the same replies are cross-checked with `openssl ts -verify`; where it
is not, that one test reports a skip rather than passing.

Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from genomic_variant_classifier.repository_records.timestamp_token import (
    TimestampTokenError, parse_request, pem_to_der, verify_reply)

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251/artifacts"


def _read(rel: str) -> bytes:
    return (ART / rel).read_bytes()


F0 = {"data": "freezes/F0_GVC-SHADOW-RUN15-0606.json", "tsq": "f0-anchor/F0.tsq", "tsr": "f0-anchor/F0.tsr"}
F1 = {"data": "freezes/F1_GVC-SHADOW-RUN15-0606.json", "tsq": "f1-anchor/F1.tsq", "tsr": "f1-anchor/F1.tsr"}
ROOT_DER = "f0-anchor/root.der"
SIGNER_SHA256 = "32e841a95cc1164101ffde41298ef2fc75c1c4372ef095e88a6bbd47dfb191fc"


def _verify(freeze, *, reply=None, request=None, data=None, root=None):
    return verify_reply(reply if reply is not None else _read(freeze["tsr"]),
                        request=request if request is not None else _read(freeze["tsq"]),
                        data=data if data is not None else _read(freeze["data"]),
                        trusted_root_der=root if root is not None else _read(ROOT_DER))


@pytest.mark.parametrize("freeze,gen_time,serial", [
    (F0, datetime(2026, 11, 29, 5, 46, 54, tzinfo=timezone.utc), 0x0ACC6ECD),
    (F1, datetime(2026, 11, 29, 12, 23, 39, tzinfo=timezone.utc), 0x0ACFA8EC),
])
def test_the_committed_tokens_verify_and_state_what_the_record_reports(freeze, gen_time, serial):
    facts = _verify(freeze)
    assert (facts.gen_time, facts.serial, facts.policy) == (gen_time, serial, "1.2.3.4.1")
    assert facts.imprint_sha256 == hashlib.sha256(_read(freeze["data"])).hexdigest()
    assert facts.nonce == parse_request(_read(freeze["tsq"])).nonce
    assert (facts.signer_cert_sha256, facts.digest_algorithm, facts.ess_attribute) == (SIGNER_SHA256, "sha512", "signingCertificate")
    assert facts.signature_algorithm == "1.2.840.10045.4.3.4"            # ecdsa-with-SHA512
    assert facts.signer_not_before <= gen_time <= facts.signer_not_after
    assert facts.other_certificates_sha256 == (hashlib.sha256(_read(ROOT_DER)).hexdigest(),)


def test_the_published_pem_decodes_to_the_published_der():
    assert pem_to_der(_read("f0-anchor/trusted-root.pem")) == _read(ROOT_DER)
    assert pem_to_der(_read("f1-anchor/root-as-used.pem")) == _read(ROOT_DER)


def test_one_changed_data_byte_is_refused():
    data = bytearray(_read(F0["data"]))
    data[100] ^= 0x01
    with pytest.raises(TimestampTokenError, match="imprint"):
        _verify(F0, data=bytes(data))


def test_the_other_freezes_request_is_refused():
    with pytest.raises(TimestampTokenError):
        _verify(F1, request=_read(F0["tsq"]))
    with pytest.raises(TimestampTokenError):
        _verify(F0, reply=_read(F1["tsr"]), request=_read(F1["tsq"]))


def test_a_root_that_is_not_the_signers_issuer_is_refused():
    root = bytearray(_read(ROOT_DER))
    root[-10] ^= 0x01                                   # inside the root's own signature
    with pytest.raises(TimestampTokenError):
        _verify(F0, root=bytes(root))


def test_trailing_bytes_and_non_minimal_lengths_are_refused():
    reply = _read(F0["tsr"])
    with pytest.raises(TimestampTokenError, match="DER"):
        _verify(F0, reply=reply + b"\x00")
    assert reply[1] == 0x82                             # long-form length, two octets
    longer = reply[:1] + b"\x83\x00" + reply[2:]         # the same length in three octets: valid BER, not DER
    with pytest.raises(TimestampTokenError, match="non-minimal"):
        _verify(F0, reply=longer)


def test_a_pem_with_anything_around_the_block_is_refused():
    pem = _read("f0-anchor/trusted-root.pem")
    with pytest.raises(TimestampTokenError):
        pem_to_der(b"comment\n" + pem)


def _root_copy_span(reply: bytes, root: bytes):
    start = reply.find(root)
    assert start > 0 and reply.count(root) == 1
    return range(start, start + len(root))


@pytest.mark.parametrize("freeze", [F0, F1], ids=["F0", "F1"])
def test_a_flipped_bit_anywhere_outside_the_untrusted_root_copy_is_refused(freeze):
    """A strided subset of the full sweep MEASURED before commit (every byte of the F0 reply). The embedded root copy is skipped:
    the verifier never trusts it, and the record test requires it to equal the published root."""
    reply = _read(freeze["tsr"])
    skip = _root_copy_span(reply, _read(ROOT_DER))
    accepted = []
    for i in range(0, len(reply), 17):
        if i in skip:
            continue
        mutated = bytearray(reply)
        mutated[i] ^= 0x01
        try:
            _verify(freeze, reply=bytes(mutated))
        except TimestampTokenError:
            continue
        accepted.append(i)
    assert accepted == []


def test_a_flipped_bit_in_the_request_or_the_root_is_refused():
    request, root = _read(F0["tsq"]), _read(ROOT_DER)
    for i in range(len(request)):
        mutated = bytearray(request)
        mutated[i] ^= 0x01
        with pytest.raises(TimestampTokenError):
            _verify(F0, request=bytes(mutated))
    for i in range(0, len(root), 29):
        mutated = bytearray(root)
        mutated[i] ^= 0x01
        with pytest.raises(TimestampTokenError):
            _verify(F0, root=bytes(mutated))


@pytest.mark.skipif(shutil.which("openssl") is None, reason="OpenSSL is not installed here; the cross-check cannot run")
@pytest.mark.parametrize("freeze", [F0, F1], ids=["F0", "F1"])
def test_openssl_agrees(freeze, tmp_path):
    for k in ("data", "tsq", "tsr"):
        (tmp_path / k).write_bytes(_read(freeze[k]))
    (tmp_path / "root.pem").write_bytes(_read("f0-anchor/trusted-root.pem"))
    for mode in (["-queryfile", str(tmp_path / "tsq")], ["-data", str(tmp_path / "data")]):
        out = subprocess.run(["openssl", "ts", "-verify", *mode, "-in", str(tmp_path / "tsr"), "-CAfile", str(tmp_path / "root.pem")],
                             capture_output=True, text=True)
        assert out.returncode == 0 and "Verification: OK" in out.stdout, out.stdout + out.stderr
