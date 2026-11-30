"""Offline verification of the RFC 3161 (Request for Comments 3161) time-stamp replies of the preserved study evidence, with the
Python standard library only.

SCOPE (owner ruling 2026-11-30): this is a verifier for the preserved study evidence and the certificate and signature PROFILE it
supports -- one signer certificate issued directly by an approved self-signed root, the schemes listed below, the strict DER
reader below. It is not a general RFC 3161 or X.509 certificate-path validator: no intermediate certificates, revocation,
name constraints or policy processing. Its one-bit mutation sweep is regression evidence for THESE objects, not a conformance
result. A signature check may ignore the untrusted copy of the root inside a reply; the record's exact-byte check (its stage 1)
still detects an altered reply. The two checks answer different questions.

WHY THIS MODULE EXISTS
----------------------
A study freeze (study GVC-SHADOW-RUN15-0606, freezes F0 and F1) is anchored by a FreeTSA RFC 3161 token over the freeze's
SHA-256 (Secure Hash Algorithm, 256-bit). The repository keeps the freeze, the request, the reply and the approved root, so that
anyone can check the chronology from a clone alone. A check that runs only where OpenSSL (Open Secure Sockets Layer) or the
`cryptography` package happens to be installed would be a check that silently stops running: MEASURED 2026-11-30, the locked
train-test environments (requirements-train-test-*.lock), in which the suite runs, carry neither `cryptography` nor
`asn1crypto`. Adding a cryptography dependency to two platform locks to verify two public signatures would trade a large,
lock-wide change for something the standard library can do. So this module verifies, from bytes, everything a verifier must:

    reply    status granted; one CMS (Cryptographic Message Syntax) SignedData whose content type is id-ct-TSTInfo
    binding  TSTInfo imprint == SHA-256(data) == the request's imprint; nonce == the request's; certificate requested and present
    signer   identified by issuer and serial; ESS (Enhanced Security Services) signing-certificate hash binds it; extended key
             usage is critical and time stamping only; valid at genTime
    chain    the signer's issuer is the approved root's subject, byte for byte; the signer's signature verifies under the root's
             key; the root is self-signed and its own signature verifies; the root is valid at genTime
    CMS      signed content type is id-ct-TSTInfo; the message-digest attribute equals the hash of the TSTInfo; the signature over
             the DER (Distinguished Encoding Rules) of the signed attributes verifies with the signer's key

Signature schemes: RSA (Rivest-Shamir-Adleman) PKCS #1 (Public-Key Cryptography Standards #1) version 1.5 and ECDSA (Elliptic
Curve Digital Signature Algorithm) on P-256 and P-384, each over SHA-256, SHA-384 or SHA-512. Anything else is REFUSED by name,
never skipped. Verification only: no private key is ever handled, so the usual hazards of hand-written signing code (nonce
reuse, timing leaks of a secret) do not arise; the hazard that does -- accepting what should be refused -- is what the negative
controls in tests/unit/test_timestamp_token.py exist to catch, and the replies are also cross-checked against OpenSSL where it is
installed and against asn1crypto plus cryptography at build time (both recorded independently, in the evidence record).

The DER reader is STRICT: definite minimal lengths only, no trailing bytes, minimal INTEGER encodings. A reply that is valid BER
(Basic Encoding Rules) but not DER is refused, because a signature over a re-encoded structure is not a signature over the bytes.

Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

__all__ = ["TimestampTokenError", "TimestampRequest", "TokenFacts", "parse_request", "verify_reply", "pem_to_der",
           "OID_SHA256", "OID_TST_INFO"]


class TimestampTokenError(ValueError):
    """The request, the reply, the data or the root does not satisfy RFC 3161 as this module checks it."""


def _require(condition, message: str) -> None:
    if not condition:
        raise TimestampTokenError(message)


# ------------------------------------------------------------------ object identifiers (dotted strings)

OID_SHA1 = "1.3.14.3.2.26"
OID_SHA256 = "2.16.840.1.101.3.4.2.1"
OID_SHA384 = "2.16.840.1.101.3.4.2.2"
OID_SHA512 = "2.16.840.1.101.3.4.2.3"
OID_SIGNED_DATA = "1.2.840.113549.1.7.2"
OID_TST_INFO = "1.2.840.113549.1.9.16.1.4"
OID_CONTENT_TYPE = "1.2.840.113549.1.9.3"
OID_MESSAGE_DIGEST = "1.2.840.113549.1.9.4"
OID_SIGNING_CERTIFICATE = "1.2.840.113549.1.9.16.2.12"
OID_SIGNING_CERTIFICATE_V2 = "1.2.840.113549.1.9.16.2.47"
OID_RSA_ENCRYPTION = "1.2.840.113549.1.1.1"
OID_EC_PUBLIC_KEY = "1.2.840.10045.2.1"
OID_EXTENDED_KEY_USAGE = "2.5.29.37"
OID_KP_TIME_STAMPING = "1.3.6.1.5.5.7.3.8"

_HASHES = {OID_SHA1: "sha1", OID_SHA256: "sha256", OID_SHA384: "sha384", OID_SHA512: "sha512"}
#: signature algorithm -> (family, hash name)
_SIGNATURE_ALGORITHMS = {
    "1.2.840.113549.1.1.11": ("rsa", "sha256"), "1.2.840.113549.1.1.12": ("rsa", "sha384"),
    "1.2.840.113549.1.1.13": ("rsa", "sha512"),
    "1.2.840.10045.4.3.2": ("ecdsa", "sha256"), "1.2.840.10045.4.3.3": ("ecdsa", "sha384"),
    "1.2.840.10045.4.3.4": ("ecdsa", "sha512"),
}
#: the DER DigestInfo prefix of PKCS #1 v1.5 (RFC 8017 section 9.2, note 1) -- the full prefix bytes, compared exactly
_DIGEST_INFO_PREFIX = {
    "sha256": bytes.fromhex("3031300d060960864801650304020105000420"),
    "sha384": bytes.fromhex("3041300d060960864801650304020205000430"),
    "sha512": bytes.fromhex("3051300d060960864801650304020305000440"),
}


# ------------------------------------------------------------------ the strict DER reader

@dataclass(frozen=True)
class _Node:
    tag: int            # the identifier octet (single-octet tags only; RFC 3161 and X.509 need no more)
    raw: bytes          # the whole encoding: identifier, length and contents
    content: bytes

    @property
    def constructed(self) -> bool:
        return bool(self.tag & 0x20)

    def children(self) -> list:
        _require(self.constructed, "DER: tag 0x{:02x} is primitive, not constructed".format(self.tag))
        return _read_all(self.content)


def _read_one(buf: bytes, pos: int):
    _require(pos + 2 <= len(buf), "DER: truncated header")
    tag = buf[pos]
    _require(tag & 0x1F != 0x1F, "DER: multi-octet tag")
    first = buf[pos + 1]
    pos2 = pos + 2
    if first < 0x80:
        length = first
    else:
        count = first & 0x7F
        _require(count != 0, "DER: indefinite length")
        _require(count <= 4 and pos2 + count <= len(buf), "DER: bad long length")
        length = int.from_bytes(buf[pos2:pos2 + count], "big")
        _require(buf[pos2] != 0 and length >= 0x80, "DER: non-minimal length")
        pos2 += count
    end = pos2 + length
    _require(end <= len(buf), "DER: contents run past the buffer")
    return _Node(tag, bytes(buf[pos:end]), bytes(buf[pos2:end])), end


def _read_all(buf: bytes) -> list:
    out, pos = [], 0
    while pos < len(buf):
        node, pos = _read_one(buf, pos)
        out.append(node)
    return out


def _parse(raw: bytes, what: str) -> _Node:
    _require(type(raw) is bytes and raw, "{}: empty or not bytes".format(what))
    node, end = _read_one(raw, 0)
    _require(end == len(raw), "{}: trailing bytes after the DER structure".format(what))
    return node


def _expect(node: _Node, tag: int, what: str) -> _Node:
    _require(node.tag == tag, "{}: expected tag 0x{:02x}, found 0x{:02x}".format(what, tag, node.tag))
    return node


def _int(node: _Node, what: str) -> int:
    _expect(node, 0x02, what)
    c = node.content
    _require(len(c) >= 1, "{}: empty INTEGER".format(what))
    _require(not (len(c) > 1 and ((c[0] == 0 and c[1] < 0x80) or (c[0] == 0xFF and c[1] >= 0x80))),
             "{}: non-minimal INTEGER".format(what))
    return int.from_bytes(c, "big", signed=True)


def _oid(node: _Node, what: str) -> str:
    _expect(node, 0x06, what)
    c = node.content
    _require(len(c) >= 1 and c[-1] < 0x80, "{}: bad OBJECT IDENTIFIER".format(what))
    arcs, value = [], 0
    for i, b in enumerate(c):
        _require(not (value == 0 and b == 0x80), "{}: non-minimal OBJECT IDENTIFIER arc".format(what))
        value = (value << 7) | (b & 0x7F)
        if b < 0x80:
            arcs.append(value)
            value = 0
    first = arcs[0]
    head = [0, first] if first < 40 else ([1, first - 40] if first < 80 else [2, first - 80])
    return ".".join(str(a) for a in head + arcs[1:])


def _bool(node: _Node, what: str) -> bool:
    _expect(node, 0x01, what)
    _require(node.content in (b"\x00", b"\xff"), "{}: BOOLEAN must be 0x00 or 0xFF in DER".format(what))
    return node.content == b"\xff"


def _octets(node: _Node, what: str) -> bytes:
    return _expect(node, 0x04, what).content


def _bits(node: _Node, what: str) -> bytes:
    _expect(node, 0x03, what)
    _require(len(node.content) >= 1 and node.content[0] == 0, "{}: BIT STRING with unused bits".format(what))
    return node.content[1:]


def _algorithm(node: _Node, what: str):
    parts = _expect(node, 0x30, what).children()
    _require(1 <= len(parts) <= 2, "{}: AlgorithmIdentifier shape".format(what))
    return _oid(parts[0], what), (parts[1] if len(parts) == 2 else None)


def _hash_algorithm(node: _Node, what: str) -> str:
    """A digest AlgorithmIdentifier: parameters absent or NULL, nothing else (RFC 5754 section 2)."""
    oid, params = _algorithm(node, what)
    _require(params is None or params.raw == b"\x05\x00", "{}: digest parameters must be absent or NULL".format(what))
    return oid


def _signature_algorithm(node: _Node, what: str) -> str:
    """A signature AlgorithmIdentifier: NULL parameters for RSA (RFC 4055 section 5), ABSENT for ECDSA (RFC 5758 section 3.2)."""
    oid, params = _algorithm(node, what)
    _require(oid in _SIGNATURE_ALGORITHMS, "{}: unsupported signature algorithm {}".format(what, oid))
    if _SIGNATURE_ALGORITHMS[oid][0] == "rsa":
        _require(params is not None and params.raw == b"\x05\x00", "{}: RSA signature parameters must be NULL".format(what))
    else:
        _require(params is None, "{}: ECDSA signature parameters must be absent".format(what))
    return oid


def _time(node: _Node, what: str) -> datetime:
    text = node.content.decode("ascii", "strict") if node.content.isascii() else ""
    if node.tag == 0x17:              # UTCTime YYMMDDHHMMSSZ (RFC 5280 4.1.2.5.1)
        _require(len(text) == 13 and text.endswith("Z") and text[:12].isdigit(), "{}: UTCTime form".format(what))
        year = int(text[:2])
        year += 2000 if year < 50 else 1900
        rest = text[2:12]
    elif node.tag == 0x18:            # GeneralizedTime YYYYMMDDHHMMSS[.f]Z
        _require(text.endswith("Z") and len(text) >= 15 and text[:14].isdigit(), "{}: GeneralizedTime form".format(what))
        frac = text[14:-1]
        _require(frac == "" or (frac.startswith(".") and frac[1:].isdigit() and not frac.endswith("0")),
                 "{}: GeneralizedTime fraction".format(what))
        year = int(text[:4])
        rest = text[4:14]
    else:
        raise TimestampTokenError("{}: not a time (tag 0x{:02x})".format(what, node.tag))
    try:
        return datetime(year, int(rest[0:2]), int(rest[2:4]), int(rest[4:6]), int(rest[6:8]), int(rest[8:10]), tzinfo=timezone.utc)
    except ValueError as exc:
        raise TimestampTokenError("{}: invalid date: {}".format(what, exc)) from None


def _digest(name: str, data: bytes) -> bytes:
    return hashlib.new(name, data).digest()


# ------------------------------------------------------------------ certificates

@dataclass(frozen=True)
class _Certificate:
    der: bytes
    tbs_der: bytes
    serial: int
    issuer_der: bytes
    subject_der: bytes
    not_before: datetime
    not_after: datetime
    key_algorithm: str
    key_parameters: object
    key_bits: bytes
    signature_algorithm: str
    signature: bytes
    extensions: dict       # oid -> (critical, value bytes)


def _certificate(node: _Node) -> _Certificate:
    cert = _expect(node, 0x30, "certificate").children()
    _require(len(cert) == 3, "certificate: shape")
    tbs = _expect(cert[0], 0x30, "tbsCertificate").children()
    i = 0
    if tbs and tbs[0].tag == 0xA0:
        version = _int(tbs[0].children()[0], "certificate version")
        _require(version == 2, "certificate: version must be v3")
        i = 1
    else:
        raise TimestampTokenError("certificate: version 3 required (extensions carry the key usage)")
    serial = _int(tbs[i], "certificate serial")
    inner_alg = _signature_algorithm(tbs[i + 1], "certificate inner signature algorithm")
    issuer = _expect(tbs[i + 2], 0x30, "issuer")
    validity = _expect(tbs[i + 3], 0x30, "validity").children()
    _require(len(validity) == 2, "validity: shape")
    subject = _expect(tbs[i + 4], 0x30, "subject")
    spki = _expect(tbs[i + 5], 0x30, "subjectPublicKeyInfo").children()
    _require(len(spki) == 2, "subjectPublicKeyInfo: shape")
    key_alg, key_params = _algorithm(spki[0], "public key algorithm")
    if key_alg == OID_RSA_ENCRYPTION:
        _require(key_params is not None and key_params.raw == b"\x05\x00", "certificate: RSA key parameters must be NULL")
    elif key_alg == OID_EC_PUBLIC_KEY:
        _require(key_params is not None and key_params.tag == 0x06, "certificate: EC key parameters must be a named curve")
    extensions = {}
    for extra in tbs[i + 6:]:
        if extra.tag == 0xA3:
            for ext in _expect(extra.children()[0], 0x30, "extensions").children():
                parts = _expect(ext, 0x30, "extension").children()
                oid = _oid(parts[0], "extension id")
                critical = _bool(parts[1], "extension critical") if len(parts) == 3 else False
                _require(oid not in extensions, "certificate: duplicate extension {}".format(oid))
                extensions[oid] = (critical, _octets(parts[-1], "extension value"))
        else:
            _require(extra.tag in (0x81, 0x82), "certificate: unexpected tbsCertificate field 0x{:02x}".format(extra.tag))
    outer_alg = _signature_algorithm(cert[1], "certificate signature algorithm")
    _require(outer_alg == inner_alg and cert[1].raw == tbs[i + 1].raw,
             "certificate: inner and outer signature AlgorithmIdentifiers differ (RFC 5280 section 4.1.1.2)")
    return _Certificate(der=node.raw, tbs_der=cert[0].raw, serial=serial, issuer_der=issuer.raw, subject_der=subject.raw,
                        not_before=_time(validity[0], "notBefore"), not_after=_time(validity[1], "notAfter"),
                        key_algorithm=key_alg, key_parameters=key_params, key_bits=_bits(spki[1], "public key"),
                        signature_algorithm=outer_alg, signature=_bits(cert[2], "certificate signature"),
                        extensions=extensions)


# ------------------------------------------------------------------ signature verification

# NIST (National Institute of Standards and Technology) curves P-256 and P-384, FIPS (Federal Information Processing Standards)
# 186-4 appendix D.1.2, short Weierstrass form with a = -3. Cofactor 1 for both.
_CURVES = {
    "1.2.840.10045.3.1.7": dict(  # P-256
        p=0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF,
        b=0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B,
        n=0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
        gx=0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
        gy=0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5, bits=256),
    "1.3.132.0.34": dict(  # P-384
        p=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFFFF0000000000000000FFFFFFFF,
        b=0xB3312FA7E23EE7E4988E056BE3F82D19181D9C6EFE8141120314088F5013875AC656398D8A2ED19D2A85C8EDD3EC2AEF,
        n=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973,
        gx=0xAA87CA22BE8B05378EB1C71EF320AD746E1D3B628BA79B9859F741E082542A385502F25DBF55296C3A545E3872760AB7,
        gy=0x3617DE4A96262C6F5D9E98BF9292DC29F8F41DBD289A147CE9DA3113B5F0B8C00A60B1CE1D7E819D7A431D7C90EA0E5F, bits=384),
}


def _ec_add(P, Q, p):
    """Affine addition with None as the point at infinity (a = -3)."""
    if P is None:
        return Q
    if Q is None:
        return P
    (x1, y1), (x2, y2) = P, Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1 - 3) * pow(2 * y1, -1, p) % p
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)


def _ec_mul(k, P, p):
    result = None
    for bit in bin(k)[2:]:
        result = _ec_add(result, result, p)
        if bit == "1":
            result = _ec_add(result, P, p)
    return result


def _verify_ecdsa(cert: _Certificate, hash_name: str, message: bytes, signature: bytes, what: str) -> None:
    _require(cert.key_algorithm == OID_EC_PUBLIC_KEY, "{}: ECDSA signature but the key is not an EC key".format(what))
    _require(cert.key_parameters is not None, "{}: EC key without a named curve".format(what))
    curve_oid = _oid(cert.key_parameters, "{} curve".format(what))
    _require(curve_oid in _CURVES, "{}: unsupported curve {}".format(what, curve_oid))
    c = _CURVES[curve_oid]
    p, n, size = c["p"], c["n"], c["bits"] // 8
    key = cert.key_bits
    _require(len(key) == 1 + 2 * size and key[0] == 0x04, "{}: EC point must be uncompressed".format(what))
    qx, qy = int.from_bytes(key[1:1 + size], "big"), int.from_bytes(key[1 + size:], "big")
    _require(0 <= qx < p and 0 <= qy < p and (qy * qy - (qx ** 3 - 3 * qx + c["b"])) % p == 0,
             "{}: public key is not on the curve".format(what))
    rs = _expect(_parse(signature, "{} ECDSA signature".format(what)), 0x30, "{} ECDSA signature".format(what)).children()
    _require(len(rs) == 2, "{}: ECDSA signature shape".format(what))
    r, s = _int(rs[0], "ECDSA r"), _int(rs[1], "ECDSA s")
    _require(0 < r < n and 0 < s < n, "{}: ECDSA r or s out of range".format(what))
    h = _digest(hash_name, message)
    e = int.from_bytes(h, "big")
    if len(h) * 8 > n.bit_length():
        e >>= len(h) * 8 - n.bit_length()
    w = pow(s, -1, n)
    X = _ec_add(_ec_mul(e * w % n, (c["gx"], c["gy"]), p), _ec_mul(r * w % n, (qx, qy), p), p)
    _require(X is not None and X[0] % n == r, "{}: ECDSA signature does not verify".format(what))


def _rsa_key(cert: _Certificate, what: str):
    _require(cert.key_algorithm == OID_RSA_ENCRYPTION, "{}: RSA signature but the key is not an RSA key".format(what))
    parts = _expect(_parse(cert.key_bits, "{} RSA key".format(what)), 0x30, "{} RSA key".format(what)).children()
    _require(len(parts) == 2, "{}: RSAPublicKey shape".format(what))
    n, e = _int(parts[0], "RSA modulus"), _int(parts[1], "RSA exponent")
    _require(n > 0 and e > 1 and e % 2 == 1, "{}: RSA key values".format(what))
    return n, e


def _verify_rsa(cert: _Certificate, hash_name: str, message: bytes, signature: bytes, what: str) -> None:
    n, e = _rsa_key(cert, what)
    k = (n.bit_length() + 7) // 8
    _require(len(signature) == k, "{}: RSA signature length {} for a {}-byte modulus".format(what, len(signature), k))
    s = int.from_bytes(signature, "big")
    _require(s < n, "{}: RSA signature out of range".format(what))
    em = pow(s, e, n).to_bytes(k, "big")
    t = _DIGEST_INFO_PREFIX[hash_name] + _digest(hash_name, message)
    _require(k >= len(t) + 11, "{}: modulus too short".format(what))
    expected = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    _require(em == expected, "{}: RSA PKCS #1 v1.5 signature does not verify".format(what))


def _verify(cert: _Certificate, algorithm: str, message: bytes, signature: bytes, what: str) -> None:
    _require(algorithm in _SIGNATURE_ALGORITHMS, "{}: unsupported signature algorithm {}".format(what, algorithm))
    family, hash_name = _SIGNATURE_ALGORITHMS[algorithm]
    (_verify_rsa if family == "rsa" else _verify_ecdsa)(cert, hash_name, message, signature, what)


# ------------------------------------------------------------------ RFC 3161 structures

@dataclass(frozen=True)
class TimestampRequest:
    imprint_algorithm: str
    imprint: bytes
    policy: object          # str or None
    nonce: object           # int or None
    cert_requested: bool
    message_imprint_der: bytes


def parse_request(raw: bytes) -> TimestampRequest:
    """TimeStampReq (RFC 3161 section 2.4.1)."""
    parts = _expect(_parse(raw, "request"), 0x30, "request").children()
    _require(len(parts) >= 2 and _int(parts[0], "request version") == 1, "request: version 1")
    mi = _expect(parts[1], 0x30, "request messageImprint").children()
    _require(len(mi) == 2, "request messageImprint: shape")
    alg = _hash_algorithm(mi[0], "request imprint algorithm")
    imprint = _octets(mi[1], "request imprint")
    policy, nonce, cert_req = None, None, False
    for node in parts[2:]:
        if node.tag == 0x06:
            policy = _oid(node, "request policy")
        elif node.tag == 0x02:
            nonce = _int(node, "request nonce")
        elif node.tag == 0x01:
            cert_req = _bool(node, "request certReq")
            _require(cert_req, "request: certReq FALSE must be omitted in DER (it is the default)")
        else:
            _require(node.tag == 0xA0, "request: unexpected field 0x{:02x}".format(node.tag))
            raise TimestampTokenError("request: extensions are not supported")
    return TimestampRequest(alg, imprint, policy, nonce, cert_req, parts[1].raw)


@dataclass(frozen=True)
class TokenFacts:
    """What a verified reply establishes, for the record's own semantic checks."""

    gen_time: datetime
    serial: int
    policy: str
    nonce: int
    ordering: bool
    imprint_sha256: str
    signer_cert_sha256: str
    signer_serial: int
    signer_not_before: datetime
    signer_not_after: datetime
    root_der_sha256: str
    digest_algorithm: str
    signature_algorithm: str
    ess_attribute: str
    certificates_in_token: int
    other_certificates_sha256: tuple   # every certificate in the token except the signer's, by SHA-256 of its DER


def pem_to_der(pem: bytes) -> bytes:
    """One PEM (Privacy-Enhanced Mail) CERTIFICATE block to DER. Line endings are not significant in PEM; anything else outside
    the single block is refused."""
    import base64
    import binascii
    text = pem.decode("ascii").replace("\r\n", "\n")
    begin, end = "-----BEGIN CERTIFICATE-----\n", "-----END CERTIFICATE-----\n"
    _require(text.count(begin) == 1 and text.count(end) == 1 and text.startswith(begin) and text.endswith(end),
             "PEM: exactly one CERTIFICATE block, nothing around it")
    body = text[len(begin):-len(end)]
    _require(all(len(line) <= 64 for line in body.split("\n")), "PEM: line longer than 64 characters")
    try:
        return base64.b64decode(body.replace("\n", ""), validate=True)
    except binascii.Error as exc:
        raise TimestampTokenError("PEM: invalid base64: {}".format(exc)) from None


def _signed_attributes(node: _Node) -> dict:
    out = {}
    for attr in node.children():
        parts = _expect(attr, 0x30, "attribute").children()
        _require(len(parts) == 2, "attribute: shape")
        oid = _oid(parts[0], "attribute type")
        values = _expect(parts[1], 0x31, "attribute values").children()
        _require(len(values) == 1, "attribute {}: exactly one value".format(oid))
        _require(oid not in out, "signed attributes: duplicate {}".format(oid))
        out[oid] = values[0]
    return out


def verify_reply(reply: bytes, *, request: bytes, data: bytes, trusted_root_der: bytes) -> TokenFacts:
    """Verify `reply` against the nonce-bearing `request`, the exact `data` bytes and the approved root. Raises on any failure."""
    _require(type(data) is bytes and data, "data: empty or not bytes")
    req = parse_request(request)
    _require(req.imprint_algorithm == OID_SHA256, "request: imprint algorithm must be SHA-256")
    _require(req.imprint == hashlib.sha256(data).digest(), "request: imprint is not SHA-256 of the data")
    _require(req.nonce is not None, "request: no nonce")
    _require(req.cert_requested, "request: the signer certificate was not requested")

    root = _certificate(_parse(trusted_root_der, "root"))
    _require(root.issuer_der == root.subject_der, "root: not self-issued")
    _verify(root, root.signature_algorithm, root.tbs_der, root.signature, "root self-signature")

    resp = _expect(_parse(reply, "reply"), 0x30, "reply").children()
    _require(len(resp) == 2, "reply: a status and a token are required")
    status = _expect(resp[0], 0x30, "reply status").children()
    _require(status and _int(status[0], "reply status") == 0, "reply: status is not granted (0)")
    ci = _expect(resp[1], 0x30, "token").children()
    _require(len(ci) == 2 and _oid(ci[0], "token content type") == OID_SIGNED_DATA, "token: not CMS SignedData")
    explicit = _expect(ci[1], 0xA0, "token content").children()
    _require(len(explicit) == 1, "token content: shape")
    sd = _expect(explicit[0], 0x30, "SignedData").children()
    _require(len(sd) >= 4 and _int(sd[0], "SignedData version") == 3, "SignedData: version 3")
    digest_algorithms = [n.raw for n in _expect(sd[1], 0x31, "digestAlgorithms").children()]
    eci = _expect(sd[2], 0x30, "encapContentInfo").children()
    _require(len(eci) == 2 and _oid(eci[0], "eContentType") == OID_TST_INFO, "encapContentInfo: not id-ct-TSTInfo")
    e_explicit = _expect(eci[1], 0xA0, "eContent").children()
    _require(len(e_explicit) == 1, "eContent: shape")
    tst_der = _octets(e_explicit[0], "eContent")
    certificates, signer_infos = [], None
    for node in sd[3:]:
        if node.tag == 0xA0:
            certificates = [_certificate(c) for c in node.children()]
        elif node.tag == 0x31:
            _require(signer_infos is None, "SignedData: two signerInfos sets")
            signer_infos = node.children()
        else:
            raise TimestampTokenError("SignedData: unexpected field 0x{:02x} (CRLs are not supported)".format(node.tag))
    _require(signer_infos is not None and len(signer_infos) == 1, "SignedData: exactly one signer")

    # ---- TSTInfo (RFC 3161 section 2.4.2)
    tst = _expect(_parse(tst_der, "TSTInfo"), 0x30, "TSTInfo").children()
    _require(len(tst) >= 5 and _int(tst[0], "TSTInfo version") == 1, "TSTInfo: version 1")
    policy = _oid(tst[1], "TSTInfo policy")
    mi = _expect(tst[2], 0x30, "TSTInfo messageImprint").children()
    _require(len(mi) == 2, "TSTInfo messageImprint: shape")
    t_alg = _hash_algorithm(mi[0], "TSTInfo imprint algorithm")
    t_imprint = _octets(mi[1], "TSTInfo imprint")
    serial = _int(tst[3], "TSTInfo serial")
    _expect(tst[4], 0x18, "genTime")
    gen_time = _time(tst[4], "genTime")
    ordering, nonce = False, None
    for node in tst[5:]:
        if node.tag == 0x30:
            pass                                    # accuracy: recorded by the reply, not needed for the binding
        elif node.tag == 0x01:
            ordering = _bool(node, "TSTInfo ordering")
        elif node.tag == 0x02:
            nonce = _int(node, "TSTInfo nonce")
        else:
            _require(node.tag in (0xA0, 0xA1), "TSTInfo: unexpected field 0x{:02x}".format(node.tag))
    _require(tst[2].raw == req.message_imprint_der, "TSTInfo: messageImprint differs from the request's, byte for byte")
    _require(t_imprint == hashlib.sha256(data).digest(), "TSTInfo: imprint is not SHA-256 of the data")
    _require(nonce is not None and nonce == req.nonce, "TSTInfo: nonce differs from the request's")
    if req.policy is not None:
        _require(policy == req.policy, "TSTInfo: policy differs from the requested policy")

    # ---- the signer
    si = _expect(signer_infos[0], 0x30, "SignerInfo").children()
    _require(len(si) >= 6 and _int(si[0], "SignerInfo version") == 1, "SignerInfo: version 1 (issuer and serial number)")
    sid = _expect(si[1], 0x30, "SignerInfo sid").children()
    _require(len(sid) == 2, "SignerInfo sid: shape")
    sid_issuer, sid_serial = _expect(sid[0], 0x30, "sid issuer").raw, _int(sid[1], "sid serial")
    matches = [c for c in certificates if c.issuer_der == sid_issuer and c.serial == sid_serial]
    _require(len(matches) == 1, "token: the signer certificate is not in the token exactly once")
    signer = matches[0]
    digest_alg = _hash_algorithm(si[2], "SignerInfo digestAlgorithm")
    _require(si[2].raw in digest_algorithms, "SignedData: the signer's digest algorithm is not among digestAlgorithms")
    _require(digest_alg in (OID_SHA256, OID_SHA384, OID_SHA512), "SignerInfo: unsupported digest algorithm {}".format(digest_alg))
    attrs_node = _expect(si[3], 0xA0, "signedAttrs")
    attrs = _signed_attributes(attrs_node)
    sig_alg = _signature_algorithm(si[4], "SignerInfo signatureAlgorithm")
    signature = _octets(si[5], "SignerInfo signature")
    for extra in si[6:]:
        _require(extra.tag == 0xA1, "SignerInfo: unexpected field 0x{:02x}".format(extra.tag))
    _require(_SIGNATURE_ALGORITHMS.get(sig_alg, (None, None))[1] == _HASHES[digest_alg],
             "SignerInfo: signature hash differs from the digest algorithm")

    _require(OID_CONTENT_TYPE in attrs and _oid(attrs[OID_CONTENT_TYPE], "content-type attribute") == OID_TST_INFO,
             "signed attributes: content type is not id-ct-TSTInfo")
    _require(OID_MESSAGE_DIGEST in attrs and _octets(attrs[OID_MESSAGE_DIGEST], "message-digest attribute")
             == _digest(_HASHES[digest_alg], tst_der), "signed attributes: message digest is not the hash of the TSTInfo")
    if OID_SIGNING_CERTIFICATE_V2 in attrs:
        ess_name, ess = "signingCertificateV2", attrs[OID_SIGNING_CERTIFICATE_V2]
    else:
        _require(OID_SIGNING_CERTIFICATE in attrs, "signed attributes: no ESS signing-certificate attribute")
        ess_name, ess = "signingCertificate", attrs[OID_SIGNING_CERTIFICATE]
    cert_ids = _expect(_expect(ess, 0x30, "ESS").children()[0], 0x30, "ESS certs").children()
    _require(cert_ids, "ESS: no certificate identifier")
    first = _expect(cert_ids[0], 0x30, "ESSCertID").children()
    if ess_name == "signingCertificateV2":
        ess_hash = OID_SHA256
        if first[0].tag == 0x30:
            ess_hash = _hash_algorithm(first[0], "ESSCertIDv2 hashAlgorithm")
            first = first[1:]
        _require(ess_hash in _HASHES, "ESS: unsupported hash {}".format(ess_hash))
    else:
        ess_hash = OID_SHA1
    _require(_octets(first[0], "ESS certHash") == _digest(_HASHES[ess_hash], signer.der),
             "ESS: the signing-certificate hash does not bind the signer certificate")

    # DER of the signed attributes with the SET OF tag (RFC 5652 section 5.4): the IMPLICIT [0] identifier replaced by 0x31.
    signed_der = b"\x31" + attrs_node.raw[1:]
    _verify(signer, sig_alg, signed_der, signature, "CMS signature")

    # ---- the signer certificate and the chain to the approved root
    _require(OID_EXTENDED_KEY_USAGE in signer.extensions, "signer: no extended key usage")
    critical, eku_der = signer.extensions[OID_EXTENDED_KEY_USAGE]
    eku = [_oid(n, "extended key usage") for n in _expect(_parse(eku_der, "extended key usage"), 0x30, "EKU").children()]
    _require(critical and eku == [OID_KP_TIME_STAMPING], "signer: extended key usage must be critical and time stamping only")
    _require(signer.not_before <= gen_time <= signer.not_after, "signer: not valid at genTime")
    _require(root.not_before <= gen_time <= root.not_after, "root: not valid at genTime")
    _require(signer.issuer_der == root.subject_der, "signer: not issued by the approved root")
    _verify(root, signer.signature_algorithm, signer.tbs_der, signer.signature, "signer certificate signature")

    return TokenFacts(gen_time=gen_time, serial=serial, policy=policy, nonce=nonce, ordering=ordering,
                      imprint_sha256=t_imprint.hex(), signer_cert_sha256=hashlib.sha256(signer.der).hexdigest(),
                      signer_serial=signer.serial, signer_not_before=signer.not_before, signer_not_after=signer.not_after,
                      root_der_sha256=hashlib.sha256(trusted_root_der).hexdigest(), digest_algorithm=_HASHES[digest_alg],
                      signature_algorithm=sig_alg, ess_attribute=ess_name, certificates_in_token=len(certificates),
                      other_certificates_sha256=tuple(hashlib.sha256(c.der).hexdigest() for c in certificates if c is not signer))
