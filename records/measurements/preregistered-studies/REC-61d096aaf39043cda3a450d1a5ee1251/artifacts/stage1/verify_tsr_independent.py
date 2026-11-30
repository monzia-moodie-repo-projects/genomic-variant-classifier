"""Second, independent verification of the F0 RFC 3161 (Request for Comments 3161) reply, without OpenSSL's ts code: parses the reply
with asn1crypto and checks every signature with the cryptography library. Prints one JSON record; exits nonzero on any failure.
Usage: verify_tsr_independent.py MANIFEST TSQ TSR ROOT_DER. Author: Monzia Moodie."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from asn1crypto import cms, tsp, x509 as ax509
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa, ec

manifest, tsq_p, tsr_p, root_p = map(Path, sys.argv[1:5])
fail = []
def need(ok, what):
    if not ok:
        fail.append(what)

digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
req = tsp.TimeStampReq.load(tsq_p.read_bytes())
resp = tsp.TimeStampResp.load(tsr_p.read_bytes())
need(resp["status"]["status"].native == "granted", "status granted")
sd = resp["time_stamp_token"]["content"]
need(resp["time_stamp_token"]["content_type"].native == "signed_data", "token is CMS signed data")
eci = sd["encap_content_info"]
need(eci["content_type"].native == "tst_info", "content type id-ct-TSTInfo")
tst_der = eci["content"].parsed.dump()
tst = eci["content"].parsed
mi = tst["message_imprint"]
need(mi["hash_algorithm"]["algorithm"].native == "sha256", "imprint algorithm SHA-256")
need(mi["hashed_message"].native.hex() == digest, "imprint equals SHA-256 of the manifest bytes")
need(req["message_imprint"]["hashed_message"].native.hex() == digest, "request imprint equals the manifest digest")
need(req["nonce"].native is not None and tst["nonce"].native == req["nonce"].native, "nonce equals the request's")
need(req["cert_req"].native is True, "request asked for the signer certificate")

root = x509.load_der_x509_certificate(root_p.read_bytes())
certs = [c.chosen for c in sd["certificates"]]
need(len(sd["signer_infos"]) == 1, "exactly one signer")
si = sd["signer_infos"][0]
sid = si["sid"].chosen
signer = None
for c in certs:
    if c.issuer == sid["issuer"] and c.serial_number == sid["serial_number"].native:
        signer = c
need(signer is not None, "signer certificate included in the token")
scert = x509.load_der_x509_certificate(signer.dump())
gen = tst["gen_time"].native
need(scert.not_valid_before_utc <= gen <= scert.not_valid_after_utc, "signer certificate valid at the time stamp")
eku = scert.extensions.get_extension_for_class(x509.ExtendedKeyUsage)
need(eku.critical and list(eku.value) == [x509.ExtendedKeyUsageOID.TIME_STAMPING], "signer EKU (extended key usage) is critical timeStamping only")
need(scert.issuer == root.subject, "signer issued by the approved root's subject")
try:
    scert.verify_directly_issued_by(root); chain_ok = True
except Exception as e:  # noqa: BLE001
    chain_ok = False
need(chain_ok, "signer certificate signature verifies under the approved root")
try:
    root.verify_directly_issued_by(root); root_ok = True
except Exception:  # noqa: BLE001
    root_ok = False
need(root_ok, "root is self-signed and its signature verifies")

# CMS: message-digest attribute = hash of the TSTInfo, then the signature over the DER of the signed attributes (SET OF).
attrs = {a["type"].native: a["values"][0] for a in si["signed_attrs"]}
dalg = si["digest_algorithm"]["algorithm"].native
H = {"sha256": hashes.SHA256(), "sha384": hashes.SHA384(), "sha512": hashes.SHA512(), "sha1": hashes.SHA1()}[dalg]
hl = {"sha256": hashlib.sha256, "sha384": hashlib.sha384, "sha512": hashlib.sha512, "sha1": hashlib.sha1}[dalg]
need(attrs["content_type"].native == "tst_info", "signed content-type attribute")
need(attrs["message_digest"].native == hl(eci["content"].contents).digest(), "message-digest attribute equals the TSTInfo hash")
signed_attrs_der = si["signed_attrs"].untag().dump(force=True)
sig = si["signature"].native
pub = scert.public_key()
salg = si["signature_algorithm"]["algorithm"].native
try:
    if isinstance(pub, rsa.RSAPublicKey):
        pad = padding.PSS(mgf=padding.MGF1(H), salt_length=padding.PSS.AUTO) if salg == "rsassa_pss" else padding.PKCS1v15()
        pub.verify(sig, signed_attrs_der, pad, H)
    else:
        pub.verify(sig, signed_attrs_der, ec.ECDSA(H))
    sig_ok = True
except Exception:  # noqa: BLE001
    sig_ok = False
need(sig_ok, "CMS signature verifies with the signer's public key")
# ESS signing-certificate (v1 or v2) binds the signer certificate.
ess = attrs.get("signing_certificate_v2") or attrs.get("signing_certificate")
if ess is not None:
    c0 = ess["certs"][0]
    alg = c0["hash_algorithm"]["algorithm"].native if "hash_algorithm" in c0 else "sha1"
    hfun = {"sha256": hashlib.sha256, "sha1": hashlib.sha1, "sha384": hashlib.sha384, "sha512": hashlib.sha512}[alg if ess is attrs.get("signing_certificate_v2") else "sha1"]
    need(c0["cert_hash"].native == hfun(signer.dump()).digest(), "ESS (Enhanced Security Services) signing-certificate hash binds the signer")
else:
    need(False, "ESS signing-certificate attribute present")

rec = {"check": "gvc.f0.tsr-independent/1", "manifest_sha256": digest, "tsq_sha256": hashlib.sha256(tsq_p.read_bytes()).hexdigest(),
       "tsr_sha256": hashlib.sha256(tsr_p.read_bytes()).hexdigest(), "root_der_sha256": hashlib.sha256(root_p.read_bytes()).hexdigest(),
       "gen_time_utc": gen.isoformat(), "serial": hex(tst["serial_number"].native), "policy": tst["policy"].native,
       "nonce": hex(tst["nonce"].native), "accuracy": tst["accuracy"].native, "ordering": tst["ordering"].native,
       "signer_subject": scert.subject.rfc4514_string(), "signer_serial": hex(scert.serial_number),
       "signer_valid": [scert.not_valid_before_utc.isoformat(), scert.not_valid_after_utc.isoformat()],
       "signer_cert_sha256": hashlib.sha256(signer.dump()).hexdigest(), "signature_algorithm": salg, "digest_algorithm": dalg,
       "certificates_in_token": len(certs), "failures": fail, "result": "PASSED" if not fail else "FAILED"}
print(json.dumps(rec, indent=1, default=str))
sys.exit(1 if fail else 0)
