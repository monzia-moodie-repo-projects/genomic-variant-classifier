import tempfile
import unittest
from pathlib import Path
from freeze_anchor import check,digest,prepare,run,verify
from interaction_oracle import Selected,check_row

class Structural(unittest.TestCase):
    def test_mt_algebra(self):
        s=Selected("no_mane_cds_on_contig",50,None)
        for alias in (20,50,80):
            self.assertEqual(check_row("MT",50,alias,s,s,historical_half=50,mt_locus_eligible=True),50-alias)

    def test_equal_wrong_bindings(self):
        s=Selected("bound",50,"row-1")
        with self.assertRaises(ValueError):
            check_row("MT",50,80,s,s,historical_half=50,mt_locus_eligible=True)

    def test_reason_precedence(self):
        s=Selected("outside_snv",50,None)
        self.assertEqual(check_row("MT",50,50,s,s,historical_half=50,mt_locus_eligible=False),0)
        with self.assertRaises(ValueError):
            check_row("MT",50,50,s,s,historical_half=50,mt_locus_eligible=True)

    def test_off_mt_equal_values_wrong_rows(self):
        a,b=Selected("bound",75,"r1"),Selected("bound",75,"r2")
        with self.assertRaises(ValueError):
            check_row("2",85,85,a,b,historical_half=50,mt_locus_eligible=False)


class Timestamp(unittest.TestCase):
    def test_end_to_end_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            exe="openssl"
            def cmd(*args): return run(exe,*args)
            root, key, cert = d/"root.pem", d/"sign.key", d/"sign.pem"
            cmd("req","-x509","-newkey","rsa:2048","-nodes","-days","2","-subj","/CN=TEST ROOT",
                "-addext","basicConstraints=critical,CA:TRUE","-addext","keyUsage=critical,keyCertSign,cRLSign",
                "-keyout",d/"root.key","-out",root)
            cmd("req","-new","-newkey","rsa:2048","-nodes","-subj","/CN=TEST TSA","-keyout",key,"-out",d/"csr")
            (d/"extensions").write_text("basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=critical,timeStamping\n")
            cmd("x509","-req","-in",d/"csr","-CA",root,"-CAkey",d/"root.key","-CAcreateserial",
                "-days","1","-extfile",d/"extensions","-out",cert)
            (d/"serial").write_text("01\n")
            cfg=d/"tsa.conf"
            cfg.write_text(f"[tsa]\ndefault_tsa=t\n[t]\nserial={d}/serial\nsigner_cert={cert}\ncerts={root}\nsigner_key={key}\nsigner_digest=sha256\ndefault_policy=1.2.3.4.5\ndigests=sha256\naccuracy=secs:1\nordering=no\ntsa_name=yes\ness_cert_id_chain=no\n")
            bundle,q,r=d/"bundle",d/"request",d/"reply"
            bundle.write_bytes(b"test artifact")
            pin=digest(bundle)
            prepare(exe,bundle,pin,q)
            cmd("ts","-reply","-config",cfg,"-queryfile",q,"-out",r)
            def verify_q(query,bundle_pin=pin):
                return verify(exe,bundle,bundle_pin,query,digest(query),r,root,digest(root))
            self.assertEqual(verify_q(q)["bundle_sha256"],pin)
            with self.assertRaises(FileExistsError): prepare(exe,bundle,pin,q)
            q2=d/"another"
            prepare(exe,bundle,pin,q2)
            with self.assertRaises(ValueError): verify_q(q2)
            bundle.write_bytes(b"replacement artifact")
            with self.assertRaises(ValueError): verify_q(q)
            with self.assertRaises(ValueError): verify_q(q,digest(bundle))

if __name__=="__main__":
    unittest.main()
