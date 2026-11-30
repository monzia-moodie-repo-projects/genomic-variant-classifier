from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import unittest
from zipfile import ZipFile
from freeze_anchor import digest
from verify_candidate import verify_candidate


class Candidate(unittest.TestCase):
    def test_fixture_and_member_check(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"candidate"
            with ZipFile(p,"w") as z:
                z.writestr("one",b"abc")
            pins={"GVC_shadow_comparison_v3.zip":digest(p),"one":hashlib.sha256(b"abc").hexdigest()}
            self.assertEqual(verify_candidate(p,pins),1)
            for change in [{"one":"a"*64},{"two":"a"*64},{"GVC_shadow_comparison_v3.zip":"b"*64}]:
                with self.assertRaises(ValueError): verify_candidate(p,pins|change)
