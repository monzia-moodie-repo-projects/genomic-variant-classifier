import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from locus_plan import contig, decide, build_index
from test_locus_plan import seg
from verify_pairs import audit, read_rows, HALF, quanta

P, PLAN = "a"*64, "b"*64
HIGH, LOW = "0000403f", "0000803e"


def fixture(chrom="MT"):
    key = dict(split="test", ordinal0=0, observation_id="v1")
    def cell(state, bits=None, selected=False):
        return dict(key, state=state, bits=bits, physical_row=P+":7" if state=="bound" else None,
                    choice_digest=PLAN if selected else None)
    # Revision 4: on literal MT both selected arms abstain structurally (GENCODE v50 has no chrM MANE_Select CDS);
    # off MT the revision-2 values are kept (both selected arms bound to one row).
    a = [cell("default"), cell("observed_max", HIGH), cell("no_mane_cds_on_contig", selected=True),
         cell("no_mane_cds_on_contig", selected=True)]
    if chrom!="MT":
        a[3] = cell("bound", LOW, True)
        a[0],a[2] = copy.copy(a[1]),copy.copy(a[3])
    pop = [dict(key, raw_chrom=chrom, stored=a[0]["bits"] or HALF, choice_digest=PLAN)]
    return pop, [[c] for c in a]


class Refined(unittest.TestCase):
    def run_case(self,pop,arms):
        return audit(pop,arms,P,{"test":1})["test"]

    def test_alias_dictionary_and_case(self):
        self.assertIsNone(contig("chrMT"))
        self.assertEqual(contig("chrM"),"MT")
        self.assertEqual(decide(build_index([seg()]),"GRCh38","chr1",4,"a","t")[0],"chosen_target")

    def test_interaction_exact(self):
        c = self.run_case(*fixture())
        self.assertEqual(c["interaction_quanta_sum"], -(1<<147))   # revision 4: 0.5 - 0.75, the negated alias change
        self.assertEqual(c["interaction_negative"], 1)
        self.assertEqual(self.run_case(*fixture("chr1"))["interaction_quanta_sum"],0)

    def test_mutations(self):
        for arm,field,value in [(0,"observation_id","v2"),(0,"ordinal0",False),(1,"state","default"),
                                 (2,"choice_digest","c"*64),(3,"bits","0000803f"),
                                 (3,"physical_row","c"*64+":2"),(3,"physical_row",P+":0"),
                                 (2,"state","no_mane_cds"),(3,"bits","0000c07f")]:
            with self.subTest(arm=arm,field=field):
                pop,arms=fixture()
                arms[arm][0][field]=value
                with self.assertRaises(ValueError):
                    self.run_case(pop,arms)

    def test_equal_value_coverage_change(self):
        # Revision 4: a selected row reached only through the alias is impossible here (MT ceiling 0; alias inert off MT),
        # so the revision-2 scenario -- an equal-valued genuine 0.5 bound in arm 11 only -- must now be refused.
        pop,arms=fixture()
        arms[1][0]["bits"]=HALF
        arms[3][0].update(state="bound", bits=HALF, physical_row=P+":7")
        with self.assertRaises(ValueError):
            self.run_case(pop,arms)

    def test_sealed_choice_and_non_mt(self):
        pop,arms=fixture("1")
        arms[3][0]["physical_row"]=P+":8"
        with self.assertRaises(ValueError): self.run_case(pop,arms)
        pop,arms=fixture()
        pop[0]["choice_digest"]="c"*64
        with self.assertRaises(ValueError): self.run_case(pop,arms)

    def test_stream_closure(self):
        pop,arms=fixture()
        with self.assertRaises(ValueError): self.run_case(pop,arms[:-1])
        arms[2]=[]
        with self.assertRaises(ValueError): self.run_case(pop,arms)
        pop,arms=fixture()
        with self.assertRaises(ValueError): audit(pop,arms,P,{"test":2})
        pop,arms=fixture()
        for stream in [pop,*arms]:
            stream.append(dict(stream[0],ordinal0=1))
        with self.assertRaises(ValueError): audit(pop,arms,P,{"test":2})

    def test_reader_digest_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"rows"
            for data,pin in [(b'{"a":1}\n',"0"*64),(b'{"a":1,"a":2}\n',None)]:
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    list(read_rows(path,pin or hashlib.sha256(data).hexdigest()))

    def test_half_unit_and_signed_zero(self):
        self.assertEqual(quanta(HALF),1<<148)
        self.assertEqual(quanta("00000080"),0)
