import unittest

from quality_metrics_v1 import edit_counts, normalize_text, text_micro, fields, formulas, score


class QualityMetricsTest(unittest.TestCase):
    def test_delete(self):
        d=edit_counts("金额1000","金额100")
        self.assertEqual((d["deletions"],d["insertions"],d["substitutions"]),(1,0,0))
        self.assertAlmostEqual(d["cer"],1/6)

    def test_insert_and_empty(self):
        self.assertEqual(edit_counts("A","ABCD")["cer"],3)
        self.assertEqual(edit_counts("ABC","")["cer"],1)
        self.assertIsNone(edit_counts("","X")["cer"])
        self.assertEqual(text_micro([edit_counts("A","A"),edit_counts("","X")])["cer_text_micro"],1)

    def test_normalization_preserves_meaning(self):
        self.assertEqual(normalize_text("e\u0301 \u3000\n"),"é")
        self.assertNotEqual(normalize_text("A−²{}"),normalize_text("A-2"))

    def test_micro_and_missing(self):
        a=edit_counts("A","B");b=edit_counts("123456789","123456789")
        self.assertAlmostEqual(text_micro([a,b])["cer_text_micro"],.1)
        self.assertIsNone(text_micro([a,None]))
        self.assertIsNone(score({"sample_id":"raw-unvalidated","reference_text":"a","prediction_text":"a"})["text"])

    def test_field_scope_and_duplicate(self):
        t={"path":"total","group":"page","canonical_value":118000,"critical":True}
        c={"path":"change","group":"page","canonical_value":118000,"critical":True}
        # Repeating the change value does not establish the total field.
        d=fields([t,c],[c,c]);self.assertEqual((d["tp"],d["fp"],d["fn"]),(1,1,1))
        self.assertEqual(d["critical_exact_rate"],.5)

    def test_formula_missing_minus(self):
        d=formulas([{"id":"1","canonical_formula":"y=-x^{2}"}],
                   [{"id":"1","canonical_formula":"y=x^{2}"},{"id":"extra","canonical_formula":"a"}])
        self.assertEqual((d["correct"],d["total"],d["extra_count"]),(0,1,1))


if __name__=="__main__":unittest.main()
