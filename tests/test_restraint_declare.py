# tests/test_restraint_declare.py
# 纯标准库单测：不需要 torch / BioPython / FastAPI。
# 纪律：本文件不向仓库任何目录写文件，全部在内存中完成。
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine"))

from restraint_declare import (UnknownRestraintType, classify_term, declaration_for,  # noqa: E402
                               satisfaction_report)


def term(tid, kind, n_sel):
    return {"id": tid, "type": kind, "weight": 1.0, "params": {"max": 8.0},
            "selectors": [{"chain": "A", "resIndex": 10 + i} for i in range(n_sel)]}


class TestClassify(unittest.TestCase):
    def test_distance_bound_two_selectors_compiled(self):
        self.assertEqual("compiled", classify_term(term("A", "distance_bound", 2))["status"])

    def test_distance_bound_wrong_selector_count_dropped(self):
        r = classify_term(term("A", "distance_bound", 1))
        self.assertEqual("dropped", r["status"])
        self.assertIn("selectors", r["reason"])

    def test_unimplemented_kinds_dropped_with_reason(self):
        """契约声明 5 种类型，参考实现只支持 2 种——另外三种必须显式记为 dropped。"""
        for kind in ("angle_bound", "pocket_enclosure", "interface_contact"):
            r = classify_term(term("X", kind, 3))
            self.assertEqual("dropped", r["status"], kind)
            self.assertTrue(r["reason"], "%s 的 dropped 必须带原因" % kind)

    def test_rg_compaction_compiled(self):
        self.assertEqual("compiled", classify_term(term("A", "rg_compaction", 5))["status"])

    def test_declaration_covers_every_term(self):
        spec = {"terms": [term("A", "distance_bound", 2), term("B", "angle_bound", 3)]}
        d = declaration_for(spec)
        self.assertEqual({"A", "B"}, set(d))

    def test_duplicate_id_rejected(self):
        spec = {"terms": [term("A", "distance_bound", 2), term("A", "rg_compaction", 4)]}
        with self.assertRaises(UnknownRestraintType):
            declaration_for(spec)


class TestSatisfaction(unittest.TestCase):
    def test_all_checked_and_satisfied(self):
        terms = [term("A", "distance_bound", 2), term("B", "distance_bound", 2)]
        r = satisfaction_report(terms, {"A": True, "B": True})
        self.assertEqual(100.0, r["restraintSatisfactionPct"])
        self.assertTrue(r["reportTrustworthy"])
        self.assertEqual([], r["termsUnchecked"])

    def test_regression_unchecked_never_counted_as_satisfied(self):
        """锁死原缺陷：6 条约束只有 1 条真被核验时，不得报告 100% 满足。

        修复前 analyze_validate.py 走 `else: satisfied += 1`，此例返回 100.0。
        """
        terms = [term("A", "distance_bound", 2),
                 term("B", "angle_bound", 3),
                 term("C", "pocket_enclosure", 1),
                 term("D", "interface_contact", 2),
                 term("E", "distance_bound", 1),
                 term("F", "rg_compaction", 6)]
        r = satisfaction_report(terms, {"A": True})          # 只有 A 真被几何核验
        self.assertEqual(100.0, r["restraintSatisfactionPct"])
        self.assertEqual(1, r["termsChecked"])
        self.assertEqual(5, len(r["termsUnchecked"]))
        self.assertFalse(r["reportTrustworthy"])             # 关键：满分但不可信
        self.assertNotEqual(6, r["termsChecked"])            # 未核验项没有混进分母

    def test_nothing_checked_is_none_not_hundred(self):
        terms = [term("B", "angle_bound", 3)]
        r = satisfaction_report(terms, {})
        self.assertIsNone(r["restraintSatisfactionPct"])
        self.assertFalse(r["reportTrustworthy"])

    def test_violated_listed(self):
        terms = [term("A", "distance_bound", 2), term("B", "distance_bound", 2)]
        r = satisfaction_report(terms, {"A": True, "B": False})
        self.assertEqual(50.0, r["restraintSatisfactionPct"])
        self.assertEqual(["B"], r["termsViolated"])

    def test_partial_satisfaction_over_checked_only(self):
        terms = [term("A", "distance_bound", 2), term("B", "distance_bound", 2),
                 term("C", "angle_bound", 3)]
        r = satisfaction_report(terms, {"A": True, "B": False})
        self.assertEqual(50.0, r["restraintSatisfactionPct"])   # 2 条核验，不是 3 条
        self.assertEqual(["C"], r["termsUnchecked"])


class TestGuidedFoldingStrict(unittest.TestCase):
    """strict 行为需要 torch，缺失时跳过而不是假装通过。"""

    def setUp(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch 未安装，跳过 guided_folding 集成用例")

    def test_strict_raises_on_unimplemented_kind(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine"))
        from guided_folding import compile_llm_energy_fn
        spec = {"terms": [term("A", "angle_bound", 3)]}
        with self.assertRaises(UnknownRestraintType):
            compile_llm_energy_fn(spec, {})

    def test_non_strict_still_declares(self):
        from guided_folding import compile_llm_energy_fn
        spec = {"terms": [term("A", "angle_bound", 3)]}
        fn = compile_llm_energy_fn(spec, {}, strict=False)
        self.assertEqual(["A"], fn.declaration and [k for k, v in fn.declaration.items()
                                                    if v["status"] == "dropped"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
