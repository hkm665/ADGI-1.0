import json
import unittest
from pathlib import Path

from adgi.personal_income_tax import compile_tax_chinese, run_chinese_tax_case

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "examples/personal_income_tax/annual_comprehensive_income_22_cases.json").read_text(encoding="utf-8"))


def _case_test(case):
    def test(self):
        report = run_chinese_tax_case(case["text"], tax_year=case["tax_year"], bonus_mode=case["bonus_mode"])
        result = report["calculation"]
        for key, expected in case["expected"].items():
            self.assertEqual(result[key], expected, f"{case['id']} {key}")
        self.assertEqual(result["status"], "calculated_conditionally")
        self.assertFalse(result["assurance"]["tax_filing_ready"])
    test.__name__ = "test_" + case["id"].replace("-", "_")
    test.__doc__ = case["name"]
    return test


class AnnualIITBusinessCases(unittest.TestCase):
    pass


for _case in DATA["cases"]:
    setattr(AnnualIITBusinessCases, "test_" + _case["id"].replace("-", "_"), _case_test(_case))


class TaxCompilerBoundaryTests(unittest.TestCase):
    def test_chinese_numeral_amounts(self):
        result = compile_tax_chinese("居民个人，本年度累计金额：工资收入十二万元，专项扣除一万八千元")
        self.assertEqual(result["inputs"]["salary"], "120000.00")
        self.assertEqual(result["inputs"]["special_deductions"], "18000.00")

    def test_duplicate_field_rejected(self):
        with self.assertRaisesRegex(ValueError, "重复"):
            compile_tax_chinese("居民个人，本年度累计金额：工资收入100000元，工资收入120000元")

    def test_named_field_without_amount_rejected(self):
        with self.assertRaisesRegex(ValueError, "未识别任何受支持"):
            compile_tax_chinese("居民个人，本年度累计金额：工资收入不少")

    def test_separate_bonus_policy_not_assumed_after_2027(self):
        with self.assertRaisesRegex(ValueError, "2019至2027"):
            compile_tax_chinese("居民个人，本年度累计金额：年终奖30000元", tax_year=2028, bonus_mode="separate")

    def test_unconfigured_future_tax_year_rejected(self):
        with self.assertRaisesRegex(ValueError, "2019至2027"):
            run_chinese_tax_case("居民个人，本年度累计金额：工资收入200000元，年终奖30000元", tax_year=2028, bonus_mode="combined")

    def test_bonus_separate_requires_explicit_eligibility_confirmation(self):
        with self.assertRaisesRegex(ValueError, "符合全年一次性奖金政策条件"):
            run_chinese_tax_case("居民个人，本年度累计金额：工资收入200000元，年终奖30000元", bonus_mode="separate")

    def test_bonus_compare_does_not_assume_separate_eligibility(self):
        report = run_chinese_tax_case("居民个人，本年度累计金额：工资收入200000元，年终奖30000元", bonus_mode="compare")
        result = report["calculation"]
        self.assertEqual(result["selected_bonus_mode"], "combined_eligibility_unconfirmed")
        self.assertFalse(result["bonus_separate_eligibility_confirmed"])
        self.assertFalse(result["bonus_separate_eligible_and_available"])

    def test_unsupported_foreign_income_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "不支持的税务项目"):
            compile_tax_chinese("居民个人，本年度累计金额：工资收入120000元，境外所得50000元")

    def test_resident_scope_must_be_explicit(self):
        with self.assertRaisesRegex(ValueError, "明确确认"):
            compile_tax_chinese("本年度累计金额：工资收入120000元")

    def test_annual_period_must_be_explicit(self):
        with self.assertRaisesRegex(ValueError, "全年累计金额"):
            compile_tax_chinese("居民个人，工资收入120000元")

    def test_nonresident_scope_rejected_even_when_phrase_contains_resident(self):
        with self.assertRaisesRegex(ValueError, "非居民个人不在"):
            compile_tax_chinese("非居民个人，本年度累计金额：工资收入120000元")

    def test_duplicate_aliases_for_same_field_rejected(self):
        with self.assertRaisesRegex(ValueError, "重复"):
            compile_tax_chinese("居民个人，本年度累计金额：工资收入100000元，工资薪金收入120000元")

    def test_all_comprehensive_bracket_boundaries_and_next_cent(self):
        boundaries = [
            (36000, "0.03", "0.10"),
            (144000, "0.10", "0.20"),
            (300000, "0.20", "0.25"),
            (420000, "0.25", "0.30"),
            (660000, "0.30", "0.35"),
            (960000, "0.35", "0.45"),
        ]
        for taxable, exact_rate, next_rate in boundaries:
            with self.subTest(taxable=taxable):
                exact = run_chinese_tax_case(
                    f"居民个人，本年度累计金额：工资收入{60000 + taxable}元",
                    bonus_mode="combined")
                above = run_chinese_tax_case(
                    f"居民个人，本年度累计金额：工资收入{60000 + taxable + 0.01:.2f}元",
                    bonus_mode="combined")
                self.assertEqual(exact["calculation"]["bracket_diagnostics"]["comprehensive_without_bonus"]["rate"], exact_rate)
                self.assertEqual(above["calculation"]["bracket_diagnostics"]["comprehensive_without_bonus"]["rate"], next_rate)

    def test_explicit_personal_social_insurance_and_housing_fund_is_parsed(self):
        result = compile_tax_chinese(
            "居民个人，本年度累计金额：工资收入120000元，个人缴纳社保及公积金24000元"
        )
        self.assertEqual(result["inputs"]["special_deductions"], "24000.00")
        self.assertIn("special_deductions", result["input_presence"])

    def test_ambiguous_social_insurance_and_housing_fund_amount_is_rejected(self):
        for phrase in ("社保公积金24000元", "三险一金24000元", "单位缴纳社保公积金24000元"):
            with self.subTest(phrase=phrase):
                with self.assertRaisesRegex(ValueError, "无法确认是否为个人承担"):
                    compile_tax_chinese(
                        f"居民个人，本年度累计金额：工资收入120000元，{phrase}"
                    )

    def test_social_insurance_mention_without_personal_amount_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "无法确认是否为个人承担"):
            compile_tax_chinese(
                "居民个人，本年度累计金额：工资收入120000元，社保公积金由公司代缴"
            )

    def test_negative_amount_rejected(self):
        with self.assertRaises(ValueError):
            compile_tax_chinese("居民个人，本年度累计金额：工资收入-100元")

    def test_nonresident_scope_not_silently_inferred(self):
        report = run_chinese_tax_case("居民个人，本年度累计金额：工资收入120000元")
        self.assertEqual(report["formulation"]["taxpayer_scope"], "resident_individual_comprehensive_income")
        self.assertFalse(report["calculation"]["assurance"]["tax_filing_ready"])


if __name__ == "__main__":
    unittest.main()
