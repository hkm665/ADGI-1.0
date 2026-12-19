"""Bounded Chinese-language compiler and calculator for PRC resident comprehensive-income annual IIT.

This is an auditable calculation demonstrator, not a tax filing product or eligibility adjudicator.
All deduction amounts are explicit user-supplied, already-verified annual amounts.
"""
from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

RULESET = {
    "id": "PRC-IIT-RESIDENT-COMPREHENSIVE-2019-2027-v1",
    "tax_year_min": 2019,
    "tax_year_max": 2027,
    "tax_year_max_for_bonus_separate": 2027,
    "standard_deduction_annual": "60000",
    "comprehensive_brackets": [
        {"upper": "36000", "rate": "0.03", "quick_deduction": "0"},
        {"upper": "144000", "rate": "0.10", "quick_deduction": "2520"},
        {"upper": "300000", "rate": "0.20", "quick_deduction": "16920"},
        {"upper": "420000", "rate": "0.25", "quick_deduction": "31920"},
        {"upper": "660000", "rate": "0.30", "quick_deduction": "52920"},
        {"upper": "960000", "rate": "0.35", "quick_deduction": "85920"},
        {"upper": None, "rate": "0.45", "quick_deduction": "181920"},
    ],
    "bonus_monthly_brackets": [
        {"upper": "3000", "rate": "0.03", "quick_deduction": "0"},
        {"upper": "12000", "rate": "0.10", "quick_deduction": "210"},
        {"upper": "25000", "rate": "0.20", "quick_deduction": "1410"},
        {"upper": "35000", "rate": "0.25", "quick_deduction": "2660"},
        {"upper": "55000", "rate": "0.30", "quick_deduction": "4410"},
        {"upper": "80000", "rate": "0.35", "quick_deduction": "7160"},
        {"upper": None, "rate": "0.45", "quick_deduction": "15160"},
    ],
    "bonus_separate_policy_until": "2027-12-31",
    "sources": [
        "https://fgk.chinatax.gov.cn/zcfgk/c100011/c5238560/content.html",
        "https://fgk.chinatax.gov.cn/zcfgk/c102416/c5211524/content.html",
        "https://fgk.chinatax.gov.cn/zcfgk/c102440/c5213594/content.html",
        "https://www.chinatax.gov.cn/chinatax/n810219/n810744/n3752930/n3752974/c3970366/content.html",
        "https://zhejiang.chinatax.gov.cn/module/download/down.jsp?colID=23215&i_ID=493307",
    ],
}

_FIELDS = {
    "salary": ("工资收入", "工资薪金收入"),
    "labor": ("劳务报酬",),
    "manuscript": ("稿酬收入", "稿酬"),
    "royalty": ("特许权使用费", "特许权收入"),
    "special_deductions": (
        "个人缴纳社保及公积金", "个人缴纳社保公积金", "个人承担社保公积金",
        "个人社保及公积金", "个人社保公积金", "个人缴纳三险一金",
        "个人承担三险一金", "专项扣除", "三险一金扣除",
    ),
    "additional_deductions": ("专项附加扣除",),
    "other_deductions": ("其他依法扣除", "其他扣除"),
    "donation_deduction": ("公益捐赠可扣除额", "公益捐赠扣除"),
    "tax_reduction": ("减免税额",),
    "tax_prepaid": ("已预缴税额", "已缴税额"),
    "bonus": ("年终奖", "全年一次性奖金"),
}


def _d(value: Any, field: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a non-negative finite amount")
    try:
        result = Decimal(str(value))
    except Exception as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not result.is_finite() or result < 0:
        raise ValueError(f"{field} must be a non-negative finite amount")
    return result


def _chinese_amount(token: str) -> Decimal:
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token):
        return Decimal(token)
    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    small = {"十": 10, "百": 100, "千": 1000}
    total = section = number = 0
    for char in token:
        if char in digits:
            number = digits[char]
        elif char in small:
            section += (number or 1) * small[char]
            number = 0
        elif char == "万":
            total += (section + number) * 10000
            section = number = 0
        elif char == "亿":
            total += (section + number) * 100000000
            section = number = 0
        else:
            raise ValueError(f"不支持金额数字 {token!r}")
    return Decimal(total + section + number)


def _money(value: Decimal) -> str:
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _progressive_tax(base: Decimal, brackets: list[dict[str, Any]]) -> tuple[Decimal, dict[str, str]]:
    base = max(Decimal(0), base)
    for bracket in brackets:
        upper = Decimal(bracket["upper"]) if bracket["upper"] is not None else None
        if upper is None or base <= upper:
            rate = Decimal(bracket["rate"])
            quick = Decimal(bracket["quick_deduction"])
            return max(Decimal(0), base * rate - quick), {"rate": str(rate), "quick_deduction": str(quick), "upper": str(upper) if upper is not None else "unbounded"}
    raise AssertionError("unreachable bracket selection")


def compile_tax_chinese(text: str, *, tax_year: int | None = None, bonus_mode: str = "compare") -> dict[str, Any]:
    """Compile a constrained Chinese tax fact statement into explicit calculation inputs.

    Accepted clauses look like: 工资收入120000元，专项扣除18000元，年终奖30000元。
    Missing fields are zero. This is intentionally a domain grammar, not open-domain NLU.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请提供非空的中文个税业务描述")
    unsupported_terms = ["境外所得", "海外收入", "国外收入", "股息", "红利", "经营所得", "经营收入", "财产租赁", "财产转让", "偶然所得", "股权激励", "股票期权", "月薪", "每月工资", "月收入"]
    unsupported_found = [term for term in unsupported_terms if term in text]
    if unsupported_found:
        raise ValueError(f"检测到当前业务切片不支持的税务项目/期间口径：{unsupported_found}")
    if "非居民个人" in text or "不是居民个人" in text:
        raise ValueError("非居民个人不在本计算器范围内")
    if not re.search(r"(?<!非)居民个人|本人为居民|我是居民", text):
        raise ValueError("本计算器仅处理居民个人综合所得；请明确确认纳税人属于居民个人")
    if not re.search(r"年度累计|全年累计|本年度|今年|当年", text):
        raise ValueError("请明确说明收入和扣除金额是本年度/全年累计金额，避免把月度金额误作年度金额")
    if bonus_mode not in {"separate", "combined", "compare"}:
        raise ValueError("bonus_mode must be separate, combined, or compare")
    compact = text.replace(",", "，").replace(";", "；").replace("；", "，").replace("。", "，")
    values: dict[str, Decimal] = {key: Decimal(0) for key in _FIELDS}
    found: dict[str, str] = {}
    for field, labels in _FIELDS.items():
        candidates = []
        for label in sorted(labels, key=len, reverse=True):
            pattern = rf"{re.escape(label)}\s*(?:为|是|有)?\s*[:：]?\s*([0-9]+(?:\.[0-9]+)?|[零〇一二两三四五六七八九十百千万亿]+)\s*(?:元|块)?"
            for match in re.finditer(pattern, compact):
                candidates.append((match.start(), match.end(), label, match.group(1)))
        unique = {(start, end): (label, amount) for start, end, label, amount in candidates}
        if len(unique) > 1:
            raise ValueError(f"字段 {field} 重复出现，请只提供一个金额")
        if unique:
            (start, end), (label, amount) = next(iter(unique.items()))
            if field in found:
                raise ValueError(f"字段 {field} 重复出现，请只提供一个金额")
            found[field] = label
            values[field] = _d(_chinese_amount(amount), field)
    if not found:
        raise ValueError("未识别任何受支持的个税金额字段；请明确提供收入或扣除金额")
    # Social-insurance / housing-fund language is not enough to infer a personal
    # deductible amount: employer-paid and employee-paid portions differ. Accept
    # only explicit personal-side aliases above; reject every unclassified mention.
    social_fund_terms = ("社保公积金", "社保及公积金", "社保、公积金", "三险一金")
    if any(term in compact for term in social_fund_terms) and "special_deductions" not in found:
        raise ValueError(
            "检测到社保/公积金或三险一金金额，但无法确认是否为个人承担部分；"
            "请明确提供个人缴纳金额，单位缴纳部分不能作为个人专项扣除"
        )
    # Reject known tax concepts when their value was not captured; fail closed rather than silently treating as zero.
    for field, labels in _FIELDS.items():
        for label in labels:
            if label in compact and field not in found:
                raise ValueError(f"识别到字段 {label}，但没有跟随明确金额")
    year = tax_year if tax_year is not None else 2026
    if not isinstance(year, int) or year < RULESET["tax_year_min"] or year > RULESET["tax_year_max"]:
        raise ValueError("当前规则集仅配置2019至2027纳税年度；其他年度必须先核验并更新规则版本")
    if bonus_mode == "separate" and year > 2027 and values["bonus"] > 0:
        raise ValueError("年终奖单独计税政策参数仅配置至2027年；该年度需重新核验政策")
    bonus_eligibility_confirmed = bool(re.search(r"符合全年一次性奖金条件|符合一次性奖金规定|符合年终奖单独计税条件", text))
    if values["bonus"] > 0 and bonus_mode == "separate" and not bonus_eligibility_confirmed:
        raise ValueError("单独计税前必须明确确认该笔奖金符合全年一次性奖金政策条件")
    return {
        "tax_year": year,
        "taxpayer_scope": "resident_individual_comprehensive_income",
        "bonus_mode": bonus_mode,
        "bonus_separate_eligibility_confirmed": bonus_eligibility_confirmed,
        "inputs": {key: _money(value) for key, value in values.items()},
        "input_presence": sorted(found),
        "compiler": {"name": "PRC-IIT Chinese business statement compiler", "status": "parsed_within_domain_grammar", "unknown_fields_defaulted_to_zero": sorted(set(values) - set(found)), "requires_user_verified_deduction_amounts": True},
    }


def calculate_annual_iit(compiled: dict[str, Any]) -> dict[str, Any]:
    if compiled.get("taxpayer_scope") != "resident_individual_comprehensive_income":
        raise ValueError("only resident individual comprehensive income is supported")
    year = compiled["tax_year"]
    inp = {key: _d(value, key) for key, value in compiled["inputs"].items()}
    # Income amounts: salary 100%; labor and royalties 80%; manuscript 80% then 70%.
    income = {
        "salary_income_amount": inp["salary"],
        "labor_income_amount": inp["labor"] * Decimal("0.8"),
        "manuscript_income_amount": inp["manuscript"] * Decimal("0.8") * Decimal("0.7"),
        "royalty_income_amount": inp["royalty"] * Decimal("0.8"),
    }
    comprehensive_income = sum(income.values(), Decimal(0))
    deductions = {
        "standard": Decimal(RULESET["standard_deduction_annual"]),
        "special": inp["special_deductions"],
        "special_additional": inp["additional_deductions"],
        "other": inp["other_deductions"],
        "qualified_donation_user_confirmed": inp["donation_deduction"],
    }
    total_deductions = sum(deductions.values(), Decimal(0))
    base_without_bonus = max(Decimal(0), comprehensive_income - total_deductions)
    base_with_bonus = max(Decimal(0), comprehensive_income + inp["bonus"] - total_deductions)
    base_tax, base_band = _progressive_tax(base_without_bonus, RULESET["comprehensive_brackets"])
    combined_tax, combined_band = _progressive_tax(base_with_bonus, RULESET["comprehensive_brackets"])
    separate_bonus_tax = Decimal(0)
    bonus_band = None
    if inp["bonus"] > 0:
        policy_configured = year <= int(RULESET["tax_year_max_for_bonus_separate"])
        separate_available = policy_configured and bool(compiled.get("bonus_separate_eligibility_confirmed"))
        if separate_available:
            monthly_equivalent = inp["bonus"] / Decimal(12)
            _, bonus_band = _progressive_tax(monthly_equivalent, RULESET["bonus_monthly_brackets"])
            separate_bonus_tax = max(Decimal(0), inp["bonus"] * Decimal(bonus_band["rate"]) - Decimal(bonus_band["quick_deduction"]))
    else:
        policy_configured = year <= int(RULESET["tax_year_max_for_bonus_separate"])
        separate_available = True
    separate_total = base_tax + separate_bonus_tax
    combined_total = combined_tax
    mode = compiled["bonus_mode"]
    if mode == "separate" and not separate_available:
        raise ValueError("当前税年未配置年终奖单独计税政策")
    if mode == "separate":
        selected, selected_mode = separate_total, "separate"
    elif mode == "combined":
        selected, selected_mode = combined_total, "combined"
    else:
        selected = min(separate_total, combined_total) if separate_available else combined_total
        selected_mode = ("separate" if separate_total <= combined_total else "combined") if separate_available else ("combined_eligibility_unconfirmed" if policy_configured else "combined_policy_unavailable")
    tax_after_reduction = max(Decimal(0), selected - inp["tax_reduction"])
    net_payable = tax_after_reduction - inp["tax_prepaid"]
    return {
        "status": "calculated_conditionally",
        "tax_year": year,
        "rule_set": RULESET["id"],
        "income_components": {key: _money(value) for key, value in income.items()},
        "comprehensive_income_amount": _money(comprehensive_income),
        "deductions": {key: _money(value) for key, value in deductions.items()},
        "total_deductions": _money(total_deductions),
        "taxable_income_without_bonus": _money(base_without_bonus),
        "taxable_income_with_bonus": _money(base_with_bonus),
        "comprehensive_tax_without_bonus": _money(base_tax),
        "comprehensive_tax_with_bonus": _money(combined_tax),
        "bonus_separate_tax": _money(separate_bonus_tax),
        "bonus_separate_policy_configured": policy_configured,
        "bonus_separate_eligibility_confirmed": bool(compiled.get("bonus_separate_eligibility_confirmed")),
        "bonus_separate_eligible_and_available": separate_available,
        "selected_bonus_mode": selected_mode,
        "tax_before_reduction": _money(selected),
        "tax_reduction": _money(inp["tax_reduction"]),
        "tax_after_reduction": _money(tax_after_reduction),
        "tax_before_prepaid": _money(tax_after_reduction),
        "tax_prepaid": _money(inp["tax_prepaid"]),
        "settlement_amount": _money(net_payable),
        "settlement_interpretation": "additional_payment_due" if net_payable > 0 else ("refund_candidate" if net_payable < 0 else "balanced"),
        "bracket_diagnostics": {"comprehensive_without_bonus": base_band, "comprehensive_with_bonus": combined_band, "bonus_separate": bonus_band},
        "explanation": [
            "居民个人综合所得按年度合并计算；工资薪金按收入额计入。",
            "劳务报酬、特许权使用费按收入减除20%费用后的余额计入；稿酬在此基础上再减按70%计入。",
            "年度费用减除额按60000元计算；其余扣除金额由用户明确提供并负责核实资格与额度。",
            "年终奖分别测算单独计税与并入综合所得；单独计税仅在本规则集配置的2027年及以前提供。",
            "结果是基于输入事实和规则版本的条件性计算，不判断居民身份、扣除资格、申报义务或特殊政策适用。",
        ],
        "assurance": {"policy_sources": RULESET["sources"], "deduction_eligibility_verified_by_engine": False, "tax_filing_ready": False, "legal_advice": False},
    }


def run_chinese_tax_case(text: str, *, tax_year: int = 2026, bonus_mode: str = "compare") -> dict[str, Any]:
    compiled = compile_tax_chinese(text, tax_year=tax_year, bonus_mode=bonus_mode)
    return {"formulation": compiled, "calculation": calculate_annual_iit(compiled)}
