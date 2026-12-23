"""Bounded Chinese mathematical/constraint-language compiler.

This is a deterministic grammar for explicit finite-domain problem statements,
not unrestricted Chinese language understanding. Domains must be supplied.
"""
from __future__ import annotations
import ast, re
from typing import Any

class ChineseUnderstandingError(ValueError): pass

_ARITH = {ast.Add:"add", ast.Sub:"sub", ast.Mult:"mul", ast.Div:"div", ast.Mod:"mod", ast.Pow:"pow"}
_CMP = {ast.Eq:"eq", ast.NotEq:"ne", ast.Lt:"lt", ast.LtE:"le", ast.Gt:"gt", ast.GtE:"ge"}

def _expr(node: ast.AST, names: set[str]) -> Any:
    if isinstance(node, ast.Constant) and type(node.value) in (int,float,bool): return node.value
    if isinstance(node, ast.Name):
        if node.id not in names: raise ChineseUnderstandingError(f"变量 {node.id!r} 未提供取值域")
        return {"var":node.id}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
        v=_expr(node.operand,names); return v if isinstance(node.op,ast.UAdd) else {"sub":[0,v]}
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITH:
        return {_ARITH[type(node.op)]:[_expr(node.left,names),_expr(node.right,names)]}
    raise ChineseUnderstandingError(f"不支持的表达式结构: {type(node).__name__}")

def _to_ascii_expression(s: str) -> str:
    s=s.strip().replace("（","(").replace("）",")").replace("×","*").replace("÷","/")
    s=re.sub(r"([\w\u4e00-\u9fff]+?)和([\w\u4e00-\u9fff]+?)的和",r"(\1+\2)",s)
    s=re.sub(r"([\w\u4e00-\u9fff]+?)与([\w\u4e00-\u9fff]+?)之和",r"(\1+\2)",s)
    s=re.sub(r"([\w\u4e00-\u9fff]+?)和([\w\u4e00-\u9fff]+?)的差",r"(\1-\2)",s)
    for word,digit in sorted({"零":"0","〇":"0","一":"1","二":"2","两":"2","三":"3","四":"4","五":"5","六":"6","七":"7","八":"8","九":"9","十":"10"}.items(),key=lambda x:-len(x[0])):
        s=re.sub(rf"(?<![\w\u4e00-\u9fff]){word}(?![\w\u4e00-\u9fff])",digit,s)
    s=s.replace("乘以","*").replace("乘","*").replace("除以","/").replace("除","/").replace("加上","+").replace("加","+").replace("减去","-").replace("减","-").replace("的平方","**2").replace("平方","**2").replace("整除","//")
    return s

def _normalize_expression_numbers(expression: str, names: set[str]) -> str:
    expression = _to_ascii_expression(expression)
    number_chars = set("零〇一二两三四五六七八九十百千")
    ordered_names = sorted(names, key=len, reverse=True)
    out, i = [], 0
    while i < len(expression):
        matched = next((name for name in ordered_names if expression.startswith(name, i)), None)
        if matched:
            out.append(matched); i += len(matched); continue
        negative = expression.startswith("负", i) and i + 1 < len(expression) and expression[i+1] in number_chars
        start = i + 1 if negative else i
        if expression[i] in number_chars or negative:
            j = start
            while j < len(expression) and expression[j] in number_chars: j += 1
            numeral = _chinese_number(expression[start:j])
            out.append(str(-numeral if negative else numeral)); i = j; continue
        out.append(expression[i]); i += 1
    return "".join(out)


def _parse_comparison(text: str, names: set[str]) -> dict[str,Any]:
    text=_to_ascii_expression(text)
    # Longest textual comparison markers first.
    markers=[("不小于",">="),("不大于","<="),("大于等于",">="),("小于等于","<="),("不等于","!="),("等于","=="),("大于",">"),("小于","<"),("至少",">="),("至多","<=")]
    found=[]
    occupied=[]
    for word,sym in sorted(markers, key=lambda x: len(x[0]), reverse=True):
        start=text.find(word)
        if start >= 0 and not any(a <= start < b for a,b in occupied):
            end=start+len(word)
            occupied.append((start,end))
            found.append((start,word,sym,text[:start],text[end:]))
    found.sort(key=lambda x:x[0])
    if not found:
        m=re.search(r"(?<![<>=!])==|!=|<=|>=|(?<![<>=!])[<>](?![=])|(?<![<>=!])=(?!=)",text)
        if not m: raise ChineseUnderstandingError(f"未识别比较关系: {text}")
        left,right=text[:m.start()],text[m.end():]; sym=m.group()
    else:
        # Prefer longest semantic marker; if more than one distinct match, reject.
        _,_,sym,left,right=found[0]
        if len(found)>1: raise ChineseUnderstandingError("检测到多个比较关系，请拆分成独立约束")
    sym={"=":"=="}.get(sym,sym)
    left = _normalize_expression_numbers(left.strip(), names)
    right = _normalize_expression_numbers(right.strip(), names)
    try: l=ast.parse(left.strip(),mode="eval").body; r=ast.parse(right.strip(),mode="eval").body
    except SyntaxError as exc: raise ChineseUnderstandingError(f"无法解析表达式: {text}") from exc
    if not isinstance(l,(ast.Name,ast.Constant,ast.BinOp,ast.UnaryOp)) or not isinstance(r,(ast.Name,ast.Constant,ast.BinOp,ast.UnaryOp)):
        raise ChineseUnderstandingError("约束左右两侧必须是受支持的算术表达式")
    return ({"==":"eq","!=":"ne","<":"lt","<=":"le",">":"gt",">=":"ge"}[sym],_expr(l,names),_expr(r,names))

def _chinese_number(s: str) -> int:
    digits={"零":0,"〇":0,"一":1,"二":2,"两":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9}
    units={"十":10,"百":100,"千":1000}
    if s.isdigit(): return int(s)
    total, section, number=0,0,0
    for ch in s:
        if ch in digits: number=digits[ch]
        elif ch in units:
            unit=units[ch]; section+=(number or 1)*unit; number=0
        else: raise ChineseUnderstandingError(f"暂不支持中文数字 {s!r}")
    return total+section+number

def formulate_chinese_problem(spec: dict[str,Any]) -> dict[str,Any]:
    if not isinstance(spec,dict): raise ChineseUnderstandingError("输入必须是对象")
    domains=spec.get("domains")
    if not isinstance(domains,dict) or not domains: raise ChineseUnderstandingError("必须显式提供有限取值域 domains；不会猜测变量范围")
    names=set(domains)
    if any(not isinstance(k,str) or not k.isidentifier() for k in names): raise ChineseUnderstandingError("变量名必须是合法标识符，可使用中文变量名")
    for k,v in domains.items():
        if not isinstance(v,list) or not v: raise ChineseUnderstandingError(f"变量 {k} 的取值域必须是非空数组")
    raw=spec.get("text")
    if not isinstance(raw,str) or not raw.strip(): raise ChineseUnderstandingError("text 必须包含中文问题描述")
    text=re.sub(r"^.*?(?:使得|满足|条件是)","",raw.strip(),count=1) if re.search(r"使得|满足|条件是",raw) else raw
    text=text.replace("，","；").replace(",","；").replace("。","；").replace("并且","；").replace("而且","；").replace("同时","；").replace("且","；").replace("以及","；")
    # Natural range assertions can be expressed in text but domains remain authoritative.
    constraints=[]; assumptions=[]
    clauses=[x.strip() for x in re.split(r"[；;\n]+",text) if x.strip()]
    for clause in clauses:
        m=re.fullmatch(r"([\w\u4e00-\u9fff]+?)\s*(?:的取值范围是|取值范围是|范围是|在)\s*([负零〇一二两三四五六七八九十百千\d]+)\s*(?:到|至|~|-)\s*([负零〇一二两三四五六七八九十百千\d]+)",clause)
        if m:
            var,lo,hi=m.groups()
            if var not in names: raise ChineseUnderstandingError(f"变量 {var!r} 未在 domains 中声明")
            lo=_chinese_number(lo.lstrip("负"))*(-1 if lo.startswith("负") else 1); hi=_chinese_number(hi.lstrip("负"))*(-1 if hi.startswith("负") else 1)
            if min(domains[var])<lo or max(domains[var])>hi: assumptions.append(f"文本范围声明 {var}∈[{lo},{hi}] 与提供域交集约束")
            constraints.extend([{"ge":[{"var":var},lo]},{"le":[{"var":var},hi]}]); continue
        op,left,right=_parse_comparison(clause,names)
        constraints.append({op:[left,right]})
    if not constraints: raise ChineseUnderstandingError("没有识别到可执行约束")
    return {"problem_id":str(spec.get("problem_id","chinese-nl-problem")),"title":str(spec.get("title","中文自然语言约束问题")),"variables":domains,"constraints":constraints,"max_assignments":spec.get("max_assignments",1_000_000),"goal":spec.get("goal","find_all_solutions"),"understanding":{"status":"parsed_within_bounded_grammar","source_text":raw,"constraint_count":len(constraints),"variables":list(domains),"assumptions":assumptions+["变量有限取值域由调用者提供","仅解析受支持的数学与约束表达","未识别语句不会被猜测补全"],"unsupported":["开放域对话意图","常识隐含前提","跨句指代","因果/时序/模态语义","未声明变量域"]}}
