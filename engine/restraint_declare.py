# engine/restraint_declare.py
# 约束生效申报与满足度统计（纯标准库，可脱离 torch / BioPython 单测）。
#
# 为什么单独成模块：此前"哪些约束真的被编译进能量函数"这件事散落在
# guided_folding.py 的 if/elif 分支里，而"哪些约束真的被几何核验"散落在
# analyze_validate.py 的另一个 if/else 里。两处条件不完全一致，且都默认
# "不匹配 = 通过"，于是产生了一个会骗人的验收指标。这里把判定收拢成单一来源。
#
# 对应缺陷（本模块即为修复）：
#   engine/guided_folding.py:30-57   编译循环无 else，未实现类型静默跳过
#   engine/analyze_validate.py:150-151  else: satisfied += 1，未核验即计为满足
# 契约要求见 contracts/restraint-adapter.ts（declare()/audit() 强制、dropped 最危险）。
from typing import Any, Dict, List, Optional

# compile_llm_energy_fn 实际编译进能量函数的类型
COMPILED_KINDS = frozenset({"distance_bound", "rg_compaction"})
# validate_structure 真正做几何核验的类型（其余只可能被记为"未核验"）
CHECKED_KINDS = frozenset({"distance_bound"})

STATUS_COMPILED = "compiled"
STATUS_DROPPED = "dropped"


class UnknownRestraintType(Exception):
    """执行器收到自己不会实现的约束类型。默认抛出，禁止静默跳过。"""


def requires_selectors(kind: str) -> Optional[int]:
    """返回该类型要求的 selectors 数量；无要求返回 None。"""
    return 2 if kind == "distance_bound" else None


def classify_term(term: Dict[str, Any]) -> Dict[str, str]:
    """判定单条约束是否会被编译进能量函数。

    返回 {"status": compiled|dropped, "reason": ...}。
    dropped 必须带原因——这是契约里 declaration 的最小可用形式。
    """
    kind = term.get("type", "")
    n_sel = len(term.get("selectors", []) or [])
    need = requires_selectors(kind)

    if kind not in COMPILED_KINDS:
        return {"status": STATUS_DROPPED,
                "reason": "类型 %r 在 compile_llm_energy_fn 中无对应分支"
                          "（guided_folding.py 标注为『同构扩展』但未实现）" % kind}
    if need is not None and n_sel != need:
        return {"status": STATUS_DROPPED,
                "reason": "类型 %r 需要恰好 %d 个 selectors，实际 %d 个" % (kind, need, n_sel)}
    return {"status": STATUS_COMPILED,
            "reason": "已编译进能量函数（type=%s, selectors=%d）" % (kind, n_sel)}


def declaration_for(spec: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """整个 spec 的逐条生效申报。执行器应当把它随结果一起返回，而不是让人猜。"""
    out: Dict[str, Dict[str, str]] = {}
    for i, term in enumerate(spec.get("terms", []) or []):
        did = term.get("id") or "#%d" % i
        if did in out:
            raise UnknownRestraintType("约束 id 重复: %s" % did)
        out[did] = classify_term(term)
    return out


def satisfaction_report(terms: List[Dict[str, Any]],
                        measured: Dict[str, bool]) -> Dict[str, Any]:
    """约束满足度统计：未核验的项绝不进分子。

    measured: {约束 id: 是否满足}，只应包含**真正被几何核验过**的约束。
    分母 = 已核验项数；未核验项单独列出，不计入满足也不计入违反。
    已核验项为零时返回 None 而不是 100.0——"没测"不等于"全过"。
    """
    ids = [t.get("id", "") for t in terms] or list(measured.keys())
    checked = [i for i in ids if i in measured]
    unchecked = [i for i in ids if i not in measured]
    satisfied = [i for i in checked if measured[i]]
    violated = [i for i in checked if not measured[i]]

    pct = round(100.0 * len(satisfied) / len(checked), 2) if checked else None
    return {
        "restraintSatisfactionPct": pct,
        "termsTotal": len(ids),
        "termsChecked": len(checked),
        "termsUnchecked": unchecked,
        "termsViolated": violated,
        # 只有"全部约束都被核验且全部满足"才算满分可信
        "reportTrustworthy": (not unchecked) and bool(checked),
    }
