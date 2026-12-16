"""Conservative dialogue-act and claim tracking baseline.

This is an explicit-rule baseline, not a trained/open-domain language model.
It preserves provenance and refuses to convert questions into facts.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import re
from typing import Optional

@dataclass
class Claim:
    text: str
    source_turn_id: str
    status: str = "ACTIVE"

@dataclass
class DialogueResult:
    turn_id: str
    acts: list[str] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)

class DialogueUnderstanding:
    def __init__(self):
        self.transcript: list[tuple[str, str]] = []
        self.claims: list[Claim] = []
        self._seen_turn_ids: set[str] = set()

    @staticmethod
    def _sentences(text: str) -> list[str]:
        text = text.replace("：", ":").replace("；", ";")
        return [s.strip() for s in re.split(r"(?<=[。！？!?;；])|[\n]+", text) if s.strip()]

    @staticmethod
    def _is_question(s: str) -> bool:
        return s.endswith(("?", "？")) or s.startswith(("是否", "能否", "可不可以", "为什么", "怎么", "谁", "哪里", "什么"))

    @staticmethod
    def _is_correction(s: str) -> bool:
        return bool(re.search(r"(更正|纠正|不是.{0,20}而是|应该是|改为|改成)", s))

    @staticmethod
    def _is_negation(s: str) -> bool:
        return bool(re.search(r"(不|没|没有|并非|不是)", s))

    def process(self, turn_id: str, text: str) -> DialogueResult:
        if not turn_id or turn_id in self._seen_turn_ids:
            raise ValueError("turn_id must be non-empty and unique")
        self._seen_turn_ids.add(turn_id)
        self.transcript.append((turn_id, text))
        result = DialogueResult(turn_id)
        for sentence in self._sentences(text):
            if self._is_question(sentence):
                result.acts.append("QUESTION")
                result.unresolved.append(sentence)
                continue
            if self._is_correction(sentence):
                result.acts.append("CORRECTION")
                replacement = re.sub(r"^(更正|纠正)[：:]?", "", sentence).strip()
                # Explicit "not A but B" corrections keep B as the replacement.
                m = re.search(r"不是(.{1,80})而是(.+)", replacement)
                if m:
                    replacement = m.group(2).strip("。 ")
                    # The correction explicitly replaces the active claim set in this
                    # conservative baseline; the full old/new proposition alignment is
                    # intentionally left unresolved rather than guessed.
                    for claim in self.claims:
                        if claim.status == "ACTIVE":
                            claim.status = "SUPERSEDED"
                else:
                    for claim in self.claims:
                        if claim.status == "ACTIVE":
                            claim.status = "SUPERSEDED"
                if replacement:
                    claim = Claim(replacement, turn_id)
                    self.claims.append(claim); result.claims.append(claim)
                continue
            if self._is_negation(sentence):
                result.acts.append("NEGATION")
            elif any(x in sentence for x in ("补充", "另外", "此外")):
                result.acts.append("SUPPLEMENT")
            else:
                result.acts.append("ASSERTION")
            claim = Claim(sentence, turn_id)
            # Contradictions are retained as disputed evidence, never silently overwritten.
            for prior in self.claims:
                if prior.status == "ACTIVE" and self._rough_opposites(prior.text, sentence):
                    prior.status = "DISPUTED"; claim.status = "DISPUTED"
            self.claims.append(claim); result.claims.append(claim)
        return result

    @staticmethod
    def _rough_opposites(a: str, b: str) -> bool:
        pairs = (("是", "不是"), ("有", "没有"), ("成功", "失败"), ("完成", "未完成"), ("允许", "禁止"))
        return any(x in a and y in b or y in a and x in b for x, y in pairs)
