"""Conservative dictionary-based reference resolution baseline."""
from __future__ import annotations
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class Mention:
    text: str
    entity_type: str = "unknown"

@dataclass
class Resolution:
    mention: str
    status: str
    antecedent: str | None = None
    candidates: list[str] | None = None
    sentence_index: int = 0

class CoreferenceResolver:
    PRONOUNS = {
        "他": "person", "她": "person", "他们": "person", "她们": "person",
        "那里": "place", "这个地方": "place", "这个授权": "authorization",
        "该授权": "authorization", "它": "unknown", "这份文件": "document",
        "this": "unknown", "he": "person", "she": "person", "they": "unknown",
        "there": "place", "it": "unknown",
    }
    def resolve(self, text: str, antecedents: list[Mention | str], sentence_index: int = 0) -> list[Resolution]:
        normalized = [x if isinstance(x, Mention) else Mention(str(x)) for x in antecedents]
        found=[]
        for pronoun, expected in sorted(self.PRONOUNS.items(), key=lambda x: -len(x[0])):
            if pronoun.isascii():
                matched = bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(pronoun)}(?![A-Za-z0-9_])", text, re.I))
            else:
                # Unicode \\w includes CJK characters; use literal matching for Chinese.
                matched = pronoun in text
            if not matched:
                continue
                continue
            compatible=[m.text for m in normalized if expected == "unknown" or m.entity_type in (expected, "unknown")]
            if not compatible:
                found.append(Resolution(pronoun,"unresolved",sentence_index=sentence_index))
            elif len(compatible)==1:
                found.append(Resolution(pronoun,"resolved",compatible[-1],compatible,sentence_index))
            else:
                found.append(Resolution(pronoun,"ambiguous",None,compatible,sentence_index))
        # Longest-match aliases can overlap; retain one annotation per mention surface.
        unique={}
        for item in found: unique[item.mention]=item
        return list(unique.values())
