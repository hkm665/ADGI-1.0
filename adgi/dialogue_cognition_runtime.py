"""Multi-turn integration of dialogue claims and conservative coreference."""
from __future__ import annotations
from dataclasses import dataclass
from .dialogue_understanding import DialogueUnderstanding, DialogueResult
from .coreference_resolution import CoreferenceResolver, Mention, Resolution

@dataclass
class RuntimeTurn:
    dialogue: DialogueResult
    references: list[Resolution]
    transcript_size: int

class DialogueCognitionRuntime:
    def __init__(self):
        self.dialogue = DialogueUnderstanding()
        self.coreference = CoreferenceResolver()
        self.mentions: list[Mention] = []
        self.turn_count = 0

    def add_mention(self, text: str, entity_type: str = "unknown") -> None:
        if text and all(m.text != text for m in self.mentions):
            self.mentions.append(Mention(text, entity_type))

    def process(self, turn_id: str, text: str, mentions: list[tuple[str, str]] | None = None) -> RuntimeTurn:
        result = self.dialogue.process(turn_id, text)
        self.turn_count += 1
        for name, kind in mentions or []:
            self.add_mention(name, kind)
        references = self.coreference.resolve(text, self.mentions, self.turn_count - 1)
        return RuntimeTurn(result, references, len(self.dialogue.transcript))
