"""Append-only ADGI codebook registry and safe model-row migration.

A codebook release is an immutable extension of one parent release. Existing
surface/code assignments are copied byte-for-byte; new entries must use fresh
codes and fresh surfaces. Checkpoints bind to both the codebook digest and
release identity.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping, Sequence

from .natural_language_codec import (
    DICTIONARY_CODE_BASE,
    FixedWidthNaturalLanguageCodec,
    InformationUnit,
    SCHEMA,
    UINT32_MAX,
)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True)
class CodebookRelease:
    release_id: str
    parent_release_id: str | None
    parent_digest: str | None
    codec: FixedWidthNaturalLanguageCodec

    @property
    def digest(self) -> str:
        return self.codec.codebook_sha256

    def to_manifest(self) -> dict:
        return {
            "registry_schema": "adgi-codebook-registry-v1",
            "release_id": self.release_id,
            "parent_release_id": self.parent_release_id,
            "parent_digest": self.parent_digest,
            "codebook_schema": SCHEMA,
            "codebook_version": self.codec.version,
            "codebook_digest": self.digest,
            "entry_count": len(self.codec.entries),
        }

    def checkpoint_binding(self) -> dict:
        return {
            "codebook_release_id": self.release_id,
            "codebook_version": self.codec.version,
            "codebook_digest": self.digest,
            "code_width_bits": self.codec.code_width_bits,
        }


def create_root_release(release_id: str, codec: FixedWidthNaturalLanguageCodec) -> CodebookRelease:
    if not isinstance(release_id, str) or not release_id.strip():
        raise ValueError("release_id must be non-empty")
    return CodebookRelease(release_id, None, None, codec)


def extend_release(
    parent: CodebookRelease,
    *,
    release_id: str,
    version: str,
    additions: Sequence[InformationUnit | Mapping[str, object]],
) -> CodebookRelease:
    """Create an append-only child release; never renumber or rewrite parents."""
    if not isinstance(parent, CodebookRelease):
        raise TypeError("parent must be a CodebookRelease")
    if not isinstance(release_id, str) or not release_id.strip():
        raise ValueError("release_id must be non-empty")
    if release_id == parent.release_id:
        raise ValueError("child release must have a new release_id")
    new_entries = [
        item if isinstance(item, InformationUnit) else InformationUnit(**item)
        for item in additions
    ]
    old_by_surface = {item.surface: item for item in parent.codec.entries}
    old_by_code = {item.code: item for item in parent.codec.entries}
    for item in new_entries:
        if item.surface in old_by_surface:
            raise ValueError(f"extension cannot rewrite existing surface: {item.surface!r}")
        if item.code in old_by_code:
            raise ValueError(f"extension cannot reuse existing code: {item.code}")
        old_by_surface[item.surface] = item
        old_by_code[item.code] = item
    child_codec = FixedWidthNaturalLanguageCodec(
        [*parent.codec.entries, *new_entries], version=version
    )
    # Explicitly verify all old records remain identical after normalization.
    child_by_code = {item.code: item for item in child_codec.entries}
    for code, old_item in {
        item.code: item for item in parent.codec.entries
    }.items():
        if child_by_code.get(code) != old_item:
            raise RuntimeError(f"append-only invariant failed for code {code}")
    return CodebookRelease(
        release_id=release_id,
        parent_release_id=parent.release_id,
        parent_digest=parent.digest,
        codec=child_codec,
    )


def verify_release_chain(parent: CodebookRelease, child: CodebookRelease) -> bool:
    if child.parent_release_id != parent.release_id or child.parent_digest != parent.digest:
        return False
    parent_by_code = {item.code: item for item in parent.codec.entries}
    child_by_code = {item.code: item for item in child.codec.entries}
    return all(child_by_code.get(code) == item for code, item in parent_by_code.items())


def verify_checkpoint_binding(release: CodebookRelease, binding: Mapping[str, object]) -> bool:
    expected = release.checkpoint_binding()
    return all(binding.get(key) == value for key, value in expected.items())


def migrate_dictionary_model_rows(old_embedding, old_output, new_dictionary_codes):
    """Expand dictionary rows while copying every old code's parameters exactly.

    Returns fresh modules and a migration report. Optimizer state is deliberately
    not migrated: callers must reset or explicitly migrate optimizer moments.
    """
    import torch
    from .natural_language_model_interface import FixedWidthCodeEmbedding, FixedWidthCodeOutputHead

    new_codes = list(new_dictionary_codes)
    if any(isinstance(code, bool) or not isinstance(code, int) for code in new_codes):
        raise TypeError("new dictionary codes must be integers")
    if any(code < DICTIONARY_CODE_BASE or code > UINT32_MAX for code in new_codes):
        raise ValueError("new dictionary code outside reserved dictionary range")
    if len(new_codes) != len(set(new_codes)):
        raise ValueError("new dictionary codes must be unique")
    # Module constructors sort code IDs internally; migration indices must use
    # that exact canonical order or weights can be silently attached to wrong IDs.
    new_codes.sort()
    if old_embedding.dictionary_codes.numel() != old_output.dictionary_codes.numel():
        raise ValueError("old embedding and output codebooks disagree")
    old_codes = old_embedding.dictionary_codes.detach().cpu().tolist()
    if old_codes != old_output.dictionary_codes.detach().cpu().tolist():
        raise ValueError("old embedding and output code order must match")
    if not set(old_codes).issubset(new_codes):
        raise ValueError("migration cannot remove or renumber existing dictionary codes")

    d_model = old_embedding.d_model
    if old_output.kind_head.in_features != d_model:
        raise ValueError("embedding and output hidden dimensions differ")
    new_embedding = FixedWidthCodeEmbedding(new_codes, d_model).to(
        device=old_embedding.dictionary_embedding.weight.device,
        dtype=old_embedding.dictionary_embedding.weight.dtype,
    )
    new_output = FixedWidthCodeOutputHead(new_codes, d_model).to(
        device=old_output.kind_head.weight.device,
        dtype=old_output.kind_head.weight.dtype,
    )

    with torch.no_grad():
        old_pos = {code: index for index, code in enumerate(old_codes)}
        for new_index, code in enumerate(new_codes):
            if code in old_pos:
                new_embedding.dictionary_embedding.weight[new_index].copy_(
                    old_embedding.dictionary_embedding.weight[old_pos[code]]
                )
                new_output.dictionary_head.weight[new_index].copy_(
                    old_output.dictionary_head.weight[old_pos[code]]
                )
                new_output.dictionary_head.bias[new_index].copy_(
                    old_output.dictionary_head.bias[old_pos[code]]
                )
        for name in (
            "special_embedding", "unicode_high_embedding",
            "unicode_mid_embedding", "unicode_low_embedding",
        ):
            getattr(new_embedding, name).load_state_dict(getattr(old_embedding, name).state_dict())
        for name in (
            "kind_head", "special_head", "unicode_high_head",
            "unicode_mid_head", "unicode_low_head",
        ):
            getattr(new_output, name).load_state_dict(getattr(old_output, name).state_dict())
        # Preserve the parent's output support: newly registered rows are
        # present but masked until an explicit activation decision.
        new_output.set_active_dictionary_codes(old_codes)

    return new_embedding, new_output, {
        "old_dictionary_size": len(old_codes),
        "new_dictionary_size": len(new_codes),
        "added_dictionary_codes": [code for code in new_codes if code not in old_pos],
        "preserved_existing_codes": len(old_codes),
        "optimizer_state_migrated": False,
    }
