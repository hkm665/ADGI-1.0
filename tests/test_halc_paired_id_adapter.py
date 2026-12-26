import unittest

from adgi.halc import (
    BASE_VOCAB_SIZE,
    DictionaryEntry,
    HALCPairedTokenIDAdapter,
    HALCTokenizer,
)


def build_pair_maps(local: HALCTokenizer, union: HALCTokenizer) -> dict:
    model_by_surface = {
        entry.surface: BASE_VOCAB_SIZE + index
        for index, entry in enumerate(union.entries)
    }
    forward = {str(token_id): token_id for token_id in range(BASE_VOCAB_SIZE)}
    forward.update({
        str(BASE_VOCAB_SIZE + index): model_by_surface[entry.surface]
        for index, entry in enumerate(local.entries)
    })
    reverse = {
        str(model_id): int(local_id)
        for local_id, model_id in forward.items()
    }
    active = set(forward.values())
    reserved = sorted(
        set(range(BASE_VOCAB_SIZE, union.vocab_size)) - active
    )
    return {
        "schema": HALCPairedTokenIDAdapter.MAP_SCHEMA,
        "base_vocab_size": BASE_VOCAB_SIZE,
        "model_vocab_size": union.vocab_size,
        "local_token_id_to_model_token_id": forward,
        "model_token_id_to_local_token_id": reverse,
        "model_token_id_by_surface": model_by_surface,
        "reserved_token_ids": reserved,
    }


class HALCPairedTokenIDAdapterTests(unittest.TestCase):
    def setUp(self):
        components = [
            DictionaryEntry("经理", "word", 4, "zh"),
            DictionaryEntry("总监", "word", 4, "zh"),
            DictionaryEntry("审批", "word", 8, "zh"),
        ]
        self.selective = HALCTokenizer(
            components + [DictionaryEntry("经理审批", "phrase", 3, "zh")]
        )
        self.all_whole = HALCTokenizer(
            components + [
                DictionaryEntry("经理审批", "phrase", 3, "zh"),
                DictionaryEntry("总监审批", "phrase", 2, "zh"),
            ]
        )
        self.selective_map = build_pair_maps(self.selective, self.all_whole)
        self.all_whole_map = build_pair_maps(self.all_whole, self.all_whole)
        self.selective_adapter = HALCPairedTokenIDAdapter(
            self.selective, self.selective_map
        )
        self.all_whole_adapter = HALCPairedTokenIDAdapter(
            self.all_whole, self.all_whole_map
        )

    def test_shared_component_ids_are_identical_across_arms(self):
        for surface in ("经理", "总监", "审批"):
            selective_id = self.selective_adapter.encode(
                surface, add_bos=False
            )[0]
            all_whole_id = self.all_whole_adapter.encode(
                surface, add_bos=False
            )[0]
            self.assertEqual(selective_id, all_whole_id)

    def test_selective_reserved_phrase_slot_does_not_shift_shared_rows(self):
        omitted_phrase_id = self.selective_map["model_token_id_by_surface"]["总监审批"]
        self.assertEqual(self.selective_adapter.reserved_token_ids, (omitted_phrase_id,))
        with self.assertRaisesRegex(ValueError, "reserved model token ID"):
            self.selective_adapter.decode([omitted_phrase_id])

        selective_ids = self.selective_adapter.encode("总监审批", add_bos=False)
        all_whole_ids = self.all_whole_adapter.encode("总监审批", add_bos=False)
        self.assertEqual(len(selective_ids), 2)
        self.assertEqual(len(all_whole_ids), 1)
        self.assertEqual(self.selective_adapter.decode(selective_ids), "总监审批")
        self.assertEqual(self.all_whole_adapter.decode(all_whole_ids), "总监审批")

    def test_byte_fallback_ids_remain_identity_mapped(self):
        text = "未知🙂"
        model_ids = self.selective_adapter.encode(text, add_bos=False)
        local_ids = self.selective.encode(text, add_bos=False)
        self.assertEqual(model_ids, local_ids)
        self.assertEqual(self.selective_adapter.decode(model_ids), text)

    def test_metadata_binds_local_dictionary_and_paired_mapping(self):
        metadata = self.selective_adapter.to_metadata()
        self.assertEqual(metadata["vocab_size"], self.all_whole.vocab_size)
        self.assertEqual(
            metadata["paired_model_id_map"],
            self.selective_map,
        )
        self.assertEqual(
            metadata["local_tokenizer"]["dictionary_sha256"],
            self.selective.dictionary_sha256,
        )

    def test_rejects_inconsistent_or_incomplete_mappings(self):
        broken = dict(self.selective_map)
        broken["model_token_id_to_local_token_id"] = {}
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            HALCPairedTokenIDAdapter(self.selective, broken)

        broken = dict(self.selective_map)
        broken["reserved_token_ids"] = []
        with self.assertRaisesRegex(ValueError, "exactly cover"):
            HALCPairedTokenIDAdapter(self.selective, broken)

        broken = dict(self.selective_map)
        broken["local_token_id_to_model_token_id"] = dict(
            broken["local_token_id_to_model_token_id"]
        )
        broken["local_token_id_to_model_token_id"].pop(str(BASE_VOCAB_SIZE))
        with self.assertRaisesRegex(ValueError, "cover every local"):
            HALCPairedTokenIDAdapter(self.selective, broken)


if __name__ == "__main__":
    unittest.main()
