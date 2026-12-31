"""Tests for append-only dynamic-capacity growth manifests."""
import copy
import unittest

from adgi.experimental_capacity_manifest import (
    append_capacity_growth_event,
    canonical_json,
    create_capacity_growth_manifest,
    event_digest,
    validate_capacity_growth_manifest,
)


class CapacityGrowthManifestTests(unittest.TestCase):
    def setUp(self):
        self.initial = create_capacity_growth_manifest(32, [8, 16, 24, 32])

    def test_empty_manifest_is_valid_and_canonical(self):
        restored = validate_capacity_growth_manifest(self.initial)
        self.assertEqual(canonical_json(restored), canonical_json(self.initial))
        self.assertIsNone(restored["head_event_sha256"])

    def test_single_growth_event_uses_append_only_coordinate_ids(self):
        grown = append_capacity_growth_event(self.initial, 40)
        event = grown["events"][0]
        self.assertEqual(event["added_coordinates"], list(range(32, 40)))
        self.assertEqual(grown["capacity_levels"], [8, 16, 24, 32, 40])
        self.assertEqual(grown["head_event_sha256"], event["event_sha256"])
        self.assertEqual(validate_capacity_growth_manifest(grown), grown)

    def test_multiple_events_form_contiguous_width_and_hash_chain(self):
        once = append_capacity_growth_event(self.initial, 40)
        twice = append_capacity_growth_event(once, 48)
        first, second = twice["events"]
        self.assertEqual((first["sequence"], second["sequence"]), (0, 1))
        self.assertEqual(second["from_width"], first["to_width"])
        self.assertEqual(second["previous_event_sha256"], first["event_sha256"])
        self.assertEqual(twice["head_event_sha256"], second["event_sha256"])

    def test_rejects_reordered_or_missing_coordinate_ids(self):
        grown = append_capacity_growth_event(self.initial, 40)
        for coordinates in ([33, 32, 34, 35, 36, 37, 38, 39], list(range(32, 39))):
            damaged = copy.deepcopy(grown)
            damaged["events"][0]["added_coordinates"] = coordinates
            with self.assertRaises(ValueError):
                validate_capacity_growth_manifest(damaged)

    def test_rejects_tampered_digest_and_broken_parent_link(self):
        once = append_capacity_growth_event(self.initial, 40)
        twice = append_capacity_growth_event(once, 48)
        tampered = copy.deepcopy(twice)
        tampered["events"][0]["to_width"] = 41
        with self.assertRaises(ValueError):
            validate_capacity_growth_manifest(tampered)
        broken = copy.deepcopy(twice)
        broken["events"][1]["previous_event_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_capacity_growth_manifest(broken)

    def test_rejects_invalid_ewc_policy_and_capacity_levels(self):
        grown = append_capacity_growth_event(self.initial, 40)
        bad_policy = copy.deepcopy(grown)
        bad_policy["events"][0]["ewc_policy"] = "migrate_silently"
        with self.assertRaises(ValueError):
            validate_capacity_growth_manifest(bad_policy)
        for levels in ([8, 8, 16], [16, 8], [8, 16, 24, 41]):
            bad_levels = copy.deepcopy(grown)
            bad_levels["capacity_levels"] = levels
            with self.assertRaises(ValueError):
                validate_capacity_growth_manifest(bad_levels)

    def test_rejects_width_discontinuity_and_unknown_schema(self):
        grown = append_capacity_growth_event(self.initial, 40)
        bad_width = copy.deepcopy(grown)
        bad_width["current_width"] = 41
        with self.assertRaises(ValueError):
            validate_capacity_growth_manifest(bad_width)
        bad_schema = copy.deepcopy(self.initial)
        bad_schema["schema"] = "future-unknown"
        with self.assertRaises(ValueError):
            validate_capacity_growth_manifest(bad_schema)


    def test_rejects_non_integer_sequence_and_boolean_coordinate_ids(self):
        grown = append_capacity_growth_event(self.initial, 40)
        bad_sequence = copy.deepcopy(grown)
        bad_sequence["events"][0]["sequence"] = 0.0
        bad_sequence["events"][0]["event_sha256"] = event_digest(bad_sequence["events"][0])
        bad_sequence["head_event_sha256"] = bad_sequence["events"][0]["event_sha256"]
        with self.assertRaises(ValueError):
            validate_capacity_growth_manifest(bad_sequence)

        one = create_capacity_growth_manifest(1, [1])
        two = append_capacity_growth_event(one, 2)
        bad_coordinates = copy.deepcopy(two)
        bad_coordinates["events"][0]["added_coordinates"] = [True]
        bad_coordinates["events"][0]["event_sha256"] = event_digest(
            bad_coordinates["events"][0]
        )
        bad_coordinates["head_event_sha256"] = bad_coordinates["events"][0]["event_sha256"]
        with self.assertRaises(ValueError):
            validate_capacity_growth_manifest(bad_coordinates)


    def test_append_rejects_unsorted_duplicate_and_boolean_capacity_levels(self):
        for levels in ([8, 16, 16, 32], [16, 8, 24, 32], [8, 16, True, 32]):
            with self.assertRaises(ValueError):
                append_capacity_growth_event(
                    self.initial, 40, capacity_levels=levels
                )


    def test_largest_capacity_level_must_equal_current_width(self):
        invalid_initial = copy.deepcopy(self.initial)
        invalid_initial["capacity_levels"] = [8, 16, 24]
        with self.assertRaises(ValueError):
            validate_capacity_growth_manifest(invalid_initial)


    def test_ewc_active_growth_rejected_without_changing_input(self):
        before = canonical_json(self.initial)
        with self.assertRaises(ValueError):
            append_capacity_growth_event(self.initial, 40, ewc_active=True)
        self.assertEqual(canonical_json(self.initial), before)


if __name__ == "__main__":
    unittest.main()
