import hashlib
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from adgi.checkpoint_store import (
    CheckpointStore,
    CheckpointStoreError,
    IdempotencyConflict,
    LeaseConflict,
    ParentConflict,
    StaleFence,
)


class CheckpointStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.now = [1000.0]
        self.store = CheckpointStore(
            self.temporary.name, clock=lambda: self.now[0],
        )

    def tearDown(self):
        self.temporary.cleanup()

    def lease(self, owner="worker-a", seconds=30):
        return self.store.acquire_lease(
            "training-session-1", owner, lease_seconds=seconds,
        )

    def commit(self, lease, *, payload=b"checkpoint-one", generation=0,
               parent=None, key="commit-1", metadata=None):
        return self.store.commit_checkpoint(
            "training-session-1", lease["owner"], lease["fencing_token"],
            expected_generation=generation,
            expected_parent_digest=parent,
            idempotency_key=key,
            payload=payload,
            metadata=metadata or {"model": "native-transformer"},
        )

    def test_commit_publishes_verified_immutable_object_and_manifest(self):
        lease = self.lease()
        result = self.commit(lease)
        self.assertEqual(result["generation"], 1)
        self.assertEqual(result["manifest"]["schema"], "adgi-checkpoint-manifest-v2")
        self.assertEqual(result["manifest"]["payload_size"], len(b"checkpoint-one"))
        self.assertEqual(
            self.store.read_object(
                result["object_digest"],
                expected_size=result["manifest"]["payload_size"],
            ),
            b"checkpoint-one",
        )
        self.assertEqual(
            self.store.get_head("training-session-1")["payload"],
            b"checkpoint-one",
        )

    def test_idempotent_retry_returns_original_commit_without_advancing_generation(self):
        lease = self.lease()
        first = self.commit(lease)
        retry = self.commit(lease)
        self.assertFalse(first["replayed"])
        self.assertTrue(retry["replayed"])
        self.assertEqual(retry["object_digest"], first["object_digest"])
        self.assertEqual(retry["generation"], 1)
        self.assertEqual(self.store.get_head("training-session-1")["generation"], 1)

    def test_head_read_rejects_session_digest_mismatch(self):
        lease = self.lease()
        self.commit(lease, key="head-digest-mismatch")
        connection = self.store._connect()
        try:
            connection.execute(
                "UPDATE sessions SET head_digest=? WHERE session_id=?",
                ("0" * 64, "training-session-1"),
            )
            connection.commit()
        finally:
            connection.close()
        with self.assertRaisesRegex(CheckpointStoreError, "head digest"):
            self.store.get_head_metadata("training-session-1")
        with self.assertRaisesRegex(CheckpointStoreError, "head digest"):
            self.store.get_head("training-session-1")


    def test_copy_head_to_file_streams_and_verifies_payload(self):
        lease = self.lease()
        committed = self.commit(lease, payload=b"large-ish-checkpoint-payload", key="stream-copy")
        destination = Path(self.temporary.name) / "restored.pt"
        copied = self.store.copy_head_to_file("training-session-1", destination)
        self.assertEqual(copied["object_digest"], committed["object_digest"])
        self.assertEqual(copied["manifest"]["payload_size"], destination.stat().st_size)
        self.assertEqual(destination.read_bytes(), b"large-ish-checkpoint-payload")
        self.assertNotIn("payload", copied)

    def test_copy_head_to_existing_destination_does_not_delete_user_file(self):
        lease = self.lease()
        self.commit(lease, payload=b"checkpoint", key="existing-target")
        destination = Path(self.temporary.name) / "keep-me.bin"
        destination.write_bytes(b"pre-existing-user-data")
        with self.assertRaises(FileExistsError):
            self.store.copy_head_to_file("training-session-1", destination)
        self.assertEqual(destination.read_bytes(), b"pre-existing-user-data")

    def test_get_head_metadata_does_not_load_checkpoint_payload(self):
        lease = self.lease()
        committed = self.commit(lease, key="head-metadata")
        with mock.patch.object(
            self.store, "read_object",
            side_effect=AssertionError("metadata lookup must not load object bytes"),
        ):
            head = self.store.get_head_metadata("training-session-1")
        self.assertEqual(head["object_digest"], committed["object_digest"])
        self.assertEqual(head["generation"], 1)
        self.assertNotIn("payload", head)
        self.assertEqual(
            head["manifest"]["payload_sha256"], committed["object_digest"]
        )

    def test_get_commit_returns_idempotency_record_without_loading_payload(self):
        lease = self.lease()
        committed = self.commit(lease, key="lookup-commit")
        found = self.store.get_commit("training-session-1", "lookup-commit")
        self.assertIsNotNone(found)
        self.assertEqual(found["object_digest"], committed["object_digest"])
        self.assertEqual(found["generation"], 1)
        self.assertTrue(found["replayed"])
        self.assertIsNone(self.store.get_commit("training-session-1", "missing-key"))

    def test_idempotency_key_cannot_be_reused_for_different_payload(self):
        lease = self.lease()
        self.commit(lease)
        with self.assertRaises(IdempotencyConflict):
            self.commit(lease, payload=b"different-checkpoint")

    def test_idempotent_retry_returns_original_after_lease_expiry(self):
        lease = self.lease(seconds=5)
        first = self.commit(lease)
        self.now[0] += 10
        retry = self.commit(lease)
        self.assertTrue(retry["replayed"])
        self.assertEqual(retry["object_digest"], first["object_digest"])
        self.assertEqual(self.store.get_head("training-session-1")["generation"], 1)

    def test_committed_head_survives_store_reopen(self):
        lease = self.lease()
        first = self.commit(lease)
        reopened = CheckpointStore(
            self.temporary.name, clock=lambda: self.now[0],
        )
        restored = reopened.get_head("training-session-1")
        self.assertEqual(restored["object_digest"], first["object_digest"])
        self.assertEqual(restored["payload"], b"checkpoint-one")

    def test_active_lease_excludes_other_owner(self):
        self.lease()
        with self.assertRaises(LeaseConflict):
            self.lease(owner="worker-b")

    def test_active_lease_cannot_be_reacquired_with_same_owner_and_fence(self):
        first = self.lease(owner="worker-a")
        with self.assertRaises(LeaseConflict):
            self.lease(owner="worker-a", seconds=60)
        # The original fencing identity remains the only valid lease.
        result = self.commit(first, key="original-owner-commit")
        self.assertEqual(result["generation"], 1)

    def test_expired_lease_increments_fence_and_rejects_stale_writer(self):
        first = self.lease(seconds=5)
        self.now[0] += 6
        second = self.lease(owner="worker-b")
        self.assertEqual(second["fencing_token"], first["fencing_token"] + 1)
        with self.assertRaises(StaleFence):
            self.commit(first, key="stale-commit")
        self.assertIsNone(self.store.get_head("training-session-1"))
        accepted = self.commit(second, key="current-commit")
        self.assertEqual(accepted["generation"], 1)

    def test_parent_generation_compare_and_swap_rejects_stale_parent(self):
        lease = self.lease()
        first = self.commit(lease)
        with self.assertRaises(ParentConflict):
            self.commit(
                lease, payload=b"checkpoint-two", generation=1,
                parent=None, key="stale-parent",
            )
        head = self.store.get_head("training-session-1")
        self.assertEqual(head["generation"], 1)
        self.assertEqual(head["object_digest"], first["object_digest"])

    def test_lease_expiring_after_object_fsync_cannot_advance_committed_head(self):
        lease = self.lease(seconds=5)
        publish = self.store._publish_object

        def publish_then_expire(payload):
            result = publish(payload)
            self.now[0] += 6
            return result

        self.store._publish_object = publish_then_expire
        with self.assertRaises(StaleFence):
            self.commit(lease, key="expires-during-publish")
        self.assertIsNone(self.store.get_head("training-session-1"))
        self.assertEqual(
            self.store.read_object(
                hashlib.sha256(b"checkpoint-one").hexdigest()
            ),
            b"checkpoint-one",
        )

    def test_corrupt_or_truncated_object_is_rejected_on_read(self):
        lease = self.lease()
        result = self.commit(lease)
        path = self.store._object_path(result["object_digest"])
        path.chmod(0o600)
        path.write_bytes(b"truncated")
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            self.store.read_object(result["object_digest"])

    def test_noncanonical_metadata_is_rejected_before_publication(self):
        lease = self.lease()
        with self.assertRaises(TypeError):
            self.commit(lease, metadata={"invalid": float("nan")})
        self.assertIsNone(self.store.get_head("training-session-1"))

    def test_lease_renewal_and_release_preserve_fencing_identity(self):
        lease = self.lease(seconds=5)
        renewed = self.store.renew_lease(
            lease["session_id"], lease["owner"], lease["fencing_token"],
            lease_seconds=10,
        )
        self.assertEqual(renewed, self.now[0] + 10)
        self.store.release_lease(
            lease["session_id"], lease["owner"], lease["fencing_token"],
        )
        next_lease = self.lease(owner="worker-b")
        self.assertEqual(next_lease["fencing_token"], lease["fencing_token"] + 1)


if __name__ == "__main__":
    unittest.main()
