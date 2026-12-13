# Three-way experiment data protocol

The new `adgi.experiment_protocol` module validates disjoint TRAIN, VALIDATION, and SEALED_TEST observation IDs; hashes the canonical content of each partition; freezes candidate/configuration/code digests; and permits a single local unseal-record creation using exclusive file creation. Any partition mutation after freeze blocks unsealing. This provides tamper-evident local bookkeeping, not independent custody, secrecy, or cryptographic blinding. The output explicitly remains `NOT_INDEPENDENTLY_BLINDED` unless a genuinely separate custodian is used.
