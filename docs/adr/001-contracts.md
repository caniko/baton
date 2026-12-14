# 1. Keep immutable project revisions in PostgreSQL

The handoff domain schema defines exchange semantics, not SQL rows or mutation DTOs. Use strict Pydantic commands and FastAPI OpenAPI for the local client. Persist versioned JCS payloads with independent SHA-256 digests and update the project head under a row lock. Keep jobs, attempts, events, reservations and mutation receipts separate so progress cannot change an approved digest. This avoids replaying events to rebuild an editable strip. Preserve immutable blobs outside the database. Test exchange examples separately from application behavior.

The pilot runs native binaries on one Linux host. No container, remote store, provider, or downloaded model is implied. Fail closed on unqualified recipes. A pinned SDK readback is not a Resolve compatibility claim.
