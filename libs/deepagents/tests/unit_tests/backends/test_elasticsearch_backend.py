"""Unit tests for `ElasticsearchBackend`.

The tests use a hand-built `_FakeEsClient` (and `_FakeAsyncEsClient`) that
implements the subset of the Elasticsearch / AsyncElasticsearch surface
that the backend touches. No real Elasticsearch instance, network, or
even the `elasticsearch` Python package is required.

The fake client maintains an in-memory dict keyed by `(index, doc_id)`
and honours `op_type="create"` (raises a ConflictError-shaped exception
on duplicates) and `if_seq_no`/`if_primary_term` (raises on mismatch).
This is enough to exercise the optimistic-concurrency edit path without
spinning up a real cluster.
"""

from __future__ import annotations

from typing import Any

import pytest

from deepagents.backends.elasticsearch import (
    DEFAULT_INDEX,
    INDEX_MAPPING,
    ElasticsearchBackend,
    _document_id,
    _normalize_path,
    _parent_of,
)
from deepagents.backends.protocol import (
    EditResult,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)

# ---------------------------------------------------------------------------
# Hand-built fake Elasticsearch client
# ---------------------------------------------------------------------------


class _FakeNotFoundError(Exception):
    """Stands in for `elasticsearch.NotFoundError`."""


class _FakeConflictError(Exception):
    """Stands in for `elasticsearch.ConflictError`."""


class _FakeIndices:
    def __init__(self, parent: _FakeEsClient) -> None:
        self._parent = parent

    def exists(self, *, index: str) -> bool:
        return index in self._parent.created_indices

    def create(self, *, index: str, mappings: dict[str, Any]) -> dict[str, Any]:
        self._parent.created_indices[index] = mappings
        return {"acknowledged": True}


class _FakeEsClient:
    """Just enough of an Elasticsearch client to back the test suite."""

    def __init__(self) -> None:
        # doc_store maps (index, doc_id) -> {"_source": dict, "_seq_no": int, "_primary_term": int}
        self.doc_store: dict[tuple[str, str], dict[str, Any]] = {}
        self.created_indices: dict[str, dict[str, Any]] = {}
        self._seq_no_counter = 0
        self.indices = _FakeIndices(self)
        # Hook the exception classes onto the instance to mirror how the
        # backend's `_not_found_exception()` / `_conflict_exception()`
        # helpers find them via the `elasticsearch` package. Tests
        # monkeypatch those helpers to return these.
        self.NotFoundError = _FakeNotFoundError
        self.ConflictError = _FakeConflictError

    # --- API used by the backend ---

    def index(
        self,
        *,
        index: str,
        id: str,  # noqa: A002
        document: dict[str, Any],
        op_type: str | None = None,
        refresh: Any = None,  # noqa: ANN401 — opaque ES refresh parameter
        if_seq_no: int | None = None,
        if_primary_term: int | None = None,
    ) -> dict[str, Any]:
        key = (index, id)
        existing = self.doc_store.get(key)
        if op_type == "create" and existing is not None:
            msg = f"document already exists: {id}"
            raise _FakeConflictError(msg)
        if if_seq_no is not None:
            if existing is None:
                msg = "optimistic concurrency check on missing doc"
                raise _FakeConflictError(msg)
            if existing["_seq_no"] != if_seq_no or existing["_primary_term"] != if_primary_term:
                msg = "seq_no/primary_term mismatch"
                raise _FakeConflictError(msg)
        self._seq_no_counter += 1
        self.doc_store[key] = {
            "_source": dict(document),
            "_seq_no": self._seq_no_counter,
            "_primary_term": 1,
        }
        return {"result": "created" if existing is None else "updated"}

    def get(self, *, index: str, id: str) -> dict[str, Any]:  # noqa: A002
        key = (index, id)
        entry = self.doc_store.get(key)
        if entry is None:
            msg = f"missing: {id}"
            raise _FakeNotFoundError(msg)
        return {
            "found": True,
            "_source": entry["_source"],
            "_seq_no": entry["_seq_no"],
            "_primary_term": entry["_primary_term"],
        }

    def search(
        self,
        *,
        index: str,
        query: dict[str, Any],
        size: int,
        seq_no_primary_term: bool = False,
    ) -> dict[str, Any]:
        # Pull `must` clauses, match on namespace.
        must = query.get("bool", {}).get("must", [])
        wanted_namespace = None
        for clause in must:
            term = clause.get("term", {})
            if "namespace" in term:
                wanted_namespace = term["namespace"]
                break
        hits = []
        for (doc_index, doc_id), entry in self.doc_store.items():
            if doc_index != index:
                continue
            source = entry["_source"]
            if wanted_namespace is not None and source.get("namespace") != wanted_namespace:
                continue
            hits.append(
                {
                    "_id": doc_id,
                    "_source": source,
                    "_seq_no": entry["_seq_no"],
                    "_primary_term": entry["_primary_term"],
                }
            )
            if len(hits) >= size:
                break
        return {"hits": {"hits": hits, "total": {"value": len(hits)}}}


class _FakeAsyncIndices:
    def __init__(self, parent: _FakeAsyncEsClient) -> None:
        self._parent = parent

    async def exists(self, *, index: str) -> bool:
        return self._parent.sync.indices.exists(index=index)

    async def create(self, *, index: str, mappings: dict[str, Any]) -> dict[str, Any]:
        return self._parent.sync.indices.create(index=index, mappings=mappings)


class _FakeAsyncEsClient:
    """Async wrapper that delegates to a shared `_FakeEsClient`."""

    def __init__(self, sync: _FakeEsClient | None = None) -> None:
        self.sync = sync or _FakeEsClient()
        self.indices = _FakeAsyncIndices(self)

    async def index(self, **kwargs: Any) -> dict[str, Any]:
        return self.sync.index(**kwargs)

    async def get(self, **kwargs: Any) -> dict[str, Any]:
        return self.sync.get(**kwargs)

    async def search(self, **kwargs: Any) -> dict[str, Any]:
        return self.sync.search(**kwargs)


@pytest.fixture
def fake_es(monkeypatch: pytest.MonkeyPatch) -> _FakeEsClient:
    """Sync fake client + patched exception lookups."""
    client = _FakeEsClient()
    monkeypatch.setattr(
        "deepagents.backends.elasticsearch._not_found_exception",
        lambda: _FakeNotFoundError,
    )
    monkeypatch.setattr(
        "deepagents.backends.elasticsearch._conflict_exception",
        lambda: _FakeConflictError,
    )
    return client


@pytest.fixture
def fake_async_es(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_FakeAsyncEsClient, _FakeEsClient]:
    """Async fake client + the shared sync state behind it."""
    sync = _FakeEsClient()
    async_client = _FakeAsyncEsClient(sync=sync)
    monkeypatch.setattr(
        "deepagents.backends.elasticsearch._not_found_exception",
        lambda: _FakeNotFoundError,
    )
    monkeypatch.setattr(
        "deepagents.backends.elasticsearch._conflict_exception",
        lambda: _FakeConflictError,
    )
    return async_client, sync


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestPathHelpers:
    def test_normalize_collapses_double_slashes(self) -> None:
        assert _normalize_path("/foo//bar///baz") == "/foo/bar/baz"

    def test_normalize_strips_trailing_slash(self) -> None:
        assert _normalize_path("/foo/bar/") == "/foo/bar"
        # ...but never strips a lone root.
        assert _normalize_path("/") == "/"

    def test_normalize_empty_path_becomes_root(self) -> None:
        assert _normalize_path("") == "/"

    def test_parent_of_top_level_file_is_root(self) -> None:
        assert _parent_of("/file.txt") == "/"

    def test_parent_of_nested_file(self) -> None:
        assert _parent_of("/a/b/c.txt") == "/a/b"

    def test_parent_of_root_is_root(self) -> None:
        assert _parent_of("/") == "/"

    def test_document_id_is_namespace_scoped(self) -> None:
        a = _document_id("tenant-a", "/x.txt")
        b = _document_id("tenant-b", "/x.txt")
        assert a != b
        assert len(a) == 64  # sha256 hex

    def test_index_mapping_minimum_fields(self) -> None:
        props = INDEX_MAPPING["properties"]
        # Anything reading or filtering files depends on these fields.
        for required in ("namespace", "path", "parent_path", "content", "encoding"):
            assert required in props


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------


class TestConstructor:
    def test_requires_at_least_one_client(self) -> None:
        with pytest.raises(ValueError, match="requires at least one"):
            ElasticsearchBackend()

    def test_default_index_used_when_not_specified(self, fake_es: _FakeEsClient) -> None:
        be = ElasticsearchBackend(client=fake_es)
        assert be._index == DEFAULT_INDEX  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Sync CRUD round-trip
# ---------------------------------------------------------------------------


class TestSyncCrud:
    def test_write_then_read(self, fake_es: _FakeEsClient) -> None:
        be = ElasticsearchBackend(client=fake_es, namespace="t1")
        result = be.write("/docs/readme.md", "hello es")
        assert isinstance(result, WriteResult)
        assert result.error is None
        assert result.path == "/docs/readme.md"

        read = be.read("/docs/readme.md")
        assert isinstance(read, ReadResult)
        assert read.error is None
        assert read.file_data is not None
        assert "hello es" in read.file_data["content"]

    def test_write_creates_index_with_mapping(self, fake_es: _FakeEsClient) -> None:
        be = ElasticsearchBackend(client=fake_es, namespace="t1", index="my-index")
        be.write("/a.txt", "x")
        # The fake records `indices.create` calls — confirm our mapping
        # was the one applied.
        assert "my-index" in fake_es.created_indices
        assert fake_es.created_indices["my-index"]["properties"]["path"]["type"] == "keyword"

    def test_write_rejects_existing_file(self, fake_es: _FakeEsClient) -> None:
        be = ElasticsearchBackend(client=fake_es, namespace="t1")
        first = be.write("/a.txt", "1")
        assert first.error is None
        second = be.write("/a.txt", "2")
        assert second.error is not None
        assert "already exists" in second.error
        # Original content preserved (op_type=create rejected the second write).
        read = be.read("/a.txt")
        assert read.file_data is not None
        assert read.file_data["content"] == "1"

    def test_read_missing_file_returns_error_not_exception(self, fake_es: _FakeEsClient) -> None:
        be = ElasticsearchBackend(client=fake_es, namespace="t1")
        result = be.read("/never-written.txt")
        assert result.error is not None
        assert "not found" in result.error.lower()
        assert result.file_data is None

    def test_namespaces_isolated(self, fake_es: _FakeEsClient) -> None:
        be_a = ElasticsearchBackend(client=fake_es, namespace="tenant-a")
        be_b = ElasticsearchBackend(client=fake_es, namespace="tenant-b")
        be_a.write("/secret.txt", "tenant-a secret")
        be_b.write("/secret.txt", "tenant-b secret")
        # Same path, two namespaces, two stored documents.
        assert be_a.read("/secret.txt").file_data["content"] == "tenant-a secret"  # type: ignore[index]
        assert be_b.read("/secret.txt").file_data["content"] == "tenant-b secret"  # type: ignore[index]

    def test_edit_replaces_content_and_reports_occurrences(self, fake_es: _FakeEsClient) -> None:
        be = ElasticsearchBackend(client=fake_es, namespace="t1")
        be.write("/notes.txt", "old line one\nold line two\n")
        result = be.edit("/notes.txt", "old", "new", replace_all=True)
        assert isinstance(result, EditResult)
        assert result.error is None
        assert result.occurrences == 2
        read = be.read("/notes.txt")
        assert "new line one" in read.file_data["content"]  # type: ignore[index]
        assert "old line" not in read.file_data["content"]  # type: ignore[index]

    def test_edit_missing_file(self, fake_es: _FakeEsClient) -> None:
        be = ElasticsearchBackend(client=fake_es, namespace="t1")
        result = be.edit("/missing.txt", "x", "y")
        assert result.error is not None
        assert "not found" in result.error.lower()

    def test_edit_optimistic_concurrency_conflict(self, fake_es: _FakeEsClient) -> None:
        """If another writer races us, the edit raises a ConflictError.

        Real users rarely see this because the backend reads then writes
        in the same logical step, but the test pins the contract so future
        refactors don't silently regress to last-writer-wins.
        """
        be = ElasticsearchBackend(client=fake_es, namespace="t1")
        be.write("/race.txt", "v0")
        # Simulate a competing writer that bumps the seq_no in between
        # the backend's read and write inside `edit`.
        original_index_method = fake_es.index
        race_done = {"flag": False}

        def racy_index(**kwargs: Any) -> dict[str, Any]:
            if not race_done["flag"] and "if_seq_no" in kwargs:
                # Sneak in a competing write right before the optimistic
                # check fires — that bumps seq_no past what the backend saw.
                race_done["flag"] = True
                fake_es.doc_store[(kwargs["index"], kwargs["id"])]["_seq_no"] += 99
            return original_index_method(**kwargs)

        fake_es.index = racy_index  # type: ignore[method-assign]
        with pytest.raises(_FakeConflictError):
            be.edit("/race.txt", "v0", "v1")


# ---------------------------------------------------------------------------
# ls / glob / grep
# ---------------------------------------------------------------------------


class TestListingAndSearch:
    @pytest.fixture
    def populated(self, fake_es: _FakeEsClient) -> ElasticsearchBackend:
        be = ElasticsearchBackend(client=fake_es, namespace="t1")
        be.write("/notes/today.md", "stand-up notes for TODO project alpha")
        be.write("/notes/yesterday.md", "yesterday's notes mention TODO")
        be.write("/docs/readme.md", "Project README — no todos here")
        be.write("/docs/archive/old.md", "old archive, no todos")
        return be

    def test_ls_returns_files_and_immediate_subdirs(self, populated: ElasticsearchBackend) -> None:
        result = populated.ls("/")
        assert isinstance(result, LsResult)
        paths = [entry["path"] for entry in (result.entries or [])]
        # Top-level lists ONLY the two immediate subdirs, no files at root.
        assert "/notes/" in paths
        assert "/docs/" in paths
        # Top-level shouldn't surface nested file paths.
        for p in paths:
            assert not p.endswith(".md")

    def test_ls_returns_files_in_subdir(self, populated: ElasticsearchBackend) -> None:
        result = populated.ls("/notes/")
        paths = [entry["path"] for entry in (result.entries or [])]
        assert "/notes/today.md" in paths
        assert "/notes/yesterday.md" in paths
        # Files outside this directory are NOT included.
        assert "/docs/readme.md" not in paths

    def test_ls_exposes_size_and_modified_at(self, populated: ElasticsearchBackend) -> None:
        result = populated.ls("/notes/")
        assert result.entries is not None
        for entry in result.entries:
            if entry["path"] == "/notes/today.md":
                assert entry["size"] > 0
                assert entry["modified_at"]  # non-empty ISO timestamp
                break
        else:
            pytest.fail("Expected /notes/today.md in entries")

    def test_grep_finds_literal_pattern(self, populated: ElasticsearchBackend) -> None:
        result = populated.grep("TODO")
        assert isinstance(result, GrepResult)
        assert result.matches is not None
        match_paths = {m["path"] for m in result.matches}
        assert "/notes/today.md" in match_paths
        assert "/notes/yesterday.md" in match_paths
        # README mentions "todos" lowercase only; literal "TODO" must NOT match.
        assert "/docs/readme.md" not in match_paths

    def test_grep_respects_path_scope(self, populated: ElasticsearchBackend) -> None:
        result = populated.grep("todo", path="/notes")
        assert result.matches is not None
        # Even though /docs/readme.md mentions "todos", path-scoping
        # restricts results to /notes.
        match_paths = {m["path"] for m in (result.matches or [])}
        assert all(p.startswith("/notes/") for p in match_paths)

    def test_glob_simple_pattern(self, populated: ElasticsearchBackend) -> None:
        result = populated.glob("**/*.md", path="/")
        assert isinstance(result, GlobResult)
        match_paths = {m["path"] for m in (result.matches or [])}
        # All four are .md files.
        assert match_paths == {
            "/notes/today.md",
            "/notes/yesterday.md",
            "/docs/readme.md",
            "/docs/archive/old.md",
        }


# ---------------------------------------------------------------------------
# Section: binary and text upload/download round-trips
# ---------------------------------------------------------------------------


class TestUploadDownload:
    def test_upload_text_then_download(self, fake_es: _FakeEsClient) -> None:
        be = ElasticsearchBackend(client=fake_es, namespace="t1")
        responses = be.upload_files(
            [
                ("/a.txt", b"plain utf-8 text"),
                ("/b.txt", b"second file"),
            ]
        )
        assert [r.error for r in responses] == [None, None]
        downloaded = be.download_files(["/a.txt", "/b.txt", "/missing"])
        assert downloaded[0].content == b"plain utf-8 text"
        assert downloaded[1].content == b"second file"
        assert downloaded[2].error == "file_not_found"

    def test_upload_binary_round_trips(self, fake_es: _FakeEsClient) -> None:
        be = ElasticsearchBackend(client=fake_es, namespace="t1")
        # A byte string that is NOT valid UTF-8.
        raw = bytes(range(256))
        responses = be.upload_files([("/blob.bin", raw)])
        assert responses[0].error is None
        downloaded = be.download_files(["/blob.bin"])
        assert downloaded[0].content == raw


# ---------------------------------------------------------------------------
# Async path parity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestAsyncParity:
    async def test_async_write_read(self, fake_async_es) -> None:
        async_client, _sync = fake_async_es
        be = ElasticsearchBackend(async_client=async_client, namespace="t1")
        result = await be.awrite("/a.txt", "async hi")
        assert result.error is None
        read = await be.aread("/a.txt")
        assert read.file_data is not None
        assert read.file_data["content"] == "async hi"

    async def test_async_edit(self, fake_async_es) -> None:
        async_client, _sync = fake_async_es
        be = ElasticsearchBackend(async_client=async_client, namespace="t1")
        await be.awrite("/notes.txt", "alpha")
        result = await be.aedit("/notes.txt", "alpha", "beta")
        assert result.error is None
        assert result.occurrences == 1
        read = await be.aread("/notes.txt")
        assert read.file_data["content"] == "beta"  # type: ignore[index]

    async def test_async_ls_and_grep(self, fake_async_es) -> None:
        async_client, _sync = fake_async_es
        be = ElasticsearchBackend(async_client=async_client, namespace="t1")
        await be.awrite("/notes/a.md", "TODO refactor")
        await be.awrite("/notes/b.md", "DONE refactor")

        ls = await be.als("/notes/")
        assert {e["path"] for e in (ls.entries or [])} == {
            "/notes/a.md",
            "/notes/b.md",
        }

        grep = await be.agrep("TODO")
        assert grep.matches is not None
        assert {m["path"] for m in grep.matches} == {"/notes/a.md"}

    async def test_sync_method_with_only_async_client_under_running_loop(self, fake_async_es) -> None:
        """Sync method raises when called from an active event loop with only async client.

        Calling a sync method from an async context with only an async
        client must raise — not silently spin a private event loop.
        """
        async_client, _sync = fake_async_es
        be = ElasticsearchBackend(async_client=async_client, namespace="t1")
        with pytest.raises(RuntimeError, match="async client"):
            be.read("/anything")
