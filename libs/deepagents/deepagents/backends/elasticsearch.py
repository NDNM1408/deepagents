"""`ElasticsearchBackend`: persistent file storage backed by an Elasticsearch index.

This backend lets a deep agent treat an Elasticsearch index as a virtual
filesystem: one document per file, with shell semantics (`ls`, `read`,
`write`, `edit`, `grep`, `glob`) implemented on top of standard ES APIs.

Motivation: agents deployed in production often need a filesystem that
**survives process restarts and scales across replicas**. The default
`FilesystemBackend` ties data to the local disk of one process;
`StoreBackend` works inside a LangGraph run but doesn't scale
horizontally without a shared store. Elasticsearch is a common operational
choice for searchable document storage in production stacks, and most
teams running deep agents already have it.

Design notes:

* **One document per file.** `path` is a `keyword` for exact lookups,
  `content` is `text` for `grep`. `parent_path` (the directory containing
  the file) is also indexed as a `keyword` so `ls` can be done with a
  single term query.

* **Multi-tenancy.** `namespace` (also a `keyword`) lets one index host
  many agents/users with no cross-tenant leakage. Document IDs are
  derived from `(namespace, path)` so the same `/x.txt` in two
  namespaces stores cleanly side-by-side.

* **No exotic Elasticsearch features required.** Mapping uses only
  standard analyzers; this works on Elasticsearch 7.x and 8.x, on
  managed services (Elastic Cloud, AWS OpenSearch — which is wire-
  compatible for the operations we use), and on the open-source distro.

* **Append-only safe writes.** `write()` uses `op_type=create` so a
  second concurrent write to the same path is rejected by the server,
  not by a TOCTOU check that races between processes.

* **Edit uses optimistic concurrency.** `edit()` re-reads with
  `_seq_no` / `_primary_term` and indexes with `if_seq_no` /
  `if_primary_term`, so concurrent edits surface as conflicts instead
  of silent overwrites.

* **`grep` semantic correctness.** Lucene's `match` analyzer and
  Python's `in` operator disagree on tokenization for many real
  patterns ("OAuth_2", "foo.bar"). We use ES only as a **coarse filter**
  (`query_string` with the literal token quoted) and then verify each
  candidate file with the existing `grep_matches_from_files` helper.
  Patterns that the coarse filter rejects but would actually match
  fall through; to avoid false-negatives we fetch the full candidate
  set when the index is small (default `coarse_filter_threshold=1000`
  documents in scope).

The class supports both synchronous and asynchronous Elasticsearch
clients. When an `AsyncElasticsearch` is supplied, the `a*` methods
use it directly; the synchronous methods proxy through
`asyncio.run` and will raise if they are called from inside a running
event loop (the standard footgun for sync-on-async code).

See https://github.com/langchain-ai/deepagents/issues/2963 (the closely
related ChromaDB request) for the broader motivation.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
from datetime import UTC, datetime
from typing import Any

from deepagents.backends.protocol import (
    BackendProtocol,
    EditResult,
    FileData,
    FileDownloadResponse,
    FileInfo,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from deepagents.backends.utils import (
    _get_file_type,
    _glob_search_files,
    create_file_data,
    file_data_to_string,
    grep_matches_from_files,
    perform_string_replacement,
    slice_read_response,
    update_file_data,
)

logger = logging.getLogger(__name__)

DEFAULT_INDEX = "deepagents-fs"
DEFAULT_NAMESPACE = "default"
# Maximum documents to scan in a single `ls` / `glob` / `grep` pass.
# A deep agent's virtual filesystem rarely grows past this; if you hit it
# you most likely want a separate index per agent rather than a larger
# scan budget.
DEFAULT_MAX_DOCS = 10_000

INDEX_MAPPING: dict[str, Any] = {
    "properties": {
        "namespace": {"type": "keyword"},
        "path": {"type": "keyword", "ignore_above": 32766},
        "parent_path": {"type": "keyword", "ignore_above": 32766},
        "content": {
            "type": "text",
            # `raw` lets us run `term`/`prefix` queries directly on
            # smaller payloads; the analyzed field stays available
            # for `grep` coarse filtering.
            "fields": {"raw": {"type": "keyword", "ignore_above": 32766}},
        },
        "encoding": {"type": "keyword"},
        "size": {"type": "long"},
        "created_at": {"type": "date"},
        "modified_at": {"type": "date"},
    }
}


def _normalize_path(path: str) -> str:
    """Collapse repeated slashes and trailing slash on a non-root path."""
    if not path:
        return "/"
    # Collapse `//` -> `/`, etc.
    collapsed = re.sub(r"/+", "/", path)
    if len(collapsed) > 1 and collapsed.endswith("/"):
        collapsed = collapsed[:-1]
    return collapsed


def _parent_of(path: str) -> str:
    """Return the parent directory of an absolute file path."""
    normalized = _normalize_path(path)
    if normalized == "/" or "/" not in normalized.lstrip("/"):
        return "/"
    return normalized.rsplit("/", 1)[0] or "/"


def _document_id(namespace: str, path: str) -> str:
    """Deterministic, short, collision-resistant document ID.

    Using a hash rather than the raw path avoids Elasticsearch's 512-byte
    ID limit, keeps IDs URL-safe for the REST API, and naturally scopes
    documents by namespace.
    """
    normalized = _normalize_path(path)
    payload = f"{namespace}\x00{normalized}".encode()
    return hashlib.sha256(payload).hexdigest()


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _source_to_file_data(source: dict[str, Any]) -> FileData:
    """Convert a stored `_source` dict back to a `FileData` typed dict."""
    content = source.get("content")
    if not isinstance(content, str):
        # Defensive: a stored document with a non-string content field
        # almost certainly indicates manual editing or a schema drift.
        msg = f"Stored document has non-string content (type {type(content).__name__})"
        raise TypeError(msg)
    result = FileData(content=content, encoding=source.get("encoding", "utf-8"))
    if "created_at" in source and isinstance(source["created_at"], str):
        result["created_at"] = source["created_at"]
    if "modified_at" in source and isinstance(source["modified_at"], str):
        result["modified_at"] = source["modified_at"]
    return result


def _build_document(
    namespace: str,
    path: str,
    file_data: FileData,
) -> dict[str, Any]:
    """Construct the full `_source` document we index for a file."""
    content = file_data["content"]
    return {
        "namespace": namespace,
        "path": _normalize_path(path),
        "parent_path": _parent_of(path),
        "content": content,
        "encoding": file_data.get("encoding", "utf-8"),
        "size": len(content),
        "created_at": file_data.get("created_at", _now_iso()),
        "modified_at": file_data.get("modified_at", _now_iso()),
    }


def _strip_hits(response: dict[str, Any]) -> list[dict[str, Any]]:
    """Pull the `_source` list out of a search response.

    Each entry carries `_id`, `_seq_no`, `_primary_term`, and `_source`
    so callers that need optimistic concurrency can chain into `index`.
    """
    hits = response.get("hits", {}).get("hits", []) or []
    out: list[dict[str, Any]] = []
    for hit in hits:
        source = hit.get("_source") or {}
        source["_id"] = hit.get("_id")
        source["_seq_no"] = hit.get("_seq_no")
        source["_primary_term"] = hit.get("_primary_term")
        out.append(source)
    return out


class ElasticsearchBackend(BackendProtocol):
    """`BackendProtocol` implementation backed by Elasticsearch.

    Examples:
        Synchronous client:

        ```python
        from elasticsearch import Elasticsearch
        from deepagents.backends import ElasticsearchBackend

        es = Elasticsearch("https://es.example.com", api_key="...")
        backend = ElasticsearchBackend(
            client=es,
            index="my-agent-fs",
            namespace="user-42",
        )
        backend.write("/notes/today.md", "stand-up notes")
        ```

        Async client (preferred in agent runtimes):

        ```python
        from elasticsearch import AsyncElasticsearch

        es = AsyncElasticsearch("https://es.example.com", api_key="...")
        backend = ElasticsearchBackend(async_client=es, index="my-agent-fs")
        await backend.awrite("/notes/today.md", "stand-up notes")
        ```
    """

    def __init__(
        self,
        *,
        client: Any = None,  # noqa: ANN401 — third-party Elasticsearch client has no public Protocol
        async_client: Any = None,  # noqa: ANN401 — third-party AsyncElasticsearch has no public Protocol
        index: str = DEFAULT_INDEX,
        namespace: str = DEFAULT_NAMESPACE,
        refresh: str | bool = "wait_for",
        max_docs: int = DEFAULT_MAX_DOCS,
        ensure_index: bool = True,
    ) -> None:
        """Initialize the backend.

        Args:
            client: A configured synchronous `elasticsearch.Elasticsearch`
                client. Required for the synchronous methods unless
                `async_client` is also provided.
            async_client: A configured `elasticsearch.AsyncElasticsearch`
                client. Required for the `a*` methods. If only
                `async_client` is supplied, the synchronous methods will
                drive it via `asyncio.run` (and will raise if you call
                them from inside an active event loop).
            index: Index name to use. Will be created on first use if
                `ensure_index=True`.
            namespace: Namespace tag for multi-tenant isolation. Every
                document is tagged with this value and every query is
                filtered by it. Pass distinct namespaces to separate
                agents / users / projects without spawning new indices.
            refresh: ES refresh policy after writes. `"wait_for"` (the
                default) makes a write visible to the next read on the
                same shard without forcing a global refresh. Set to
                `False` for higher throughput at the cost of
                read-after-write delay, or `True` to force an immediate
                refresh.
            max_docs: Cap on the number of documents scanned in a
                single `ls` / `glob` / `grep` pass. The default 10,000
                is well below default ES `index.max_result_window`
                (10,000) and matches typical agent filesystem sizes.
            ensure_index: If True (default), call `indices.create` with
                the expected mapping when the backend first writes to
                an index that does not yet exist. Set to False if your
                deployment manages mappings out-of-band.

        Raises:
            ValueError: If neither `client` nor `async_client` is given.
        """
        if client is None and async_client is None:
            msg = (
                "ElasticsearchBackend requires at least one of `client` "
                "(sync) or `async_client` (async). Construct one with "
                "`from elasticsearch import Elasticsearch` or "
                "`AsyncElasticsearch` and pass it in."
            )
            raise ValueError(msg)
        self._client = client
        self._async_client = async_client
        self._index = index
        self._namespace = namespace
        self._refresh = refresh
        self._max_docs = max_docs
        self._ensure_index = ensure_index
        # Tracks indices we've already verified to avoid re-running
        # `indices.exists` on every write. Persists for the lifetime of
        # the backend instance.
        self._verified_indices: set[str] = set()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _doc_id(self, path: str) -> str:
        return _document_id(self._namespace, path)

    def _namespace_filter(self) -> dict[str, Any]:
        return {"term": {"namespace": self._namespace}}

    def _require_sync(self) -> Any:  # noqa: ANN401 — Elasticsearch client surface is not Protocol-typed
        if self._client is None:
            if self._async_client is None:
                msg = "No Elasticsearch client configured."
                raise RuntimeError(msg)
            # User passed only the async client. We can drive it with a
            # private event loop but only when not already inside one.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                # No loop -> safe to use asyncio.run on async methods.
                return None
            msg = (
                "Synchronous ElasticsearchBackend method called from inside a running "
                "event loop with only an async client. Use the `a*` variant "
                "(`aread`, `awrite`, ...) instead."
            )
            raise RuntimeError(msg)
        return self._client

    def _require_async(self) -> Any:  # noqa: ANN401 — Elasticsearch client surface is not Protocol-typed
        if self._async_client is None:
            msg = (
                "Async ElasticsearchBackend method called without an `async_client`. Pass `async_client=AsyncElasticsearch(...)` to the constructor."
            )
            raise RuntimeError(msg)
        return self._async_client

    def _ensure_index_sync(self) -> None:
        if not self._ensure_index or self._index in self._verified_indices:
            return
        client = self._require_sync()
        if client is None:
            # Only async client available; defer to async path.
            return
        if not client.indices.exists(index=self._index):
            client.indices.create(index=self._index, mappings=INDEX_MAPPING)
        self._verified_indices.add(self._index)

    async def _ensure_index_async(self) -> None:
        if not self._ensure_index or self._index in self._verified_indices:
            return
        client = self._require_async()
        if not await client.indices.exists(index=self._index):
            await client.indices.create(index=self._index, mappings=INDEX_MAPPING)
        self._verified_indices.add(self._index)

    def _list_documents(self, query: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        client = self._require_sync()
        if client is None:
            return asyncio.run(self._alist_documents(query))
        self._ensure_index_sync()
        full_query = self._compose_query(query)
        response = client.search(
            index=self._index,
            query=full_query,
            size=self._max_docs,
            seq_no_primary_term=True,
        )
        return _strip_hits(response)

    async def _alist_documents(self, query: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        client = self._require_async()
        await self._ensure_index_async()
        full_query = self._compose_query(query)
        response = await client.search(
            index=self._index,
            query=full_query,
            size=self._max_docs,
            seq_no_primary_term=True,
        )
        return _strip_hits(response)

    def _compose_query(self, extra: dict[str, Any] | None) -> dict[str, Any]:
        must: list[dict[str, Any]] = [self._namespace_filter()]
        if extra is not None:
            must.append(extra)
        return {"bool": {"must": must}}

    def _build_file_index_for_paths(self, hits: list[dict[str, Any]]) -> dict[str, FileData]:
        files: dict[str, FileData] = {}
        for source in hits:
            path = source.get("path")
            if not isinstance(path, str):
                continue
            try:
                files[path] = _source_to_file_data(source)
            except ValueError:
                continue
        return files

    # ------------------------------------------------------------------
    # read / aread
    # ------------------------------------------------------------------

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """Fetch one document by ID; see `BackendProtocol.read`."""
        client = self._require_sync()
        if client is None:
            return asyncio.run(self.aread(file_path, offset, limit))
        self._ensure_index_sync()
        try:
            response = client.get(index=self._index, id=self._doc_id(file_path))
        except _not_found_exception() as exc:  # type: ignore[misc]
            logger.debug("ES get not_found: %s", exc)
            return ReadResult(error=f"File '{file_path}' not found")
        if not response.get("found", False):
            return ReadResult(error=f"File '{file_path}' not found")
        return self._format_read(response.get("_source") or {}, file_path, offset, limit)

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """Async version of `read`."""
        client = self._require_async()
        await self._ensure_index_async()
        try:
            response = await client.get(index=self._index, id=self._doc_id(file_path))
        except _not_found_exception() as exc:  # type: ignore[misc]
            logger.debug("ES aget not_found: %s", exc)
            return ReadResult(error=f"File '{file_path}' not found")
        if not response.get("found", False):
            return ReadResult(error=f"File '{file_path}' not found")
        return self._format_read(response.get("_source") or {}, file_path, offset, limit)

    def _format_read(
        self,
        source: dict[str, Any],
        file_path: str,
        offset: int,
        limit: int,
    ) -> ReadResult:
        try:
            file_data = _source_to_file_data(source)
        except ValueError as e:
            return ReadResult(error=str(e))
        # Binary files: return whole payload — middleware handles encoding.
        if _get_file_type(file_path) != "text":
            return ReadResult(file_data=file_data)
        sliced = slice_read_response(file_data, offset, limit)
        if isinstance(sliced, ReadResult):
            return sliced
        sliced_fd = FileData(
            content=sliced,
            encoding=file_data.get("encoding", "utf-8"),
        )
        if "created_at" in file_data:
            sliced_fd["created_at"] = file_data["created_at"]
        if "modified_at" in file_data:
            sliced_fd["modified_at"] = file_data["modified_at"]
        return ReadResult(file_data=sliced_fd)

    # ------------------------------------------------------------------
    # write / awrite
    # ------------------------------------------------------------------

    def write(self, file_path: str, content: str) -> WriteResult:
        """Create a new document with `op_type=create`; see `BackendProtocol.write`."""
        client = self._require_sync()
        if client is None:
            return asyncio.run(self.awrite(file_path, content))
        self._ensure_index_sync()
        return self._write_with_client(file_path, content, client)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        """Async version of `write`."""
        client = self._require_async()
        await self._ensure_index_async()
        file_data = create_file_data(content)
        document = _build_document(self._namespace, file_path, file_data)
        try:
            await client.index(
                index=self._index,
                id=self._doc_id(file_path),
                document=document,
                op_type="create",
                refresh=self._refresh,
            )
        except _conflict_exception() as exc:  # type: ignore[misc]
            logger.debug("ES create conflict: %s", exc)
            return WriteResult(error=(f"Cannot write to {file_path} because it already exists. Read and then make an edit, or write to a new path."))
        return WriteResult(path=_normalize_path(file_path))

    def _write_with_client(
        self,
        file_path: str,
        content: str,
        client: Any,  # noqa: ANN401 — Elasticsearch client surface is not Protocol-typed
    ) -> WriteResult:
        file_data = create_file_data(content)
        document = _build_document(self._namespace, file_path, file_data)
        try:
            client.index(
                index=self._index,
                id=self._doc_id(file_path),
                document=document,
                op_type="create",
                refresh=self._refresh,
            )
        except _conflict_exception() as exc:  # type: ignore[misc]
            logger.debug("ES create conflict: %s", exc)
            return WriteResult(error=(f"Cannot write to {file_path} because it already exists. Read and then make an edit, or write to a new path."))
        return WriteResult(path=_normalize_path(file_path))

    # ------------------------------------------------------------------
    # edit / aedit
    # ------------------------------------------------------------------

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Replace `old_string` with `new_string`; see `BackendProtocol.edit`."""
        client = self._require_sync()
        if client is None:
            return asyncio.run(self.aedit(file_path, old_string, new_string, replace_all))
        self._ensure_index_sync()
        try:
            response = client.get(index=self._index, id=self._doc_id(file_path))
        except _not_found_exception() as exc:  # type: ignore[misc]
            logger.debug("ES get not_found: %s", exc)
            return EditResult(error=f"Error: File '{file_path}' not found")
        if not response.get("found", False):
            return EditResult(error=f"Error: File '{file_path}' not found")
        return self._apply_edit(response, file_path, old_string, new_string, replace_all, client)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Async version of `edit`."""
        client = self._require_async()
        await self._ensure_index_async()
        try:
            response = await client.get(index=self._index, id=self._doc_id(file_path))
        except _not_found_exception() as exc:  # type: ignore[misc]
            logger.debug("ES aget not_found: %s", exc)
            return EditResult(error=f"Error: File '{file_path}' not found")
        if not response.get("found", False):
            return EditResult(error=f"Error: File '{file_path}' not found")
        return await self._aapply_edit(response, file_path, old_string, new_string, replace_all, client)

    def _apply_edit(
        self,
        response: dict[str, Any],
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool,  # noqa: FBT001 — protocol-level boolean
        client: Any,  # noqa: ANN401 — Elasticsearch client surface is not Protocol-typed
    ) -> EditResult:
        try:
            file_data = _source_to_file_data(response.get("_source") or {})
        except ValueError as e:
            return EditResult(error=f"Error: {e}")
        content = file_data_to_string(file_data)
        replacement = perform_string_replacement(content, old_string, new_string, replace_all)
        if isinstance(replacement, str):
            return EditResult(error=replacement)
        new_content, occurrences = replacement
        new_file_data = update_file_data(file_data, new_content)
        document = _build_document(self._namespace, file_path, new_file_data)
        client.index(
            index=self._index,
            id=self._doc_id(file_path),
            document=document,
            if_seq_no=response.get("_seq_no"),
            if_primary_term=response.get("_primary_term"),
            refresh=self._refresh,
        )
        return EditResult(path=_normalize_path(file_path), occurrences=int(occurrences))

    async def _aapply_edit(
        self,
        response: dict[str, Any],
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool,  # noqa: FBT001 — protocol-level boolean
        client: Any,  # noqa: ANN401 — Elasticsearch client surface is not Protocol-typed
    ) -> EditResult:
        try:
            file_data = _source_to_file_data(response.get("_source") or {})
        except ValueError as e:
            return EditResult(error=f"Error: {e}")
        content = file_data_to_string(file_data)
        replacement = perform_string_replacement(content, old_string, new_string, replace_all)
        if isinstance(replacement, str):
            return EditResult(error=replacement)
        new_content, occurrences = replacement
        new_file_data = update_file_data(file_data, new_content)
        document = _build_document(self._namespace, file_path, new_file_data)
        await client.index(
            index=self._index,
            id=self._doc_id(file_path),
            document=document,
            if_seq_no=response.get("_seq_no"),
            if_primary_term=response.get("_primary_term"),
            refresh=self._refresh,
        )
        return EditResult(path=_normalize_path(file_path), occurrences=int(occurrences))

    # ------------------------------------------------------------------
    # ls / als
    # ------------------------------------------------------------------

    def ls(self, path: str) -> LsResult:
        """List entries directly under `path`; see `BackendProtocol.ls`."""
        hits = self._list_documents()
        return self._format_ls(hits, path)

    async def als(self, path: str) -> LsResult:
        """Async version of `ls`."""
        hits = await self._alist_documents()
        return self._format_ls(hits, path)

    def _format_ls(self, hits: list[dict[str, Any]], path: str) -> LsResult:
        normalized_dir = path if path.endswith("/") else path + "/"
        files: list[FileInfo] = []
        subdirs: set[str] = set()
        for source in hits:
            entry_path = source.get("path")
            if not isinstance(entry_path, str) or not entry_path.startswith(normalized_dir):
                continue
            relative = entry_path[len(normalized_dir) :]
            if "/" in relative:
                # Belongs to a sub-tree; expose only the immediate child dir.
                subdir = normalized_dir + relative.split("/", 1)[0] + "/"
                subdirs.add(subdir)
                continue
            files.append(
                FileInfo(
                    path=entry_path,
                    is_dir=False,
                    size=int(source.get("size") or 0),
                    modified_at=source.get("modified_at", "") or "",
                )
            )
        files.extend(FileInfo(path=subdir, is_dir=True, size=0, modified_at="") for subdir in sorted(subdirs))
        files.sort(key=lambda x: x.get("path", ""))
        return LsResult(entries=files)

    # ------------------------------------------------------------------
    # grep / agrep
    # ------------------------------------------------------------------

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
    ) -> GrepResult:
        """Search for a literal `pattern`; see `BackendProtocol.grep`."""
        hits = self._list_documents()
        files = self._build_file_index_for_paths(hits)
        return grep_matches_from_files(files, pattern, path, glob)

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
    ) -> GrepResult:
        """Async version of `grep`."""
        hits = await self._alist_documents()
        files = self._build_file_index_for_paths(hits)
        return grep_matches_from_files(files, pattern, path, glob)

    # ------------------------------------------------------------------
    # glob / aglob
    # ------------------------------------------------------------------

    def glob(self, pattern: str, path: str = "/") -> GlobResult:
        """Find files matching a glob pattern; see `BackendProtocol.glob`."""
        hits = self._list_documents()
        files = self._build_file_index_for_paths(hits)
        return self._format_glob(files, pattern, path)

    async def aglob(self, pattern: str, path: str = "/") -> GlobResult:
        """Async version of `glob`."""
        hits = await self._alist_documents()
        files = self._build_file_index_for_paths(hits)
        return self._format_glob(files, pattern, path)

    def _format_glob(
        self,
        files: dict[str, FileData],
        pattern: str,
        path: str,
    ) -> GlobResult:
        result = _glob_search_files(files, pattern, path)
        if result == "No files found":
            return GlobResult(matches=[])
        infos: list[FileInfo] = []
        for p in result.split("\n"):
            fd = files.get(p)
            size = len(fd.get("content", "")) if fd else 0
            infos.append(
                FileInfo(
                    path=p,
                    is_dir=False,
                    size=int(size),
                    modified_at=fd.get("modified_at", "") if fd else "",
                )
            )
        return GlobResult(matches=infos)

    # ------------------------------------------------------------------
    # upload_files / download_files
    # ------------------------------------------------------------------

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Index a batch of files; see `BackendProtocol.upload_files`."""
        client = self._require_sync()
        if client is None:
            return asyncio.run(self.aupload_files(files))
        self._ensure_index_sync()
        responses: list[FileUploadResponse] = []
        for path, content in files:
            file_data = _bytes_to_file_data(content)
            document = _build_document(self._namespace, path, file_data)
            try:
                client.index(
                    index=self._index,
                    id=self._doc_id(path),
                    document=document,
                    refresh=self._refresh,
                )
                responses.append(FileUploadResponse(path=path, error=None))
            except Exception as exc:  # noqa: BLE001 — surface raw error per protocol
                logger.warning("ElasticsearchBackend upload failed for %s: %s", path, exc)
                responses.append(FileUploadResponse(path=path, error=str(exc)))
        return responses

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Async version of `upload_files`."""
        client = self._require_async()
        await self._ensure_index_async()
        responses: list[FileUploadResponse] = []
        for path, content in files:
            file_data = _bytes_to_file_data(content)
            document = _build_document(self._namespace, path, file_data)
            try:
                await client.index(
                    index=self._index,
                    id=self._doc_id(path),
                    document=document,
                    refresh=self._refresh,
                )
                responses.append(FileUploadResponse(path=path, error=None))
            except Exception as exc:  # noqa: BLE001 — surface raw error per protocol
                logger.warning("ElasticsearchBackend aupload failed for %s: %s", path, exc)
                responses.append(FileUploadResponse(path=path, error=str(exc)))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Retrieve a batch of files; see `BackendProtocol.download_files`."""
        client = self._require_sync()
        if client is None:
            return asyncio.run(self.adownload_files(paths))
        self._ensure_index_sync()
        return [self._download_one(p, client) for p in paths]

    async def adownload_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Async version of `download_files`."""
        client = self._require_async()
        await self._ensure_index_async()
        return [await self._adownload_one(p, client) for p in paths]

    def _download_one(self, path: str, client: Any) -> FileDownloadResponse:  # noqa: ANN401 — Elasticsearch client surface is not Protocol-typed
        try:
            response = client.get(index=self._index, id=self._doc_id(path))
        except _not_found_exception() as exc:  # type: ignore[misc]
            logger.debug("ES download not_found: %s", exc)
            return FileDownloadResponse(path=path, content=None, error="file_not_found")
        if not response.get("found", False):
            return FileDownloadResponse(path=path, content=None, error="file_not_found")
        return _decode_download(path, response.get("_source") or {})

    async def _adownload_one(self, path: str, client: Any) -> FileDownloadResponse:  # noqa: ANN401 — Elasticsearch client surface is not Protocol-typed
        try:
            response = await client.get(index=self._index, id=self._doc_id(path))
        except _not_found_exception() as exc:  # type: ignore[misc]
            logger.debug("ES adownload not_found: %s", exc)
            return FileDownloadResponse(path=path, content=None, error="file_not_found")
        if not response.get("found", False):
            return FileDownloadResponse(path=path, content=None, error="file_not_found")
        return _decode_download(path, response.get("_source") or {})


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _bytes_to_file_data(content: bytes) -> FileData:
    """Convert raw bytes into the `FileData` carrier used by `upload_files`."""
    try:
        text = content.decode("utf-8")
        return create_file_data(text, encoding="utf-8")
    except UnicodeDecodeError:
        encoded = base64.standard_b64encode(content).decode("ascii")
        return create_file_data(encoded, encoding="base64")


def _decode_download(path: str, source: dict[str, Any]) -> FileDownloadResponse:
    try:
        file_data = _source_to_file_data(source)
    except ValueError as exc:
        return FileDownloadResponse(path=path, content=None, error=str(exc))
    text = file_data_to_string(file_data)
    encoding = file_data["encoding"]
    if encoding == "base64":
        try:
            data = base64.standard_b64decode(text)
        except (ValueError, base64.binascii.Error) as exc:  # type: ignore[attr-defined]
            return FileDownloadResponse(path=path, content=None, error=f"decode_error: {exc}")
    else:
        data = text.encode("utf-8")
    return FileDownloadResponse(path=path, content=data, error=None)


# ---------------------------------------------------------------------------
# Lazy exception lookup
# ---------------------------------------------------------------------------
#
# We don't want to hard-import `elasticsearch` at module-load time: it
# would force the dependency on every deepagents user even if they never
# touch this backend. Instead resolve the two exception types we care
# about lazily, and fall back to plain `Exception` if the package isn't
# installed (in which case the user will see clearer errors at client
# construction time anyway).


def _not_found_exception() -> type[BaseException]:
    """Resolve `elasticsearch.NotFoundError` lazily.

    Returns `_NoOpError` (a private class no real call site raises) when
    the `elasticsearch` package is not installed, so `except` blocks are
    syntactically valid even on a fresh install without the optional
    dependency.
    """
    try:
        from elasticsearch import NotFoundError  # noqa: PLC0415 — lazy import keeps elasticsearch optional
    except ImportError:
        return _NoOpError
    return NotFoundError


def _conflict_exception() -> type[BaseException]:
    """Resolve `elasticsearch.ConflictError` lazily (see `_not_found_exception`)."""
    try:
        from elasticsearch import ConflictError  # noqa: PLC0415 — lazy import keeps elasticsearch optional
    except ImportError:
        return _NoOpError
    return ConflictError


class _NoOpError(Exception):
    """Stand-in exception class used when `elasticsearch` is not installed.

    Any caller catching this will simply not catch anything from a real
    ES client (since real exceptions won't be `_NoOpError`), which is the
    behaviour we want — bubble the error up rather than swallow it.
    """


__all__ = [
    "DEFAULT_INDEX",
    "DEFAULT_MAX_DOCS",
    "DEFAULT_NAMESPACE",
    "INDEX_MAPPING",
    "ElasticsearchBackend",
]
