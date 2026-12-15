# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

import importlib
import importlib.util
import json
import logging
import os
import pickle
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from ...memagent import MemAgentModel

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None

from ..._time import to_epoch, utc_now_iso
from ...embeddings import embed_as_query
from ...enums.memory_type import MemoryType
from ..base import _UNSET as _ANY_USER
from ..base import (
    MemoryProvider,
    MemoryProviderCapabilities,
    filter_tool_log_rows,
    user_scope_matches,
)
from ..vectors import cosine, flatten_vector
from .vector_staging import FileSystemVectorStaging

logger = logging.getLogger(__name__)


class _FsUserIdUnset:
    """Sentinel for "user_id filter not supplied" — distinct from explicit None."""

    def __repr__(self) -> str:  # pragma: no cover
        return "<user_id unset>"


_FS_UNSET = _FsUserIdUnset()

# Record ids double as filenames inside the per-type store directory. These
# are the only shapes that could leave that directory or collide with the
# provider's own files; everything else (":" "@" spaces, unicode) stays legal
# so stores written before validation remain readable.
_RECORD_ID_MAX_LENGTH = 255
_RECORD_ID_FORBIDDEN_CHARS = ("/", "\\", "\x00")


def _validate_record_id(record_id: Any) -> str:
    """Return ``record_id`` as a string safe to use as a filename stem.

    Raises ``ValueError`` for ids containing a path separator or NUL, a ``..``
    segment, a leading ``.``, an empty value, or more than 255 characters.
    """
    text = str(record_id) if record_id is not None else ""
    if not text:
        raise ValueError("record id must not be empty")
    if len(text) > _RECORD_ID_MAX_LENGTH:
        raise ValueError(
            f"record id longer than {_RECORD_ID_MAX_LENGTH} characters: {text[:40]!r}..."
        )
    if any(char in text for char in _RECORD_ID_FORBIDDEN_CHARS):
        raise ValueError(f"record id contains a path separator or NUL: {text!r}")
    # With separators rejected above, a ".." segment can only be the whole id.
    if text.startswith("."):
        raise ValueError(f"record id must not start with '.': {text!r}")
    return text


_FS_USER_SCOPED_TYPES = frozenset(
    {
        MemoryType.CONVERSATION_MEMORY,
        MemoryType.KNOWLEDGE_BASE,
        MemoryType.SHORT_TERM_MEMORY,
        MemoryType.WORKFLOW_MEMORY,
        MemoryType.SUMMARIES,
        MemoryType.SEMANTIC_CACHE,
        MemoryType.ENTITY_MEMORY,
        MemoryType.TOOL_LOG,
        MemoryType.PROSPECTS,
        # Skills carry a user_id (MongoDB scopes them too); listing for one
        # tenant must not leak another's.
        MemoryType.SKILLBOX,
    }
)


@dataclass
class FileSystemConfig:
    """Configuration for the filesystem provider."""

    root_path: Union[str, Path]
    lazy_vector_indexes: bool = False
    use_faiss: bool = True
    embedding_provider: Optional[Any] = None
    embedding_config: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        self.root_path = Path(self.root_path).expanduser().resolve()
        self.embedding_config = self.embedding_config or {}


def _document_cache_bytes() -> int:
    try:
        megabytes = float(os.environ.get("MEMORIZZ_FS_DOCUMENT_CACHE_MB", "256"))
    except ValueError:
        megabytes = 256.0
    return int(max(0.0, megabytes) * 1024 * 1024)


class _DocumentCache:
    """Parsed documents, kept while their files are unchanged.

    A page of the console lists a store several times, and each listing
    read and parsed every file again. An entry is the document pickled after
    parsing, stamped with its file's write time, size and inode; a read that
    finds the same stamp unpickles a fresh copy (cheaper than reading and
    parsing the file, and nothing a caller does to its copy reaches another).
    Bounded by total size; the least recently read go first.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._entries: "OrderedDict[Tuple[Any, str], Tuple[Any, bytes]]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, memory_type: Any, document_id: str, version: Any) -> Optional[Any]:
        if not self.max_bytes:
            return None
        key = (memory_type, document_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry[0] != version:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            data = entry[1]
        return pickle.loads(data)

    def put(self, memory_type: Any, document_id: str, version: Any, doc: Any) -> None:
        if not self.max_bytes:
            return
        try:
            data = pickle.dumps(doc, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            return
        if len(data) > self.max_bytes // 8:
            return
        key = (memory_type, document_id)
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= len(previous[1])
            self._entries[key] = (version, data)
            self._bytes += len(data)
            while self._bytes > self.max_bytes and self._entries:
                _, dropped = self._entries.popitem(last=False)
                self._bytes -= len(dropped[1])

    def forget(self, memory_type: Any, document_id: str) -> None:
        with self._lock:
            previous = self._entries.pop((memory_type, document_id), None)
            if previous is not None:
                self._bytes -= len(previous[1])

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0


class FileSystemProvider(FileSystemVectorStaging, MemoryProvider):
    """
    Filesystem-backed implementation of the MemoryProvider interface.

    Data is stored as JSON documents arranged by MemoryType. Vector search is
    handled via FAISS when available, falling back to brute-force cosine scoring
    when the dependency is missing.
    """

    INDEX_VERSION = 1

    def memory_capabilities(self) -> MemoryProviderCapabilities:
        return MemoryProviderCapabilities(
            provider=type(self).__name__,
            batch_store=True,
            transactional_batch=False,
            scoped_search=True,
            result_scores=True,
            provenance=True,
            native_vector_search=bool(self.config.use_faiss),
            native_hybrid_search=False,
            vector_store=True,
        )

    def query_vectors(
        self, namespace, embedding, *, limit=10, scope=None, include_embedding=False
    ):
        """Exact cosine ranking of content-free vectors, scoped before top-k."""
        from ..vectors import (
            VECTOR_MARKER,
            scope_matches,
            validate_scope,
            validate_vector,
            vector_hit,
        )

        query = validate_vector(embedding)
        filters = validate_scope(scope or {})
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        ranked = []
        with self._locks[MemoryType.KNOWLEDGE_BASE]:
            # CLI sync can run in another process. One cheap catalog stat keeps
            # readers coherent without rereading every vector on warm queries.
            index_path = self._store_paths[MemoryType.KNOWLEDGE_BASE] / "index.json"
            try:
                stat = index_path.stat()
                revision = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            except FileNotFoundError:
                if self._indexes[MemoryType.KNOWLEDGE_BASE]:
                    raise RuntimeError(
                        "The semantic vector catalog is missing"
                    ) from None
                revision = None
            if revision != getattr(self, "_composed_vector_revision", None):
                with index_path.open(encoding="utf-8") as handle:
                    catalog = json.load(handle)
                if not isinstance(catalog, dict) or not isinstance(
                    catalog.get("items"), dict
                ):
                    raise ValueError(
                        "Invalid semantic vector catalog; rebuild the index"
                    )
                self._indexes[MemoryType.KNOWLEDGE_BASE] = catalog["items"]
                self._composed_vector_cache = None
            cache = getattr(self, "_composed_vector_cache", None)
            if cache is None:
                cache = {}
                for identifier in self._indexes[MemoryType.KNOWLEDGE_BASE]:
                    row = self._read_document(MemoryType.KNOWLEDGE_BASE, identifier)
                    if (
                        row
                        and (row.get("metadata") or {}).get("format") == VECTOR_MARKER
                    ):
                        cache.setdefault(row.get("namespace"), []).append(row)
                self._composed_vector_cache = cache
                self._composed_vector_revision = revision
            eligible = []
            for row in cache.get(namespace, []):
                if not scope_matches(row["metadata"], filters):
                    continue
                stored = validate_vector(row.get("embedding"))
                if len(stored) != len(query):
                    raise ValueError(
                        "Embedding dimensions changed; rebuild this semantic index"
                    )
                eligible.append(row)
            if eligible and np is not None:
                matrix = np.asarray(
                    [row["embedding"] for row in eligible], dtype="float64"
                )
                query_array = np.asarray(query, dtype="float64")
                scores = (matrix @ query_array) / (
                    np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_array)
                )
            else:
                scores = [
                    cosine(query, row["embedding"], on_mismatch="raise")
                    for row in eligible
                ]
            # Only materialize the requested result vectors; all ranking and
            # scope checks run from the warmed vector cache, not per-file reads.
            order = sorted(
                range(len(eligible)),
                key=lambda index: (-float(scores[index]), eligible[index]["id"]),
            )[:limit]
            for index in order:
                row = {**eligible[index], "score": float(scores[index])}
                ranked.append(vector_hit(row, include_embedding=include_embedding))
        ranked.sort(key=lambda hit: (-hit["score"], hit["source_id"]))
        return ranked[:limit]

    def __init__(self, config: FileSystemConfig):
        self.config = config
        self.root_path = config.root_path
        self.root_path.mkdir(parents=True, exist_ok=True)

        self._embedding_provider = self._setup_embedding_provider(config)
        self._faiss = self._load_faiss() if config.use_faiss else None
        self._store_paths: Dict[MemoryType, Path] = {}
        self._indexes: Dict[MemoryType, Dict[str, Dict[str, Any]]] = {}
        # What index.json held when this instance last read or wrote it;
        # ``_save_index`` diffs against it so only local edits are merged in.
        self._index_baselines: Dict[MemoryType, Dict[str, Dict[str, Any]]] = {}
        # (mtime_ns, size) of index.json at the last read/write per store, so a
        # read path can notice another process's write with one stat() call.
        self._index_signatures: Dict[MemoryType, Any] = {}
        # Parsed documents, reused while their files are unchanged.
        # MEMORIZZ_FS_DOCUMENT_CACHE_MB sizes it; 0 turns it off.
        self._document_cache = _DocumentCache(_document_cache_bytes())
        self._locks: Dict[MemoryType, threading.RLock] = {
            memory_type: threading.RLock() for memory_type in MemoryType
        }
        self._vector_state: Dict[
            MemoryType, Dict[str, Any]
        ] = {}  # {"index": faiss.Index, "doc_ids": [...], "dirty": bool}
        # Toolbox rows that are bookkeeping rather than tools, so are never
        # embedded (see _embed_tool_rows).
        self._unembeddable_tool_rows: set = set()

        self._initialize_storage()

    @staticmethod
    def _load_faiss() -> Optional[Any]:
        if sys.platform == "darwin":
            # FAISS and PyTorch (local embedding models, fine-tuning) each ship
            # an OpenMP runtime; on macOS the second one aborts the process.
            # Let both load and keep FAISS on one thread. That is not enough
            # when FAISS's runtime starts first: loading a second language
            # model later crashed in transformers (tie_weights). PyTorch's
            # runtime starting first is stable, so when PyTorch is installed
            # it is loaded before FAISS.
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            if "torch" not in sys.modules and importlib.util.find_spec("torch"):
                try:
                    importlib.import_module("torch")
                except Exception:  # a broken torch install must not stop the store
                    pass
        try:
            faiss = importlib.import_module("faiss")
        except ImportError:  # pragma: no cover - optional dependency
            return None
        if sys.platform == "darwin" and hasattr(faiss, "omp_set_num_threads"):
            faiss.omp_set_num_threads(1)
        return faiss

    # ---------------------------------------------------------------------
    # Public API - Required by MemoryProvider
    # ---------------------------------------------------------------------
    def store(
        self,
        data: Dict[str, Any] = None,
        memory_store_type: Union[str, MemoryType, None] = None,
        memory_id: Optional[str] = None,
        memory_unit: Any = None,
    ) -> str:
        if memory_unit is not None:
            data = self._convert_memory_unit(memory_unit)
            if memory_id:
                data["memory_id"] = memory_id
            if getattr(memory_unit, "memory_type", None):
                memory_store_type = memory_unit.memory_type
            elif data.get("memory_type"):
                memory_store_type = data["memory_type"]
            else:
                memory_store_type = MemoryType.CONVERSATION_MEMORY

        if data is None or memory_store_type is None:
            raise ValueError(
                "Either (data, memory_store_type) or (memory_unit) must be provided"
            )

        memory_type = self._normalize_memory_type(memory_store_type)
        if memory_type == MemoryType.MEMAGENT:
            from ...memagent import MemAgentModel

            memagent = (
                data if isinstance(data, MemAgentModel) else MemAgentModel(**data)
            )
            return self.store_memagent(memagent)

        document = self._prepare_document(data)
        if memory_id:
            document.setdefault("memory_id", memory_id)

        # A tool log's own tool_log_id doubles as its record ID, so either ID
        # the model has seen finds it. A shared session's memory_id is its
        # record ID too, as on Oracle and MongoDB: a coordinator that joins a
        # session reads the ID from the record, and with two different IDs a
        # nested coordinator wrote to one no record was filed under.
        natural_id = (
            document.get("tool_log_id")
            if memory_type == MemoryType.TOOL_LOG
            else document.get("prospect_id")
            if memory_type == MemoryType.PROSPECTS
            else document.get("memory_id")
            if memory_type == MemoryType.SHARED_MEMORY
            else None
        )
        record_id = str(
            document.get("_id") or document.get("id") or natural_id or uuid.uuid4()
        )
        document["_id"] = record_id
        document["id"] = record_id

        self._write_document(memory_type, record_id, document)
        return record_id

    def store_archive_record(
        self, memory_type, record_id, data, *, replace=False, reembed=False
    ):
        # Bypass agent save side effects; the archive explicitly contains the
        # tools and all timestamps. Loading it never imports executable code.
        document = self._prepare_document(dict(data, _id=record_id, id=record_id))
        if reembed:
            from ...embeddings import get_embedding

            text = (
                document.get("content")
                or document.get("description")
                or document.get("name")
            )
            if isinstance(text, str) and text:
                document["embedding"] = get_embedding(text)
        with self._locks[memory_type]:
            if not replace and self._read_document(memory_type, record_id) is not None:
                raise ValueError("A destination record appeared after import preview")
            self._write_document(memory_type, record_id, document)
        return record_id

    def store_many(
        self,
        rows: List[Dict[str, Any]],
        memory_store_type: Union[str, MemoryType],
        *,
        memory_id: Optional[str] = None,
    ) -> List[str]:
        """Store a batch while persisting the shared index only once.

        Benchmark ingestion can contain thousands of independently retrievable
        chunks. Rewriting the complete JSON index after every chunk makes that
        path quadratic in corpus size, so this optional provider extension
        retains ordinary ``store`` semantics with one final index checkpoint.
        """
        memory_type = self._normalize_memory_type(memory_store_type)
        if memory_type == MemoryType.MEMAGENT:
            return [
                self.store(row, memory_store_type=memory_type, memory_id=memory_id)
                for row in rows
            ]
        prepared: List[Tuple[str, Dict[str, Any]]] = []
        for row in rows:
            document = self._prepare_document(row)
            if memory_id:
                document.setdefault("memory_id", memory_id)
            record_id = str(document.get("_id") or document.get("id") or uuid.uuid4())
            document["_id"] = record_id
            document["id"] = record_id
            prepared.append((record_id, document))
        if not prepared:
            return []

        written = False
        with self._locks[memory_type]:
            try:
                for record_id, document in prepared:
                    self._write_document(
                        memory_type,
                        record_id,
                        document,
                        persist_index=False,
                    )
                    written = True
            finally:
                if written:
                    self._save_index(memory_type)
                    self._mark_vector_index_dirty(memory_type)
        return [record_id for record_id, _ in prepared]

    def retrieve_by_query(
        self,
        query: Union[Dict[str, Any], str],
        memory_store_type: Union[str, MemoryType, None] = None,
        limit: int = 1,
        memory_id: Optional[str] = None,
        memory_type: Union[str, MemoryType, None] = None,
        **kwargs,
    ) -> Optional[List[Dict[str, Any]]]:
        resolved_type = self._normalize_memory_type(memory_type or memory_store_type)
        self._refresh_index_from_disk(resolved_type)
        user_id_scope = kwargs.get("user_id", _FS_UNSET)
        thread_id = kwargs.get("thread_id")
        namespace = kwargs.get("namespace")

        knowledge_base_ids = kwargs.get("knowledge_base_ids")
        if (
            knowledge_base_ids
            and isinstance(query, str)
            and resolved_type == MemoryType.KNOWLEDGE_BASE
        ):
            return self._knowledge_base_scoped_search(
                query,
                limit,
                memory_id,
                frozenset(str(value) for value in knowledge_base_ids),
                user_id=user_id_scope,
                namespace=namespace,
            )

        if isinstance(query, dict):
            return self._filter_documents(
                resolved_type,
                query,
                limit,
                memory_id=memory_id,
                user_id=user_id_scope,
                thread_id=thread_id,
                namespace=namespace,
            )
        elif isinstance(query, str):
            return self._semantic_search(
                resolved_type,
                query,
                limit,
                memory_id=memory_id,
                user_id=user_id_scope,
                thread_id=thread_id,
                namespace=namespace,
                # Tools are ranked per agent (its own rows and shared ones);
                # every agent with the same MCP server has identical rows.
                agent_id=(
                    kwargs.get("agent_id", _FS_UNSET)
                    if resolved_type == MemoryType.TOOLBOX
                    else _FS_UNSET
                ),
            )
        else:
            raise ValueError("query must be either a dict filter or a string")

    def retrieve_skillbox_candidates(
        self,
        query: str,
        *,
        limit: int,
        statuses: List[str],
        agent_id: Optional[str],
        user_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Score only lifecycle/tenant-eligible skill documents.

        The generic FAISS index is global to the store. Filtering after its
        top-k can let ACTIVE or another tenant's skills crowd out a valid
        SHADOW candidate, so this dedicated background path narrows the
        documents before final ranking.
        """
        wanted = {str(status) for status in statuses}
        candidates: List[Dict[str, Any]] = []
        with self._locks[MemoryType.SKILLBOX]:
            for doc_id in self._indexes[MemoryType.SKILLBOX]:
                document = self._read_document(MemoryType.SKILLBOX, doc_id)
                if not document:
                    continue
                if document.get("status") not in wanted:
                    continue
                if document.get("agent_id") != agent_id:
                    continue
                if not user_scope_matches(
                    document.get("user_id"), user_id, MemoryType.SKILLBOX
                ):
                    continue
                candidates.append(document)

        embedding_provider = self._get_embedding_provider()
        scored: List[Tuple[float, Dict[str, Any]]] = []
        if embedding_provider is not None:
            query_embedding = embed_as_query(embedding_provider.get_embedding, query)
            for document in candidates:
                target = document.get("embedding")
                if not target:
                    continue
                similarity = self._cosine_similarity(query_embedding, target)
                if similarity is None:
                    continue
                document["score"] = float(similarity)
                scored.append((float(similarity), document))
        else:
            query_terms = set(str(query).lower().split())
            for document in candidates:
                applicability = " ".join(
                    str(document.get(field) or "")
                    for field in (
                        "name",
                        "description",
                        "preconditions",
                        "queries",
                    )
                )
                terms = set(applicability.lower().split())
                similarity = len(query_terms.intersection(terms)) / max(
                    len(query_terms.union(terms)), 1
                )
                document["score"] = float(similarity)
                scored.append((float(similarity), document))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [document for _, document in scored[: max(int(limit), 1)]]

    def retrieve_by_id(
        self, id: str, memory_store_type: Union[str, MemoryType, None] = None
    ) -> Optional[Dict[str, Any]]:
        if memory_store_type:
            memory_types = [self._normalize_memory_type(memory_store_type)]
        else:
            memory_types = list(MemoryType)

        for memory_type in memory_types:
            with self._locks[memory_type]:
                metadata = self._indexes.get(memory_type, {})
                if id in metadata:
                    return self._read_document(memory_type, id)
                # Another instance on this root (CLI, MCP server, UI) may have
                # written the file after this index was loaded.
                document = self._adopt_from_disk(memory_type, id)
                if document is not None:
                    try:
                        self._save_index(memory_type)
                    except (OSError, sqlite3.Error) as exc:
                        logger.debug("Index repair skipped for %s: %s", id, exc)
                    return document
                if memory_type == MemoryType.TOOL_LOG:
                    # Logs written before tool_log_id became the record ID.
                    for doc_id in list(metadata):
                        document = self._read_document(memory_type, doc_id)
                        if document and document.get("tool_log_id") == id:
                            return document
                if memory_type == MemoryType.PROSPECTS:
                    for doc_id in list(metadata):
                        document = self._read_document(memory_type, doc_id)
                        if document and document.get("prospect_id") == id:
                            return document
        return None

    def retrieve_by_name(
        self,
        name: str,
        memory_store_type: Union[str, MemoryType, None] = None,
        include_embedding: bool = False,
    ) -> Optional[Dict[str, Any]]:
        memory_types = (
            [self._normalize_memory_type(memory_store_type)]
            if memory_store_type
            else list(MemoryType)
        )
        for memory_type in memory_types:
            self._refresh_index_from_disk(MemoryType.CONVERSATION_MEMORY)
        with self._locks[memory_type]:
            for doc_id, meta in self._indexes[memory_type].items():
                if meta.get("name") == name:
                    document = self._read_document(memory_type, doc_id)
                    if not include_embedding and document:
                        document.pop("embedding", None)
                    return document
        return None

    def delete_observability_bundle(self, record_id, fingerprint):
        from ...observability.index import digest
        from ...observability.normalization import read_payload

        with self._locks[MemoryType.SHARED_MEMORY]:
            row = self.retrieve_by_id(record_id, MemoryType.SHARED_MEMORY)
            payload = read_payload(row) if row else None
            if (
                not payload
                or payload.get("record_type") != "observability_trace_bundle"
                or digest(payload) != fingerprint
            ):
                return False
            return self.delete_by_id(record_id, MemoryType.SHARED_MEMORY)

    def delete_by_id(
        self, id: str, memory_store_type: Union[str, MemoryType, None]
    ) -> bool:
        memory_type = self._normalize_memory_type(memory_store_type)
        self._refresh_index_from_disk(memory_type)
        with self._locks[memory_type]:
            metadata = self._indexes[memory_type]
            if (
                id not in metadata
                and self._adopt_from_disk(memory_type, id, as_baseline=True) is None
            ):
                return False
            file_path = self._document_path(memory_type, id)
            if file_path.exists():
                file_path.unlink()
            metadata.pop(id, None)
            self._save_index(memory_type)
            self._mark_vector_index_dirty(memory_type)
            return True

    def delete_by_name(
        self, name: str, memory_store_type: Union[str, MemoryType, None]
    ) -> bool:
        memory_type = self._normalize_memory_type(memory_store_type)
        with self._locks[memory_type]:
            metadata = self._indexes[memory_type]
            for doc_id, meta in list(metadata.items()):
                if meta.get("name") == name:
                    return self.delete_by_id(doc_id, memory_type)
        return False

    def delete_all(self, memory_store_type: Union[str, MemoryType, None]) -> bool:
        memory_type = self._normalize_memory_type(memory_store_type)
        with self._locks[memory_type]:
            store_path = self._store_paths[memory_type]
            for path in store_path.glob("*.json"):
                path.unlink()
            self._indexes[memory_type] = {}
            self._save_index(memory_type)
            self._mark_vector_index_dirty(memory_type)
            return True

    # Each observability query reads every document of its store, so trace
    # reads take as many rows per query as a query may return.
    observability_batch_size = 1000

    def observability_row_cursor(self, row: Dict[str, Any]) -> str:
        """Cursor that continues ``query_observability_records`` after ``row``.

        With it, trace reads take rows in batches. Without it they took one
        row per query, and each query reads every document of the store, so a
        store of a thousand records took a million reads (two minutes)."""
        from ..base import observability_cursor_after

        return observability_cursor_after(row)

    def list_all(
        self,
        memory_store_type: Union[str, MemoryType, None],
        user_id: Any = _FS_UNSET,
    ) -> List[Dict[str, Any]]:
        memory_type = self._normalize_memory_type(memory_store_type)
        self._refresh_index_from_disk(memory_type)
        documents: List[Dict[str, Any]] = []
        apply_user_filter = (
            user_id is not _FS_UNSET and memory_type in _FS_USER_SCOPED_TYPES
        )
        with self._locks[memory_type]:
            for doc_id in self._indexes[memory_type].keys():
                document = self._read_document(memory_type, doc_id)
                if not document:
                    continue
                if apply_user_filter and not self._user_id_scope_matches(
                    document, user_id, memory_type
                ):
                    continue
                documents.append(document)
        return documents

    def query_memory_observations(
        self,
        memory_store_type,
        *,
        agent_id=None,
        memory_ids=None,
        user_id=_ANY_USER,
        application_id=None,
        exclude_ids=(),
        limit=200,
    ):
        from ..base import _observation_matches

        kind = self._normalize_memory_type(memory_store_type)
        self._refresh_index_from_disk(kind)
        matches, safe_limit = [], max(1, min(int(limit), 1000))
        scope = dict(
            agent_id=agent_id,
            memory_ids=memory_ids,
            user_id=user_id,
            application_id=application_id,
            exclude_ids=exclude_ids,
        )
        with self._locks[kind]:
            for identifier, metadata in self._indexes[kind].items():
                document = None
                if "observation_scope_version" not in metadata:
                    # Upgrade old index entries lazily in memory, including
                    # read-only portals. Subsequent queries use cached scope.
                    document = self._read_document(kind, identifier)
                    if not document:
                        continue
                    metadata = self._build_metadata(document)
                    self._indexes[kind][identifier] = metadata
                if not _observation_matches({**metadata, "_id": identifier}, **scope):
                    continue
                document = document or self._read_document(kind, identifier)
                if _observation_matches(document, **scope):
                    matches.append(document)
                    if len(matches) == safe_limit:
                        break
        return matches

    def list_tool_logs(
        self,
        memory_id: Optional[str] = None,
        user_id: Any = _FS_UNSET,
        limit: int = 20,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Recent tool-log rows for a memory/thread (most-recent first).

        Native counterpart to the MongoDB provider's indexed query: reads every
        tool_log document and narrows in Python via the shared
        :func:`filter_tool_log_rows`, so the ``thread_id`` scoping that keeps the
        digest to one conversation behaves identically across providers.
        """
        rows = self.list_all(MemoryType.TOOL_LOG)
        return filter_tool_log_rows(
            rows,
            memory_id=memory_id,
            # The shared filter only knows its own "not supplied" marker.
            user_id=_ANY_USER if user_id is _FS_UNSET else user_id,
            thread_id=thread_id,
            limit=limit,
        )

    def retrieve_conversation_history_ordered_by_timestamp(
        self,
        memory_id: str,
        memory_type: Union[str, MemoryType, None] = None,
        limit: Optional[int] = None,
        user_id: Any = _FS_UNSET,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        resolved_type = self._normalize_memory_type(
            memory_type or MemoryType.CONVERSATION_MEMORY
        )
        apply_user_filter = user_id is not _FS_UNSET
        self._refresh_index_from_disk(MemoryType.CONVERSATION_MEMORY)
        with self._locks[resolved_type]:
            documents: List[Tuple[float, Dict[str, Any]]] = []
            for doc_id in self._indexes[resolved_type]:
                document = self._read_document(resolved_type, doc_id)
                if not document:
                    continue
                if document.get("memory_id") != memory_id:
                    continue
                if apply_user_filter and document.get("user_id") != user_id:
                    continue
                if thread_id is not None and str(
                    document.get("thread_id") or document.get("conversation_id") or ""
                ) != str(thread_id):
                    continue
                timestamp = self._coerce_timestamp(
                    document.get("timestamp") or document.get("created_at")
                )
                documents.append((timestamp, document))

        sorted_docs = sorted(documents, key=lambda item: item[0])
        final_docs = [doc for _, doc in sorted_docs]
        if limit:
            return final_docs[-limit:]
        return final_docs

    def compare_and_swap_shared_memory(self, memory_id, expected_content, content):
        """Use a bounded cross-process lock, then atomically replace the JSON row.

        SQLite supplies crash-released locking on all supported platforms. No
        network-filesystem locking guarantees are implied. Content-only updates
        leave the discovery index unchanged (its metadata has not changed).
        """
        memory_type = MemoryType.SHARED_MEMORY
        with self._locks[memory_type]:
            with closing(
                sqlite3.connect(
                    self.root_path / ".shared-memory-lock.sqlite3", timeout=5
                )
            ) as lock:
                lock.execute("BEGIN IMMEDIATE")
                try:
                    document = self._read_document(memory_type, memory_id)
                    if not document or document.get("content") != expected_content:
                        return False
                    document["content"] = content
                    document["updated_at"] = utc_now_iso()
                    self._write_document(
                        memory_type, memory_id, document, persist_index=False
                    )
                    return True
                finally:
                    lock.rollback()

    def update_by_id(
        self,
        id: str,
        data: Dict[str, Any],
        memory_store_type: Union[str, MemoryType, None],
    ) -> bool:
        memory_type = self._normalize_memory_type(memory_store_type)
        self._refresh_index_from_disk(memory_type)
        with self._locks[memory_type]:
            document = self._read_document(memory_type, id)
            if not document:
                return False
            document.update(self._normalize_document(data))
            document["_id"] = id
            document["id"] = id
            document["updated_at"] = utc_now_iso()
            self._write_document(memory_type, id, document)
            return True

    def get_observability_index(self):
        from ...observability.sql_index import SQLiteSpanIndex

        if not hasattr(self, "_observability_index"):
            self._observability_index = SQLiteSpanIndex(self.root_path)
        return self._observability_index

    def close(self) -> None:
        """No persistent connections to close; provided for API parity."""
        return

    def store_memagent(self, memagent: "MemAgentModel") -> str:  # noqa: F821
        memagent_dict = memagent.model_dump()
        agent_id = memagent_dict.get("agent_id") or str(uuid.uuid4())
        memagent_dict["agent_id"] = agent_id
        memagent_dict["_id"] = agent_id
        memagent_dict["id"] = agent_id
        # Saves replace the whole document, so carry the creation time over;
        # the agents list sorts by it.
        existing = self._read_document(MemoryType.MEMAGENT, agent_id) or {}
        now = datetime.now(timezone.utc).isoformat()
        memagent_dict["created_at"] = existing.get("created_at") or now
        memagent_dict["updated_at"] = now

        # The UI passes the persona as a dict; the SDK passes a Persona.
        if memagent.persona and hasattr(memagent.persona, "to_dict"):
            memagent_dict["persona"] = memagent.persona.to_dict()

        tools = memagent_dict.get("tools")
        if isinstance(tools, list):
            for tool in tools:
                if (
                    isinstance(tool, dict)
                    and "function" in tool
                    and callable(tool["function"])
                ):
                    tool.pop("function")

        self._write_document(MemoryType.MEMAGENT, agent_id, memagent_dict)
        self._sync_agent_tools_to_toolbox(agent_id, tools)
        return agent_id

    def delete_memagent(self, agent_id: str, cascade: bool = False) -> bool:
        if cascade:
            memagent = self.retrieve_memagent(agent_id)
            for memory_id in (memagent.memory_ids if memagent else None) or []:
                self.delete_memory_units(memory_id, agent_id=agent_id)
            for row in list(self.list_all(MemoryType.PROSPECTS) or []):
                if isinstance(row, dict) and row.get("agent_id") == agent_id:
                    row_id = row.get("_id") or row.get("id") or row.get("prospect_id")
                    if row_id:
                        self.delete_by_id(str(row_id), MemoryType.PROSPECTS)
            for row in list(self.list_all(MemoryType.SHARED_MEMORY) or []):
                if (
                    isinstance(row, dict)
                    and row.get("record_type") == "proactive_state"
                    and (
                        row.get("owner_agent_id") == agent_id
                        or row.get("agent_id") == agent_id
                    )
                ):
                    row_id = row.get("_id") or row.get("id") or row.get("memory_id")
                    if row_id:
                        self.delete_by_id(str(row_id), MemoryType.SHARED_MEMORY)
        return self.delete_by_id(agent_id, MemoryType.MEMAGENT)

    def update_memagent_memory_ids(self, agent_id: str, memory_ids: List[str]) -> bool:
        return self.update_by_id(
            agent_id, {"memory_ids": memory_ids}, MemoryType.MEMAGENT
        )

    def delete_memagent_memory_ids(self, agent_id: str) -> bool:
        return self.update_by_id(agent_id, {"memory_ids": []}, MemoryType.MEMAGENT)

    def list_memagents(self) -> List["MemAgentModel"]:
        from ...memagent import MemAgentModel

        documents = self.list_all(MemoryType.MEMAGENT) or []
        return [MemAgentModel.from_document(doc) for doc in documents]

    def retrieve_memagent(self, agent_id: str) -> Optional["MemAgentModel"]:
        document = self.retrieve_by_id(agent_id, MemoryType.MEMAGENT)
        if not document:
            return None

        from ...memagent import MemAgentModel

        return MemAgentModel.from_document(document)

    def supports_entity_memory(self) -> bool:
        return True

    def migrate_entity_memory_user_scope(self, *, memory_id: str, user_id: str) -> int:
        """Adopt anonymous entity rows under the filesystem provider write lock."""
        memory_type = MemoryType.ENTITY_MEMORY
        migrated = 0
        with self._locks[memory_type]:
            for document_id in list(self._indexes[memory_type]):
                document = self._read_document(memory_type, document_id)
                if not document:
                    continue
                if document.get("memory_id") != memory_id:
                    continue
                if document.get("user_id") is not None:
                    continue
                document["user_id"] = user_id
                self._write_document(memory_type, document_id, document)
                migrated += 1
        return migrated

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _initialize_storage(self) -> None:
        for memory_type in MemoryType:
            store_path = self.root_path / memory_type.value
            store_path.mkdir(parents=True, exist_ok=True)
            self._store_paths[memory_type] = store_path
            index = self._read_index_file(store_path)
            if index is None:
                index = self._rebuild_index_from_files(memory_type)
            self._indexes[memory_type] = index
            self._index_baselines[memory_type] = dict(index)
            self._index_signatures[memory_type] = self._index_signature(store_path)
            self._vector_state[memory_type] = {
                "index": None,
                "doc_ids": [],
                "dirty": True,
                # Bumped on every write; a rebuild only clears ``dirty`` when
                # no write landed while it ran outside the store lock.
                "generation": 0,
            }

    def _setup_embedding_provider(self, config: FileSystemConfig):
        if config.embedding_provider is None:
            return None
        if isinstance(config.embedding_provider, str):
            from ...embeddings import EmbeddingManager

            provider = EmbeddingManager(
                config.embedding_provider, config.embedding_config
            )
            logger.info(
                "Filesystem provider using explicit embedding provider: %s",
                provider.get_provider_info(),
            )
            return provider
        from ...embeddings import as_embedding_manager

        return as_embedding_manager(config.embedding_provider)

    def _get_embedding_provider(self):
        if self._embedding_provider is not None:
            return self._embedding_provider
        try:
            from ...embeddings import get_embedding_manager

            return get_embedding_manager()
        except Exception as exc:  # pragma: no cover - depends on env config
            logger.debug("Global embedding provider is not configured: %s", exc)
            return None

    def _normalize_memory_type(
        self, memory_type: Union[str, MemoryType, None]
    ) -> MemoryType:
        if memory_type is None:
            raise ValueError("memory_store_type or memory_type must be provided")
        if isinstance(memory_type, MemoryType):
            return memory_type
        return MemoryType(memory_type)

    def _convert_memory_unit(self, memory_unit: Any) -> Dict[str, Any]:
        if isinstance(memory_unit, dict):
            return dict(memory_unit)
        if hasattr(memory_unit, "model_dump"):
            return memory_unit.model_dump()
        if hasattr(memory_unit, "dict"):
            return memory_unit.dict()
        if hasattr(memory_unit, "__dict__"):
            return dict(memory_unit.__dict__)
        return dict(memory_unit)

    def _prepare_document(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Normalise a whole document for storage, stamping a default timestamp."""
        document = dict(data)
        if document.get("timestamp") is None:
            document["timestamp"] = utc_now_iso()
        return self._normalize_document(document)

    def _normalize_document(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """JSON-normalise ``data`` without adding fields.

        Partial updates go through here: a patch such as ``{"embedding": [...]}``
        must not receive ``timestamp=now`` or it reorders conversation history.
        """
        document = dict(data)

        tools = document.get("tools")
        if isinstance(tools, list):
            for tool in tools:
                if (
                    isinstance(tool, dict)
                    and "function" in tool
                    and callable(tool["function"])
                ):
                    tool.pop("function")

        persona = document.get("persona")
        if persona and hasattr(persona, "to_dict"):
            document["persona"] = persona.to_dict()

        # Ensure JSON-serializable payload
        document = json.loads(json.dumps(document, default=self._json_default_handler))
        return document

    def _json_default_handler(self, value: Any):
        if isinstance(value, (datetime,)):
            return value.isoformat()
        if hasattr(value, "model_dump"):
            return value.model_dump()
        if hasattr(value, "dict"):
            return value.dict()
        if hasattr(value, "value"):
            return value.value
        if callable(value):
            return None
        return str(value)

    def _write_document(
        self,
        memory_type: MemoryType,
        document_id: str,
        document: Dict[str, Any],
        *,
        persist_index: bool = True,
    ) -> None:
        # Serialize writers per store: ``store()`` runs on the caller's
        # thread while the conversation-embedding backfill worker calls
        # ``update_by_id`` concurrently; without the (re-entrant) lock the
        # two racers clobber each other's index tmp-file rename.
        with self._locks[memory_type]:
            file_path = self._document_path(memory_type, document_id)
            tmp_path = file_path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
            with tmp_path.open("w", encoding="utf-8") as handle:
                json.dump(document, handle, ensure_ascii=False)
            if (
                document.get("immutable_trace") is True
                and document.get("record_type") == "observability_trace_bundle"
            ):
                try:
                    # Atomic no-replace publication, including across processes.
                    os.link(tmp_path, file_path)
                except FileExistsError:
                    document = self._read_document(memory_type, document_id)
                    if not document:
                        raise RuntimeError("Existing immutable trace cannot be read")
                finally:
                    tmp_path.unlink(missing_ok=True)
            else:
                os.replace(tmp_path, file_path)

            metadata = self._indexes[memory_type]
            metadata[document_id] = self._build_metadata(document)
            if persist_index:
                self._save_index(memory_type)
                self._mark_vector_index_dirty(memory_type)

    def _document_path(self, memory_type: MemoryType, document_id: str) -> Path:
        # Every id-to-filename conversion goes through here, so a caller
        # supplied id can never resolve outside the store directory.
        return (
            self._store_paths[memory_type] / f"{_validate_record_id(document_id)}.json"
        )

    def _read_document(
        self, memory_type: MemoryType, document_id: str
    ) -> Optional[Dict[str, Any]]:
        try:
            file_path = self._document_path(memory_type, document_id)
        except ValueError:
            # An id that cannot name a file inside the store is a plain miss
            # for readers; only writers reject it loudly.
            return None
        try:
            stat = file_path.stat()
        except OSError:
            self._document_cache.forget(memory_type, document_id)
            return None
        # A file is rewritten by replacing it, so the same inode, size and
        # write time mean the same contents: parse it once, hand out copies.
        version = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        cached = self._document_cache.get(memory_type, document_id, version)
        if cached is not None:
            return cached
        try:
            with file_path.open("r", encoding="utf-8") as handle:
                doc = json.load(handle)
            if (
                memory_type == MemoryType.MEMAGENT
                and isinstance(doc, dict)
                and not doc.get("created_at")
            ):
                # Agents saved before created_at was recorded: use the file's
                # creation time (macOS/BSD), else its last write.
                created = getattr(stat, "st_birthtime", None) or stat.st_mtime
                doc["created_at"] = datetime.fromtimestamp(
                    created, timezone.utc
                ).isoformat()
            # Backward compat: migrate old conversation_id → thread_id on read
            if "conversation_id" in doc and "thread_id" not in doc:
                doc["thread_id"] = doc.pop("conversation_id")
            if (
                "associated_conversation_ids" in doc
                and "associated_thread_ids" not in doc
            ):
                doc["associated_thread_ids"] = doc.pop("associated_conversation_ids")
            self._document_cache.put(memory_type, document_id, version, doc)
            return doc
        except Exception as exc:
            logger.warning("Failed to read %s: %s", file_path, exc)
            return None

    def _build_metadata(self, document: Dict[str, Any]) -> Dict[str, Any]:
        timestamp = document.get("timestamp") or document.get("created_at")
        return {
            "id": document.get("id"),
            "name": document.get("name") or document.get("title"),
            "memory_id": document.get("memory_id"),
            "user_id": document.get("user_id"),
            "agent_id": document.get("agent_id"),
            "owner_agent_id": document.get("owner_agent_id"),
            "application_id": document.get("application_id"),
            "observation_scope_version": 1,
            "timestamp": timestamp,
            "has_embedding": bool(document.get("embedding")),
            "thread_id": document.get("thread_id") or document.get("conversation_id"),
        }

    @staticmethod
    def _index_signature(store_path: Path) -> Any:
        try:
            stat = (store_path / "index.json").stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _refresh_index_from_disk(self, memory_type: MemoryType) -> bool:
        """Pick up index entries written by another process since our last sync.

        One ``stat()`` per read path; when index.json changed on disk, merge
        it under the store lock while keeping this instance's own unsynced
        edits (additions, updates and removals relative to the baseline).
        Returns True when anything changed. The vector index is marked dirty
        so new documents become searchable without a restart.
        """
        store_path = self._store_paths.get(memory_type)
        if store_path is None:
            return False
        signature = self._index_signature(store_path)
        if signature is None or signature == self._index_signatures.get(memory_type):
            return False
        with self._locks[memory_type]:
            if signature == self._index_signatures.get(memory_type):
                return False
            on_disk = self._read_index_file(store_path)
            if on_disk is None:
                return False
            mine = self._indexes[memory_type]
            baseline = self._index_baselines.get(memory_type, {})
            merged = dict(on_disk)
            for doc_id in baseline:
                if doc_id not in mine:
                    merged.pop(doc_id, None)
            for doc_id, meta in mine.items():
                if doc_id not in baseline or baseline[doc_id] != meta:
                    merged[doc_id] = meta
            changed = merged != mine
            mine.clear()
            mine.update(merged)
            self._index_baselines[memory_type] = dict(on_disk)
            self._index_signatures[memory_type] = signature
            if changed:
                self._mark_vector_index_dirty(memory_type)
        return changed

    def _read_index_file(self, store_path: Path) -> Optional[Dict[str, Dict[str, Any]]]:
        """Return the on-disk index items, or ``None`` when missing or corrupt."""
        index_path = store_path / "index.json"
        if not index_path.exists():
            return None
        try:
            with index_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            items = payload.get("items")
            if isinstance(items, dict):
                return items
            logger.warning("Index %s has no items mapping; rebuilding", index_path)
        except Exception as exc:
            logger.warning("Failed to load index from %s: %s", index_path, exc)
        return None

    def _rebuild_index_from_files(
        self, memory_type: MemoryType
    ) -> Dict[str, Dict[str, Any]]:
        """Recreate index metadata from the documents present in the store."""
        store_path = self._store_paths[memory_type]
        rebuilt: Dict[str, Dict[str, Any]] = {}
        for path in sorted(store_path.glob("*.json")):
            if path.name == "index.json":
                continue
            document = self._read_document(memory_type, path.stem)
            if document:
                rebuilt[path.stem] = self._build_metadata(document)
        return rebuilt

    @contextmanager
    def _cross_process_index_lock(self):
        """Serialize index.json read-merge-write across processes on one root.

        The CLI, MCP server and UI each hold their own provider instance over
        the same directory; SQLite gives crash-released locking everywhere.
        """
        with closing(
            sqlite3.connect(self.root_path / ".index-lock.sqlite3", timeout=5)
        ) as lock:
            lock.execute("BEGIN IMMEDIATE")
            try:
                yield
            finally:
                lock.rollback()

    def _save_index(self, memory_type: MemoryType) -> None:
        """Persist this instance's index changes without dropping others'.

        The in-memory index is a snapshot plus local edits. Reload the file,
        apply only what changed here since the last sync (additions, updates
        and removals relative to the baseline) and write the merge back, so
        two instances on one root never orphan each other's records.
        """
        store_path = self._store_paths[memory_type]
        index_path = store_path / "index.json"
        mine = self._indexes[memory_type]
        baseline = self._index_baselines.get(memory_type, {})
        with self._cross_process_index_lock():
            on_disk = self._read_index_file(store_path)
            if on_disk is None:
                on_disk = self._rebuild_index_from_files(memory_type)
            merged = dict(on_disk)
            for doc_id in baseline:
                if doc_id not in mine:
                    merged.pop(doc_id, None)
            for doc_id, meta in mine.items():
                if doc_id not in baseline or baseline[doc_id] != meta:
                    merged[doc_id] = meta
            # Unique tmp name: two threads saving the same index must never
            # race on one shared tmp path (os.replace of a missing file
            # raises ENOENT).
            tmp_path = index_path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
            payload = {"version": self.INDEX_VERSION, "items": merged}
            with tmp_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            os.replace(tmp_path, index_path)
        # Keep the dict identity: callers hold references to it under the lock.
        mine.clear()
        mine.update(merged)
        self._index_baselines[memory_type] = dict(merged)
        self._index_signatures[memory_type] = self._index_signature(store_path)

    def _adopt_from_disk(
        self,
        memory_type: MemoryType,
        document_id: str,
        *,
        as_baseline: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Index a document another instance wrote after this index was loaded.

        Returns the document, or ``None`` when no such file exists (or the id
        cannot name a file). With ``as_baseline`` the entry also counts as
        already synced, so a following removal propagates to index.json.
        """
        document = self._read_document(memory_type, document_id)
        if not document:
            return None
        metadata = self._build_metadata(document)
        self._indexes[memory_type][document_id] = metadata
        if as_baseline:
            self._index_baselines[memory_type][document_id] = metadata
        return document

    @staticmethod
    def _user_id_scope_matches(
        document: Dict[str, Any], user_id: Any, memory_type: Any = None
    ) -> bool:
        """Return True when ``document`` is visible to the given tenant scope.

        ``_FS_UNSET`` disables filtering entirely. Any other value enforces
        strict equality — ``None`` only matches rows where ``user_id`` is
        missing or literally ``None`` — except that a user also sees the
        agent-wide rows (no user) of AGENT_WIDE_STORES (``user_scope_matches``).
        """
        if user_id is _FS_UNSET:
            return True
        return user_scope_matches(document.get("user_id"), user_id, memory_type)

    @classmethod
    def _metadata_scope_may_match(
        cls,
        meta: Dict[str, Any],
        memory_id: Optional[str],
        user_id: Any,
        memory_type: Any = None,
    ) -> bool:
        """Cheap pre-filter on index metadata; the document check still runs.

        Index rows written before a field was recorded lack the key and stay
        eligible so the document-level filter decides for them.
        """
        if memory_id and "memory_id" in meta and meta.get("memory_id") != memory_id:
            return False
        if "user_id" in meta and not cls._user_id_scope_matches(
            meta, user_id, memory_type
        ):
            return False
        return True

    @staticmethod
    def _retrieval_scope_matches(
        document: Dict[str, Any],
        *,
        thread_id: Optional[str] = None,
        namespace: Optional[str] = None,
    ) -> bool:
        """Apply exact episodic/knowledge boundaries before ranking."""
        if thread_id is not None:
            document_thread_id = document.get("thread_id") or document.get(
                "conversation_id"
            )
            if str(document_thread_id or "") != str(thread_id):
                return False
        if namespace is not None:
            content = document.get("content")
            nested = content if isinstance(content, dict) else {}
            document_namespace = document.get("namespace") or nested.get("namespace")
            if str(document_namespace or "") != str(namespace):
                return False
        return True

    @staticmethod
    def _memory_scope_matches(
        document: Dict[str, Any],
        memory_id: Optional[str],
        knowledge_base_ids: Optional[frozenset] = None,
    ) -> bool:
        """``memory_id`` boundary, widened to rows of attached knowledge bases."""
        if knowledge_base_ids:
            if str(document.get("knowledge_base_id") or "") in knowledge_base_ids:
                return True
            return bool(memory_id) and document.get("memory_id") == memory_id
        return not memory_id or document.get("memory_id") == memory_id

    def _filter_documents(
        self,
        memory_type: MemoryType,
        filters: Dict[str, Any],
        limit: int,
        memory_id: Optional[str],
        user_id: Any = _FS_UNSET,
        thread_id: Optional[str] = None,
        namespace: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        matches: List[Dict[str, Any]] = []
        with self._locks[memory_type]:
            for doc_id in self._indexes[memory_type]:
                document = self._read_document(memory_type, doc_id)
                if not document:
                    continue
                if memory_id and document.get("memory_id") != memory_id:
                    continue
                if not self._user_id_scope_matches(document, user_id, memory_type):
                    continue
                if not self._retrieval_scope_matches(
                    document, thread_id=thread_id, namespace=namespace
                ):
                    continue
                if all(document.get(k) == v for k, v in filters.items()):
                    matches.append(document)
                    if limit and len(matches) >= limit:
                        break
        return matches

    def _embed_tool_rows(self, embedding_provider) -> None:
        """Embed toolbox rows stored without a vector, once, on first search.

        Tools are bound at startup as metadata only (Toolbox.register_tool
        leaves embedding to the provider), and this provider does not embed
        on store. Without vectors they could not be ranked beside tools that
        have one, such as a connected MCP server's.
        """
        from ...long_term.procedural.toolbox.indexing import (
            NOT_SEARCHABLE,
            embed_documents,
            row_type,
            search_text,
        )

        with self._locks[MemoryType.TOOLBOX]:
            pending = [
                doc_id
                for doc_id, meta in self._indexes[MemoryType.TOOLBOX].items()
                if not meta.get("has_embedding")
                and doc_id not in self._unembeddable_tool_rows
            ]
        rows = []
        for doc_id in pending:
            document = self._read_document(MemoryType.TOOLBOX, doc_id)
            text = search_text(document or {})
            if not document or row_type(document) in NOT_SEARCHABLE or not text:
                self._unembeddable_tool_rows.add(doc_id)
                continue
            rows.append((doc_id, text))
        if not rows:
            return
        try:
            vectors = embed_documents(embedding_provider, [text for _, text in rows])
        except Exception as exc:
            logger.debug("Toolbox rows were not embedded: %s", exc)
            return
        for (doc_id, _), vector in zip(rows, vectors):
            self.update_by_id(doc_id, {"embedding": vector}, MemoryType.TOOLBOX)

    def _semantic_search(
        self,
        memory_type: MemoryType,
        query: str,
        limit: int,
        memory_id: Optional[str],
        user_id: Any = _FS_UNSET,
        thread_id: Optional[str] = None,
        namespace: Optional[str] = None,
        agent_id: Any = _FS_UNSET,
    ) -> List[Dict[str, Any]]:
        embedding_provider = self._get_embedding_provider()
        if embedding_provider is not None and memory_type == MemoryType.TOOLBOX:
            self._embed_tool_rows(embedding_provider)
        if embedding_provider is None:
            logger.debug(
                "Embedding provider not configured; falling back to keyword search"
            )
            return self._keyword_search(
                memory_type,
                query,
                limit,
                memory_id,
                user_id=user_id,
                thread_id=thread_id,
                namespace=namespace,
                agent_id=agent_id,
            )

        # Documents created while embeddings were disabled have no vector to
        # rank. A later global embedder must not turn exact scoped recall into
        # a false miss or spend tokens embedding a query that cannot match.
        with self._locks[memory_type]:
            has_scoped_embedding = any(
                bool(meta.get("has_embedding"))
                and (not memory_id or meta.get("memory_id") == memory_id)
                and self._user_id_scope_matches(meta, user_id, memory_type)
                and (
                    thread_id is None
                    or str(meta.get("thread_id") or "") == str(thread_id)
                )
                for meta in self._indexes[memory_type].values()
            )
        if not has_scoped_embedding:
            return self._keyword_search(
                memory_type,
                query,
                limit,
                memory_id,
                user_id=user_id,
                thread_id=thread_id,
                namespace=namespace,
                agent_id=agent_id,
            )

        if self._faiss is None or np is None:
            logger.debug(
                "FAISS/numpy unavailable; falling back to brute-force cosine search"
            )
            matches = self._brute_force_search(
                memory_type,
                query,
                limit,
                memory_id,
                embedding_provider,
                user_id=user_id,
                thread_id=thread_id,
                namespace=namespace,
                agent_id=agent_id,
            )
            return matches or self._keyword_search(
                memory_type,
                query,
                limit,
                memory_id,
                user_id=user_id,
                thread_id=thread_id,
                namespace=namespace,
                agent_id=agent_id,
            )

        # A global FAISS top-k followed by filtering can return a false miss
        # when another thread/namespace crowds the requested scope. Rank only
        # eligible documents for explicitly scoped recall.
        if thread_id is not None or namespace is not None:
            matches = self._brute_force_search(
                memory_type,
                query,
                limit,
                memory_id,
                embedding_provider,
                user_id=user_id,
                thread_id=thread_id,
                namespace=namespace,
                agent_id=agent_id,
            )
            return matches or self._keyword_search(
                memory_type,
                query,
                limit,
                memory_id,
                user_id=user_id,
                thread_id=thread_id,
                namespace=namespace,
                agent_id=agent_id,
            )

        query_embedding = embed_as_query(embedding_provider.get_embedding, query)
        query_vector = self._normalize_vector(
            np.array(query_embedding, dtype="float32")
        )

        index, doc_ids = self._ensure_vector_index(
            memory_type, dimension=int(query_vector.shape[0])
        )
        if index is None or not doc_ids:
            return self._keyword_search(
                memory_type,
                query,
                limit,
                memory_id,
                user_id=user_id,
                thread_id=thread_id,
                namespace=namespace,
                agent_id=agent_id,
            )

        top_k = max(limit or 1, 1)
        # A global top-k followed by memory_id/user_id filtering gives a small
        # tenant a false miss when a larger one fills every slot. Narrow the
        # candidates from index metadata first (no document reads for other
        # tenants) and widen to the whole index when the scope is still short.
        eligible: Optional[set] = None
        if memory_id or user_id is not _FS_UNSET or agent_id is not _FS_UNSET:
            with self._locks[memory_type]:
                eligible = {
                    doc_id
                    for doc_id, meta in self._indexes[memory_type].items()
                    if self._metadata_scope_may_match(
                        meta, memory_id, user_id, memory_type
                    )
                    and self._agent_scope_matches(meta, agent_id)
                }
            if not eligible:
                return self._keyword_search(
                    memory_type,
                    query,
                    limit,
                    memory_id,
                    user_id=user_id,
                    thread_id=thread_id,
                    namespace=namespace,
                    agent_id=agent_id,
                )
        wanted = top_k if eligible is None else min(top_k, len(eligible))

        matches: List[Dict[str, Any]] = []
        k = min(top_k * 4, len(doc_ids))
        while True:
            distances, indices = index.search(query_vector.reshape(1, -1), k)
            matches = []
            for position, score in zip(indices[0], distances[0]):
                if position < 0 or position >= len(doc_ids):
                    continue
                doc_id = doc_ids[position]
                if eligible is not None and doc_id not in eligible:
                    continue
                document = self._read_document(memory_type, doc_id)
                if not document:
                    continue
                if memory_id and document.get("memory_id") != memory_id:
                    continue
                if not self._user_id_scope_matches(document, user_id, memory_type):
                    continue
                if not self._retrieval_scope_matches(
                    document, thread_id=thread_id, namespace=namespace
                ):
                    continue
                document["score"] = float(score)
                matches.append(document)
                if len(matches) >= top_k:
                    break
            if len(matches) >= wanted or k >= len(doc_ids):
                break
            k = len(doc_ids)
        return matches or self._keyword_search(
            memory_type,
            query,
            limit,
            memory_id,
            user_id=user_id,
            thread_id=thread_id,
            namespace=namespace,
            agent_id=agent_id,
        )

    @staticmethod
    def _agent_scope_matches(record: Dict[str, Any], agent_id: Any) -> bool:
        """A row of this agent, or one no agent owns (the toolbox ranks per agent)."""
        return agent_id is _FS_UNSET or record.get("agent_id") in (None, agent_id)

    def _brute_force_search(
        self,
        memory_type: MemoryType,
        query: str,
        limit: int,
        memory_id: Optional[str],
        embedding_provider=None,
        user_id: Any = _FS_UNSET,
        thread_id: Optional[str] = None,
        namespace: Optional[str] = None,
        knowledge_base_ids: Optional[frozenset] = None,
        agent_id: Any = _FS_UNSET,
    ) -> List[Dict[str, Any]]:
        embedding_provider = embedding_provider or self._get_embedding_provider()
        if embedding_provider is None:
            return self._keyword_search(
                memory_type,
                query,
                limit,
                memory_id,
                user_id=user_id,
                thread_id=thread_id,
                namespace=namespace,
                knowledge_base_ids=knowledge_base_ids,
                agent_id=agent_id,
            )

        query_embedding = embed_as_query(embedding_provider.get_embedding, query)
        query_vector = (
            np.array(query_embedding, dtype="float32") if np else query_embedding
        )

        scored: List[Tuple[float, Dict[str, Any]]] = []
        with self._locks[memory_type]:
            for doc_id in self._indexes[memory_type]:
                document = self._read_document(memory_type, doc_id)
                if not document or "embedding" not in document:
                    continue
                if not self._memory_scope_matches(
                    document, memory_id, knowledge_base_ids
                ):
                    continue
                if not self._user_id_scope_matches(document, user_id, memory_type):
                    continue
                if not self._agent_scope_matches(document, agent_id):
                    continue
                if not self._retrieval_scope_matches(
                    document, thread_id=thread_id, namespace=namespace
                ):
                    continue
                target = document["embedding"]
                similarity = self._cosine_similarity(query_vector, target)
                if similarity is None:
                    continue
                document["score"] = similarity
                scored.append((similarity, document))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[: limit or 1]]

    def _keyword_search(
        self,
        memory_type: MemoryType,
        query: str,
        limit: int,
        memory_id: Optional[str],
        user_id: Any = _FS_UNSET,
        thread_id: Optional[str] = None,
        namespace: Optional[str] = None,
        knowledge_base_ids: Optional[frozenset] = None,
        agent_id: Any = _FS_UNSET,
    ) -> List[Dict[str, Any]]:
        if not query:
            return []
        needle = query.lower().strip()
        query_terms = set(re.findall(r"[a-z0-9_]+", needle))
        scored: List[Tuple[float, Dict[str, Any]]] = []
        with self._locks[memory_type]:
            for doc_id in self._indexes[memory_type]:
                document = self._read_document(memory_type, doc_id)
                if not document:
                    continue
                if not self._memory_scope_matches(
                    document, memory_id, knowledge_base_ids
                ):
                    continue
                if not self._user_id_scope_matches(document, user_id, memory_type):
                    continue
                if not self._agent_scope_matches(document, agent_id):
                    continue
                if not self._retrieval_scope_matches(
                    document, thread_id=thread_id, namespace=namespace
                ):
                    continue
                haystacks = [
                    str(document.get("content", "")),
                    str(document.get("name", "")),
                    str(document.get("title", "")),
                ]
                if memory_type == MemoryType.TOOL_LOG:
                    haystacks.extend(
                        str(document.get(field) or "")
                        for field in ("tool_name", "arguments", "result", "error")
                    )
                if memory_type == MemoryType.PROSPECTS:
                    haystacks.extend(
                        str(document.get(field) or "")
                        for field in (
                            "predicted_situation",
                            "message",
                            "dedup_key",
                            "status",
                        )
                    )
                searchable = "\n".join(haystacks).lower()
                if needle in searchable:
                    score = 2.0
                else:
                    document_terms = set(re.findall(r"[a-z0-9_]+", searchable))
                    overlap = len(query_terms.intersection(document_terms))
                    minimum_overlap = (
                        1
                        if len(query_terms) <= 2
                        else max(2, (len(query_terms) + 4) // 5)
                    )
                    if overlap < minimum_overlap:
                        continue
                    coverage = overlap / max(len(query_terms), 1)
                    specificity = overlap / max(len(document_terms), 1)
                    score = coverage + (0.2 * specificity)
                ranked = dict(document)
                ranked["score"] = float(score)
                scored.append((float(score), ranked))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [document for _, document in scored[: max(int(limit or 1), 1)]]

    def _knowledge_base_scoped_search(
        self,
        query: str,
        limit: int,
        memory_id: Optional[str],
        knowledge_base_ids: frozenset,
        user_id: Any = _FS_UNSET,
        namespace: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Knowledge recall over the attached knowledge bases and ``memory_id``.

        Ingested chunks carry their ``knowledge_base_id``, not an agent's
        memory_id. Like other explicitly scoped recall, rank only the eligible
        rows (a global FAISS top-k could be filled by other knowledge bases).
        """
        options = {
            "user_id": user_id,
            "namespace": namespace,
            "knowledge_base_ids": knowledge_base_ids,
        }
        matches = self._brute_force_search(
            MemoryType.KNOWLEDGE_BASE, query, limit, memory_id, **options
        )
        return matches or self._keyword_search(
            MemoryType.KNOWLEDGE_BASE, query, limit, memory_id, **options
        )

    def _ensure_vector_index(
        self, memory_type: MemoryType, dimension: Optional[int] = None
    ) -> Tuple[Optional[Any], List[str]]:
        """The FAISS index (and its document ids) for one embedding size.

        A store can hold embeddings of several sizes when more than one
        embedding model wrote to it (a plugin's MCP server and the chat, say).
        Vectors of different sizes cannot be compared, so each size gets its
        own index and a query searches the one matching its own size;
        ``dimension=None`` returns the largest group.
        """
        if np is None or self._faiss is None:
            return None, []
        state = self._vector_state[memory_type]
        if state["index"] is None or state.get("dirty"):
            grouped: Dict[int, Tuple[List[str], List[Any]]] = {}
            with self._locks[memory_type]:
                generation = state.get("generation", 0)
                for doc_id in self._indexes[memory_type]:
                    document = self._read_document(memory_type, doc_id)
                    if not document:
                        continue
                    embedding = document.get("embedding")
                    if not embedding:
                        continue
                    vector = self._normalize_vector(
                        np.array(flatten_vector(embedding), dtype="float32")
                    )
                    ids, vectors = grouped.setdefault(int(vector.shape[0]), ([], []))
                    ids.append(doc_id)
                    vectors.append(vector)

            indexes: Dict[int, Tuple[Any, List[str]]] = {}
            for size, (ids, vectors) in grouped.items():
                index = self._faiss.IndexFlatIP(size)
                index.add(np.stack(vectors, axis=0))
                indexes[size] = (index, ids)
            if len(indexes) > 1:
                logger.info(
                    "%s store for %s holds embeddings of %d sizes (%s); a query "
                    "only searches rows embedded at its own size",
                    self.__class__.__name__,
                    memory_type.value,
                    len(indexes),
                    ", ".join(
                        f"{size}: {len(ids)}"
                        for size, (_, ids) in sorted(indexes.items())
                    ),
                )

            with self._locks[memory_type]:
                state["index"] = indexes or None
                state["doc_ids"] = []
                # A write that landed after the read phase bumped the generation;
                # leave ``dirty`` set so the next search rebuilds instead of
                # hiding that record until some later write.
                if state.get("generation", 0) == generation:
                    state["dirty"] = False

        indexes = state["index"] or {}
        if not indexes:
            return None, []
        if dimension is None:
            dimension = max(indexes, key=lambda size: len(indexes[size][1]))
        index, doc_ids = indexes.get(int(dimension), (None, []))
        return index, list(doc_ids)

    def _mark_vector_index_dirty(self, memory_type: MemoryType) -> None:
        if memory_type == MemoryType.KNOWLEDGE_BASE:
            self._composed_vector_cache = None
        if memory_type not in self._vector_state:
            return
        state = self._vector_state[memory_type]
        state["dirty"] = True
        state["generation"] = state.get("generation", 0) + 1

    def _cosine_similarity(
        self, vector_a: Union[List[float], Any], vector_b: Union[List[float], Any]
    ) -> Optional[float]:
        # Flatten first: a document embedded with a nested [[...]] shape must
        # still score; a dimension mismatch is None and the document is skipped
        # instead of aborting brute-force retrieval.
        return cosine(flatten_vector(vector_a), flatten_vector(vector_b))

    def _normalize_vector(self, vector: np.ndarray) -> np.ndarray:
        if np is None:
            return vector
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    def _coerce_timestamp(self, value: Any) -> float:
        # Conversation rows without an offset were written with datetime.now().
        epoch = to_epoch(value, naive="local")
        return time.time() if epoch is None else epoch

    def _delete_scope_rows(self, memory_type, rows) -> int:
        """Delete one store's delete_scope rows with a single index write."""
        memory_type = self._normalize_memory_type(memory_type)
        ids = {
            str(row.get("_id") or row.get("id"))
            for row in rows
            if row.get("_id") or row.get("id")
        }
        if not ids:
            return 0
        self._refresh_index_from_disk(memory_type)
        deleted = 0
        with self._locks[memory_type]:
            metadata = self._indexes[memory_type]
            for doc_id in ids:
                file_path = self._document_path(memory_type, doc_id)
                existed = doc_id in metadata or file_path.exists()
                if file_path.exists():
                    file_path.unlink()
                metadata.pop(doc_id, None)
                deleted += int(existed)
            self._save_index(memory_type)
            self._mark_vector_index_dirty(memory_type)
        return deleted

    def _delete_memory_units_by_memory_id(
        self, memory_id: str, memory_type: MemoryType
    ) -> None:
        # Rows another instance on this root wrote must go too.
        self._refresh_index_from_disk(memory_type)
        with self._locks[memory_type]:
            metadata = self._indexes[memory_type]
            for doc_id, meta in list(metadata.items()):
                if meta.get("memory_id") == memory_id:
                    file_path = self._document_path(memory_type, doc_id)
                    if file_path.exists():
                        file_path.unlink()
                    metadata.pop(doc_id, None)
            self._save_index(memory_type)
            self._mark_vector_index_dirty(memory_type)
