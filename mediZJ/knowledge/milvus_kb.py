"""
医学知识库（Milvus）— 三路混合检索（Milvus 2.5+ 内置中文 BM25 Function 优化版）

检索路径：
  Path 1 — 稠密向量 : bge-small-zh-v1.5 → Milvus IP ANN
  Path 2 — 内置 BM25 稀疏 : 原始文本字符串流 → Milvus 内置结巴分词与标准 BM25 评分
  Path 3 — 医学实体精确匹配 : jieba + 内存倒排索引

融合策略：Milvus RRF (Path1+2) + App-level Entity Boost (Path3)

兼容性：search() 签名与返回值结构保持不变，所有 Skill 无需改动
"""
import json
import math
import os
import threading
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
from loguru import logger

from pymilvus import (
    MilvusClient, DataType,
    AnnSearchRequest, RRFRanker,
    Function, FunctionType,
)
from mediZJ.core.education_search import EducationSearchCache, index_revision, invalidate_index, public_query, supplemental_search
from mediZJ.knowledge.entity_index import MedicalEntityIndex
from mediZJ.knowledge.passage_relevance import ENTITY_BONUS, RRF_K, verify_passages
from mediZJ.memory.embedding import load_embedding_model

COLLECTION_NAME = "medical_knowledge_v2"

# 语义相关性门控阈值（余弦相似度）。低于该值的召回视为不相关，直接不返回，
# 避免库内没有对应文档时把最相近的无关文档当成证据引用。
# 实测标定（bge-small-zh-v1.5，clinical_guideline）：命中 0.81~0.84，未命中 0.49~0.59。
# 设为 0 可关闭门控，回退到改动前行为。
_DEFAULT_MIN_RELEVANCE = float(os.getenv("KB_MIN_RELEVANCE", "0.65"))


def _cosine_relevance(query_vector, doc_vector) -> Optional[float]:
    """query 与文档向量的余弦相似度（两侧均已 L2 归一化，点积即余弦）

    拿不到向量时返回 None —— 上层视为放行，保证检索不因缺少相关度而整体失效。
    """
    if doc_vector is None or query_vector is None:
        return None
    try:
        return float(np.dot(np.asarray(query_vector), np.asarray(doc_vector)))
    except (TypeError, ValueError) as e:
        logger.warning(f"Relevance computation failed: {e}")
        return None


def join_document_chunks(chunks: List[Dict[str, Any]]) -> str:
    """按写入时的顺序拼回原文，去掉分块时复制的 100 字上下文。"""
    parts = []
    previous = ""
    for chunk in sorted(chunks, key=lambda item: item["chunk_id"]):
        text = chunk["content"]
        overlap = min(100, len(text))
        if previous and len(previous) > 100 and previous.endswith(text[:overlap]):
            parts.append(text[overlap:])
        else:
            if parts:
                parts.append("\n")
            parts.append(text)
        previous = text
    return "".join(parts)


def _serialized(func):
    """串行化 Milvus 客户端调用（pymilvus 对本地文件型客户端无线程安全保证）"""
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        # 补检属于可选工作，不能和主请求一起排队等待同一个本地客户端。
        if not self._client_lock.acquire(blocking=not supplemental_search.get()):
            raise TimeoutError("知识库忙，跳过补充检索")
        try:
            return func(self, *args, **kwargs)
        finally:
            self._client_lock.release()
    return wrapper


# ---- Trace 集成（可选）----
try:
    from mediZJ.trace import get_current_trace_id, traced_span, SpanType, ToolAttributes as TraceToolAttrs
    _TRACE_AVAILABLE = True
except ImportError:
    _TRACE_AVAILABLE = False
    traced_span = None  # type: ignore
    SpanType = None  # type: ignore
    TraceToolAttrs = None  # type: ignore


@contextmanager
def _noop_ctx():
    yield None


class MedicalKnowledgeBase:
    """医学知识库（单例）"""

    _instance = None
    _creation_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._creation_lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._client_lock = threading.RLock()
                cls._instance = instance
            return cls._instance

    @_serialized
    def __init__(
        self,
        db_path: Optional[str] = None,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = "BAAI/bge-small-zh-v1.5",
    ):
        if db_path is None:
            import os
            db_path = os.path.join(os.path.dirname(__file__), "data", "milvus_lite.db")
        if hasattr(self, "_initialized"):
            return

        self.db_path = db_path
        self.collection_name = collection_name

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        # ---- Embedding 模型（进程内共享缓存实例） ----
        self.embedding_model = load_embedding_model(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded (dimension={self.embedding_dim})")

        # ---- Milvus Client ----
        logger.info(f"Connecting to Milvus Lite: {db_path}")
        # Lite 通过本地套接字通信，空闲探活会触发服务端 too_many_pings 并断开连接。
        self.milvus_client = MilvusClient(
            db_path, grpc_options={"grpc.keepalive_permit_without_calls": False}
        )

        # ---- 创建 Collection ----
        if not self.milvus_client.has_collection(collection_name):
            logger.info(f"Creating collection: {collection_name}")
            self._create_collection()

        # ---- Entity Index ----
        self.entity_index = MedicalEntityIndex()
        self._build_entity_index()

        self._initialized = True

    # ------------------------------------------------------------------
    # Schema 创建 (Milvus内置端到端全文检索方案)
    # ------------------------------------------------------------------

    def _create_collection(self):
        """创建内置中文分词与 BM25 Function 的显式 Schema"""
        schema = MilvusClient.create_schema(
            auto_id=True, enable_dynamic_field=True,
        )

        schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=256)
        schema.add_field("doc_type", DataType.VARCHAR, max_length=64)
        schema.add_field("chunk_id", DataType.INT64)
        schema.add_field("total_chunks", DataType.INT64)

        # 为原始文本添加内置中文 Jieba 分析器
        schema.add_field(
            "text", DataType.VARCHAR, max_length=65535,
            analyzer_params={"type": "chinese"}
        )

        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.embedding_dim)
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)

        # 声明内置 BM25 Function
        # 数据落盘时，Milvus 会自动调用此 Function 将 text 离线分词并转化为稀疏向量进行存储
        bm25_fn = Function(
            name="text_bm25_emb",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=["sparse_vector"]
        )
        schema.add_function(bm25_fn)

        index_params = self.milvus_client.prepare_index_params()
        index_params.add_index("dense_vector", index_type="FLAT", metric_type="IP")

        # 将 metric_type 改为标准的 BM25 评分机制
        index_params.add_index(
            "sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25",
        )

        self.milvus_client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        logger.info("Collection created successfully with native Chinese BM25 Function.")

    def _build_entity_index(self):
        """从当前 collection 的文档文本构建实体倒排索引"""
        try:
            rows = self.milvus_client.query(
                collection_name=self.collection_name,
                filter="id >= 0",
                output_fields=["doc_id", "text"],
                limit=16384,
            )
        except Exception as e:
            logger.warning(f"Failed to query docs for entity index: {e}")
            return

        if not rows:
            return

        # 按 doc_id 聚合所有 chunk 文本（避免仅取 chunk_0 遗漏关键实体）
        docs_by_id: dict = {}
        for row in rows:
            doc_id = row.get("doc_id", "")
            text = row.get("text", "")
            if doc_id and text:
                if doc_id not in docs_by_id:
                    docs_by_id[doc_id] = text
                else:
                    docs_by_id[doc_id] += "\n" + text

        docs = [{"doc_id": k, "text": v} for k, v in docs_by_id.items()]

        self.entity_index.build_from_kb(docs)

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 1024, overlap: int = 100) -> List[str]:
        if chunk_size <= 0 or not 0 <= overlap < chunk_size:
            raise ValueError("分块长度必须为正，重叠长度应小于分块长度且不能为负")
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start = end - overlap
        return chunks

    # ------------------------------------------------------------------
    # 文档 CRUD
    # ------------------------------------------------------------------

    @_serialized
    def add_documents(
        self, documents: List[Dict[str, Any]], chunk_size: int = 1024,
    ) -> int:
        """
        添加文档到知识库（分块 + 稠密向量化 + 插入）。
        内置 BM25 稀疏向量无需传入，会在 Milvus 端自动生成。
        """
        if not documents:
            logger.warning("No documents to add")
            return 0

        rows = self._document_rows(documents, chunk_size)
        self._insert_rows(rows)
        for doc in documents:
            self.entity_index.add_document(doc["id"], doc["content"])
        return len(rows)

    def _document_rows(
        self, documents: List[Dict[str, Any]], chunk_size: int
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for doc in documents:
            text = doc["content"]
            if not text.strip():
                raise ValueError("文档内容不能为空")
            chunks = self._chunk_text(text, chunk_size=chunk_size)
            meta = doc.get("metadata") or {}
            for index, content in enumerate(chunks):
                rows.append({
                    "doc_id": doc["id"], "doc_type": meta.get("type", ""),
                    "chunk_id": index, "total_chunks": len(chunks), "text": content,
                    **{key: meta.get(key) or "" for key in (
                        "disease", "source", "filename", "content_hash", "version",
                        "published_at", "reviewed_at", "applicable_population",
                    )},
                })
        vectors = self.embedding_model.encode([row["text"] for row in rows], show_progress_bar=True)
        for row, vector in zip(rows, vectors, strict=True):
            row["dense_vector"] = vector.tolist()
        return rows

    def _insert_rows(self, rows: List[Dict[str, Any]]) -> List[int]:
        # 新增和替换文档共用此路径，调用方已持有 _client_lock。
        self._invalidate_search_cache()
        result = self.milvus_client.insert(self.collection_name, rows)
        ids = list(result.get("ids", []))
        try:
            if len(ids) != len(rows):
                raise RuntimeError("知识库未确认全部分块写入")
            self.milvus_client.flush(self.collection_name)
        except Exception:
            if ids:
                self.milvus_client.delete(collection_name=self.collection_name, ids=ids)
            raise
        return ids

    def _invalidate_search_cache(self) -> None:
        invalidate_index()
        self._education_cache = EducationSearchCache()

    @_serialized
    def add_unique_document(self, doc: Dict[str, Any]) -> int:
        if self.get_document_chunks(doc["id"]):
            raise ValueError("同名文档已存在，请编辑原文或更改文件名")
        if self.document_exists_by_hash(doc["metadata"]["content_hash"]):
            raise ValueError("内容相同的文档已存在")
        return self.add_documents([doc])

    # ------------------------------------------------------------------
    # 三路混合检索
    # ------------------------------------------------------------------

    def _hybrid_search(
        self,
        query: str,
        top_k: int,
        filter_expr: Optional[str],
    ) -> tuple:
        """Path 1+2: Dense + BM25 混合检索（Milvus RRF）

        Returns:
            (hits, query_vector)。query_vector 供上层计算语义相关度（余弦）。
        """
        # 空集合的 BM25 权重可能为 NaN。按相同条件检查一条主键，
        # 保留查询异常，避免把实际故障误报为无匹配文档。
        if not self.milvus_client.query(
            collection_name=self.collection_name,
            filter=filter_expr or "",
            output_fields=["id"],
            limit=1,
        ):
            return [], None

        query_vector = self.embedding_model.encode(
            [query], normalize_embeddings=True,
        )[0]

        dense_req = AnnSearchRequest(
            data=[query_vector.tolist()],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 16}},
            limit=top_k * 3,
            expr=filter_expr,
        )

        # 不再调用客户端编码，直接传中文原始文本字符串
        sparse_req = AnnSearchRequest(
            data=[query],  # 传入原始文本，Milvus 在服务端对其执行 chinese analyzer 分词并利用索引完成检索评分
            anns_field="sparse_vector",
            param={"metric_type": "BM25"},  # 指明评分度量为标准的 BM25 算法
            limit=top_k * 3,
            expr=filter_expr,
        )

        results = self.milvus_client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_req, sparse_req],
            ranker=RRFRanker(k=RRF_K),
            limit=top_k * 3,
            output_fields=[
                "id", "doc_id", "doc_type", "chunk_id",
                "total_chunks", "text", "dense_vector",
            ],
        )

        if not results or len(results) == 0:
            return [], query_vector

        # 安全加固：在第一优先级进行异常值过滤与防护
        for hit in results[0]:
            dist = hit.get("distance", 0.0)
            if math.isnan(dist) or math.isinf(dist) or dist < 0:
                hit["distance"] = 0.0
        return results[0], query_vector

    def _verify_hits(
        self, query: str, query_vector: Any, hits: list[dict[str, Any]],
        entity_boost: dict[str, float], threshold: float,
    ) -> dict[str, float]:
        """使用同一余弦门槛复核长块中的匹配段落，不改变 RRF 排名。"""
        for hit in hits:
            entity = hit.get("entity", {})
            hit["_doc_id"] = entity.get("doc_id", "")
            hit["_text"] = entity.get("text", "")
            hit["_relevance"] = _cosine_relevance(query_vector, entity.get("dense_vector"))
        return verify_passages(
            query, query_vector, hits, entity_boost, threshold, self.entity_index, self.embedding_model
        )

    @_serialized
    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_type: Optional[str] = None,
        min_relevance: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        三路混合检索。

        Args:
            query: 查询文本
            top_k: 返回 Top-K 个去重文档
            filter_type: 可选文档类型过滤
            min_relevance: 块或复核段落的余弦下限，缺省取 KB_MIN_RELEVANCE。
                低于该值的召回会被丢弃——库内没有对应文档时宁可返回空，
                也不要把最相近的无关文档当作证据。

        Returns:
            文档列表，每个文档含 ``id``, ``content``, ``metadata``, ``score``（RRF 融合分，
            仅用于排序）, ``relevance``（余弦相似度，用于判断是否真的相关）
        """
        threshold = (
            _DEFAULT_MIN_RELEVANCE if min_relevance is None else min_relevance
        )
        # 与查询共用 _serialized 读写锁。同问并发时，后续请求只读取首个请求的结果。
        cache_key = None
        if query and public_query.get() == query:
            if not hasattr(self, "_education_cache"):
                self._education_cache = EducationSearchCache()
            cache_key = (index_revision(), self.collection_name, query, top_k, filter_type, threshold)
            cached = self._education_cache.get(cache_key)
            if cached is not None:
                return cached
        logger.debug(
            f"Hybrid search: query_length={len(query)} top_k={top_k} "
            f"filter_type={filter_type} min_relevance={threshold}"
        )

        _ctx = traced_span(SpanType.TOOL, name="knowledge_search") if _TRACE_AVAILABLE and get_current_trace_id() else _noop_ctx()
        with _ctx as t:
            if t is not None:
                t.tool_attrs = TraceToolAttrs(
                    tool_name="knowledge_search",
                    arguments={"query_length": len(query), "top_k": top_k, "filter_type": filter_type},
                )

            # Step 1: 实体加权（Path 3）
            entity_boost = self.entity_index.search(query)

            # Step 2: Dense + BM25 混合检索（Path 1+2）
            filter_expr = (
                f'doc_type == {json.dumps(filter_type, ensure_ascii=False)}' if filter_type else None
            )
            try:
                hits, query_vector = self._hybrid_search(query, top_k, filter_expr)
            except Exception as e:
                logger.error("Hybrid search failed ({})", type(e).__name__)
                if t:
                    t.tool_attrs.result_summary = "knowledge_search_failed"
                raise RuntimeError("知识库检索暂不可用") from e

            # 先过滤块，再合并文档并取前 K。低相关块不能挤掉同文档的有效片段。
            passages = self._verify_hits(query, query_vector, hits, entity_boost, threshold)
            normalization = 2.0 / (RRF_K + 1)
            scoring_detail = []
            ranked = []
            filtered_count = 0
            for hit in hits:
                doc_id = hit["_doc_id"] or str(hit.get("id", ""))
                raw_rrf = hit.get("distance", 0.0)
                normalized_rrf = raw_rrf / normalization
                bonus = entity_boost.get(doc_id, 0.0) * ENTITY_BONUS
                score = min(normalized_rrf + bonus, 1.0)
                chunk = hit["_relevance"]
                passage = passages.get(str(hit.get("id")))
                local = passage is not None and chunk is not None and passage > chunk
                rel = passage if local else chunk
                rel = round(rel, 4) if rel is not None else None
                scoring_detail.append({
                    "doc_id": doc_id,
                    "raw_rrf": round(raw_rrf, 6),
                    "normalized_rrf": round(normalized_rrf, 4),
                    "entity_bonus": round(bonus, 4),
                    "final_score": round(score, 4),
                    "relevance": rel,
                    "relevance_scope": "passage" if local else "chunk",
                })
                if threshold > 0 and rel is not None and rel < threshold:
                    filtered_count += 1
                    continue
                ranked.append((score, doc_id, hit, rel, local))

            # 同分保留 Milvus 的原始顺序，比较未舍入的融合分。
            top_docs: List[Dict[str, Any]] = []
            seen: set[str] = set()
            for score, doc_id, hit, rel, local in sorted(ranked, key=lambda row: -row[0]):
                if len(top_docs) >= top_k:
                    break
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                top_docs.append({
                    "id": hit.get("id"), "content": hit["_text"],
                    "metadata": {"doc_id": doc_id, "type": hit.get("entity", {}).get("doc_type", "")},
                    "score": round(score, 4), "relevance": rel,
                    "relevance_scope": "passage" if local else "chunk",
                })

            # Step 7: 还原完整文档内容（拼接所有 chunk），补充完整 metadata
            for doc in top_docs:
                doc_id = doc["metadata"].get("doc_id", "")
                if doc_id:
                    full_chunks = self.get_document_chunks(doc_id)
                    if full_chunks:
                        doc["content"] = join_document_chunks(full_chunks)
                        doc["metadata"] = full_chunks[0].get("metadata", {})

            # 回填 trace 监控指标
            if t:
                t.tool_attrs.result_summary = json.dumps({
                    "paths": ["dense_vector(IP)", "native_bm25_sparse", "entity_exact_match"],
                    "rrf_k": RRF_K,
                    "entity_bonus_coefficient": ENTITY_BONUS,
                    "entity_boost_matches": len(entity_boost),
                    "passages_checked": len(passages),
                    "raw_candidates": len(hits),
                    "scoring_top5": scoring_detail[:5],
                    "min_relevance": threshold,
                    "filtered_by_relevance": filtered_count,
                    "final_count": len(top_docs),
                    "top_score": top_docs[0]["score"] if top_docs else 0,
                    "top_relevance": top_docs[0].get("relevance") if top_docs else None,
                }, ensure_ascii=False)
                t.tool_attrs.success = len(top_docs) > 0

            logger.debug(f"Found {len(top_docs)} unique documents")
            if cache_key is not None:
                self._education_cache.put(cache_key, top_docs)
            return top_docs

    # ------------------------------------------------------------------
    # Collection 管理
    # ------------------------------------------------------------------

    @_serialized
    def delete_collection(self):
        """删除并重建 collection（用于重建）"""
        self._invalidate_search_cache()
        if self.milvus_client.has_collection(self.collection_name):
            self.milvus_client.drop_collection(self.collection_name)
            logger.info(f"Deleted collection: {self.collection_name}")
        self._create_collection()
        self.entity_index = MedicalEntityIndex()

    @_serialized
    def is_ready(self) -> bool:
        return self.milvus_client.has_collection(self.collection_name)

    def count_documents(self) -> int:
        """统计去重后的文档数量"""
        return len(self.list_documents())

    @_serialized
    def list_documents(self) -> List[Dict[str, Any]]:
        """列出知识库中所有去重后的文档摘要"""
        try:
            all_rows = self.milvus_client.query(
                collection_name=self.collection_name,
                filter="id >= 0",
                output_fields=["doc_id", "doc_type", "disease", "source",
                               "filename", "chunk_id", "version", "published_at",
                               "reviewed_at", "applicable_population"],
                limit=16384,
            )
        except Exception as e:
            raise RuntimeError("知识库文档列表不可用") from e

        docs: Dict[str, Dict[str, Any]] = {}
        for row in all_rows:
            doc_id = row.get("doc_id", "unknown")
            if doc_id not in docs:
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "filename": row.get("filename", ""),
                    "type": row.get("doc_type", ""),
                    "disease": row.get("disease", ""),
                    "source": row.get("source", ""),
                    "version": row.get("version") or None,
                    "published_at": row.get("published_at") or None,
                    "reviewed_at": row.get("reviewed_at") or None,
                    "applicable_population": row.get("applicable_population") or None,
                    "chunk_ids": set(),
                }
            chunk_id = row.get("chunk_id")
            if chunk_id is not None:
                docs[doc_id]["chunk_ids"].add(chunk_id)

        result = []
        for doc in docs.values():
            doc["chunk_count"] = len(doc["chunk_ids"])
            del doc["chunk_ids"]
            result.append(doc)

        return result

    @_serialized
    def document_exists_by_hash(self, content_hash: str) -> bool:
        """根据内容 hash 检查文档是否已存在"""
        rows = self.milvus_client.query(
            collection_name=self.collection_name,
            filter=f"content_hash == {json.dumps(content_hash)}",
            output_fields=["doc_id"],
            limit=1,
        )
        return bool(rows)

    @_serialized
    def get_document_chunks(self, doc_id: str) -> List[Dict[str, Any]]:
        """获取指定文档的所有 chunk，按 chunk_id 排序"""
        filter_expr = f'doc_id == {json.dumps(doc_id, ensure_ascii=False)}'
        try:
            rows = self.milvus_client.query(
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=[
                    "id", "chunk_id", "total_chunks", "text",
                    "doc_type", "disease", "source", "filename",
                    "content_hash", "version", "published_at", "reviewed_at",
                    "applicable_population",
                ],
                limit=16384,
            )
        except Exception as e:
            raise RuntimeError("知识库文档暂不可用") from e

        chunks = []
        seen_chunk_ids: set = set()
        for row in rows:
            chunk_id = row.get("chunk_id", 0)
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            chunks.append({
                "milvus_id": row["id"],
                "chunk_id": chunk_id,
                "content": row.get("text", ""),
                "total_chunks": row.get("total_chunks", 0),
                "metadata": {
                    "doc_id": doc_id,
                    "type": row.get("doc_type", ""),
                    "disease": row.get("disease", ""),
                    "source": row.get("source", ""),
                    "filename": row.get("filename", ""),
                    "content_hash": row.get("content_hash", ""),
                    "version": row.get("version") or None,
                    "published_at": row.get("published_at") or None,
                    "reviewed_at": row.get("reviewed_at") or None,
                    "applicable_population": row.get("applicable_population") or None,
                    "chunk_id": chunk_id,
                    "total_chunks": row.get("total_chunks", 0),
                },
            })

        chunks.sort(key=lambda c: c["chunk_id"])
        return chunks

    @_serialized
    def delete_document(self, doc_id: str) -> int:
        """删除指定文档的所有 chunk，返回删除数量"""
        chunks = self.get_document_chunks(doc_id)
        if not chunks:
            return 0

        filter_expr = f'doc_id == {json.dumps(doc_id, ensure_ascii=False)}'
        try:
            self._invalidate_search_cache()
            self.milvus_client.delete(
                collection_name=self.collection_name,
                filter=filter_expr,
            )
            logger.info(f"Deleted {len(chunks)} chunks for doc_id={doc_id}")
        except Exception as e:
            raise RuntimeError("知识库删除失败") from e

        # 同步更新实体索引
        self.entity_index.remove_document(doc_id)
        return len(chunks)

    @_serialized
    def update_document(
        self,
        doc_id: str,
        content: str,
        metadata: Dict[str, Any],
        chunk_size: int = 1024,
    ) -> int:
        """新版本全部写入后，才按主键移除旧版本。读写操作共用同一把锁。"""
        original = self.get_document_chunks(doc_id)
        if not original:
            raise LookupError(doc_id)
        old_ids = [chunk["milvus_id"] for chunk in original]
        rows = self._document_rows(
            [{"id": doc_id, "content": content, "metadata": metadata}], chunk_size
        )
        new_ids = self._insert_rows(rows)
        try:
            self.milvus_client.delete(collection_name=self.collection_name, ids=old_ids)
        except Exception:
            # 只有确认原版本完整存在时才撤销本次写入。
            still_present = self.milvus_client.get(
                collection_name=self.collection_name, ids=old_ids, output_fields=["id"]
            )
            if {row["id"] for row in still_present} == set(old_ids):
                self.milvus_client.delete(collection_name=self.collection_name, ids=new_ids)
            raise
        self.entity_index.remove_document(doc_id)
        self.entity_index.add_document(doc_id, content)
        self.milvus_client.flush(self.collection_name)
        return len(rows)
