"""
Clinical Guideline Skill
临床指南检索 Skill（自包含，无需依赖tools）
"""

import asyncio
from typing import Dict, Any
from loguru import logger

# 全局知识库实例
_kb_instance = None


def get_knowledge_base() -> Any:
    global _kb_instance
    if _kb_instance is None:
        from mediZJ.knowledge.milvus_kb import MedicalKnowledgeBase

        _kb_instance = MedicalKnowledgeBase()
    return _kb_instance


async def clinical_guideline(query: str, max_results: int = 1) -> Dict[str, Any]:
    """
    检索临床指南

    Args:
        query: 查询内容（疾病名称或治疗主题）
        max_results: 最大结果数（默认 1，至多 5 条）

    Returns:
        {
            "answer": "格式化的临床指南信息",
            "guideline_title": "指南标题",
            "organization": "发布机构"
        }
    """
    if type(max_results) is not int or max_results < 1:
        raise ValueError("max_results 必须为正整数")
    limit = min(max_results, 5)
    logger.info("Searching clinical guidelines (limit={})", limit)

    # 使用知识库单例
    # 编码与本地数据库访问会阻塞，移出事件循环以便并行问答和补检超时生效。
    kb = await asyncio.to_thread(get_knowledge_base)
    results = await asyncio.to_thread(
        kb.search,
        query=f"{query} 临床指南 诊疗规范",
        top_k=limit,
        filter_type="clinical_guideline",
    )

    references: list[dict[str, Any]] = []
    sections = []
    seen = set()
    for doc in results:
        metadata = doc["metadata"]
        content = doc["content"]
        doc_id = metadata.get("doc_id")
        if not doc_id or doc_id in seen or not content.strip():
            continue
        seen.add(doc_id)
        index = len(references) + 1
        # 展示与记录用真实语义相关度（余弦），不用 RRF 融合分——后者不代表相关性
        ref_score = doc.get("relevance")
        if ref_score is None:
            ref_score = doc.get("score", 0.0)

        references.append(
            {
                "index": index,
                "doc_id": doc_id,
                "source": metadata.get("source", "临床指南数据库"),
                "disease": metadata.get("disease", query),
                "type": metadata.get("type", "clinical_guideline"),
                "filename": metadata.get("filename", ""),
                "score": ref_score,
                "snippet": content[:200] + ("..." if len(content) > 200 else ""),
                "content": content,
                "organization": metadata.get("organization", "N/A"),
                "year": metadata.get("year", "N/A"),
            }
        )
        sections.append(format_guideline(content, metadata, ref_score, index))
        if index == limit:
            break

    if references:
        # 单值元数据沿用首条，逐篇来源及编号以 references 为准。
        primary = references[0]
        return {
            "answer": "\n\n".join(sections),
            "guideline_title": f"{primary['disease']}相关临床指南",
            "organization": primary["organization"],
            "year": primary["year"],
            "source": "向量数据库",
            "references": references,
        }
    else:
        # 未找到相关内容
        logger.warning("No citable clinical guidelines found")
        return {
            "answer": f"未找到'{query}'的相关临床指南，建议使用更具体的疾病名称或联系专业机构获取权威指南。",
            "guideline_title": "",
            "organization": "",
            "source": "未找到",
            "references": [],
        }


def format_guideline(
    content: str,
    metadata: Dict[str, Any],
    score: float = 0.0,
    index: int = 1,
) -> str:
    """格式化临床指南信息"""
    output = [
        f"【临床诊疗指南】（引用编号: [{index}]）",
        f"指南名称：{metadata.get('disease', 'N/A')}相关临床指南",
        f"发布机构：{metadata.get('organization', 'N/A')}",
        f"发布年份：{metadata.get('year', 'N/A')}",
    ]
    if score > 0:
        output.append(f"相关度: {score:.2%}")
    output.append(f"\n内容：\n{content}")

    return "\n".join(output)


def clinical_guideline_sync(query: str, max_results: int = 1) -> Dict[str, Any]:
    return asyncio.run(clinical_guideline(query, max_results))
