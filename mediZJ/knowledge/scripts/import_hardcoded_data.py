"""
导入医学知识文档到 Milvus 知识库

数据来源：knowledge/data/documents/*.txt
文档分类：
- 01-09: 生活方式建议
- 10-19: ICD-10疾病编码
- 20-29: 临床指南

用法：
  python knowledge/scripts/import_hardcoded_data.py          # 追加导入
  python knowledge/scripts/import_hardcoded_data.py --add-medication  # 仅补齐内置用药资料
  python knowledge/scripts/import_hardcoded_data.py --clean  # 清空后重新导入
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Any
from loguru import logger

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


# 只允许项目内明确维护的文件使用这两个来源名称。
MEDICATION_SOURCES = {
    "52_medication_布洛芬.txt": "NHS 成人布洛芬用药资料（中文整理）",
    "53_medication_对乙酰氨基酚.txt": "FDA 对乙酰氨基酚用药资料（中文整理）",
}


def load_documents_from_directory(doc_dir: Path) -> list:
    """从 documents 目录加载所有 txt 文件"""
    documents: list[dict] = []
    txt_files = sorted(doc_dir.glob("*.txt"))

    if not txt_files:
        logger.warning(f"No txt files found in {doc_dir}")
        return documents

    logger.info(f"Found {len(txt_files)} txt files in {doc_dir}")

    for txt_file in txt_files:
        try:
            content = txt_file.read_text(encoding='utf-8')

            # 从文件名推断文档类型
            filename = txt_file.stem  # 例如：01_lifestyle_hypertension
            parts = filename.split('_', 2)

            if len(parts) < 2:
                logger.warning(f"Skipping {txt_file.name}: invalid filename format")
                continue

            file_num = parts[0]
            disease_name = parts[2] if len(parts) > 2 else ""

            # 确定文档类型和元数据
            # 优先使用文件名中的类型关键词（更可靠）
            type_from_name = parts[1] if len(parts) > 1 else ""
            if txt_file.name in MEDICATION_SOURCES:
                doc_type = "lifestyle"
                source = MEDICATION_SOURCES[txt_file.name]
            elif type_from_name == "lifestyle":
                doc_type = "lifestyle"
                source = "生活方式建议数据库"
            elif type_from_name == "symptoms":
                doc_type = "lifestyle"
                source = "生活方式建议数据库"
            elif type_from_name == "icd10":
                doc_type = "disease_classification"
                source = "ICD-10疾病编码数据库"
            elif type_from_name == "guideline":
                doc_type = "clinical_guideline"
                source = "临床指南数据库"
            # 回退：使用数字范围判断（兼容旧命名）
            elif file_num.startswith('0') and int(file_num) < 10:
                doc_type = "lifestyle"
                source = "生活方式建议数据库"
            elif 10 <= int(file_num) < 20:
                doc_type = "disease_classification"
                source = "ICD-10疾病编码数据库"
            elif 20 <= int(file_num) < 30:
                doc_type = "clinical_guideline"
                source = "临床指南数据库"
            else:
                doc_type = "general"
                source = "医学知识库"

            # 从内容中提取疾病名称（如果有）
            if not disease_name:
                # 尝试从内容第一行提取
                first_line = content.split('\n')[0].strip()
                disease_name = first_line

            # 构建文档
            doc = {
                "id": f"{doc_type}_{filename}",
                "content": content,
                "metadata": {
                    "type": doc_type,
                    "disease": disease_name,
                    "source": source,
                    "filename": txt_file.name,
                    "content_hash": hashlib.md5(content.encode("utf-8")).hexdigest(),
                }
            }

            documents.append(doc)
            logger.debug(f"Loaded: {txt_file.name} -> type={doc_type}, disease={disease_name}")

        except Exception as e:
            logger.error(f"Error loading {txt_file.name}: {e}")
            continue

    return documents


def extract_documents_by_type(documents: list, doc_type: str) -> list:
    """按类型筛选文档"""
    return [doc for doc in documents if doc["metadata"]["type"] == doc_type]


def add_missing_medication(kb: Any, documents: list[dict]) -> int:
    """给已有索引补齐公开资料。同名或内容重复时跳过，不覆盖管理员的编辑。"""
    selected = [doc for doc in documents if doc["metadata"]["filename"] in MEDICATION_SOURCES]
    if (
        {doc["metadata"]["filename"] for doc in selected} != set(MEDICATION_SOURCES)
        or any(not doc["content"].strip() for doc in selected)
    ):
        raise ValueError("内置用药资料不完整，请检查数据目录")
    added = 0
    for doc in selected:
        if kb.get_document_chunks(doc["id"]) or kb.document_exists_by_hash(doc["metadata"]["content_hash"]):
            continue
        kb.add_unique_document(doc)
        added += 1
    return added


def main() -> None:
    """主函数：加载文档并导入到 Milvus"""
    parser = argparse.ArgumentParser(description="导入内置医学知识")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--clean", action="store_true", help="清空并重建索引")
    mode.add_argument("--add-medication", action="store_true", help="只追加缺失的内置用药资料")
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("开始导入医学知识文档到 Milvus 知识库")
    logger.info("=" * 70)

    # Compose 的持久卷会遮住镜像中的 data 目录，增量导入与首次初始化共用种子目录。
    doc_dir = Path(__file__).parent.parent / "data" / "documents"
    if args.add_medication and (seed_dir := os.getenv("KNOWLEDGE_DOCUMENTS_DIR")):
        doc_dir = Path(seed_dir)

    if not doc_dir.exists():
        if args.add_medication:
            raise FileNotFoundError("找不到内置用药资料目录")
        logger.error(f"Documents directory not found: {doc_dir}")
        logger.error("Please create the directory and add txt files")
        return

    # 加载所有文档
    logger.info(f"\n📚 从目录加载文档: {doc_dir}")
    all_docs = load_documents_from_directory(doc_dir)

    if not all_docs:
        if args.add_medication:
            raise ValueError("内置用药资料为空")
        logger.error("No documents loaded. Please add txt files to knowledge/data/documents/")
        return

    # 统计
    lifestyle_docs = extract_documents_by_type(all_docs, "lifestyle")
    icd10_docs = extract_documents_by_type(all_docs, "disease_classification")
    guideline_docs = extract_documents_by_type(all_docs, "clinical_guideline")
    general_docs = extract_documents_by_type(all_docs, "general")

    logger.info(f"\n✅ 总共加载 {len(all_docs)} 个文档")
    logger.info(f"   - 生活方式建议: {len(lifestyle_docs)}")
    logger.info(f"   - ICD-10编码: {len(icd10_docs)}")
    logger.info(f"   - 临床指南: {len(guideline_docs)}")
    logger.info(f"   - 其他: {len(general_docs)}")

    # 创建知识库实例
    from mediZJ.knowledge.milvus_kb import MedicalKnowledgeBase

    kb = MedicalKnowledgeBase()

    # 清空旧数据
    if args.add_medication:
        logger.info("新增 {} 篇用药资料，原有条目保留", add_missing_medication(kb, all_docs))
        return
    if args.clean:
        logger.info("\n🗑️  清空旧数据...")
        kb.delete_collection()
        logger.info("已清空并重建 collection")

    # 导入数据
    logger.info("\n💾 导入到 Milvus...")
    num_added = kb.add_documents(all_docs)

    logger.info("\n" + "=" * 70)
    logger.info(f"🎉 完成！成功导入 {num_added} 个文档到知识库")
    logger.info("=" * 70)

    # 测试检索
    logger.info("\n🔍 测试语义检索...")
    test_queries = [
        ("血压高怎么办", "lifestyle"),
        ("糖尿病编码", "disease_classification"),
        ("高血压治疗指南", "clinical_guideline")
    ]

    for query, filter_type in test_queries:
        results = kb.search(query, top_k=1, filter_type=filter_type)
        if results:
            logger.info(f"  ✅ '{query}' → 找到 {len(results)} 个结果")
            logger.info(f"     最相关: {results[0]['metadata'].get('disease', 'N/A')} (相似度: {results[0]['score']:.3f})")
        else:
            logger.warning(f"  ⚠️  '{query}' → 未找到结果")


if __name__ == "__main__":
    main()
