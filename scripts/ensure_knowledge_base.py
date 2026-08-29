"""Ensure the bundled knowledge documents are imported once at container boot."""

import os
from pathlib import Path

from loguru import logger

from mediZJ.knowledge.milvus_kb import MedicalKnowledgeBase
from mediZJ.knowledge.scripts.import_hardcoded_data import (
    load_documents_from_directory,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    documents_dir = Path(
        os.getenv(
            "KNOWLEDGE_DOCUMENTS_DIR",
            str(project_root / "mediZJ" / "knowledge" / "data" / "documents"),
        )
    )

    knowledge_base = MedicalKnowledgeBase()
    existing_documents = knowledge_base.count_documents()
    if existing_documents:
        logger.info(
            "Knowledge base already contains {} documents; skipping seed import",
            existing_documents,
        )
        return

    documents = load_documents_from_directory(documents_dir)
    if not documents:
        raise RuntimeError(f"No seed documents found in {documents_dir}")

    added = knowledge_base.add_documents(documents)
    if added <= 0:
        raise RuntimeError("Knowledge base seed import did not add any documents")

    logger.info("Imported {} seed documents into the knowledge base", added)


if __name__ == "__main__":
    main()
