# -*- coding: utf-8 -*-
"""Extract document structure: headings + first 200 chars of each paragraph."""
import sys
import os
from pathlib import Path
from docx import Document

project_root = Path(__file__).resolve().parent
source_override = os.environ.get("COURSE_SOURCE_DOC")
if source_override:
    source_doc = source_override
else:
    candidates = [project_root / "强化学习课程开发2026.8.16.docx", project_root / "强化学习课程开发2026.8.2.docx"]
    existing = next((p for p in candidates if p.exists()), None)
    if existing is None:
        raise FileNotFoundError("未找到源文档，请设置 COURSE_SOURCE_DOC")
    source_doc = str(existing)
doc = Document(source_doc)

paras = doc.paragraphs
print(f"Total paragraphs: {len(paras)}")
print(f"Total tables: {len(doc.tables)}")
print("=" * 80)

# Print headings and their index to map the outline
for i, p in enumerate(paras):
    style = p.style.name if p.style else ""
    if "Heading" in style or "标题" in style:
        text = p.text.strip()
        if text:
            print(f"[{i:5d}] [{style}] {text}")
