# -*- coding: utf-8 -*-
"""Dump full content of paragraphs[start:end] including tables."""
import sys
import os
from pathlib import Path
from docx import Document

# 参数：可选 [docx路径] start end（路径缺省时用新文档）
args = sys.argv[1:]
if len(args) >= 3 and not args[0].isdigit():
    DOC = args[0]
    args = args[1:]
else:
    project_root = Path(__file__).resolve().parent
    source_override = os.environ.get("COURSE_SOURCE_DOC")
    if source_override:
        DOC = source_override
    else:
        candidates = [project_root / "强化学习课程开发2026.8.16.docx", project_root / "强化学习课程开发2026.8.2.docx"]
        existing = next((p for p in candidates if p.exists()), None)
        if existing is None:
            raise FileNotFoundError("未找到源文档，请设置 COURSE_SOURCE_DOC")
        DOC = str(existing)
doc = Document(DOC)
paras = doc.paragraphs

start = int(args[0]) if len(args) > 0 else 492
end = int(args[1]) if len(args) > 1 else 510

for i in range(start, min(end, len(paras))):
    p = paras[i]
    style = p.style.name if p.style else ""
    text = p.text
    # detect code-ish formatting
    has_code = any(r.font.name and ("Consolas" in r.font.name or "Courier" in r.font.name) for r in p.runs)
    has_bold = any(r.bold for r in p.runs)
    marker = ""
    if has_code:
        marker = " [CODE-STYLE]"
    if has_bold:
        marker += " [BOLD]"
    print(f"--- [{i}] ({style}){marker} ---")
    print(text)
    print()
