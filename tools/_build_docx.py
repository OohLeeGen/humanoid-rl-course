# -*- coding: utf-8 -*-
"""将重写章节内容构建为 DOCX（复用源文档样式，便于直接覆盖回源文档）。

构建方式：以源文档为模板（保留其全部样式定义：标题、代码样式 20210420-code、
图注、表正文、编号等），清空正文后按重写内容重新填充。
支持：标题/正文/加粗/行内代码/代码块/列表/表格/图片/公式（$...$ 内联、$$...$$ 独立行，
LaTeX 子集自动转换为 Word 原生公式 OMML）。
"""
import re
import sys
import os
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import nsmap, qn
from docx.shared import Cm

# 注册 OMML（Word 公式）命名空间，供 OxmlElement('m:...') 使用
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
nsmap["m"] = M_NS

# 用法: python _build_docx.py <md草稿> <输出docx> [嵌入图片]
# 源文档可通过 COURSE_SOURCE_DOC 指定；默认值是当前工程目录中的同名模板，
# 不绑定任何用户目录或固定盘符。
PROJECT_ROOT = Path(__file__).resolve().parent
_default_sources = [
    PROJECT_ROOT / "强化学习课程开发2026.8.16.docx",
    PROJECT_ROOT / "强化学习课程开发2026.8.2.docx",
]
_source_override = os.environ.get("COURSE_SOURCE_DOC")
if _source_override:
    SRC = _source_override
else:
    _existing = next((p for p in _default_sources if p.exists()), None)
    if _existing is None:
        raise FileNotFoundError("未找到源文档模板，请设置 COURSE_SOURCE_DOC 指向项目内的模板文件")
    SRC = str(_existing)
MD = sys.argv[1] if len(sys.argv) > 1 else str(PROJECT_ROOT / "_draft.md")
OUT = sys.argv[2] if len(sys.argv) > 2 else str(PROJECT_ROOT / "_out.docx")
IMG = sys.argv[3] if len(sys.argv) > 3 else None

doc = Document(SRC)

# ---------- 从源文档找出编号定义（项目符号 / 十进制编号，自动探测，跨文档版本稳健） ----------
numbering_xml = doc.part.numbering_part.element.xml
BULLET_NUMID = None
DECIMAL_NUMID = None
for m in re.finditer(r'<w:num w:numId="(\d+)"[^>]*>\s*<w:abstractNumId w:val="(\d+)"', numbering_xml):
    numid, aid = m.groups()
    am = re.search(r'<w:abstractNum w:abstractNumId="%s".*?</w:abstractNum>' % aid, numbering_xml, re.S)
    if not am:
        continue
    lvl0 = re.search(r'<w:lvl w:ilvl="0"[^>]*>(.*?)</w:lvl>', am.group(0), re.S)
    fmt = re.search(r'w:numFmt w:val="(\w+)"', lvl0.group(1)) if lvl0 else None
    if fmt is None:
        continue
    if fmt.group(1) == "bullet" and BULLET_NUMID is None:
        BULLET_NUMID = numid
    elif fmt.group(1) == "decimal" and DECIMAL_NUMID is None:
        DECIMAL_NUMID = numid
print("编号定义: bullet numId =", BULLET_NUMID, "| decimal numId =", DECIMAL_NUMID)


def make_numpr(numid, ilvl="0"):
    numpr = OxmlElement("w:numPr")
    il = OxmlElement("w:ilvl"); il.set(qn("w:val"), ilvl)
    ni = OxmlElement("w:numId"); ni.set(qn("w:val"), numid)
    numpr.append(il); numpr.append(ni)
    return numpr


# ---------- LaTeX（子集）→ OMML 公式转换 ----------
_GREEK = {"\\theta": "θ", "\\pi": "π", "\\tau": "τ", "\\gamma": "γ", "\\lambda": "λ", "\\delta": "δ",
          "\\epsilon": "ε", "\\alpha": "α", "\\infty": "∞", "\\mu": "μ", "\\sigma": "σ", "\\phi": "φ",
          "\\beta": "β", "\\rho": "ρ", "\\eta": "η", "\\omega": "ω", "\\Theta": "Θ", "\\Pi": "Π",
          "\\Gamma": "Γ", "\\Delta": "Δ", "\\Lambda": "Λ", "\\Sigma": "Σ", "\\Omega": "Ω",
          "\\kappa": "κ", "\\nu": "ν", "\\xi": "ξ", "\\zeta": "ζ", "\\psi": "ψ", "\\chi": "χ"}
_SYMBOLS = {"\\nabla": "∇", "\\cdot": "·", "\\times": "×", "\\approx": "≈", "\\le": "≤",
            "\\ge": "≥", "\\ne": "≠", "\\sim": "∼", "\\in": "∈", "\\mid": "∣",
            "\\pm": "±", "\\mathbb{E}": "𝔼", "\\hat{A}": "Â", "\\dots": "…"}
_FUNCS = {"\\min": "min", "\\max": "max", "\\log": "log", "\\exp": "exp",
          "\\operatorname{clip}": "clip", "\\operatorname{GAE}": "GAE"}

_MATH_INLINE = re.compile(r"\$([^$]+)\$")


def _me(children):
    e = OxmlElement("m:e")
    for c in children:
        e.append(c)
    return e


def _mr(text, plain=False):
    r = OxmlElement("m:r")
    if plain:  # 函数名使用正体
        rpr = OxmlElement("m:rPr")
        sty = OxmlElement("m:sty")
        sty.set(qn("m:val"), "p")
        rpr.append(sty)
        r.append(rpr)
    t = OxmlElement("m:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    r.append(t)
    return r


def _md(children, beg, end):
    """定界符组（beg/end 为空串时表示无括号的分组）"""
    d = OxmlElement("m:d")
    dpr = OxmlElement("m:dPr")
    bc = OxmlElement("m:begChr"); bc.set(qn("m:val"), beg)
    ec = OxmlElement("m:endChr"); ec.set(qn("m:val"), end)
    dpr.append(bc); dpr.append(ec)
    d.append(dpr); d.append(_me(children))
    return d


def _frac(num, den):
    f = OxmlElement("m:f")
    n = OxmlElement("m:num"); n.append(_me([num]))
    d = OxmlElement("m:den"); d.append(_me([den]))
    f.append(n); f.append(d)
    return f


def _sum(sub, sup, body):
    nary = OxmlElement("m:nary")
    pr = OxmlElement("m:naryPr")
    ch = OxmlElement("m:chr"); ch.set(qn("m:val"), "∑")
    lim = OxmlElement("m:limLoc"); lim.set(qn("m:val"), "undOvr")
    pr.append(ch); pr.append(lim)
    nary.append(pr)
    if sub is not None:
        s = OxmlElement("m:sub"); s.append(_me([sub])); nary.append(s)
    if sup is not None:
        s = OxmlElement("m:sup"); s.append(_me([sup])); nary.append(s)
    nary.append(_me(body))
    return nary


class LatexToOMML:
    """将教程公式所用的 LaTeX 子集解析为 OMML 元素列表。"""

    def __init__(self, s):
        self.s, self.i, self.n = s, 0, len(s)

    def _peek(self):
        return self.s[self.i] if self.i < self.n else ""

    def _skip(self):
        while self.i < self.n and self.s[self.i] == " ":
            self.i += 1

    def parse_list(self, stop):
        elems = []
        while self.i < self.n:
            self._skip()
            if self.i >= self.n:
                break
            if stop and self.s[self.i] in stop:
                break
            base = self.parse_atom()
            sub = sup = None
            if self._peek() == "_":
                self.i += 1
                sub = self.parse_atom()
            if self._peek() == "^":
                self.i += 1
                sup = self.parse_atom()
            if sub is not None and sup is not None:
                el = OxmlElement("m:sSubSup")
                el.append(_me([base])); el.append(_me([sub])); el.append(_me([sup]))
            elif sub is not None:
                el = OxmlElement("m:sSub")
                el.append(_me([base])); el.append(_me([sub]))
            elif sup is not None:
                el = OxmlElement("m:sSup")
                el.append(_me([base])); el.append(_me([sup]))
            else:
                el = base
            elems.append(el)
        return elems

    def parse_atom(self):
        c = self._peek()
        if c == "{":
            self.i += 1
            inner = self.parse_list({"}"})
            self.i += 1  # 消费 '}'
            return inner[0] if len(inner) == 1 else _md(inner, "", "")
        if c and c in "([|":
            close = {"(": ")", "[": "]", "|": "|"}[c]
            self.i += 1
            inner = self.parse_list({close})
            self.i += 1
            return _md(inner, c, close)
        if c == "\\":
            return self._command()
        self.i += 1
        return _mr(c)

    def _command(self):
        self.i += 1  # 消费 '\\'
        if self.s.startswith("operatorname{", self.i):
            self.i += len("operatorname{")
            name = self._braced_text()
            arg = self._optional_arg()
            if arg is not None:
                f = OxmlElement("m:func")
                fn = OxmlElement("m:fName"); fn.append(_mr(name, plain=True))
                f.append(fn); f.append(_me([arg]))
                return f
            return _mr(name, plain=True)
        if self.s.startswith("mathbb{", self.i):  # \mathbb{E} → 𝔼
            self.i += len("mathbb{")
            letter = self._braced_text()
            return _mr({"E": "𝔼", "R": "ℝ", "N": "ℕ", "Z": "ℤ", "P": "ℙ"}.get(letter, letter))
        if self.s.startswith("dot{", self.i):  # \dot{x} → ẋ（字母/希腊字母上方加点）
            self.i += len("dot{")
            inner = self.parse_list({"}"})
            self.i += 1  # 消费 '}'
            acc = OxmlElement("m:acc")
            accpr = OxmlElement("m:accPr")
            ch = OxmlElement("m:chr"); ch.set(qn("m:val"), "̇")  # U+0307 组合点
            accpr.append(ch)
            acc.append(accpr)
            acc.append(_me(inner))
            return acc
        if self.s.startswith("ddot{", self.i):  # \ddot{x} → ẍ
            self.i += len("ddot{")
            inner = self.parse_list({"}"})
            self.i += 1  # 消费 '}'
            acc = OxmlElement("m:acc")
            accpr = OxmlElement("m:accPr")
            ch = OxmlElement("m:chr"); ch.set(qn("m:val"), "̈")  # U+0308 组合双点
            accpr.append(ch)
            acc.append(accpr)
            acc.append(_me(inner))
            return acc
        if self.s.startswith("hat{", self.i):  # \hat{A} → Â（字母 + 组合抑扬符）
            self.i += len("hat{")
            letter = self._braced_text()
            return _mr({"A": "Â", "V": "V̂", "Q": "Q̂", "x": "x̂", "y": "ŷ", "r": "r̂"}.get(letter, letter + "̂"))
        if self.s.startswith("bar{", self.i):  # \bar{x} → x̄
            self.i += len("bar{")
            letter = self._braced_text()
            return _mr(letter + "̄")
        j = self.i
        while j < self.n and self.s[j].isalpha():
            j += 1
        name = "\\" + self.s[self.i:j]
        self.i = j
        if name in _GREEK:
            return _mr(_GREEK[name])
        if name in _SYMBOLS:
            return _mr(_SYMBOLS[name])
        if name in _FUNCS:
            arg = self._optional_arg()
            if arg is not None:
                f = OxmlElement("m:func")
                fn = OxmlElement("m:fName"); fn.append(_mr(_FUNCS[name], plain=True))
                f.append(fn); f.append(_me([arg]))
                return f
            return _mr(_FUNCS[name], plain=True)
        if name == "\\frac":
            num = self.parse_atom()
            den = self.parse_atom()
            return _frac(num, den)
        if name == "\\sum":
            sub = sup = None
            if self._peek() == "_":
                self.i += 1
                sub = self.parse_atom()
            if self._peek() == "^":
                self.i += 1
                sup = self.parse_atom()
            if self._peek() == "{":
                body = [self.parse_atom()]
            else:
                body = self.parse_list(None)
            return _sum(sub, sup, body)
        return _mr(name)

    def _braced_text(self):
        """读取当前位置到下一个 '}' 之间的纯文本（用于 \operatorname{xxx} 的命令名）"""
        self._skip()
        j = self.i
        while self.i < self.n and self.s[self.i] != "}":
            self.i += 1
        txt = self.s[j:self.i]
        self.i += 1  # 消费 '}'
        return txt

    def _optional_arg(self):
        self._skip()
        p = self._peek()
        if p and p in "{[(":
            return self.parse_atom()
        return None


def append_math(p_element, latex):
    """把 LaTeX 公式转为 m:oMath 并追加到段落元素"""
    om = OxmlElement("m:oMath")
    try:
        for el in LatexToOMML(latex).parse_list(None):
            om.append(el)
    except Exception:
        print("MATH PARSE FAIL:", repr(latex))
        raise
    p_element.append(om)


# ---------- 清空正文（保留 sectPr 与所有样式/编号定义） ----------
body = doc.element.body
for child in list(body):
    if child.tag != qn("w:sectPr"):
        body.remove(child)


# ---------- 工具函数 ----------
def add_para(runs, style=None, numid=None, ilvl="0"):
    """runs: [(text, bold), ...]；文本中的 $...$ 会转换为内联公式"""
    p = doc.add_paragraph(style=style)
    for txt, bold in runs:
        pos = 0
        for m in _MATH_INLINE.finditer(txt):
            if m.start() > pos:
                r = p.add_run(txt[pos:m.start()])
                r.bold = bold
            append_math(p._p, m.group(1))
            pos = m.end()
        if pos < len(txt):
            r = p.add_run(txt[pos:])
            r.bold = bold
    if numid:
        p._p.get_or_add_pPr().append(make_numpr(numid, ilvl))
    return p


def parse_inline(text):
    """解析 **加粗** 与 `行内代码`（行内代码仅去反引号，与源文档一致）。"""
    runs = []
    for part in re.split(r"(\*\*.+?\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            runs.append((part[2:-2], True))
        elif part.startswith("`") and part.endswith("`"):
            runs.append((part[1:-1], False))
        else:
            runs.append((part, False))
    return runs


def flush_table(buf):
    rows = [r for r in buf if not re.match(r"^\|[\s:\-|]+\|$", r)]
    data = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
    t = doc.add_table(rows=len(data), cols=len(data[0]))
    t.style = "Table Grid"
    for ri, row in enumerate(data):
        for ci, cell in enumerate(row):
            par = t.cell(ri, ci).paragraphs[0]
            par.style = "表正文"
            for txt, bold in parse_inline(cell):
                r = par.add_run(txt)
                r.bold = bold or (ri == 0)
    print("  表格: %d 行 x %d 列" % (len(data), len(data[0])))


# ---------- 解析重写内容 ----------
lines = open(MD, encoding="utf-8").read().split("\n")
i, n = 0, len(lines)
in_code, code_buf = False, []
in_table, table_buf = False, []
stats = {}

while i < n:
    line = lines[i]
    stripped = line.strip()

    # 代码围栏
    if stripped.startswith("```"):
        if not in_code:
            in_code, code_buf = True, []
        else:
            in_code = False
            for cl in code_buf:
                add_para([(cl, False)], style="20210420-code")
            doc.add_paragraph()  # 代码块后空行（与源文档一致）
            stats["code_lines"] = stats.get("code_lines", 0) + len(code_buf)
        i += 1
        continue
    if in_code:
        code_buf.append(line)
        i += 1
        continue

    # 公式（独立行 $$...$$ → 居中显示公式）
    m = re.match(r"^\$\$(.+?)\$\$\s*$", stripped)
    if m:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        append_math(p._p, m.group(1))
        stats["math_display"] = stats.get("math_display", 0) + 1
        i += 1
        continue

    # 图片（IMG 未显式传入时，取 md 中引用的路径）
    m = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
    if m:
        img_path = IMG if IMG else m.group(2)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(img_path, width=Cm(13.5))
        cap = add_para([(m.group(1), False)], style="图注")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        stats["image"] = stats.get("image", 0) + 1
        i += 1
        continue

    # 表格
    if stripped.startswith("|"):
        if not in_table:
            in_table, table_buf = True, []
        table_buf.append(stripped)
        i += 1
        continue
    if in_table:
        in_table = False
        flush_table(table_buf)
        stats["tables"] = stats.get("tables", 0) + 1
        continue

    # 标题（# → Heading 3，## → Heading 4，### → 加粗正文，与源文档一致）
    if stripped.startswith("### "):
        add_para([(stripped[4:], True)])
        stats["h4_bold"] = stats.get("h4_bold", 0) + 1
        i += 1
        continue
    if stripped.startswith("## "):
        add_para([(stripped[3:], False)], style="Heading 4")
        stats["h4"] = stats.get("h4", 0) + 1
        i += 1
        continue
    if stripped.startswith("# "):
        add_para([(stripped[2:], False)], style="Heading 3")
        stats["h3"] = stats.get("h3", 0) + 1
        i += 1
        continue

    # 编号列表：源文档 2.3.1 的问题列表即为项目符号（非数字编号），
    # 保持一致改为项目符号（Word 自动编号跨列表续号问题也一并规避）
    m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
    if m:
        add_para(parse_inline(m.group(2)), numid=BULLET_NUMID)
        stats["bullet"] = stats.get("bullet", 0) + 1
        i += 1
        continue

    # 项目符号列表
    if stripped.startswith("- "):
        add_para(parse_inline(stripped[2:]), numid=BULLET_NUMID)
        stats["bullet"] = stats.get("bullet", 0) + 1
        i += 1
        continue

    # 普通段落（跳过多余空行）
    if stripped:
        add_para(parse_inline(stripped))
        stats["normal"] = stats.get("normal", 0) + 1
    i += 1

doc.save(OUT)
print("已保存:", OUT)
print("统计:", stats)
