# -*- coding: utf-8 -*-
"""独立生成《3.1 PPO算法》一节 DOCX（不依赖原文档模板）。
公式为 Word 原生 OMML，严格按 OOXML 数学 schema 生成：
  m:sSub  -> m:e + m:sub        m:sSup -> m:e + m:sup
  m:sSubSup -> m:e+ m:sub + m:sup
  m:f -> m:num + m:den          m:nary -> m:naryPr + m:sub + m:sup + m:e
  m:d -> m:dPr + m:e            m:func -> m:fName + m:e
  m:acc -> m:accPr(m:chr) + m:e （用于 \\hat{} 抑扬符）
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import nsmap, qn
from docx.shared import Pt, RGBColor

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
nsmap["m"] = M_NS

OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().with_name("第3.1节_PPO算法_独立版.docx"))

# ---------------------------------------------------------------- OMML 构造
def _box(tag, children):
    """通用容器：m:e / m:sub / m:sup / m:num / m:den / m:fName，子元素直接追加。"""
    e = OxmlElement(tag)
    for c in children:
        e.append(c)
    return e


def _mr(text, plain=False):
    r = OxmlElement("m:r")
    if plain:
        rpr = OxmlElement("m:rPr")
        sty = OxmlElement("m:sty"); sty.set(qn("m:val"), "p")
        rpr.append(sty); r.append(rpr)
    t = OxmlElement("m:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    r.append(t)
    return r


def _d(children, beg, end):
    """定界符组；beg/end 传空串表示不可见分组（必须显式写出空 begChr/endChr，
    否则 Word 默认按圆括号渲染）。"""
    d = OxmlElement("m:d")
    dpr = OxmlElement("m:dPr")
    bc = OxmlElement("m:begChr"); bc.set(qn("m:val"), beg)
    ec = OxmlElement("m:endChr"); ec.set(qn("m:val"), end)
    dpr.append(bc); dpr.append(ec)
    d.append(dpr)
    d.append(_box("m:e", children))
    return d


def _frac(num, den):
    f = OxmlElement("m:f")
    fpr = OxmlElement("m:fPr")
    f.append(fpr)
    f.append(_box("m:num", [num]))
    f.append(_box("m:den", [den]))
    return f


def _ssub(base, sub):
    el = OxmlElement("m:sSub")
    el.append(_box("m:e", [base])); el.append(_box("m:sub", [sub]))
    return el


def _ssup(base, sup):
    el = OxmlElement("m:sSup")
    el.append(_box("m:e", [base])); el.append(_box("m:sup", [sup]))
    return el


def _ssubsup(base, sub, sup):
    el = OxmlElement("m:sSubSup")
    el.append(_box("m:e", [base])); el.append(_box("m:sub", [sub])); el.append(_box("m:sup", [sup]))
    return el


def _nary(sub, sup, body):
    nary = OxmlElement("m:nary")
    pr = OxmlElement("m:naryPr")
    ch = OxmlElement("m:chr"); ch.set(qn("m:val"), "∑")
    lim = OxmlElement("m:limLoc"); lim.set(qn("m:val"), "undOvr")
    pr.append(ch); pr.append(lim)
    nary.append(pr)
    if sub is not None:
        nary.append(_box("m:sub", [sub]))
    if sup is not None:
        nary.append(_box("m:sup", [sup]))
    nary.append(_box("m:e", body))
    return nary


def _func(name, arg):
    f = OxmlElement("m:func")
    f.append(_box("m:fName", [_mr(name, plain=True)]))
    f.append(_box("m:e", [arg]))
    return f


def _acc(base, mark="̂"):
    a = OxmlElement("m:acc")
    apr = OxmlElement("m:accPr")
    ch = OxmlElement("m:chr"); ch.set(qn("m:val"), mark)
    apr.append(ch); a.append(apr)
    a.append(_box("m:e", [base]))
    return a


# ---------------------------------------------------------------- LaTeX 子集解析
_GREEK = {"\\theta": "θ", "\\pi": "π", "\\tau": "τ", "\\gamma": "γ", "\\lambda": "λ",
          "\\delta": "δ", "\\epsilon": "ε", "\\alpha": "α", "\\infty": "∞", "\\mu": "μ",
          "\\sigma": "σ", "\\phi": "φ", "\\beta": "β", "\\rho": "ρ", "\\eta": "η", "\\omega": "ω"}
_SYMBOLS = {"\\nabla": "∇", "\\cdot": "·", "\\times": "×", "\\approx": "≈", "\\le": "≤",
            "\\ge": "≥", "\\ne": "≠", "\\sim": "∼", "\\in": "∈", "\\mid": "∣",
            "\\pm": "±", "\\dots": "…", "\\to": "→", "\\infty": "∞"}
_BB = {"E": "𝔼", "R": "ℝ", "N": "ℕ", "Z": "ℤ", "P": "ℙ"}


class LatexToOMML:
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
                elems.append(_ssubsup(base, sub, sup))
            elif sub is not None:
                elems.append(_ssub(base, sub))
            elif sup is not None:
                elems.append(_ssup(base, sup))
            else:
                elems.append(base)
        return elems

    def parse_atom(self):
        c = self._peek()
        if c == "{":
            self.i += 1
            inner = self.parse_list({"}"})
            self.i += 1
            return inner[0] if len(inner) == 1 else _d(inner, "", "")
        if c and c in "([":
            close = {"(": ")", "[": "]"}[c]
            self.i += 1
            inner = self.parse_list({close})
            self.i += 1
            return _d(inner, c, close)
        if c == "\\":
            return self._command()
        self.i += 1
        return _mr(c)

    def _braced(self):
        self._skip()
        j = self.i
        while self.i < self.n and self.s[self.i] != "}":
            self.i += 1
        txt = self.s[j:self.i]
        self.i += 1
        return txt

    def _opt_arg(self):
        self._skip()
        return self.parse_atom() if self._peek() in "{[(" else None

    def _command(self):
        self.i += 1
        if self.s.startswith("operatorname{", self.i):
            self.i += len("operatorname{")
            name = self._braced()
            arg = self._opt_arg()
            return _func(name, arg) if arg is not None else _mr(name, plain=True)
        if self.s.startswith("mathbb{", self.i):
            self.i += len("mathbb{")
            return _mr(_BB.get(self._braced(), "E"))
        if self.s.startswith("hat{", self.i):
            self.i += len("hat{")
            return _acc(_mr(self._braced()), "̂")
        if self.s.startswith("bar{", self.i):
            self.i += len("bar{")
            return _acc(_mr(self._braced()), "̄")
        j = self.i
        while j < self.n and self.s[j].isalpha():
            j += 1
        name = "\\" + self.s[self.i:j]
        self.i = j
        if name in _GREEK:
            return _mr(_GREEK[name])
        if name in _SYMBOLS:
            return _mr(_SYMBOLS[name])
        if name in ("\\min", "\\max", "\\log", "\\exp"):
            fname = name[1:]
            arg = self._opt_arg()
            return _func(fname, arg) if arg is not None else _mr(fname, plain=True)
        if name == "\\frac":
            return _frac(self.parse_atom(), self.parse_atom())
        if name == "\\sum":
            sub = sup = None
            if self._peek() == "_":
                self.i += 1
                sub = self.parse_atom()
            if self._peek() == "^":
                self.i += 1
                sup = self.parse_atom()
            body = [self.parse_atom()] if self._peek() == "{" else self.parse_list(None)
            return _nary(sub, sup, body)
        return _mr(name)


def make_omath(latex):
    om = OxmlElement("m:oMath")
    for el in LatexToOMML(latex).parse_list(None):
        om.append(el)
    return om


# ---------------------------------------------------------------- 文档搭建
doc = Document()

# 正文样式：宋体小四(12pt)、1.3 倍行距、两端对齐、首行缩进 2 字符
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.element.get_or_add_rPr()
rfonts = normal.element.rPr.get_or_add_rFonts()
rfonts.set(qn("w:eastAsia"), "宋体")
pf = normal.paragraph_format
pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
pf.line_spacing = 1.3
pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

for hname, hsize in (("Heading 1", 16), ("Heading 2", 14)):
    h = doc.styles[hname]
    h.font.name = "Calibri"
    h.font.size = Pt(hsize)
    h.font.bold = True
    h.font.color.rgb = RGBColor(0, 0, 0)
    h.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "微软雅黑")

_MATH_INLINE = re.compile(r"\$([^$]+)\$")


def add_body(text, indent=True):
    """正文段落，支持 **加粗** 与 $...$ 行内公式。"""
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Pt(24)
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        seg = part[2:-2] if bold else part
        pos = 0
        for m in _MATH_INLINE.finditer(seg):
            if m.start() > pos:
                r = p.add_run(seg[pos:m.start()])
                r.bold = bold
            p._p.append(make_omath(m.group(1)))
            pos = m.end()
        if pos < len(seg):
            r = p.add_run(seg[pos:])
            r.bold = bold
    return p


def add_display(latex):
    """独立行公式：oMathPara，整体居中。"""
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    omp = OxmlElement("m:oMathPara")
    ompr = OxmlElement("m:oMathParaPr")
    jc = OxmlElement("m:jc"); jc.set(qn("m:val"), "center")
    ompr.append(jc); omp.append(ompr)
    omp.append(make_omath(latex))
    p._p.append(omp)
    return p


def add_heading(text, level):
    h = doc.add_heading(text, level=level)
    return h


# ---------------------------------------------------------------- 内容
add_heading("3.1 PPO算法", 1)

add_body("PPO（Proximal Policy Optimization，近端策略优化）是 Isaac Lab 训练流程中 rsl_rl 库默认使用的强化学习算法，由 OpenAI 于 2017 年提出。它属于策略梯度（Policy Gradient）方法家族，设计目标是在数据效率、训练鲁棒性和实现简单性之间取得平衡。PPO 通过裁剪（clip）替代目标函数来限制每次策略更新的幅度，既避免了标准策略梯度算法（Vanilla Policy Gradient，VPG）训练不稳定的问题，又比此前的信任区域策略优化算法（Trust Region Policy Optimization，TRPO）更易于实现。这些特性使 PPO 成为广受欢迎的基线（baseline）算法，在机器人领域的许多研究和应用中被广泛使用。")

add_heading("3.1.1 策略梯度：PPO 的出发点", 2)
add_body("PPO 直接学习一个由参数 $\\theta$ 表示的策略网络 $\\pi_{\\theta}$（输入状态、输出动作的概率分布），通过梯度上升优化网络参数，使智能体从初始状态出发所获得的期望回报最大化。目标函数定义为：")
add_display(r"J(\theta)=\mathbb{E}_{\tau\sim\pi_{\theta}}[R(\tau)]")
add_body("其中 $\\tau=(s_{0},a_{0},r_{0},s_{1},a_{1},r_{1},\\dots)$ 是一条完整轨迹（序列），$R(\\tau)=\\sum_{t}r_{t}$ 是轨迹 $\\tau$ 的总回报，即所有奖励之和。")
add_body("需要说明的是，虽然理论上 PPO 使用梯度上升，但在 PyTorch 等深度学习库中，优化器（如 Adam）默认执行梯度下降。工程上通常把“最大化 $J(\\theta)$”等价地改写为“最小化 $-J(\\theta)$”，从而直接复用现成的梯度下降优化器，二者的数学效果完全相同。")
add_body("对目标函数求梯度，可得到标准策略梯度方法的梯度估计器：")
add_display(r"\hat{g}=\mathbb{E}_{t}[\nabla_{\theta}\log\pi_{\theta}(a_{t}\mid s_{t})\hat{A}_{t}]")
add_body("其中 $\\hat{A}_{t}$ 是优势函数（Advantage Function）在时刻 $t$ 的估计量。优势函数的精确定义为：")
add_display(r"A^{\pi}(s_{t},a_{t})=Q^{\pi}(s_{t},a_{t})-V^{\pi}(s_{t})")
add_body("它衡量“在状态 $s_{t}$ 下执行动作 $a_{t}$，比按当前策略行动的平均水平好多少”：若 $A^{\\pi}>0$，说明该动作优于平均水平，具有正优势，算法会提高其被选概率；若 $A^{\\pi}<0$，说明该动作劣于平均水平，具有负优势，其概率会被降低。式中 $Q^{\\pi}(s_{t},a_{t})$ 是在状态 $s_{t}$ 采取特定动作 $a_{t}$ 的价值，$V^{\\pi}(s_{t})$ 是该状态的平均期望回报。")

add_heading("3.1.2 优势函数的估计：广义优势估计（GAE）", 2)
add_body("实际应用中无法精确计算 $Q^{\\pi}$ 与 $V^{\\pi}$，只能借助值函数网络对优势函数进行估计，记估计值为 $\\hat{A}_{t}$。最常用的方法是广义优势估计（Generalized Advantage Estimation，GAE）。首先定义时刻 $t$ 的单步 TD 误差（残差）：")
add_display(r"\delta_{t}=r_{t}+\gamma V(s_{t+1})-V(s_{t})")
add_body("其中 $\\gamma$ 是标准折扣因子（Discount Factor），$V$ 是当前值函数网络给出的状态价值。GAE 将优势估计定义为折扣 TD 误差的指数加权和，即把后续各步的 TD 误差按指数衰减权重求和：")
add_display(r"\hat{A}_{t}^{GAE(\gamma,\lambda)}=\sum_{l=0}^{\infty}(\gamma\lambda)^{l}\delta_{t+l}")
add_body("其中 $\\lambda\\in[0,1]$ 是 GAE 参数，控制对未来 TD 误差的权重衰减速度，从而调节估计的偏差-方差权衡。通过两个极端情况可以理解它的作用。")
add_body("当 $\\lambda=0$ 时：")
add_display(r"\hat{A}_{t}^{GAE(\gamma,0)}=\delta_{t}=r_{t}+\gamma V(s_{t+1})-V(s_{t})")
add_body("此时 GAE 退化为单步 TD 误差，只利用一步信息，对应低方差、高偏差的估计。")
add_body("当 $\\lambda=1$ 时：")
add_display(r"\hat{A}_{t}^{GAE(\gamma,1)}=\sum_{l=0}^{\infty}\gamma^{l}\delta_{t+l}=G_{t}-V(s_{t})")
add_body("其中 $G_{t}=\\sum_{l=0}^{\\infty}\\gamma^{l}r_{t+l}$ 是折扣回报。此时 GAE 退化为无偏的蒙特卡洛（Monte Carlo）估计（假设值函数 $V$ 准确），对应高方差、低偏差的估计。实践中取 $0<\\lambda<1$（常见设置为 $\\lambda\\approx0.95$、$\\gamma\\approx0.99$），GAE 即可得到一个兼顾短期（低方差）与长期（低偏差）信息的优势函数估计。")

add_heading("3.1.3 裁剪目标：PPO 的核心创新", 2)
add_body("有了优势估计后，一个朴素的目标函数是直接使用对数概率：")
add_display(r"L^{PG}(\theta)=\mathbb{E}_{t}[\log\pi_{\theta}(a_{t}\mid s_{t})\hat{A}_{t}]")
add_body("它的梯度正是 3.1.1 节的策略梯度估计器。但该目标在理论上只适合在同一批采样数据上进行一次梯度更新：一旦参数更新，旧数据的分布就与新策略不再匹配。如果多次使用同一批数据进行更新，很容易导致策略更新步长过大，新策略偏离旧策略太远，进入性能很差的区域，导致训练崩溃，即所谓的“破坏性的大策略更新”（destructively large policy updates）。")
add_body("PPO 的解决思路是用新旧策略的概率比率代替对数概率：")
add_display(r"r_{t}(\theta)=\frac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{old}}(a_{t}\mid s_{t})}")
add_body("其中 $\\pi_{\\theta_{old}}$ 是采集这批数据时使用的旧策略。概率比率直接衡量了新旧策略对同一个状态-动作对的概率变化：$r_{t}=1$ 表示概率未变，离 1 越远说明策略变化越显著。同时，它恰好是修正这种分布不匹配问题的“修正系数”（重要性采样比率）：借助它，即使策略参数在一轮优化中被多次更新，依然可以复用同一批由旧策略采样的数据，从而极大地提高数据利用率和学习效率。")
add_body("为防止更新过大，PPO 引入截断函数，将概率比率“截断”在区间 $[1-\\epsilon,1+\\epsilon]$ 内：")
add_display(r"\operatorname{clip}(r_{t}(\theta),1-\epsilon,1+\epsilon)=\min(\max(r_{t}(\theta),1-\epsilon),1+\epsilon)")
add_body("其中 $\\epsilon$ 是超参数，通常取 0.1 或 0.2。最终的裁剪目标函数为：")
add_display(r"L^{CLIP}(\theta)=\mathbb{E}_{t}[\min(r_{t}(\theta)\hat{A}_{t},\operatorname{clip}(r_{t}(\theta),1-\epsilon,1+\epsilon)\hat{A}_{t})]")
add_body("外层通过 $\\min$ 函数取原始目标和截断后目标的较小值，让更新保持“保守”：当 $\\hat{A}_{t}>0$ 时，目标值被封顶在 $(1+\\epsilon)\\hat{A}_{t}$，防止过度提高该动作的概率；当 $\\hat{A}_{t}<0$ 时，目标值被封底在 $(1-\\epsilon)\\hat{A}_{t}$，防止过度压低该动作的概率。概率比率超出区间的部分不再贡献梯度，策略更新因此不会过于激进，新策略不会偏离旧策略太远，从而起到稳定训练的作用。")

add_heading("3.1.4 完整的损失函数", 2)
add_body("仅有裁剪目标还不够：PPO 还需要同时训练值函数网络（供 GAE 使用）并保持足够的探索。如果策略网络和值函数网络共享参数，则需要联合优化，最终目标由三项加权组成。")
add_body("值函数损失（Value Function Loss），衡量值函数网络 $V_{\\theta}$ 与目标值 $V_{t}^{targ}$ 的差距，通常取平方误差项：")
add_display(r"L^{VF}(\theta)=\mathbb{E}_{t}[(V_{\theta}(s_{t})-V_{t}^{targ})^{2}]")
add_body("熵奖励（Entropy Bonus），即策略在状态 $s_{t}$ 上动作分布的熵，用于鼓励探索：")
add_display(r"S[\pi_{\theta}](s_{t})=-\sum_{a}\pi_{\theta}(a\mid s_{t})\log\pi_{\theta}(a\mid s_{t})")
add_body("最终的目标函数是这三项的加权和：")
add_display(r"L^{CLIP+VF+S}(\theta)=\mathbb{E}_{t}[L_{t}^{CLIP}(\theta)-c_{1}L_{t}^{VF}(\theta)+c_{2}S[\pi_{\theta}](s_{t})]")
add_body("其中 $c_{1}$、$c_{2}$ 分别是值函数损失和熵奖励的权重超参数。注意值函数项前是负号（希望误差越小越好），熵项前是正号（希望熵越大、探索越充分越好）。")

add_heading("3.1.5 PPO 的训练流程", 2)
add_body("结合以上各部件，PPO 的完整训练流程如下。")
add_body("**数据收集**：并行运行多个 actor（智能体），每个 actor 使用当前策略（记为 $\\pi_{\\theta_{old}}$）与环境交互 $T$ 个时间步，收集一批轨迹数据 $(s_{t},a_{t},r_{t},s_{t+1})$。")
add_body("**优势估计**：使用当前值函数网络 $V$ 计算各状态的价值和每一步的单步 TD 误差 $\\delta_{t}$，再按 GAE 公式（实际使用截断版本，因为轨迹是有限长的）计算每一步的优势估计 $\\hat{A}_{t}$，同时确定值函数的目标值 $V_{t}^{targ}$。")
add_body("**批量优化**：将收集到的数据作为一个大批量，使用 Adam 优化器对 3.1.4 节的目标函数进行多轮（$K$ 个 epochs）的小批量（mini-batch）梯度上升优化，更新策略网络与值函数网络的参数。")
add_body("**策略更新**：优化结束后，将旧策略参数 $\\theta_{old}$ 替换为新策略参数 $\\theta$，回到第一步重新采集数据，如此循环往复，直到策略收敛（例如累计回报不再增长）。")
add_body("以上流程正是 Isaac Lab 中 rsl_rl 等训练框架对 PPO 的标准实现方式，第 3.4 节的训练实践将基于它完成具体任务的训练。")

doc.save(OUT)
print("已保存:", OUT)
print("段落数:", len(doc.paragraphs))
