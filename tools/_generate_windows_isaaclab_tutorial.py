# -*- coding: utf-8 -*-
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_LINE_SPACING
from pathlib import Path

OUT = str(Path(__file__).resolve().with_name("Windows安装PyTorch_RSL-RL与IsaacLab教程.docx"))

doc = Document()
sec = doc.sections[0]
sec.top_margin = Cm(2.54)
sec.bottom_margin = Cm(2.54)
sec.left_margin = Cm(3.0)
sec.right_margin = Cm(2.5)

# Default Chinese typography
styles = doc.styles
normal = styles['Normal']
normal.font.name = 'Times New Roman'
normal._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
normal.font.size = Pt(12)
normal.paragraph_format.line_spacing = 1.3
normal.paragraph_format.space_after = Pt(6)

for name, size, font in [('Title', 28, '黑体'), ('Heading 1', 16, '黑体'), ('Heading 2', 15, '黑体'), ('Heading 3', 14, '黑体')]:
    s = styles[name]
    s.font.name = 'Times New Roman'
    s._element.rPr.rFonts.set(qn('w:eastAsia'), font)
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.paragraph_format.line_spacing = 1.3

if 'Code Block' not in styles:
    code_style = styles.add_style('Code Block', WD_STYLE_TYPE.PARAGRAPH)
else:
    code_style = styles['Code Block']
code_style.font.name = 'Consolas'
code_style._element.rPr.rFonts.set(qn('w:eastAsia'), '等宽更纱黑体 SC')
code_style.font.size = Pt(9.5)
code_style.paragraph_format.line_spacing = 1.0
code_style.paragraph_format.left_indent = Cm(0.55)
code_style.paragraph_format.right_indent = Cm(0.35)
code_style.paragraph_format.space_before = Pt(3)
code_style.paragraph_format.space_after = Pt(3)

# Header/footer
header = sec.header.paragraphs[0]
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = header.add_run('Windows 安装 PyTorch、RSL-RL 和 Isaac Lab')
r.font.name = 'Calibri'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑'); r.font.size = Pt(9); r.font.color.rgb = RGBColor(100,100,100)
footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = footer.add_run('Windows 安装教程')
r.font.name = 'Calibri'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑'); r.font.size = Pt(9); r.font.color.rgb = RGBColor(120,120,120)

# helpers
def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); tcPr.append(shd)
def border(cell, color='B7C9D6', size='6'):
    tcPr = cell._tc.get_or_add_tcPr(); borders = OxmlElement('w:tcBorders')
    for side in ('top','left','bottom','right'):
        el = OxmlElement(f'w:{side}'); el.set(qn('w:val'),'single'); el.set(qn('w:sz'),size); el.set(qn('w:color'),color); borders.append(el)
    tcPr.append(borders)
def set_cell_text(cell, text, bold=False, size=10.5, color=None):
    cell.text = ''
    p = cell.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.15
    rr = p.add_run(text); rr.bold = bold; rr.font.name = 'Times New Roman'; rr._element.rPr.rFonts.set(qn('w:eastAsia'),'宋体'); rr.font.size = Pt(size)
    if color: rr.font.color.rgb = RGBColor(*color)
def para(text='', bold=False, indent=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(6)
    if indent: p.paragraph_format.first_line_indent = Cm(0.74)
    r = p.add_run(text); r.bold = bold
    return p
def note(label, text):
    t = doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell=t.cell(0,0); shade(cell,'FFF4E5'); border(cell,'E6B980','8')
    p=cell.paragraphs[0]; p.paragraph_format.space_after=Pt(0); p.paragraph_format.line_spacing=1.2
    r=p.add_run(label); r.bold=True; r.font.color.rgb=RGBColor(156,87,0)
    p.add_run(text)
def code(lines):
    t=doc.add_table(rows=len(lines), cols=1); t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for i,line in enumerate(lines):
        cell=t.cell(i,0); shade(cell,'F3F6F8'); border(cell,'D9E2E8','4')
        p=cell.paragraphs[0]; p.style='Code Block'; p.paragraph_format.space_after=Pt(0)
        r=p.add_run(line); r.font.name='Consolas'; r._element.rPr.rFonts.set(qn('w:eastAsia'),'等宽更纱黑体 SC')
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
def heading(text, level=1):
    p=doc.add_paragraph(style=f'Heading {level}')
    p.paragraph_format.space_before=Pt(14 if level==1 else 10); p.paragraph_format.space_after=Pt(6)
    p.add_run(text)
def bullet(text):
    p=doc.add_paragraph(style='List Bullet'); p.paragraph_format.line_spacing=1.3; p.paragraph_format.space_after=Pt(2); p.add_run(text)

# Cover
p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(155)
p.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=p.add_run('WINDOWS INSTALLATION GUIDE'); r.font.name='Calibri'; r.font.size=Pt(12); r.font.color.rgb=RGBColor(43,99,139); r.font.bold=True
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(22); p.paragraph_format.space_after=Pt(16)
r=p.add_run('Windows 安装 PyTorch、RSL-RL\n与 Isaac Lab 教程'); r.font.name='Times New Roman'; r._element.rPr.rFonts.set(qn('w:eastAsia'),'黑体'); r.font.size=Pt(28); r.font.bold=True; r.font.color.rgb=RGBColor(31,65,96)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=p.add_run('适用于 Windows 11、NVIDIA GPU 与 Conda 环境'); r.font.name='Times New Roman'; r._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑'); r.font.size=Pt(14); r.font.color.rgb=RGBColor(90,90,90)
p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(160); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=p.add_run('内容范围：CUDA 版 PyTorch、Windows 编译工具、Isaac Lab 与 RSL-RL 验证训练'); r.font.name='Times New Roman'; r._element.rPr.rFonts.set(qn('w:eastAsia'),'宋体'); r.font.size=Pt(11); r.font.color.rgb=RGBColor(100,100,100)
doc.add_page_break()

heading('1. 适用范围与安装前准备')
para('本教程将 Linux 命令替换为 Windows 环境下可执行的操作，说明如何在独立 Conda 环境中安装指定 CUDA 版本的 PyTorch、准备本地编译工具，并下载、安装和验证 Isaac Lab 的 RSL-RL 强化学习框架。')
note('重要说明：', 'nvidia-smi 中的 CUDA Version 表示当前 NVIDIA 驱动最高支持的 CUDA 运行时版本，不等同于已安装 CUDA Toolkit 的版本。选择 PyTorch wheel 时，驱动支持的版本应不低于所选 wheel 的 CUDA 版本；无需强制与 nvidia-smi 显示的数值完全一致。')
heading('推荐软硬件条件', 2)
bullet('Windows 10 或 Windows 11（64 位），建议使用 Windows 11。')
bullet('NVIDIA RTX 系列显卡；训练四足机器人等任务建议至少 16 GB 显存。')
bullet('系统内存建议 32 GB 或以上，SSD 可用空间建议不少于 50 GB。')
bullet('已安装 Miniconda 或 Anaconda，以及 Git。')
bullet('已安装并更新 NVIDIA 显卡驱动。')
heading('检查 NVIDIA 驱动', 2)
para('打开 Anaconda Prompt、PowerShell 或命令提示符，执行以下命令查看 GPU、驱动和驱动支持的 CUDA 版本：')
code(['nvidia-smi'])

heading('2. 创建独立 Conda 环境')
para('建议为 Isaac Lab 单独创建 Conda 环境，避免与其他 PyTorch、CUDA 或机器人项目产生依赖冲突。以下示例使用 Python 3.11；实际版本必须以所使用 Isaac Lab 与 Isaac Sim 版本的官方兼容性要求为准。')
code(['conda create -n isaaclab python=3.11 -y', 'conda activate isaaclab', 'python -m pip install --upgrade pip'])

heading('3. 安装指定 CUDA 版本的 PyTorch')
para('RSL-RL 基于 PyTorch 训练。torch 与 torchvision 必须使用相互匹配的版本组合；不要在已有环境中任意升级其中一个组件。以下示例对应 PyTorch 2.7.0、torchvision 0.22.0 和 CUDA 12.8。')
heading('3.1 配置阿里云 PyPI 镜像', 2)
para('Linux 中使用 export 设置环境变量；Windows 的命令不同。使用 Anaconda Prompt 或 CMD 时执行：')
code(['set PIP_EXTRA_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/'])
para('使用 PowerShell 时执行：')
code(['$env:PIP_EXTRA_INDEX_URL="https://mirrors.aliyun.com/pypi/simple/"'])
heading('3.2 安装 CUDA 12.8 版 PyTorch', 2)
code(['python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128'])
note('镜像可用性提示：', '第三方镜像中的 PyTorch CUDA wheel 不一定覆盖所有版本或所有 Python 版本。如果阿里云源返回找不到匹配版本，请保留 torch 与 torchvision 的匹配关系，并改用 PyTorch 官方安装页面给出的对应索引地址。')
heading('3.3 验证 PyTorch 与 GPU', 2)
code(['python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"'])
para('输出中的 torch.cuda.is_available() 为 True，表示 PyTorch 已成功识别 NVIDIA GPU。')

heading('4. 安装 Windows 本地编译工具')
para('Isaac Lab 的部分依赖需要在本地编译 C/C++ 扩展。Linux 中的 sudo apt install cmake build-essential 不适用于 Windows，应安装 CMake 和 Visual Studio C++ Build Tools。')
heading('4.1 安装 CMake', 2)
para('从 https://cmake.org/download/ 下载并安装 Windows 版本 CMake。安装过程中选择将 CMake 加入系统 PATH。完成后重新打开终端并验证：')
code(['cmake --version'])
heading('4.2 安装 Visual Studio Build Tools', 2)
para('从 https://visualstudio.microsoft.com/visual-cpp-build-tools/ 下载 Visual Studio Build Tools。在安装器中选择 Desktop development with C++，并确认包含以下组件：')
bullet('MSVC v143 或更新版本的 C++ 生成工具。')
bullet('Windows 10 SDK 或 Windows 11 SDK。')
bullet('C++ CMake tools for Windows。')
para('安装完成后，推荐从开始菜单启动 x64 Native Tools Command Prompt for VS 2022，再执行后续安装命令；也可以重新打开 Anaconda Prompt。')

heading('5. 下载指定版本 Isaac Lab')
para('先进入存放项目的目录，再从 GitHub 克隆 Isaac Lab 仓库。Windows 下如需切换磁盘，可使用 cd /d。')
code(['cd /d <your-workspace>', 'git clone https://github.com/isaac-sim/IsaacLab.git', 'cd IsaacLab'])
para('如果需要指定 Isaac Lab 版本，先查看标签，再切换到目标版本：')
code(['git tag', 'git checkout v2.1.0'])
note('版本兼容性：', 'Isaac Lab 必须与 Isaac Sim 版本兼容。安装前请查阅目标 Isaac Lab 标签或分支中的 README.md 与官方安装矩阵，确认 Python、Isaac Sim、PyTorch 和操作系统支持范围。')

heading('6. 在 Windows 中安装 Isaac Lab 与 RSL-RL')
para('Windows 使用批处理脚本 isaaclab.bat，而 Linux 使用 ./isaaclab.sh。确保当前工作目录为 IsaacLab 根目录，并已激活前面创建的 isaaclab Conda 环境。')
heading('6.1 安装全部支持的强化学习框架', 2)
code(['isaaclab.bat --install'])
heading('6.2 仅安装 RSL-RL（推荐）', 2)
para('如果当前任务只使用 RSL-RL，可减少不必要的依赖安装：')
code(['isaaclab.bat --install rsl_rl'])
heading('6.3 其他可选框架', 2)
code(['isaaclab.bat --install rl_games', 'isaaclab.bat --install sb3', 'isaaclab.bat --install skrl', 'isaaclab.bat --install robomimic'])

heading('7. 验证 Isaac Lab 与 RSL-RL 训练')
para('安装完成后，在 Isaac Lab 根目录中运行自带 ANYmal-C 四足机器人速度控制训练示例：')
code(['isaaclab.bat -p scripts\\reinforcement_learning\\rsl_rl\\train.py --task=Isaac-Velocity-Rough-Anymal-C-v0'])
para('如需关闭图形界面、降低桌面渲染资源占用，可添加 --headless：')
code(['isaaclab.bat -p scripts\\reinforcement_learning\\rsl_rl\\train.py --task=Isaac-Velocity-Rough-Anymal-C-v0 --headless'])
para('训练过程中的日志、模型检查点和实验结果通常会保存在 Isaac Lab 项目目录下的 logs 目录中。')

heading('8. 常见问题排查')
heading('8.1 pip 提示找不到 torch 或 torchvision 版本', 2)
para('先检查当前 Python 版本，再检查镜像是否提供对应 CUDA wheel。应保证 torch 与 torchvision 的版本配对；如镜像不完整，使用官方 PyTorch 安装指令中的索引地址。')
code(['python --version', 'python -m pip --version'])
heading('8.2 PyTorch 无法识别 GPU', 2)
para('依次确认 nvidia-smi 能正常输出、torch.cuda.is_available() 是否为 True、NVIDIA 驱动是否足够新，以及安装的 wheel 是否为 CUDA 版本而非 CPU 版本。')
heading('8.3 isaaclab.bat 无法找到 Isaac Sim', 2)
para('确认 Isaac Sim 已按目标 Isaac Lab 版本的官方要求安装，并检查二者版本兼容性。不要将不兼容的 Isaac Sim、Isaac Lab 和 Python 版本混用。')
heading('8.4 C++ 扩展构建失败', 2)
para('确认 CMake 已在 PATH 中，Visual Studio Build Tools 的 C++ 工作负载和 Windows SDK 已安装。必要时在 x64 Native Tools Command Prompt for VS 2022 中激活 Conda 环境后重新运行安装命令。')

heading('9. 安装流程速查')
table = doc.add_table(rows=1, cols=2); table.alignment=WD_TABLE_ALIGNMENT.CENTER; table.style='Table Grid'
for i, text in enumerate(['步骤', '关键操作']):
    set_cell_text(table.rows[0].cells[i], text, bold=True, color=(255,255,255)); shade(table.rows[0].cells[i],'1F4E78')
for a,b in [
    ('1', '检查 nvidia-smi，确认 NVIDIA 驱动与 GPU 可用。'),
    ('2', '创建并激活独立的 isaaclab Conda 环境。'),
    ('3', '安装版本匹配的 CUDA 版 torch 与 torchvision，并验证 GPU。'),
    ('4', '安装 CMake 与 Visual Studio C++ Build Tools。'),
    ('5', '克隆 Isaac Lab，并切换到与 Isaac Sim 匹配的版本。'),
    ('6', '执行 isaaclab.bat --install rsl_rl。'),
    ('7', '运行 ANYmal-C 训练脚本，确认环境可用。'),
]:
    cells=table.add_row().cells
    set_cell_text(cells[0],a, size=10.5); set_cell_text(cells[1],b,size=10.5)
    for c in cells: border(c)

doc.save(OUT)
print(OUT)
