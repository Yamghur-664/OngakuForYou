# OngakuForYou

> 将富有编曲层次的多乐器音乐，重构为**极致可演奏的风格化乐器谱（吉他优先）**与**开箱即用的 DAW 分层 MIDI 工程**。

## 项目理念

`OngakuForYou` 采用类似编译器的 **“单前端解析 + 统一编曲语义中间层（Music IR）+ 双解耦后端”** 架构：

1. **前端解析与重构层（Frontend）**：音源分离 → 节拍/和弦/结构提取 → 多轨初扒 → **基于跨声部律动与和声先验的基底重构**（专治摇滚/失真重混段落低频“糊成一团”）。
2. **统一中间层（Music IR）**：保存 BPM、调性、乐段能量、主旋律、特色 Riff、和弦进行、鼓点网格以及“声学直扒 vs 推算补全”置信度。
3. **双独立后端（Backends）**：
   * **方向 A（风格化吉他谱 + 演奏建议）**：根据原曲层次与风格做织体翻译（如抒情分解、摇滚强力和弦/闷音），结合 `6×24` 指板 Viterbi DP 与全局 Capo 寻优最大化可演奏性，并自动生成逐段演奏建议。
   * **方向 B（分层 MIDI 工程）**：导出严谨对齐小节线、带乐段 Marker 与标准分轨命名的 Type-1 `.mid` 工程文件，拖进 GarageBand / FL Studio / Logic / Reaper 即可继续编曲。

---

## 快速体验（零重型依赖，立刻运行）

项目核心算法、分层 MIDI 导出与吉他排谱原型均不依赖重型模型即可运行自检 Demo：

```powershell
# 进入项目目录后运行端到端摇滚曲目 Demo
$env:PYTHONPATH = "src"
python scripts/run_demo.py
```

运行后会在 `output/demo_jrock/` 生成：
* `song_ir.json` — 完整编曲语义中间表示（Music IR）
* `layered_project.mid` — **方向 B**：工程级分层 MIDI（可直接拖进 DAW / GarageBand 试听）
* `guitar_tab_guide.md` — **方向 A**：吉他六线谱、全局 Capo 推荐与逐乐段演奏建议
* `guitar_preview.html` — 浏览器直接打开即可看谱并试听的交互预览页

---

## 双机开发环境配置指南

推荐使用 `uv` 创建 Python 3.12 虚拟环境（对 PyTorch 与音频 AI 生态兼容性最佳）：

```bash
uv venv --python 3.12
# Windows PowerShell 激活:
.\.venv\Scripts\Activate.ps1
# macOS / Linux 激活:
source .venv/bin/activate
```

### 1. RTX 5070 Laptop（Windows · 主力音频推理机）
> 注意：RTX 50 系列（Blackwell 架构，`sm_120`）请安装 **PyTorch 2.7+ (CUDA 12.8)**。

```powershell
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[guitar,audio]"
```

### 2. Apple Silicon M5（macOS · 算法研发 & 现场展示机）
```bash
uv pip install torch torchaudio
uv pip install -e ".[guitar,audio]"
```

---

## 目录结构

```text
OngakuForYou/
├── docs/ARCHITECTURE.md                # 详细架构、Music IR 规范与寒假实测指南
├── pyproject.toml                      # 分级依赖配置
├── scripts/run_demo.py                 # 零模型依赖端到端验证 Demo
└── src/ongakuforyou/
    ├── cli.py                          # CLI 命令行入口
    ├── ir/schema.py                    # Music IR 数据模型与 JSON 序列化
    ├── frontend/
    │   ├── separator.py                # 音源分离适配器 (BS-RoFormer / HTDemucs)
    │   ├── transcriber.py              # 多轨转录适配器 (YourMT3+ / Basic Pitch)
    │   └── rhythm_reconstructor.py     # 摇滚/失真基底“底鼓+和弦+节奏型”重构引擎
    └── backends/
        ├── midi_exporter.py            # 方向 B：标准 Type-1 分层 MIDI 工程导出器
        └── guitar/
            ├── fretboard.py            # 6x24 指板几何与物理代价模型
            ├── optimizer.py            # Viterbi DP 指法寻优 + 全局 Capo 寻优
            ├── arranger.py             # 风格修饰 + 层次融合 + 演奏建议生成
            └── renderer.py             # ASCII 六线谱 / Markdown 指南 / HTML 互动预览 / GP5
```
