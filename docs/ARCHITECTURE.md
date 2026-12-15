# OngakuForYou 架构设计文档

## 1. 设计原则

`OngakuForYou` 围绕两条独立但同源的产品主线设计：
* **方向 A（吉他优先的可演奏改编 + 演奏建议）**：不做机械转录，而是结合原曲编曲层次与音乐风格进行织体翻译、指板物理约束优化与演奏指导生成。
* **方向 B（工程级分层 MIDI）**：输出严格对齐小节线、按编曲功能分轨、可直接拖进 DAW 二次制作的 `.mid` 工程文件。

为避免重复开发与模块耦合，两条主线统一由 **编曲语义中间表示（`MusicIR`）** 解耦。

```mermaid
flowchart TD
    Audio["输入音频 (.mp3 / .wav)"] --> Sep["音源分离\nBS-RoFormer / HTDemucs"]
    Sep --> Trans["多轨初扒 & 节拍/和弦提取\nYourMT3+ / Beat This!"]
    Trans --> Recon["摇滚/重混基底重构引擎\n底鼓瞬态 + 和弦根音 + 节奏型先验"]
    Recon --> IR[("统一中间表示 MusicIR\n(song_ir.json)")]
    IR --> MidiB["方向 B: 分层 MIDI 工程后端\nTempo/小节对齐/结构Marker/分轨"]
    IR --> GuitarA["方向 A: 吉他风格化排谱后端\n层次筛选 -> Capo寻优 -> 6x24 DP -> 演奏建议"]
    GuitarA --> OutA["输出: TAB Markdown / 交互 HTML / .gp5"]
    MidiB --> OutB["输出: layered_project.mid"]
```

---

## 2. 核心数据结构：`MusicIR`

`MusicIR`（定义在 `src/ongakuforyou/ir/schema.py`）以 **节拍（Beat）** 而非裸秒数作为核心对齐基准，保证无论是生成六线谱还是导出 DAW MIDI，都能精准落到小节与十六分音符网格上：

* **SongMeta**：曲名、BPM、拍号（如 `4/4`）、调性（如 `F# minor`）、风格标签（如 `jrock` / `pop_rock` / `acoustic`）。
* **Section**：乐段划分（`Intro` / `Verse` / `Pre-Chorus` / `Chorus` / `Bridge`），含起止小节、能量值（`0.0 ~ 1.0`）、失真/混叠程度（`density`）与推荐节奏型（`groove_hint`）。
* **ChordSpan**：小节/半小节级和弦标注（如 `F#m`, `D`, `A`, `E`），含根音 MIDI 音级与和弦性质。
* **DrumHit**：高精度鼓组瞬态（`kick` / `snare` / `hihat`），用于驱动基底重构。
* **Track / NoteEvent**：按编曲角色分层（`melody`, `riff`, `harmony`, `rhythm_guitar`, `bass`, `drums`）。每个 `NoteEvent` 显式携带：
  * `confidence`（声学置信度 `0.0 ~ 1.0`）
  * `source`（`acoustic` 声学直扒 vs `reconstructed` 律动与和声推算补全）
  * `articulation`（演奏技法：`normal`, `palm_mute`, `power_chord`, `accent`, `slide` 等）

---

## 3. 核心算法一：摇滚/失真基底“节奏型推算重构”

针对摇滚、金属、J-Rock 副歌失真吉他与底鼓混叠导致低音轨“糊成一团”的问题，`frontend/rhythm_reconstructor.py` 按乐段能量与局部声学置信度自适应工作：

1. **置信度评估**：逐小节统计原始 `bass` / `rhythm_guitar` 音符的平均置信度与音高离散度（判断是否处于失真混叠区）。
2. **高置信度保真**：若小节清晰（如清音主歌、Bass Solo），保留原始声学转录音符，仅做轻微网格吸附。
3. **低置信度先验接管**：若小节糊成一团，基于以下先验生成干净基底：
   * **音高锚定**：锁定当前 `ChordSpan` 的和弦根音（Root）及五度音（Fifth）；
   * **时间锚定**：
     * `kick_locked` 模式：强绑定该小节内底鼓（Kick）起音时间点；
     * `driving_8th` 模式（摇滚/朋克常见）：生成稳定的八分音符推进行进，并在底鼓落点叠加 `accent` 重音，在非重拍标注 `palm_mute`（闷音）提示；
     * `sustained` 模式：低能量段落保持长音根音铺底。
4. **透明标注**：所有推算生成的音符标记为 `source="reconstructed"`，在分层 MIDI 中保留清晰结构，并在吉他预览中可视化高亮供人工复核。

---

## 4. 核心算法二：吉他 `6×24` 指板 DP 与全局 Capo 寻优

位于 `src/ongakuforyou/backends/guitar/`：

1. **全局 Capo 寻优（`optimizer.py`）**：
   * 枚举 `capo ∈ [0, 7]`，计算整首曲目对应和弦/单音在标准调弦减去 `capo` 偏移后的总物理代价。
   * 优先选择**开放和弦命中率高、空弦多、大横按（Barre）最少**的变调夹位置，并输出对比原因。
2. **风格化编曲翻译（`arranger.py`）**：
   * **摇滚高能量段落**：将重构后的根音转为吉他最顺手的 **Power Chord（强力和弦：根音 + 纯五度 + 可选八度）**，结合 `palm_mute` 闷音与重音扫弦；在主旋律空隙自动插入原曲标志性 `riff`。
   * **抒情/主歌段落**：采用清晰的低音根音 + 分解和弦织体，避免把音符堆满。
3. **指板 Viterbi 动态规划（`fretboard.py` + `optimizer.py`）**：
   * 状态空间：每个时间切片对应的合法 `(string, fret)` 组合（满足单弦互斥、最高/最低非空弦品距 `<= 4`、手指数 `<= 4`）。
   * 发射代价（Emission Cost）：偏向低把位（0~7 品）、奖励空弦（`fret == 0`）、惩罚过宽品距与连续大横按。
   * 转移代价（Transition Cost）：惩罚相邻切片左手重心品格大跳与不必要换弦。
4. **演奏建议生成（`arranger.py`）**：
   * 基于计算出的真实统计量（最优 Capo、大横按比例、把位最大跨度、能量突变小节、重构补全小节），自动生成**宏观调弦/变调夹建议**与**逐乐段实操技巧提示**。

---

## 5. 寒假真人测试验证清单（姐姐实测反馈维度）

寒假交付首版给吉他手实测时，建议重点采集 4 项反馈并回流调参：
1. **和弦与根音准确度**：有没有明显刺耳的错根音？摇滚副歌的强力和弦走向是否贴合原曲？
2. **节奏型与风格还原度**：闷音、强弱拍、分解/扫弦切换是否符合原曲听感？
3. **左手指法舒适度**：推荐的 Capo 是否合理？有没有反人类的跨度或连续累手的大横按？（用于校准 `fretboard.py` 权重）
4. **演奏建议实用性**：段落切换提示和难点提醒对上手练曲是否有真实帮助？
