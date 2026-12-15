"""Renderers for Direction A Guitar Arrangements:
  1. Readable ASCII TAB + Chinese Performance Guide Markdown (`guitar_tab_guide.md`)
  2. Standalone Interactive HTML Preview (`guitar_preview.html`) with Web Audio
     guitar synth playback, live fretboard fingering animation, and reconstructed
     note highlighting — zero build step, opens directly on Windows/macOS/iPad!
  3. Optional Guitar Pro 5 (`.gp5`) export when `pyguitarpro` is installed.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from ongakuforyou.backends.guitar.arranger import GuitarArrangement, GuitarSlice


class GuitarTabRenderer:
    """Exports a GuitarArrangement into Markdown TAB, interactive HTML, and optional GP5."""

    def render_markdown(self, arr: GuitarArrangement, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        lines: list[str] = [
            f"# {arr.title} — 吉他可演奏改编谱 & 演奏指南",
            "",
            f"- **风格**：`{arr.style}` | **模式**：`{arr.mode}` | **速度**：`{arr.bpm:.0f} BPM` ({arr.time_signature[0]}/{arr.time_signature[1]})",
            f"- **原调**：`{arr.original_key}` | **推荐变调夹**：`Capo {arr.recommended_capo}`（标准 EADGBE 调弦，下方品格均为相对变调夹品位）",
            "",
            "---",
            "",
            "## 一、 宏观演奏建议",
            "",
        ]
        for tip in arr.global_advice:
            lines.append(f"- {tip}")

        lines.extend(["", "## 二、 全局 Capo 寻优对比（Top 4）", ""])
        lines.append("| Capo | 综合物理代价 | 空弦率 | 大横按次数 | 平均把位 | 最大把位跳动 |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for ev in arr.capo_evaluations[:4]:
            mark = " ✅" if ev.capo == arr.recommended_capo else ""
            lines.append(
                f"| Capo {ev.capo}{mark} | {ev.total_cost:.2f} | {ev.open_string_ratio * 100:.1f}% | "
                f"{ev.barre_count} | {ev.avg_fret:.1f} 品 | {ev.max_position_jump:.1f} 品 |"
            )

        lines.extend(["", "## 三、 逐乐段演奏指导", ""])
        for sec in arr.section_advice:
            lines.append(f"### {sec.section_name}（{sec.bar_range}）— {sec.texture_summary}")
            for tip in sec.tips:
                lines.append(f"- {tip}")
            lines.append("")

        lines.extend(["---", "", "## 四、 六线谱（ASCII TAB）", ""])
        lines.append("> 图例：`P.M.` = 右手闷音，`>` = 重音/底鼓落点，`R` = 节奏型+和弦根音推算补全，`B` = 大横按")
        lines.append("")

        by_bar: dict[int, list[GuitarSlice]] = defaultdict(list)
        for sl in arr.slices:
            by_bar[sl.bar].append(sl)

        all_bars = sorted(by_bar.keys())
        # Render 2 bars per visual staff block for clean wrapping
        for i in range(0, len(all_bars), 2):
            chunk_bars = all_bars[i : i + 2]
            sec_title = by_bar[chunk_bars[0]][0].section_name
            lines.append(f"#### [{sec_title}] Bar {chunk_bars[0]} - {chunk_bars[-1]}")
            lines.append("```text")
            lines.extend(self._format_ascii_block(chunk_bars, by_bar))
            lines.append("```")
            lines.append("")

        out.write_text("\n".join(lines), encoding="utf-8")
        return out

    def _format_ascii_block(
        self,
        bars: list[int],
        by_bar: dict[int, list[GuitarSlice]],
    ) -> list[str]:
        string_names = {1: "e", 2: "B", 3: "G", 4: "D", 5: "A", 6: "E"}
        chord_row = "   "
        art_row = "   "
        tab_rows = {s: f"{string_names[s]}|" for s in range(1, 7)}

        for bar in bars:
            bar_slices = by_bar[bar]
            last_chord = None
            for sl in bar_slices:
                col_w = 5
                chord_label = sl.chord_symbol if sl.chord_symbol != last_chord else ""
                last_chord = sl.chord_symbol
                chord_row += chord_label.ljust(col_w)

                tag = ""
                if sl.articulation == "palm_mute":
                    tag = "PM"
                elif sl.articulation in ("power_chord", "accent"):
                    tag = ">"
                elif sl.articulation == "riff":
                    tag = "*"
                if sl.source == "reconstructed":
                    tag += "R"
                if sl.voicing.is_barre:
                    tag += "B"
                art_row += tag.ljust(col_w)

                pos_map = {p.string: p.fret for p in sl.voicing.positions}
                for s in range(1, 7):
                    if s in pos_map:
                        fret_str = str(pos_map[s])
                        cell = f"-{fret_str}" + "-" * max(1, col_w - 1 - len(fret_str))
                    else:
                        cell = "-" * col_w
                    tab_rows[s] += cell

            chord_row += " "
            art_row += " "
            for s in range(1, 7):
                tab_rows[s] += "|"

        return [
            f"Chord: {chord_row.rstrip()}",
            f"Tech : {art_row.rstrip()}",
            *(tab_rows[s] for s in range(1, 7)),
        ]

    def render_interactive_html(self, arr: GuitarArrangement, output_path: str | Path) -> Path:
        """Export a self-contained HTML preview with Web Audio synth & live fretboard."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "title": arr.title,
            "bpm": arr.bpm,
            "key": arr.original_key,
            "capo": arr.recommended_capo,
            "style": arr.style,
            "mode": arr.mode,
            "global_advice": arr.global_advice,
            "section_advice": [
                {
                    "section_name": s.section_name,
                    "bar_range": s.bar_range,
                    "texture_summary": s.texture_summary,
                    "tips": s.tips,
                }
                for s in arr.section_advice
            ],
            "slices": [
                {
                    "start_beat": sl.start_beat,
                    "duration_beats": sl.duration_beats,
                    "bar": sl.bar,
                    "section": sl.section_name,
                    "chord": sl.chord_symbol,
                    "articulation": sl.articulation,
                    "source": sl.source,
                    "velocity": sl.velocity,
                    "is_barre": sl.voicing.is_barre,
                    "positions": [
                        {"string": p.string, "fret": p.fret, "midi": p.midi_pitch}
                        for p in sl.voicing.positions
                    ],
                }
                for sl in arr.slices
            ],
        }

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{arr.title} — OngakuForYou 吉他互动谱面</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8;
    --accent: #38bdf8; --recon: #f59e0b; --active: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); padding: 24px; line-height: 1.55; }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ margin: 0 0 8px; font-size: 26px; }}
  .meta {{ color: var(--muted); margin-bottom: 18px; display: flex; flex-wrap: wrap; gap: 12px; }}
  .badge {{ background: #0ea5e922; border: 1px solid #38bdf866; color: var(--accent); padding: 2px 10px; border-radius: 999px; font-size: 13px; }}
  .badge.recon {{ background: #f59e0b22; border-color: #f59e0b88; color: var(--recon); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; margin-bottom: 18px; }}
  .controls {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }}
  button {{ background: var(--accent); color: #0f172a; border: none; padding: 9px 18px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 14px; }}
  button.secondary {{ background: #334155; color: var(--text); }}
  label {{ font-size: 13px; color: var(--muted); display: flex; align-items: center; gap: 6px; }}
  #fretboard {{ width: 100%; overflow-x: auto; margin-top: 12px; }}
  .fb-grid {{ display: grid; grid-template-columns: 44px repeat(13, minmax(46px, 1fr)); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: #141c2f; }}
  .fb-cell {{ height: 30px; border-right: 1px solid #33415588; border-bottom: 1px solid #475569aa; display: flex; align-items: center; justify-content: center; position: relative; font-size: 12px; color: var(--muted); }}
  .fb-head {{ background: #0f172a; font-weight: 600; height: 26px; }}
  .dot {{ width: 22px; height: 22px; border-radius: 50%; background: var(--active); color: #052e16; font-weight: 800; display: flex; align-items: center; justify-content: center; font-size: 12px; box-shadow: 0 0 12px #22c55e88; }}
  .dot.recon {{ background: var(--recon); color: #451a03; box-shadow: 0 0 12px #f59e0b88; }}
  .tab-strip {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .slice-box {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 8px; min-width: 72px; cursor: pointer; transition: 0.12s; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  .slice-box:hover {{ border-color: var(--accent); }}
  .slice-box.recon {{ border-color: #f59e0b66; }}
  .slice-box.active {{ border-color: var(--active); background: #052e16; transform: translateY(-2px); }}
  .slice-hdr {{ font-size: 11px; color: var(--accent); font-weight: 700; margin-bottom: 4px; display: flex; justify-content: space-between; }}
  .slice-hdr .tag {{ color: var(--recon); }}
  .tips-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
  .tip-item {{ background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .tip-item h3 {{ margin: 0 0 6px; font-size: 15px; color: var(--accent); }}
  ul {{ margin: 6px 0 0; padding-left: 18px; font-size: 13px; color: #cbd5e1; }}
</style>
</head>
<body>
<div class="container">
  <h1>🎸 {arr.title}</h1>
  <div class="meta">
    <span class="badge">Capo {arr.recommended_capo}</span>
    <span class="badge">{arr.bpm:.0f} BPM · {arr.original_key}</span>
    <span class="badge">风格: {arr.style} / {arr.mode}</span>
    <span class="badge recon">橙框 = 摇滚节奏型+和弦推算补全</span>
  </div>

  <div class="card">
    <div class="controls">
      <button id="playBtn">▶ 播放试听</button>
      <button id="stopBtn" class="secondary">■ 停止</button>
      <label>速度倍率 <input id="speedSlider" type="range" min="0.5" max="1.2" step="0.05" value="1.0" /><span id="speedVal">100%</span></label>
      <span id="statusText" style="color:var(--muted);font-size:13px;">点击任意切片可单点试听并查看指板按法</span>
    </div>
    <div id="fretboard"></div>
  </div>

  <div class="card">
    <h2 style="margin:0 0 12px;font-size:17px;">六线谱时间线（点击交互）</h2>
    <div id="tabStrip" class="tab-strip"></div>
  </div>

  <div class="card">
    <h2 style="margin:0 0 10px;font-size:17px;">宏观与逐段演奏建议</h2>
    <ul id="globalAdvice"></ul>
    <div id="sectionAdvice" class="tips-grid" style="margin-top:14px;"></div>
  </div>
</div>

<script>
const DATA = {json.dumps(payload, ensure_ascii=False)};
const STRING_LABELS = {{1:'e(1)', 2:'B(2)', 3:'G(3)', 4:'D(4)', 5:'A(5)', 6:'E(6)'}};
let audioCtx = null;
let playing = false;
let timers = [];

function midiToFreq(m) {{ return 440 * Math.pow(2, (m - 69) / 12); }}

function playPluck(midi, durationSec, velocity, palmMute) {{
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const now = audioCtx.currentTime;
  const osc = audioCtx.createOscillator();
  const osc2 = audioCtx.createOscillator();
  const filter = audioCtx.createBiquadFilter();
  const gain = audioCtx.createGain();

  osc.type = palmMute ? 'triangle' : 'sawtooth';
  osc2.type = 'triangle';
  const freq = midiToFreq(midi);
  osc.frequency.setValueAtTime(freq, now);
  osc2.frequency.setValueAtTime(freq * 2, now);

  filter.type = 'lowpass';
  filter.frequency.setValueAtTime(palmMute ? 650 : 2800, now);
  filter.frequency.exponentialRampToValueAtTime(palmMute ? 240 : 520, now + Math.max(0.12, durationSec));

  const amp = (velocity / 127) * (palmMute ? 0.18 : 0.22);
  gain.gain.setValueAtTime(0.001, now);
  gain.gain.linearRampToValueAtTime(amp, now + 0.01);
  gain.gain.exponentialRampToValueAtTime(0.001, now + (palmMute ? Math.min(0.18, durationSec) : Math.max(0.25, durationSec)));

  osc.connect(filter);
  osc2.connect(filter);
  filter.connect(gain);
  gain.connect(audioCtx.destination);

  osc.start(now); osc2.start(now);
  const stopAt = now + Math.max(0.28, durationSec + 0.05);
  osc.stop(stopAt); osc2.stop(stopAt);
}}

function playSlice(idx) {{
  const sl = DATA.slices[idx];
  const speed = parseFloat(document.getElementById('speedSlider').value);
  const secPerBeat = 60 / (DATA.bpm * speed);
  const durSec = Math.max(0.15, sl.duration_beats * secPerBeat);
  const pm = sl.articulation === 'palm_mute';
  sl.positions.forEach((p, i) => {{
    setTimeout(() => playPluck(p.midi, durSec, sl.velocity, pm), i * 12);
  }});
  highlightSlice(idx);
}}

function renderFretboard(activeSlice) {{
  const container = document.getElementById('fretboard');
  const posMap = {{}};
  if (activeSlice) activeSlice.positions.forEach(p => posMap[`${{p.string}}-${{p.fret}}`] = p);

  let html = '<div class="fb-grid">';
  html += '<div class="fb-cell fb-head">弦</div>';
  for (let f = 0; f <= 12; f++) html += `<div class="fb-cell fb-head">${{f === 0 ? '空弦' : f + '品'}}</div>`;

  for (let s = 1; s <= 6; s++) {{
    html += `<div class="fb-cell fb-head">${{STRING_LABELS[s]}}</div>`;
    for (let f = 0; f <= 12; f++) {{
      const p = posMap[`${{s}}-${{f}}`];
      if (p) {{
        const cls = activeSlice.source === 'reconstructed' ? 'dot recon' : 'dot';
        html += `<div class="fb-cell"><div class="${{cls}}">${{f}}</div></div>`;
      }} else {{
        html += '<div class="fb-cell"></div>';
      }}
    }}
  }}
  html += '</div>';
  container.innerHTML = html;
}}

function highlightSlice(idx) {{
  document.querySelectorAll('.slice-box').forEach(el => el.classList.remove('active'));
  const el = document.getElementById('slice-' + idx);
  if (el) el.classList.add('active');
  const sl = DATA.slices[idx];
  renderFretboard(sl);
  document.getElementById('statusText').textContent =
    `Bar ${{sl.bar}} [${{sl.section}}] · 和弦 ${{sl.chord}} · 技法 ${{sl.articulation}} · 来源 ${{sl.source === 'reconstructed' ? '节奏型推算' : '声学直扒'}}`;
}}

function renderTabs() {{
  const strip = document.getElementById('tabStrip');
  strip.innerHTML = DATA.slices.map((sl, idx) => {{
    const map = {{}};
    sl.positions.forEach(p => map[p.string] = p.fret);
    const rows = [1,2,3,4,5,6].map(s => `${{STRING_LABELS[s][0]}}|-${{map[s] !== undefined ? String(map[s]).padEnd(2,'-') : '--'}}`).join('\\n');
    const tag = (sl.articulation === 'palm_mute' ? 'PM ' : '') + (sl.source === 'reconstructed' ? '[R]' : '');
    const cls = sl.source === 'reconstructed' ? 'slice-box recon' : 'slice-box';
    return `<div id="slice-${{idx}}" class="${{cls}}" onclick="playSlice(${{idx}})">
      <div class="slice-hdr"><span>B${{sl.bar}} ${{sl.chord}}</span><span class="tag">${{tag}}</span></div>
      <pre style="margin:0;">${{rows}}</pre>
    </div>`;
  }}).join('');
}}

function renderAdvice() {{
  document.getElementById('globalAdvice').innerHTML =
    DATA.global_advice.map(t => `<li>${{t}}</li>`).join('');
  document.getElementById('sectionAdvice').innerHTML = DATA.section_advice.map(sec => `
    <div class="tip-item">
      <h3>${{sec.section_name}} (${{sec.bar_range}})</h3>
      <div style="font-size:12px;color:#94a3b8;margin-bottom:6px;">${{sec.texture_summary}}</div>
      <ul>${{sec.tips.map(t => `<li>${{t}}</li>`).join('')}}</ul>
    </div>
  `).join('');
}}

function stopPlayback() {{
  playing = false;
  timers.forEach(t => clearTimeout(t));
  timers = [];
}}

document.getElementById('playBtn').onclick = () => {{
  stopPlayback();
  playing = true;
  const speed = parseFloat(document.getElementById('speedSlider').value);
  const secPerBeat = 60 / (DATA.bpm * speed);
  const baseBeat = DATA.slices.length ? DATA.slices[0].start_beat : 0;
  DATA.slices.forEach((sl, idx) => {{
    const delayMs = (sl.start_beat - baseBeat) * secPerBeat * 1000;
    timers.push(setTimeout(() => {{ if (playing) playSlice(idx); }}, delayMs));
  }});
}};
document.getElementById('stopBtn').onclick = stopPlayback;
document.getElementById('speedSlider').oninput = (e) => {{
  document.getElementById('speedVal').textContent = Math.round(parseFloat(e.target.value) * 100) + '%';
}};

renderFretboard(DATA.slices[0] || null);
renderTabs();
renderAdvice();
</script>
</body>
</html>
"""
        out.write_text(html, encoding="utf-8")
        return out

    def export_gp5_if_available(self, arr: GuitarArrangement, output_path: str | Path) -> Path | None:
        """Export standard Guitar Pro 5 (.gp5) if `pyguitarpro` is installed."""
        try:
            import guitarpro  # type: ignore
        except ImportError:
            return None

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        song = guitarpro.Song()
        song.title = arr.title
        song.tempo = int(round(arr.bpm))
        track = song.tracks[0]
        track.name = f"OngakuForYou Guitar (Capo {arr.recommended_capo})"
        track.offset = arr.recommended_capo

        # Populate measures with arranged slices
        by_bar: dict[int, list[GuitarSlice]] = defaultdict(list)
        for sl in arr.slices:
            by_bar[sl.bar].append(sl)

        max_bar = max(by_bar.keys(), default=1)
        while len(track.measures) < max_bar:
            header = guitarpro.MeasureHeader()
            song.measureHeaders.append(header)
            track.measures.append(guitarpro.Measure(track, header))

        for bar_idx in range(1, max_bar + 1):
            measure = track.measures[bar_idx - 1]
            voice = measure.voices[0]
            voice.beats.clear()
            for sl in by_bar.get(bar_idx, []):
                beat = guitarpro.Beat(voice)
                dur_val = 8 if sl.duration_beats <= 0.6 else 4
                beat.duration = guitarpro.Duration(value=dur_val)
                beat.status = guitarpro.BeatStatus.normal
                for pos in sl.voicing.positions:
                    note = guitarpro.Note(beat)
                    note.string = pos.string
                    note.value = pos.fret
                    note.velocity = sl.velocity
                    if sl.articulation == "palm_mute":
                        note.effect.palmMute = True
                    beat.notes.append(note)
                voice.beats.append(beat)

        guitarpro.write(song, str(out))
        return out
