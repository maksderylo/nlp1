"""
Generate 3 genuinely distinct visual prototypes for the NLI architecture walkthrough
so the author can compare them side-by-side in a browser:

  1. Interactive click-to-step tabs with flat ACL/TikZ-style SVGs (no UI cards)
  2. Playable/pausable MP4 video (<video controls>) with smooth bar transitions
  3. Static hand-drawn whiteboard / Excalidraw-style sketch (all 4 stages at once)

All probabilities are read directly from part3/results and part4/results.

Usage:
    part4/.venv/bin/python -m part4.blog_prototypes --out <dir>
"""
import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

from .blog_animation import load_example_probs

# Restrained textbook inks (zero SaaS pastels / zero rounded dashboard chrome)
INK = "#111111"
MID = "#444444"
LIGHT = "#888888"
HAIR = "#CCCCCC"
WRONG = "#A61C1C"
RIGHT = "#1B6B3A"
ACCENT = "#1D4E89"


# =============================================================================
# PROTOTYPE 1: Flat ACL/TikZ-style SVGs for pure-CSS click-to-step tabs
# =============================================================================

def _p1_bars(probs, is_correct):
    ent, neu, con = probs
    non_ent = neu + con
    bar_x, max_w = 575, 165
    rows = [
        ("Entailment", ent, WRONG if not is_correct else "#999999"),
        ("Neutral", neu, "#BBBBBB" if not is_correct else "#6BAF84"),
        ("Contradiction", con, "#BBBBBB" if not is_correct else RIGHT),
    ]
    out = [
        f'<line x1="555" y1="20" x2="555" y2="232" stroke="{HAIR}" stroke-width="0.9"/>',
        f'<text x="575" y="36" class="sec-head">Predicted distribution</text>',
    ]
    for i, (lbl, val, col) in enumerate(rows):
        y = 72 + i * 44
        w = max(1.5, max_w * val)
        out.append(f'<text x="{bar_x}" y="{y}" class="lbl">{lbl}</text>')
        out.append(f'<text x="{bar_x + max_w + 46}" y="{y}" text-anchor="end" class="num">{val*100:.1f}%</text>')
        out.append(f'<line x1="{bar_x}" y1="{y+11}" x2="{bar_x+max_w}" y2="{y+11}" stroke="#E5E5E5" stroke-width="7"/>')
        out.append(f'<line x1="{bar_x}" y1="{y+11}" x2="{bar_x+w:.1f}" y2="{y+11}" stroke="{col}" stroke-width="7"/>')

    if is_correct:
        verdict = f'Non-entailment ({non_ent*100:.1f}%) — correct'
        vcol = RIGHT
    else:
        verdict = f'Entailment ({ent*100:.1f}%) — wrong'
        vcol = WRONG
    out.append(f'<text x="575" y="218" class="verdict" fill="{vcol}">{verdict}</text>')
    return "\n  ".join(out)


def _p1_wrap(body_svg):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 250" width="820" height="250">
  <defs>
    <marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 2 L 8 5 L 0 8 z" fill="{INK}"/>
    </marker>
    <marker id="a-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 2 L 8 5 L 0 8 z" fill="{ACCENT}"/>
    </marker>
    <marker id="a-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 2 L 8 5 L 0 8 z" fill="{RIGHT}"/>
    </marker>
  </defs>
  <style>
    .sec-head {{ font: 600 12.5px "IBM Plex Serif", Georgia, serif; fill: {INK}; }}
    .lbl {{ font: 400 11.5px "IBM Plex Serif", Georgia, serif; fill: {INK}; }}
    .note {{ font: italic 11.5px "IBM Plex Serif", Georgia, serif; fill: {MID}; }}
    .verdict {{ font: 600 11.5px "IBM Plex Serif", Georgia, serif; }}
    .mono {{ font: 400 10.8px "SFMono-Regular", Menlo, Consolas, monospace; fill: {INK}; }}
    .mono-m {{ font: 400 10px "SFMono-Regular", Menlo, Consolas, monospace; fill: {MID}; }}
    .num {{ font: 500 11px "SFMono-Regular", Menlo, Consolas, monospace; fill: {INK}; }}
  </style>
  <rect width="820" height="250" fill="#FFFFFF"/>
  {body_svg}
</svg>
"""


def build_p1_svgs(probs, out_dir):
    # Stage 1: Exact Part 1 Overlap + MLP architecture from NLP1_Slides.pdf (Slides 3-4)
    p_toks = [("the", True, 18, 34), ("managers", False, 56, 66), ("behind", False, 126, 50),
              ("the", True, 180, 34), ("lawyer", True, 218, 52), ("danced", True, 274, 54)]
    t_svg = []
    for w, m, x, wid in p_toks:
        col = ACCENT if m else INK
        sw = "1.3" if m else "0.7"
        t_svg.append(f'<rect x="{x}" y="46" width="{wid}" height="20" fill="none" stroke="{col}" stroke-width="{sw}"/>')
        t_svg.append(f'<text x="{x+wid/2}" y="60" text-anchor="middle" class="mono-m" fill="{col}">{w}</text>')
    for w, x, wid in [("the", 18, 34), ("lawyer", 56, 52), ("danced", 112, 54)]:
        t_svg.append(f'<rect x="{x}" y="74" width="{wid}" height="20" fill="none" stroke="{ACCENT}" stroke-width="1.3"/>')
        t_svg.append(f'<text x="{x+wid/2}" y="88" text-anchor="middle" class="mono-m" fill="{ACCENT}">{w}</text>')

    s1 = f"""
  <text x="18" y="32" class="sec-head">1. Overlap representation + 1-layer MLP (Part 1 best)</text>
  {''.join(t_svg)}
  <text x="176" y="88" class="note">← 10k custom BPE; 3/3 hyp. words in premise</text>

  <!-- Three branches into 20,007-d feature vector (Slide 3) -->
  <line x1="88" y1="95" x2="88" y2="112" stroke="{INK}" stroke-width="0.9" marker-end="url(#a)"/>
  <line x1="250" y1="95" x2="250" y2="112" stroke="{INK}" stroke-width="0.9" marker-end="url(#a)"/>
  <rect x="18" y="116" width="144" height="38" fill="none" stroke="{ACCENT}" stroke-width="1"/>
  <text x="90" y="131" text-anchor="middle" class="mono-m" fill="{ACCENT}">shared hyp. BoW (10k)</text>
  <text x="90" y="146" text-anchor="middle" class="mono-m">&#123;the, lawyer, danced&#125;</text>

  <rect x="170" y="116" width="134" height="38" fill="none" stroke="{INK}" stroke-width="0.9"/>
  <text x="237" y="131" text-anchor="middle" class="mono-m">new hyp. BoW (10k)</text>
  <text x="237" y="146" text-anchor="middle" class="mono-m">&#8709; (empty!)</text>

  <rect x="312" y="116" width="136" height="38" fill="none" stroke="{INK}" stroke-width="0.9"/>
  <text x="380" y="131" text-anchor="middle" class="mono-m">7 overlap/neg stats</text>
  <text x="380" y="146" text-anchor="middle" class="mono-m">ratio=1.00, neg=0</text>

  <!-- Concat into MLP (Slide 4) -->
  <line x1="90" y1="154" x2="90" y2="168" stroke="{INK}" stroke-width="0.9"/>
  <line x1="237" y1="154" x2="237" y2="168" stroke="{INK}" stroke-width="0.9"/>
  <line x1="380" y1="154" x2="380" y2="168" stroke="{INK}" stroke-width="0.9"/>
  <line x1="90" y1="168" x2="380" y2="168" stroke="{INK}" stroke-width="0.9"/>
  <line x1="237" y1="168" x2="237" y2="177" stroke="{INK}" stroke-width="0.9" marker-end="url(#a)"/>

  <rect x="44" y="180" width="386" height="28" fill="none" stroke="{INK}" stroke-width="1.1"/>
  <text x="237" y="198" text-anchor="middle" class="mono">concat (20,007-d) → 128 ReLU + dropout(0.1) → softmax(3)</text>
  <line x1="431" y1="194" x2="534" y2="194" stroke="{INK}" stroke-width="1" marker-end="url(#a)"/>

  <text x="18" y="232" class="note">No premise BoW, no word order: empty "new" bag + ratio 1.0 triggers entailment.</text>
  {_p1_bars(probs['p1'], False)}"""

    # Stage 2: Exact Part 2 BiLSTM-max architecture from NLP project 2.pdf (Slide 5)
    s2 = f"""
  <text x="18" y="36" class="sec-head">2. Frozen GloVe 840B + BiLSTM-max (Part 2 best)</text>
  <rect x="18" y="56" width="295" height="24" fill="none" stroke="{INK}" stroke-width="0.9"/>
  <text x="165" y="72" text-anchor="middle" class="mono">The managers behind the lawyer danced</text>
  <line x1="165" y1="80" x2="165" y2="95" stroke="{INK}" stroke-width="0.9" marker-end="url(#a)"/>
  <rect x="18" y="98" width="295" height="24" fill="none" stroke="{ACCENT}" stroke-width="1.1"/>
  <text x="165" y="114" text-anchor="middle" class="mono" fill="{ACCENT}">GloVe 300d → ⇄ BiLSTM (256) → max-pool</text>

  <rect x="18" y="140" width="184" height="24" fill="none" stroke="{INK}" stroke-width="0.9"/>
  <text x="110" y="156" text-anchor="middle" class="mono">The lawyer danced</text>
  <line x1="110" y1="164" x2="110" y2="177" stroke="{INK}" stroke-width="0.9" marker-end="url(#a)"/>
  <rect x="18" y="180" width="184" height="24" fill="none" stroke="{ACCENT}" stroke-width="1.1"/>
  <text x="110" y="196" text-anchor="middle" class="mono" fill="{ACCENT}">⇄ BiLSTM (256) → max-pool</text>

  <line x1="314" y1="110" x2="368" y2="138" stroke="{INK}" stroke-width="1" marker-end="url(#a)"/>
  <text x="345" y="118" class="mono">u</text>
  <line x1="203" y1="192" x2="368" y2="162" stroke="{INK}" stroke-width="1" marker-end="url(#a)"/>
  <text x="285" y="188" class="mono">v</text>

  <rect x="374" y="118" width="148" height="66" fill="none" stroke="{INK}" stroke-width="1.1"/>
  <text x="448" y="139" text-anchor="middle" class="mono">[u, v, |u−v|, u⊙v]</text>
  <text x="448" y="157" text-anchor="middle" class="mono-m">128 ReLU + dropout</text>
  <text x="448" y="173" text-anchor="middle" class="mono-m">→ softmax(3)</text>
  <line x1="523" y1="151" x2="544" y2="151" stroke="{INK}" stroke-width="1" marker-end="url(#a)"/>
  <text x="18" y="226" class="note">Reads word order into separate vectors, yet MNLI training keeps the shortcut.</text>
  {_p1_bars(probs['p2'], False)}"""

    # Stage 3: Exact Part 3 LLM + LoRA architecture from NLP1 Project 3 results-1.pdf (Slide 2)
    s3 = f"""
  <text x="18" y="36" class="sec-head">3. Qwen2.5-0.5B + LoRA (Part 3 best)</text>
  <rect x="18" y="56" width="212" height="128" fill="none" stroke="{INK}" stroke-width="0.9"/>
  <text x="28" y="75" class="mono-m">Premise: The managers behind</text>
  <text x="38" y="90" class="mono-m">the lawyer danced.</text>
  <text x="28" y="108" class="mono-m">Hypothesis: The lawyer danced.</text>
  <text x="28" y="129" class="mono">(A) entailment</text>
  <text x="28" y="144" class="mono">(B) neutral</text>
  <text x="28" y="159" class="mono">(C) contradiction</text>
  <text x="28" y="176" class="mono" fill="{ACCENT}">Answer: _</text>

  <line x1="231" y1="120" x2="258" y2="120" stroke="{INK}" stroke-width="1" marker-end="url(#a)"/>
  <rect x="264" y="84" width="118" height="72" fill="none" stroke="{INK}" stroke-width="1.1"/>
  <text x="323" y="106" text-anchor="middle" class="lbl">Qwen2.5-0.5B</text>
  <text x="323" y="124" text-anchor="middle" class="mono-m">LoRA r=32 (q,k,v,o)</text>
  <text x="323" y="141" text-anchor="middle" class="mono-m">4.3M / 0.87% params</text>

  <line x1="383" y1="104" x2="406" y2="82" stroke="{HAIR}" stroke-width="1"/>
  <text x="412" y="84" class="mono-m" fill="{LIGHT}" text-decoration="line-through">generate text + parse</text>

  <line x1="383" y1="132" x2="406" y2="148" stroke="{ACCENT}" stroke-width="1.1" marker-end="url(#a-acc)"/>
  <rect x="412" y="124" width="124" height="50" fill="none" stroke="{ACCENT}" stroke-width="1.1"/>
  <text x="474" y="144" text-anchor="middle" class="mono" fill="{ACCENT}">1-pass logits:</text>
  <text x="474" y="162" text-anchor="middle" class="mono" fill="{ACCENT}">(A / (B / (C</text>

  <text x="18" y="218" class="note">Bypassing generation fixes formatting, not the shortcuts MNLI rewards.</text>
  {_p1_bars(probs['p3'], False)}"""

    # Stage 4: System One (basal)
    s4 = f"""
  <text x="18" y="36" class="sec-head" fill="{RIGHT}">4. System One decision model — basal-omni-pico (0.8B, 0-shot)</text>
  <rect x="18" y="56" width="212" height="128" fill="none" stroke="{RIGHT}" stroke-width="1.1"/>
  <text x="28" y="75" class="mono">state: &#123;</text>
  <text x="40" y="91" class="mono-m">premise: "The managers..."</text>
  <text x="40" y="106" class="mono-m">hypothesis: "The lawyer..."</text>
  <text x="28" y="121" class="mono">&#125;</text>
  <text x="28" y="139" class="mono">question: &#123;</text>
  <text x="40" y="155" class="mono" fill="{RIGHT}">type: "choice",</text>
  <text x="40" y="170" class="mono-m">options: [ent, neu, con]</text>
  <text x="28" y="182" class="mono">&#125;</text>

  <line x1="231" y1="120" x2="264" y2="120" stroke="{RIGHT}" stroke-width="1.2" marker-end="url(#a-ok)"/>
  <rect x="270" y="88" width="118" height="64" fill="none" stroke="{RIGHT}" stroke-width="1.3"/>
  <text x="329" y="112" text-anchor="middle" class="lbl" fill="{RIGHT}">basal-omni-pico</text>
  <text x="329" y="129" text-anchor="middle" class="mono-m">0.8B · zero-shot</text>
  <text x="329" y="144" text-anchor="middle" class="mono-m">1 forward pass</text>

  <line x1="389" y1="120" x2="416" y2="120" stroke="{RIGHT}" stroke-width="1.2" marker-end="url(#a-ok)"/>
  <rect x="422" y="92" width="114" height="56" fill="none" stroke="{RIGHT}" stroke-width="1.1"/>
  <text x="479" y="115" text-anchor="middle" class="mono" fill="{RIGHT}">calibrated</text>
  <text x="479" y="133" text-anchor="middle" class="mono" fill="{RIGHT}">choice probs</text>

  <text x="18" y="218" class="note" fill="{RIGHT}">No MNLI fine-tuning, no text generation — rejects the substring trap zero-shot.</text>
  {_p1_bars(probs['p4'], True)}"""

    paths = []
    for idx, body in enumerate((s1, s2, s3, s4), 1):
        p = out_dir / f"p1_stage{idx}.svg"
        p.write_text(_p1_wrap(body))
        paths.append(p)
    return paths


# =============================================================================
# PROTOTYPE 2: Playable/pausable MP4 (<video controls>) with smooth transitions
# =============================================================================

def build_p2_video(probs, out_dir):
    frames_dir = out_dir / "_frames"
    frames_dir.mkdir(exist_ok=True)

    plt.rcParams.update({
        "font.family": "IBM Plex Serif",
        "axes.edgecolor": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    stages = [
        ("1. Overlap + MLP",
         "Handcrafted word overlap & negation counts\n→ 1-layer MLP (no word order)",
         "3/3 hypothesis words appear in premise → 100% overlap.",
         probs["p1"], False),
        ("2. GloVe + BiLSTM-max",
         "Frozen GloVe 840B → bidirectional LSTM\n→ [u, v, |u−v|, u⊙v] → MLP",
         "Reads word order, but separate pooling + MNLI training keeps shortcut.",
         probs["p2"], False),
        ("3. Qwen2.5-0.5B + LoRA",
         "Chat prompt → Qwen2.5-0.5B + LoRA (0.87% params)\n→ 1-pass logit slice over (A / (B / (C",
         "Replaces text generation with logits, yet LoRA still reinforces MNLI overlap.",
         probs["p3"], False),
        ("4. System One — basal-omni-pico (0.8B, 0-shot)",
         "Typed state {premise, hypothesis} + choice schema\n→ single forward pass → native calibrated probabilities",
         "Zero-shot, no MNLI training — separates who danced (90.5% non-entailment).",
         probs["p4"], True),
    ]

    fps = 24
    hold_frames = 66   # ~2.75 s hold per stage
    trans_frames = 18  # ~0.75 s smooth interpolation between stages
    total_idx = 0

    def draw_frame(title, body, footer, cur_probs, ok_blend, step_frac, fname):
        fig = plt.figure(figsize=(9.6, 4.4), dpi=135)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4.6)
        ax.axis("off")

        # Top textbook rule & pinned example
        ax.text(0.35, 4.30, 'Premise:  "The managers behind the lawyer danced."',
                fontsize=11.5, color=INK, fontweight="bold")
        ax.text(0.35, 3.98, 'Hypothesis:  "The lawyer danced."   (Gold: Non-entailment — HANS subsequence)',
                fontsize=10.5, color=MID)
        ax.plot([0.35, 9.65], [3.76, 3.76], color=INK, lw=1.0)
        # Subtle progress bar along the rule
        ax.plot([0.35, 0.35 + 9.30 * step_frac], [3.76, 3.76],
                color=RIGHT if ok_blend > 0.5 else ACCENT, lw=2.5)

        # Left column: stage description
        tcol = RIGHT if ok_blend > 0.5 else INK
        ax.text(0.35, 3.30, title, fontsize=13.5, fontweight="bold", color=tcol)
        ax.text(0.35, 2.55, body, fontsize=10.8, color=INK, linespacing=1.55, va="top",
                fontfamily="DejaVu Sans Mono")
        ax.text(0.35, 0.55, footer, fontsize=10.5, style="italic",
                color=RIGHT if ok_blend > 0.5 else MID)

        # Vertical hairline divider
        ax.plot([5.85, 5.85], [0.45, 3.55], color=HAIR, lw=0.9)

        # Right column: smoothly interpolating probability bars
        labels = ["Entailment", "Neutral", "Contradiction"]
        ax.text(6.15, 3.30, "Predicted probability", fontsize=11.5, fontweight="bold", color=INK)
        for i, (lbl, val) in enumerate(zip(labels, cur_probs)):
            y = 2.65 - i * 0.72
            if ok_blend > 0.5:
                col = "#999999" if i == 0 else ("#6BAF84" if i == 1 else RIGHT)
            else:
                col = WRONG if i == 0 else "#BBBBBB"
            ax.text(6.15, y + 0.22, lbl, fontsize=10.5, color=INK)
            ax.text(9.60, y + 0.22, f"{val*100:4.1f}%", fontsize=10.5, ha="right",
                    fontfamily="DejaVu Sans Mono", color=INK)
            ax.add_patch(Rectangle((6.15, y - 0.04), 3.45, 0.16, facecolor="#EAEAEA", edgecolor="none"))
            ax.add_patch(Rectangle((6.15, y - 0.04), max(0.03, 3.45 * val), 0.16, facecolor=col, edgecolor="none"))

        non_ent = cur_probs[1] + cur_probs[2]
        if ok_blend > 0.5:
            ax.text(6.15, 0.55, f"Non-entailment ({non_ent*100:.1f}%) — Correct",
                    fontsize=11, fontweight="bold", color=RIGHT)
        else:
            ax.text(6.15, 0.55, f"Entailment ({cur_probs[0]*100:.1f}%) — Wrong",
                    fontsize=11, fontweight="bold", color=WRONG)

        fig.savefig(fname, dpi=135)
        plt.close(fig)

    total_frames = len(stages) * hold_frames + (len(stages) - 1) * trans_frames
    key_frame_paths = []
    for s_idx, (title, body, footer, pr, is_ok) in enumerate(stages):
        for h in range(hold_frames):
            f = frames_dir / f"f_{total_idx:04d}.png"
            draw_frame(title, body, footer, pr, 1.0 if is_ok else 0.0,
                       total_idx / max(1, total_frames - 1), f)
            if h == hold_frames // 2:
                key_frame_paths.append(f)
            total_idx += 1
        if s_idx < len(stages) - 1:
            next_title, next_body, next_footer, next_pr, next_ok = stages[s_idx + 1]
            for t in range(1, trans_frames + 1):
                alpha = 0.5 - 0.5 * np.cos(np.pi * t / trans_frames)  # smooth cosine ease
                interp = tuple((1 - alpha) * a + alpha * b for a, b in zip(pr, next_pr))
                ok_b = (1 - alpha) * (1.0 if is_ok else 0.0) + alpha * (1.0 if next_ok else 0.0)
                cur_t = next_title if alpha >= 0.5 else title
                cur_b = next_body if alpha >= 0.5 else body
                cur_f = next_footer if alpha >= 0.5 else footer
                f = frames_dir / f"f_{total_idx:04d}.png"
                draw_frame(cur_t, cur_b, cur_f, interp, ok_b,
                           total_idx / max(1, total_frames - 1), f)
                total_idx += 1

    mp4_path = out_dir / "p2_walkthrough.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", str(frames_dir / "f_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
        str(mp4_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return mp4_path, key_frame_paths


# =============================================================================
# PROTOTYPE 3: Hand-drawn whiteboard / Excalidraw-style static sketch
# =============================================================================

def build_p3_sketch(probs, out_dir):
    out_path = out_dir / "p3_sketch.png"
    with plt.xkcd(scale=0.55, length=115, randomness=1.6):
        plt.rcParams.update({
            "font.family": "Handlee",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        })
        fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=180)
        ax.set_xlim(0, 10.5)
        ax.set_ylim(0, 6.4)
        ax.axis("off")

        # Title + pinned example like a whiteboard header
        ax.text(0.3, 6.08, "Same HANS trick, four different minds:",
                fontsize=17, fontweight="bold", color=INK)
        ax.text(0.3, 5.66, 'Premise: "The managers behind the lawyer danced."   |   Hypothesis: "The lawyer danced."',
                fontsize=11.5, color=INK)
        ax.text(0.3, 5.36, "(Gold: Non-entailment — the managers danced, not the lawyer!)",
                fontsize=10.5, color=RIGHT)
        ax.plot([0.25, 10.25], [5.16, 5.16], color=INK, lw=1.4)

        rows = [
            ("1. Overlap + MLP",
             ["3/3 shared words", "1-layer MLP"],
             probs["p1"][0], False,
             "no word order -> looks like entailment"),
            ("2. GloVe + BiLSTM",
             ["BiLSTM(P) -> u\nBiLSTM(H) -> v", "[u, v, |u-v|, u*v]"],
             probs["p2"][0], False,
             "reads order, still learns overlap"),
            ("3. Qwen-0.5B + LoRA",
             ["A/B/C chat prompt", "1-pass logit slice\n(skip generation)"],
             probs["p3"][0], False,
             "MNLI LoRA keeps MNLI's shortcuts"),
            ("4. basal-omni-pico\n(0.8B, 0-shot)",
             ["{premise, hyp}\n+ choice schema", "native calibrated\n1-pass head"],
             probs["p4"][1] + probs["p4"][2], True,
             "zero-shot! knows who danced"),
        ]

        ys = [4.45, 3.22, 1.99, 0.72]
        for y, (name, boxes, score, ok, caption) in zip(ys, rows):
            col = RIGHT if ok else INK
            res_col = RIGHT if ok else WRONG

            # Stage label on left
            ax.text(0.30, y, name, fontsize=11.8, fontweight="bold", color=col, va="center")

            # Two hand-drawn boxes connected by arrows
            b1_x, b2_x = 2.45, 4.95
            bw, bh = 2.05, 0.78
            for bx, txt in [(b1_x, boxes[0]), (b2_x, boxes[1])]:
                ax.add_patch(Rectangle((bx, y - bh / 2), bw, bh,
                                       facecolor="#F2FBF5" if ok else "white",
                                       edgecolor=col, lw=1.5))
                ax.text(bx + bw / 2, y, txt, fontsize=10.0, color=col,
                        ha="center", va="center", linespacing=1.25)

            # Arrow between boxes and to result
            ax.add_patch(FancyArrowPatch((b1_x + bw + 0.05, y), (b2_x - 0.05, y),
                                         arrowstyle="->", mutation_scale=13, color=col, lw=1.4))
            ax.add_patch(FancyArrowPatch((b2_x + bw + 0.05, y), (7.52, y),
                                         arrowstyle="->", mutation_scale=13, color=res_col, lw=1.5))

            # Hand-sketched probability bar + verdict
            bar_x, bar_w = 7.62, 2.45
            ax.add_patch(Rectangle((bar_x, y + 0.02), bar_w, 0.24, facecolor="#ECECEC", edgecolor="none", zorder=1))
            ax.add_patch(Rectangle((bar_x, y + 0.02), bar_w * score, 0.24, facecolor=res_col, edgecolor="none", alpha=0.88, zorder=2))
            ax.add_patch(Rectangle((bar_x, y + 0.02), bar_w, 0.24, facecolor="none", edgecolor=INK, lw=1.0, zorder=3))
            verdict = f"{score*100:.0f}% non-ent (OK)" if ok else f"{score*100:.0f}% entail (WRONG)"
            ax.text(bar_x, y + 0.36, verdict, fontsize=10.5, fontweight="bold", color=res_col)
            ax.text(bar_x, y - 0.26, caption, fontsize=9.3, color=MID)

        fig.tight_layout(pad=0.3)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    return out_path


# =============================================================================
# Side-by-side HTML comparison page (open in browser to test all 3 live)
# =============================================================================

def build_compare_html(out_dir):
    html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Architecture Visual Prototypes — Compare All 3</title>
<style>
  body { font-family: "IBM Plex Serif", Georgia, serif; max-width: 900px; margin: 36px auto; padding: 0 20px; color: #111; line-height: 1.55; }
  h1 { font-size: 1.7rem; border-bottom: 1px solid #ddd; padding-bottom: 10px; }
  h2 { font-size: 1.2rem; margin-top: 44px; color: #1d4e89; }
  .desc { color: #555; font-size: 0.95rem; margin-bottom: 14px; }
  .box { border: 1px solid #e2e2e2; padding: 18px; background: #fff; }
  img, video { max-width: 100%; height: auto; display: block; }

  /* Prototype 1: Pure CSS click-to-step tabs (works directly in Jekyll Markdown) */
  .nli-tabs { border-top: 1px solid #111; border-bottom: 1px solid #ccc; padding: 14px 0 8px; }
  .nli-tabs input[type="radio"] { display: none; }
  .nli-tabs .tab-bar { display: flex; flex-wrap: wrap; gap: 18px; border-bottom: 1px solid #ddd; margin-bottom: 12px; }
  .nli-tabs label { cursor: pointer; padding: 6px 2px 8px; font-size: 0.92rem; color: #666; border-bottom: 2px solid transparent; margin-bottom: -1px; }
  .nli-tabs label:hover { color: #111; }
  .nli-tabs .specimen { font-size: 0.92rem; background: #f8f8f8; border-left: 3px solid #111; padding: 8px 12px; margin-bottom: 10px; }
  .nli-tabs .panel { display: none; }
  #tab1:checked ~ .tab-bar label[for="tab1"],
  #tab2:checked ~ .tab-bar label[for="tab2"],
  #tab3:checked ~ .tab-bar label[for="tab3"] { color: #111; font-weight: 700; border-bottom-color: #1d4e89; }
  #tab4:checked ~ .tab-bar label[for="tab4"] { color: #1b6b3a; font-weight: 700; border-bottom-color: #1b6b3a; }
  #tab1:checked ~ .p1, #tab2:checked ~ .p2, #tab3:checked ~ .p3, #tab4:checked ~ .p4 { display: block; }
</style>
</head>
<body>
  <h1>Three prototypes for the NLI architecture walkthrough</h1>
  <p class="desc">All three use the exact same real HANS subsequence pair and real model probabilities. Compare readability, pacing, and visual feel.</p>

  <h2>Option 1 — Interactive click-to-step tabs (flat academic/TikZ SVGs, pure HTML+CSS)</h2>
  <p class="desc">Reader clicks at their own speed — zero timer, zero JavaScript, zero SaaS cards. Works directly inside a Jekyll Markdown post.</p>
  <div class="nli-tabs">
    <input type="radio" name="nli-stage" id="tab1" checked>
    <input type="radio" name="nli-stage" id="tab2">
    <input type="radio" name="nli-stage" id="tab3">
    <input type="radio" name="nli-stage" id="tab4">
    <div class="specimen">
      <strong>Premise:</strong> The managers behind <u>the lawyer danced</u>. &nbsp;·&nbsp;
      <strong>Hypothesis:</strong> <u>The lawyer danced</u>. &nbsp;·&nbsp;
      <span style="color:#1b6b3a;"><strong>Gold:</strong> Non-entailment</span>
    </div>
    <div class="tab-bar">
      <label for="tab1">1. Overlap + MLP</label>
      <label for="tab2">2. GloVe + BiLSTM</label>
      <label for="tab3">3. LLM + LoRA</label>
      <label for="tab4">4. System One (basal)</label>
    </div>
    <div class="panel p1"><img src="p1_stage1.svg" alt="Stage 1: Overlap + MLP"></div>
    <div class="panel p2"><img src="p1_stage2.svg" alt="Stage 2: GloVe + BiLSTM"></div>
    <div class="panel p3"><img src="p1_stage3.svg" alt="Stage 3: LLM + LoRA"></div>
    <div class="panel p4"><img src="p1_stage4.svg" alt="Stage 4: System One"></div>
  </div>

  <h2>Option 2 — Playable &amp; pausable MP4 video (<code>&lt;video controls&gt;</code>)</h2>
  <p class="desc">Smooth probability transitions with full Play / Pause / Scrub control.</p>
  <div class="box">
    <video controls loop playsinline preload="metadata">
      <source src="p2_walkthrough.mp4" type="video/mp4">
    </video>
  </div>

  <h2>Option 3 — Single hand-drawn whiteboard sketch (all 4 stages at once)</h2>
  <p class="desc">Zero UI chrome, zero clicking, zero timers — scannable in 5 seconds.</p>
  <div class="box">
    <img src="p3_sketch.png" alt="Hand-drawn whiteboard sketch of all four architectures">
  </div>
</body>
</html>
"""
    p = out_dir / "compare.html"
    p.write_text(html)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    probs = load_example_probs()

    svgs = build_p1_svgs(probs, args.out)
    mp4, keyframes = build_p2_video(probs, args.out)
    sketch = build_p3_sketch(probs, args.out)
    html = build_compare_html(args.out)

    print("Prototype 1 SVGs:", [p.name for p in svgs])
    print("Prototype 2 MP4 :", mp4)
    print("Prototype 3 PNG :", sketch)
    print("Compare page    :", html)


if __name__ == "__main__":
    main()
