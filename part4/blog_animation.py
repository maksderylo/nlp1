"""
Generate a clean, academic animated SVG illustrating how four architectures
process the same real HANS subsequence trap ("The managers behind the lawyer
danced." -> "The lawyer danced.").

All probabilities are read directly from part3/results and part4/results.
Uses pure CSS @keyframes (no JS), so it animates smoothly inside standard
Markdown / Jekyll <img> tags across all modern browsers.

Usage:
    part4/.venv/bin/python -m part4.blog_animation
    part4/.venv/bin/python -m part4.blog_animation --preview-dir /tmp/svg_preview
"""
import argparse
from pathlib import Path
import numpy as np

from part3 import analysis as a3
from . import compare as cmp4, data as d4

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "nlp1-blog" / "assets" / "blog" / "2026" / "group3" / "architecture_animation.svg"

PREMISE_RAW = "The managers behind the lawyer danced ."
HYPOTHESIS_RAW = "The lawyer danced ."

# Clean academic palette (ink, paper, cobalt, muted crimson, forest emerald)
PAPER = "#FFFFFF"
PANEL_BG = "#F8FAFC"
SPECIMEN_BG = "#F3F4F6"
INK = "#111827"
INK_MID = "#374151"
INK_MUTED = "#6B7280"
RULE = "#D1D5DB"
RULE_LIGHT = "#E5E7EB"
COBALT = "#1E40AF"
COBALT_SOFT = "#EFF6FF"
COBALT_BORDER = "#93C5FD"
CRIMSON = "#B91C1C"
CRIMSON_SOFT = "#FEF2F2"
CRIMSON_BORDER = "#FCA5A5"
EMERALD = "#047857"
EMERALD_SOFT = "#ECFDF5"
EMERALD_BORDER = "#6EE7B7"
SLATE_BAR = "#9CA3AF"


def load_example_probs():
    hans = d4.load("hans")
    idx = hans.index[(hans["premise"] == PREMISE_RAW) & (hans["hypothesis"] == HYPOTHESIS_RAW)][0]
    prev = {s.label: s for s in a3.main_systems()}
    models = {
        "p1": prev["P1 MLP (overlap features)"],
        "p2": prev["P2 BiLSTM"],
        "p3": prev["Qwen2.5-0.5B + LoRA"],
        "p4": cmp4.basal_system("basal-omni-pico", "definitions"),
    }
    out = {}
    for key, sys_obj in models.items():
        df = sys_obj.results("hans")
        lp = df.loc[idx, a3.LP].to_numpy(dtype=float)
        p = np.exp(lp)
        p /= p.sum()
        out[key] = (float(p[0]), float(p[1]), float(p[2]))  # ent, neu, con
    return out


def output_panel_svg(scene_idx, probs, model_label, is_correct):
    """Right-hand panel (x=634..896, y=166..444) showing real 3-class probabilities."""
    ent, neu, con = probs
    non_ent = neu + con
    bar_x = 654
    bar_max_w = 182
    rows = [
        ("Entailment", ent, CRIMSON if not is_correct else SLATE_BAR),
        ("Neutral", neu, SLATE_BAR if not is_correct else "#34D399"),
        ("Contradiction", con, SLATE_BAR if not is_correct else EMERALD),
    ]
    border = EMERALD_BORDER if is_correct else RULE
    header_col = EMERALD if is_correct else INK
    bg = "#FAFFFC" if is_correct else PANEL_BG

    bars_svg = []
    y0 = 232
    for r_i, (lbl, val, col) in enumerate(rows):
        y = y0 + r_i * 46
        w = max(2.0, bar_max_w * val)
        bars_svg.append(f"""
      <text x="{bar_x}" y="{y}" class="lbl-sm" fill="{INK_MID}">{lbl}</text>
      <text x="{bar_x + bar_max_w + 40}" y="{y}" text-anchor="end" class="mono-val" fill="{INK}">{val*100:.1f}%</text>
      <rect x="{bar_x}" y="{y + 7}" width="{bar_max_w}" height="12" rx="3" fill="{RULE_LIGHT}"/>
      <rect x="{bar_x}" y="{y + 7}" width="{w:.1f}" height="12" rx="3" fill="{col}" class="bar-s{scene_idx}"/>""")

    if is_correct:
        v_bg, v_bd, v_fg = EMERALD_SOFT, EMERALD_BORDER, "#065F46"
        v_title = "✓  Non-entailment (Correct)"
        v_sub = f"P(non-entailment) = {non_ent*100:.1f}%"
    else:
        v_bg, v_bd, v_fg = CRIMSON_SOFT, CRIMSON_BORDER, "#991B1B"
        v_title = "✕  Entailment (Wrong)"
        v_sub = f"P(entailment) = {ent*100:.1f}%  ·  fooled"

    return f"""
    <rect x="634" y="166" width="262" height="278" rx="6" fill="{bg}" stroke="{border}" stroke-width="1.2"/>
    <text x="654" y="191" class="kicker" fill="{header_col}">MODEL OUTPUT (REAL RUN)</text>
    <text x="654" y="209" class="sub-bold" fill="{INK}">{model_label}</text>
    <line x1="654" y1="218" x2="876" y2="218" stroke="{RULE_LIGHT}" stroke-width="1"/>
    {''.join(bars_svg)}
    <rect x="654" y="374" width="222" height="52" rx="5" fill="{v_bg}" stroke="{v_bd}" stroke-width="1"/>
    <text x="668" y="395" class="verdict-title" fill="{v_fg}">{v_title}</text>
    <text x="668" y="414" class="verdict-sub" fill="{v_fg}">{v_sub}</text>"""


def scene1_svg(probs):
    """Part 1: Bag-of-words overlap + MLP."""
    # Premise tokens with matching hypothesis tokens highlighted
    prem_tokens = [
        ("the", True, 44, 42),
        ("managers", False, 92, 74),
        ("behind", False, 172, 56),
        ("the", True, 234, 42),
        ("lawyer", True, 282, 58),
        ("danced", True, 346, 62),
    ]
    tok_svg = []
    for word, match, x, w in prem_tokens:
        fill = COBALT_SOFT if match else PAPER
        stroke = COBALT if match else RULE
        fw = "600" if match else "400"
        col = COBALT if match else INK_MID
        tok_svg.append(
            f'<rect x="{x}" y="228" width="{w}" height="24" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.1"/>'
            f'<text x="{x + w/2}" y="244" text-anchor="middle" class="mono-tok" font-weight="{fw}" fill="{col}">{word}</text>'
        )

    hyp_tokens = [("the", 44, 42), ("lawyer", 92, 58), ("danced", 156, 62)]
    for word, x, w in hyp_tokens:
        tok_svg.append(
            f'<rect x="{x}" y="274" width="{w}" height="24" rx="4" fill="{COBALT_SOFT}" stroke="{COBALT}" stroke-width="1.1"/>'
            f'<text x="{x + w/2}" y="290" text-anchor="middle" class="mono-tok" font-weight="600" fill="{COBALT}">{word}</text>'
        )

    left = f"""
    <rect x="24" y="166" width="592" height="278" rx="6" fill="{PANEL_BG}" stroke="{RULE}" stroke-width="1.2"/>
    <text x="44" y="191" class="kicker" fill="{COBALT}">STAGE 1 · HANDCRAFTED OVERLAP + MLP</text>
    <text x="44" y="210" class="scene-desc" fill="{INK_MID}">Counts shared words between premise and hypothesis (no word order).</text>

    <text x="44" y="223" class="micro" fill="{INK_MUTED}">PREMISE TOKENS (blue = matched in hypothesis)</text>
    {''.join(tok_svg)}
    <text x="44" y="269" class="micro" fill="{INK_MUTED}">HYPOTHESIS TOKENS (3 / 3 matched → 100% overlap)</text>

    <!-- Clean arrows from tokens into feature vector, then MLP, then output -->
    <line x1="145" y1="300" x2="145" y2="315" stroke="{COBALT}" stroke-width="1.5" class="flow-dash" marker-end="url(#arr-cobalt)"/>
    <path d="M 340 254 L 340 286 L 238 286 L 238 315" fill="none" stroke="{COBALT}" stroke-width="1.4" class="flow-dash" marker-end="url(#arr-cobalt)"/>

    <!-- Feature vector box -->
    <rect x="44" y="318" width="248" height="72" rx="5" fill="{PAPER}" stroke="{COBALT_BORDER}" stroke-width="1.2"/>
    <text x="56" y="335" class="micro" fill="{COBALT}">OVERLAP FEATURE VECTOR</text>
    <text x="56" y="352" class="mono-sm" fill="{INK}">shared_ratio  = 1.00 (3/3)</text>
    <text x="56" y="367" class="mono-sm" fill="{INK}">new_hyp_words = 0</text>
    <text x="56" y="382" class="mono-sm" fill="{INK}">negation_cue  = 0</text>

    <line x1="294" y1="354" x2="352" y2="354" stroke="{INK_MID}" stroke-width="1.5" class="flow-dash" marker-end="url(#arr-ink)"/>

    <!-- MLP box -->
    <rect x="358" y="324" width="136" height="60" rx="5" fill="{PAPER}" stroke="{INK_MID}" stroke-width="1.2"/>
    <text x="426" y="348" text-anchor="middle" class="box-title" fill="{INK}">1-layer MLP</text>
    <text x="426" y="366" text-anchor="middle" class="micro-clean" fill="{INK_MUTED}">linear → ReLU → 3-way</text>

    <line x1="496" y1="354" x2="604" y2="354" stroke="{CRIMSON}" stroke-width="1.5" class="flow-dash" marker-end="url(#arr-crimson)"/>

    <text x="44" y="424" class="takeaway" fill="{INK_MID}">Why it fails: 100% word overlap looks identical to entailment without syntax.</text>"""

    return f'<g class="scene s1">{left}{output_panel_svg(1, probs, "P1 MLP (overlap)", False)}</g>'


def scene2_svg(probs):
    """Part 2: Frozen GloVe + BiLSTM-max (InferSent)."""
    p_toks = ["The", "managers", "behind", "the", "lawyer", "danced"]
    h_toks = ["The", "lawyer", "danced"]

    p_boxes = []
    for i, w in enumerate(p_toks):
        x = 44 + i * 62
        p_boxes.append(
            f'<rect x="{x}" y="238" width="56" height="22" rx="3" fill="{PAPER}" stroke="{RULE}" stroke-width="1"/>'
            f'<text x="{x + 28}" y="253" text-anchor="middle" class="mono-xs" fill="{INK}">{w}</text>'
        )
    h_boxes = []
    for i, w in enumerate(h_toks):
        x = 44 + i * 62
        h_boxes.append(
            f'<rect x="{x}" y="318" width="56" height="22" rx="3" fill="{PAPER}" stroke="{RULE}" stroke-width="1"/>'
            f'<text x="{x + 28}" y="333" text-anchor="middle" class="mono-xs" fill="{INK}">{w}</text>'
        )

    left = f"""
    <rect x="24" y="166" width="592" height="278" rx="6" fill="{PANEL_BG}" stroke="{RULE}" stroke-width="1.2"/>
    <text x="44" y="191" class="kicker" fill="{COBALT}">STAGE 2 · FROZEN GLOVE + BiLSTM-MAX (INFERSENT)</text>
    <text x="44" y="210" class="scene-desc" fill="{INK_MID}">Encodes each sentence in order into a fixed vector, then compares u and v.</text>

    <!-- Premise encoder -->
    <text x="44" y="232" class="micro" fill="{INK_MUTED}">PREMISE → FROZEN GLOVE 840B (300d)</text>
    {''.join(p_boxes)}
    <rect x="44" y="266" width="366" height="24" rx="4" fill="{COBALT_SOFT}" stroke="{COBALT_BORDER}" stroke-width="1"/>
    <text x="227" y="282" text-anchor="middle" class="mono-sm" fill="{COBALT}">⇄  BiLSTM (left-to-right &amp; right-to-left) → max-pool</text>

    <!-- Hypothesis encoder -->
    <text x="44" y="312" class="micro" fill="{INK_MUTED}">HYPOTHESIS → FROZEN GLOVE 840B (300d)</text>
    {''.join(h_boxes)}
    <rect x="44" y="346" width="180" height="24" rx="4" fill="{COBALT_SOFT}" stroke="{COBALT_BORDER}" stroke-width="1"/>
    <text x="134" y="362" text-anchor="middle" class="mono-sm" fill="{COBALT}">⇄  BiLSTM → max-pool</text>

    <!-- Vectors u and v converging -->
    <line x1="412" y1="278" x2="440" y2="304" stroke="{COBALT}" stroke-width="1.4" class="flow-dash" marker-end="url(#arr-cobalt)"/>
    <text x="430" y="284" class="mono-bold" fill="{COBALT}">u</text>
    <line x1="226" y1="358" x2="440" y2="334" stroke="{COBALT}" stroke-width="1.4" class="flow-dash" marker-end="url(#arr-cobalt)"/>
    <text x="340" y="357" class="mono-bold" fill="{COBALT}">v</text>

    <!-- Interaction box -->
    <rect x="446" y="286" width="138" height="72" rx="5" fill="{PAPER}" stroke="{INK_MID}" stroke-width="1.2"/>
    <text x="515" y="305" text-anchor="middle" class="micro" fill="{COBALT}">COMPARE &amp; CLASSIFY</text>
    <text x="515" y="324" text-anchor="middle" class="mono-sm" fill="{INK}">[u, v, |u−v|, u⊙v]</text>
    <text x="515" y="344" text-anchor="middle" class="micro-clean" fill="{INK_MUTED}">MLP → 3-way softmax</text>

    <line x1="586" y1="322" x2="608" y2="322" stroke="{CRIMSON}" stroke-width="1.5" class="flow-dash" marker-end="url(#arr-crimson)"/>

    <text x="44" y="424" class="takeaway" fill="{INK_MID}">Why it fails: separate sentence pooling + MNLI training still lean on lexical overlap.</text>"""

    return f'<g class="scene s2">{left}{output_panel_svg(2, probs, "P2 BiLSTM (GloVe)", False)}</g>'


def scene3_svg(probs):
    """Part 3: Qwen2.5-0.5B + LoRA with single-pass constrained logit scoring."""
    left = f"""
    <rect x="24" y="166" width="592" height="278" rx="6" fill="{PANEL_BG}" stroke="{RULE}" stroke-width="1.2"/>
    <text x="44" y="191" class="kicker" fill="{COBALT}">STAGE 3 · AUTOREGRESSIVE LLM + LoRA (CONSTRAINED SCORING)</text>
    <text x="44" y="210" class="scene-desc" fill="{INK_MID}">Adapts Qwen2.5-0.5B (0.87% params) and reads answer-token logits in 1 pass.</text>

    <!-- Prompt box -->
    <rect x="44" y="232" width="228" height="148" rx="5" fill="{PAPER}" stroke="{RULE}" stroke-width="1.1"/>
    <text x="56" y="250" class="micro" fill="{INK_MUTED}">MULTIPLE-CHOICE CHAT PROMPT</text>
    <text x="56" y="269" class="mono-xs" fill="{INK_MID}">Premise: The managers behind</text>
    <text x="68" y="284" class="mono-xs" fill="{INK_MID}">the lawyer danced.</text>
    <text x="56" y="302" class="mono-xs" fill="{INK_MID}">Hypothesis: The lawyer danced.</text>
    <text x="56" y="322" class="mono-xs" fill="{INK}">(A) entailment</text>
    <text x="56" y="337" class="mono-xs" fill="{INK}">(B) neutral</text>
    <text x="56" y="352" class="mono-xs" fill="{INK}">(C) contradiction</text>
    <text x="56" y="370" class="mono-xs" font-weight="600" fill="{COBALT}">Answer: _</text>

    <line x1="274" y1="306" x2="304" y2="306" stroke="{INK_MID}" stroke-width="1.5" class="flow-dash" marker-end="url(#arr-ink)"/>

    <!-- LLM + LoRA box -->
    <rect x="310" y="266" width="112" height="80" rx="5" fill="{PAPER}" stroke="{INK_MID}" stroke-width="1.2"/>
    <text x="366" y="294" text-anchor="middle" class="box-title" fill="{INK}">Qwen2.5</text>
    <text x="366" y="311" text-anchor="middle" class="box-title" fill="{INK}">0.5B + LoRA</text>
    <text x="366" y="331" text-anchor="middle" class="micro-clean" fill="{COBALT}">answer-only loss</text>

    <!-- Split into crossed-out generation vs active logit slice -->
    <line x1="424" y1="286" x2="450" y2="264" stroke="{RULE}" stroke-width="1.2"/>
    <rect x="454" y="236" width="148" height="46" rx="4" fill="#F3F4F6" stroke="{RULE}" stroke-dasharray="3,2"/>
    <text x="528" y="256" text-anchor="middle" class="micro-clean" fill="{INK_MUTED}" text-decoration="line-through">Generate text</text>
    <text x="528" y="271" text-anchor="middle" class="micro-clean" fill="{INK_MUTED}" text-decoration="line-through">&amp; regex parse</text>

    <line x1="424" y1="322" x2="450" y2="338" stroke="{COBALT}" stroke-width="1.5" class="flow-dash" marker-end="url(#arr-cobalt)"/>
    <rect x="454" y="302" width="148" height="72" rx="5" fill="{COBALT_SOFT}" stroke="{COBALT}" stroke-width="1.2"/>
    <text x="528" y="320" text-anchor="middle" class="micro" fill="{COBALT}">OUR WORKAROUND</text>
    <text x="528" y="337" text-anchor="middle" class="mono-xs" fill="{INK}">1-pass logit slice</text>
    <text x="528" y="352" text-anchor="middle" class="mono-xs" fill="{INK}">tokens: (A / (B / (C</text>
    <text x="528" y="366" text-anchor="middle" class="micro-clean" fill="{COBALT}">no unparseable text</text>

    <text x="44" y="424" class="takeaway" fill="{INK_MID}">Why it still fails: fine-tuning on MNLI cannot remove shortcuts MNLI rewards.</text>"""

    return f'<g class="scene s3">{left}{output_panel_svg(3, probs, "Qwen2.5-0.5B + LoRA", False)}</g>'


def scene4_svg(probs):
    """Part 4: System One decision model (basal-omni-pico, 0.8B, 0-shot)."""
    left = f"""
    <rect x="24" y="166" width="592" height="278" rx="6" fill="#FAFFFC" stroke="{EMERALD_BORDER}" stroke-width="1.4"/>
    <text x="44" y="191" class="kicker" fill="{EMERALD}">STAGE 4 · SYSTEM ONE DECISION MODEL (ZERO-SHOT)</text>
    <text x="44" y="210" class="scene-desc" fill="{INK_MID}">Reads structured state + typed choice schema; returns calibrated probs natively.</text>

    <!-- Structured JSON state/question box -->
    <rect x="44" y="232" width="234" height="148" rx="5" fill="{PAPER}" stroke="{EMERALD_BORDER}" stroke-width="1.2"/>
    <text x="56" y="250" class="micro" fill="{EMERALD}">TYPED DECISION REQUEST</text>
    <text x="56" y="269" class="mono-xs" fill="{INK}">state: &#123;</text>
    <text x="68" y="284" class="mono-xs" fill="{INK_MID}">premise: "The managers..."</text>
    <text x="68" y="299" class="mono-xs" fill="{INK_MID}">hypothesis: "The lawyer..."</text>
    <text x="56" y="314" class="mono-xs" fill="{INK}">&#125;</text>
    <text x="56" y="332" class="mono-xs" fill="{INK}">question: &#123;</text>
    <text x="68" y="347" class="mono-xs" fill="{EMERALD}">type: "choice",</text>
    <text x="68" y="362" class="mono-xs" fill="{INK_MID}">options: [ent, neu, con]</text>
    <text x="56" y="376" class="mono-xs" fill="{INK}">&#125;</text>

    <line x1="280" y1="306" x2="314" y2="306" stroke="{EMERALD}" stroke-width="1.6" class="flow-dash" marker-end="url(#arr-emerald)"/>

    <!-- basal model box -->
    <rect x="320" y="260" width="124" height="92" rx="5" fill="{EMERALD_SOFT}" stroke="{EMERALD}" stroke-width="1.4"/>
    <text x="382" y="286" text-anchor="middle" class="box-title" fill="#065F46">basal-omni-pico</text>
    <text x="382" y="304" text-anchor="middle" class="mono-xs" fill="#065F46">0.8B · zero-shot</text>
    <text x="382" y="324" text-anchor="middle" class="micro-clean" fill="{EMERALD}">1 forward pass</text>
    <text x="382" y="339" text-anchor="middle" class="micro-clean" fill="{EMERALD}">no text generation</text>

    <line x1="446" y1="306" x2="472" y2="306" stroke="{EMERALD}" stroke-width="1.6" class="flow-dash" marker-end="url(#arr-emerald)"/>

    <!-- Native calibrated head box -->
    <rect x="478" y="266" width="124" height="80" rx="5" fill="{PAPER}" stroke="{EMERALD_BORDER}" stroke-width="1.2"/>
    <text x="540" y="286" text-anchor="middle" class="micro" fill="{EMERALD}">NATIVE OUTPUT</text>
    <text x="540" y="305" text-anchor="middle" class="mono-xs" fill="{INK}">Type-safe choice</text>
    <text x="540" y="321" text-anchor="middle" class="mono-xs" fill="{INK}">Temp-calibrated</text>
    <text x="540" y="336" text-anchor="middle" class="micro-clean" fill="{EMERALD}">devtest ECE 0.030</text>

    <text x="44" y="424" class="takeaway" fill="#065F46">Result: distinguishes who danced without MNLI fine-tuning — 90.5% non-entailment.</text>"""

    return f'<g class="scene s4">{left}{output_panel_svg(4, probs, "basal-omni-pico (0.8B)", True)}</g>'


def build_svg(probs, static_scene=None):
    """Build the full animated SVG, or freeze one scene (1..4) for preview checks."""
    if static_scene is None:
        anim_css = """
    .s1 { animation: show1 18s linear infinite; }
    .s2 { animation: show2 18s linear infinite; }
    .s3 { animation: show3 18s linear infinite; }
    .s4 { animation: show4 18s linear infinite; }

    @keyframes show1 {
      0%, 23%     { opacity: 1; }
      25%, 98%    { opacity: 0; }
      100%        { opacity: 1; }
    }
    @keyframes show2 {
      0%, 23.5%   { opacity: 0; }
      25.5%, 48%  { opacity: 1; }
      50%, 100%   { opacity: 0; }
    }
    @keyframes show3 {
      0%, 48.5%   { opacity: 0; }
      50.5%, 73%  { opacity: 1; }
      75%, 100%   { opacity: 0; }
    }
    @keyframes show4 {
      0%, 73.5%   { opacity: 0; }
      75.5%, 98%  { opacity: 1; }
      100%        { opacity: 0; }
    }

    .tab-hi-1 { animation: show1 18s linear infinite; }
    .tab-hi-2 { animation: show2 18s linear infinite; }
    .tab-hi-3 { animation: show3 18s linear infinite; }
    .tab-hi-4 { animation: show4 18s linear infinite; }

    .bar-s1, .bar-s2, .bar-s3, .bar-s4 {
      transform-box: fill-box;
      transform-origin: left center;
    }
    .bar-s1 { animation: grow1 18s ease-out infinite; }
    .bar-s2 { animation: grow2 18s ease-out infinite; }
    .bar-s3 { animation: grow3 18s ease-out infinite; }
    .bar-s4 { animation: grow4 18s ease-out infinite; }

    @keyframes grow1 {
      0%          { transform: scaleX(0.15); }
      4%, 25%     { transform: scaleX(1); }
      25.1%, 100% { transform: scaleX(0.15); }
    }
    @keyframes grow2 {
      0%, 24.5%   { transform: scaleX(0.15); }
      29%, 50%    { transform: scaleX(1); }
      50.1%, 100% { transform: scaleX(0.15); }
    }
    @keyframes grow3 {
      0%, 49.5%   { transform: scaleX(0.15); }
      54%, 75%    { transform: scaleX(1); }
      75.1%, 100% { transform: scaleX(0.15); }
    }
    @keyframes grow4 {
      0%, 74.5%   { transform: scaleX(0.15); }
      79%, 99%    { transform: scaleX(1); }
      100%        { transform: scaleX(0.15); }
    }

    .progress-bar {
      transform-box: fill-box;
      transform-origin: left center;
      animation: prog 18s linear infinite;
    }
    @keyframes prog {
      0%   { transform: scaleX(0); }
      100% { transform: scaleX(1); }
    }

    .flow-dash {
      stroke-dasharray: 5 4;
      animation: dashflow 1.1s linear infinite;
    }
    @keyframes dashflow {
      from { stroke-dashoffset: 18; }
      to   { stroke-dashoffset: 0; }
    }"""
    else:
        vis = [1 if i == static_scene else 0 for i in (1, 2, 3, 4)]
        anim_css = f"""
    .s1, .tab-hi-1 {{ opacity: {vis[0]}; }}
    .s2, .tab-hi-2 {{ opacity: {vis[1]}; }}
    .s3, .tab-hi-3 {{ opacity: {vis[2]}; }}
    .s4, .tab-hi-4 {{ opacity: {vis[3]}; }}
    .progress-bar {{ transform-box: fill-box; transform-origin: left center; transform: scaleX({static_scene/4:.2f}); }}
    .flow-dash {{ stroke-dasharray: 5 4; }}"""

    tabs = [
        (1, "1. Overlap MLP", 440, 108, COBALT, COBALT_SOFT),
        (2, "2. BiLSTM", 554, 94, COBALT, COBALT_SOFT),
        (3, "3. LLM + LoRA", 654, 110, COBALT, COBALT_SOFT),
        (4, "4. System One", 770, 126, EMERALD, EMERALD_SOFT),
    ]
    tab_svg = []
    for idx, label, x, w, fg, bg in tabs:
        tab_svg.append(f"""
    <rect x="{x}" y="26" width="{w}" height="26" rx="4" fill="{PANEL_BG}" stroke="{RULE_LIGHT}" stroke-width="1"/>
    <text x="{x + w/2}" y="43" text-anchor="middle" class="tab-txt" fill="{INK_MUTED}">{label}</text>
    <g class="tab-hi-{idx}">
      <rect x="{x}" y="26" width="{w}" height="26" rx="4" fill="{bg}" stroke="{fg}" stroke-width="1.3"/>
      <text x="{x + w/2}" y="43" text-anchor="middle" class="tab-txt" font-weight="600" fill="{fg}">{label}</text>
    </g>""")

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 468" width="920" height="468" role="img" aria-label="Animated comparison of four NLI architectures on a HANS subsequence example">
  <defs>
    <marker id="arr-cobalt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{COBALT}"/>
    </marker>
    <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{INK_MID}"/>
    </marker>
    <marker id="arr-crimson" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{CRIMSON}"/>
    </marker>
    <marker id="arr-emerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{EMERALD}"/>
    </marker>
  </defs>

  <style>
    .title {{ font: 700 17px Georgia, "Times New Roman", serif; }}
    .subtitle {{ font: 400 11.5px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
    .tab-txt {{ font: 500 11px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
    .kicker {{ font: 700 10px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; letter-spacing: 0.7px; }}
    .scene-desc {{ font: 400 11.5px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
    .sub-bold {{ font: 600 12.5px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
    .specimen-lbl {{ font: 700 9.5px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; letter-spacing: 0.6px; }}
    .specimen-txt {{ font: 400 13.5px Georgia, "Times New Roman", serif; }}
    .micro {{ font: 700 9px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; letter-spacing: 0.5px; }}
    .micro-clean {{ font: 400 10px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
    .box-title {{ font: 700 12px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
    .lbl-sm {{ font: 500 11.5px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
    .mono-tok {{ font: 500 11px "SFMono-Regular", Menlo, Consolas, monospace; }}
    .mono-sm {{ font: 400 10.5px "SFMono-Regular", Menlo, Consolas, monospace; }}
    .mono-xs {{ font: 400 10px "SFMono-Regular", Menlo, Consolas, monospace; }}
    .mono-bold {{ font: 700 12px "SFMono-Regular", Menlo, Consolas, monospace; }}
    .mono-val {{ font: 600 11.5px "SFMono-Regular", Menlo, Consolas, monospace; }}
    .verdict-title {{ font: 700 12.5px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
    .verdict-sub {{ font: 400 10.5px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
    .takeaway {{ font: italic 11.5px Georgia, "Times New Roman", serif; }}
    {anim_css}
  </style>

  <!-- Outer academic figure frame -->
  <rect x="1" y="1" width="918" height="466" rx="8" fill="{PAPER}" stroke="{RULE}" stroke-width="1"/>

  <!-- Header & 4-step tabs -->
  <text x="24" y="34" class="title" fill="{INK}">Four architectures on the same HANS trap</text>
  <text x="24" y="52" class="subtitle" fill="{INK_MUTED}">Real predictions on a subsequence example (loops every 18 s)</text>
  {''.join(tab_svg)}

  <!-- Subtle continuous progress bar -->
  <rect x="24" y="66" width="872" height="2.5" rx="1" fill="{RULE_LIGHT}"/>
  <rect x="24" y="66" width="872" height="2.5" rx="1" fill="{COBALT}" class="progress-bar"/>

  <!-- Pinned HANS specimen banner -->
  <rect x="24" y="80" width="872" height="72" rx="6" fill="{SPECIMEN_BG}" stroke="{RULE}" stroke-width="1"/>
  <text x="40" y="104" class="specimen-lbl" fill="{INK_MUTED}">PREMISE</text>
  <!-- Highlight under verbatim substring "the lawyer danced" -->
  <rect x="261" y="89" width="129" height="21" rx="3" fill="{COBALT_SOFT}" stroke="{COBALT_BORDER}" stroke-width="0.8"/>
  <text x="132" y="105" class="specimen-txt" fill="{INK}">The managers behind <tspan fill="{COBALT}" font-weight="600">the lawyer danced</tspan>.</text>

  <text x="40" y="135" class="specimen-lbl" fill="{INK_MUTED}">HYPOTHESIS</text>
  <rect x="126" y="120" width="126" height="21" rx="3" fill="{COBALT_SOFT}" stroke="{COBALT_BORDER}" stroke-width="0.8"/>
  <text x="132" y="136" class="specimen-txt" fill="{COBALT}" font-weight="600">The lawyer danced.</text>

  <!-- Gold label badge -->
  <rect x="634" y="90" width="248" height="52" rx="5" fill="{PAPER}" stroke="{EMERALD_BORDER}" stroke-width="1.1"/>
  <text x="648" y="110" class="kicker" fill="{EMERALD}">HANS · SUBSEQUENCE TRAP</text>
  <text x="648" y="128" class="lbl-sm" fill="{INK}">Gold: <tspan font-weight="700" fill="{EMERALD}">Non-entailment</tspan> <tspan fill="{INK_MUTED}">(managers danced)</tspan></text>

  <!-- Four animated scenes -->
  {scene1_svg(probs['p1'])}
  {scene2_svg(probs['p2'])}
  {scene3_svg(probs['p3'])}
  {scene4_svg(probs['p4'])}
</svg>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--preview-dir", type=Path, default=None, help="also write static scene1..4 SVGs for inspection")
    args = ap.parse_args()

    probs = load_example_probs()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_svg(probs))
    print("Written:", args.out)

    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        for s in (1, 2, 3, 4):
            p = args.preview_dir / f"scene{s}.svg"
            p.write_text(build_svg(probs, static_scene=s))
            print("Preview:", p)


if __name__ == "__main__":
    main()
