"""Generates MID_SEM_VIVA_Arpan_Ghosh.pptx — matches the visual theme of
Outline_Viva_Arpan_Ghosh.pptx (teal/navy palette, Calibri, card layout).
Run: python make_midsem_slides.py
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
import copy

# ---------- palette ----------
TEAL = RGBColor(0x0D, 0x73, 0x77)
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
DARK = RGBColor(0x1F, 0x29, 0x37)
LIGHT_BLUE = RGBColor(0xCA, 0xDC, 0xFC)
MUTED_BLUE = RGBColor(0x9B, 0xAF, 0xC9)
CARD_BG = RGBColor(0xF4, 0xF6, 0xF8)
FOOTER_GRAY = RGBColor(0x6B, 0x72, 0x80)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x2D, 0x8F, 0x4E)
RED = RGBColor(0xB2, 0x3B, 0x3B)
FONT = "Calibri"

SLIDE_W, SLIDE_H = 10.0, 5.625
MARGIN = 0.5
CONTENT_W = SLIDE_W - 2 * MARGIN

EVENT_LABEL = "Arpan Ghosh  ·  Mid-Sem Viva  ·  Jul 2026"

prs = Presentation()
prs.slide_width = Emu(int(SLIDE_W * 914400))
prs.slide_height = Emu(int(SLIDE_H * 914400))
BLANK = prs.slide_layouts[6]

_page_counter = {"n": 0, "total": 0}


def new_slide(bg=WHITE):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = bg
    return s


def add_rect(slide, x, y, w, h, color, line=False):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_text(slide, x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=None, wrap=True, line_spacing=None):
    """runs: list of (text, size_pt, bold, color) OR a single tuple for one run."""
    if isinstance(runs, tuple):
        runs = [runs]
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = wrap
    if anchor:
        tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    if line_spacing:
        p.line_spacing = line_spacing
    for text, size, bold, color in runs:
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = FONT
    return box


def add_multiline(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=None, space_after=4):
    """lines: list of list-of-runs (each item is a paragraph)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    if anchor:
        tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, line_runs in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        for text, size, bold, color in line_runs:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color
            r.font.name = FONT
    return box


def footer(slide, page_no, total):
    add_text(slide, MARGIN, 5.3, 5.5, 0.25, (EVENT_LABEL, 9, False, FOOTER_GRAY))
    add_text(slide, SLIDE_W - MARGIN - 0.9, 5.3, 0.9, 0.25,
              (f"{page_no} / {total}", 9, False, FOOTER_GRAY), align=PP_ALIGN.RIGHT)


def header(slide, eyebrow, title, title_size=26):
    add_text(slide, MARGIN, 0.3, CONTENT_W, 0.3, (eyebrow.upper(), 10, True, TEAL))
    add_text(slide, MARGIN, 0.6, CONTENT_W, 0.55, (title, title_size, True, NAVY))


def content_slide(eyebrow, title, page_no, total, title_size=26):
    s = new_slide()
    header(s, eyebrow, title, title_size)
    footer(s, page_no, total)
    return s


def numbered_row(slide, x, y, w, number, text, size=11):
    add_rect(slide, x, y, 0.32, 0.32, TEAL)
    add_text(slide, x, y, 0.32, 0.32, (str(number), 12, True, WHITE),
              align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, x + 0.45, y - 0.03, w - 0.45, 0.4, (text, size, False, DARK),
              anchor=MSO_ANCHOR.MIDDLE)


def card(slide, x, y, w, h, accent=TEAL, bg=CARD_BG):
    add_rect(slide, x, y, w, h, bg)
    add_rect(slide, x, y, 0.1, h, accent)


def picture_fit(slide, path, x, y, max_w, max_h):
    from PIL import Image
    im = Image.open(path)
    iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    slide.shapes.add_picture(path, Inches(px), Inches(py), Inches(w), Inches(h))


IMG = "causa"

# ============================================================ SLIDE 1 — TITLE
s = new_slide(bg=NAVY)
add_rect(s, 0.5, 1.4, 0.08, 2.6, TEAL)
add_text(s, 0.8, 1.4, 8.5, 0.9,
          ("Causal Planning for LLM Agents", 34, True, WHITE))
add_text(s, 0.8, 2.35, 8.5, 0.6,
          ("A Framework for Robust Decision-Making Under Distribution Shift", 18, False, LIGHT_BLUE))
add_text(s, 0.8, 3.2, 8.5, 0.4,
          ("M.Tech Dissertation  ·  Mid-Semester Viva", 13, False, MUTED_BLUE))
add_multiline(s, 0.8, 4.0, 6.0, 1.3, [
    [("Arpan Ghosh", 16, True, WHITE)],
    [("2024AA05807  ·  M.Tech AI & Machine Learning", 12, False, LIGHT_BLUE)],
    [("BITS Pilani  ·  WILP  ·  Dissertation @ Wells Fargo, Bangalore", 12, False, LIGHT_BLUE)],
    [("July 2026", 12, False, MUTED_BLUE)],
])

# ============================================================ SLIDE 2 — AGENDA
s = content_slide("Agenda", "What this viva covers", 2, 19)
items = [
    ("Introduction", "Problem, research question, objectives & scope"),
    ("Literature Review", "Causal hierarchy, LLM-agent limitations, positioning vs prior work"),
    ("Research Methodology", "System architecture, SCM, decision loop, evaluation design"),
    ("Progress & Results", "What's built, 140-task synthetic + 20-task live experiment results, key findings"),
    ("Plan of Work", "Remaining milestones to final viva"),
]
y = 1.5
for i, (t, d) in enumerate(items, 1):
    numbered_row(s, MARGIN, y, 3.4, i, t, size=13)
    add_text(s, MARGIN + 3.5, y - 0.03, 5.0, 0.4, (d, 11, False, FOOTER_GRAY), anchor=MSO_ANCHOR.MIDDLE)
    y += 0.62

# ============================================================ SLIDE 3 — INTRO: CONTEXT
s = content_slide("Section 1 of 5", "Introduction — background & research question", 3, 19)
add_text(s, MARGIN, 1.35, CONTENT_W, 0.8,
          ("Modern LLM agents (ReAct, Chain-of-Thought, tool-use scaffolds) are correlational at the "
           "action-selection layer: they learn what tends to work, not why. Correlations are not "
           "invariant under distribution shift — but the underlying causal mechanisms are (Peters et al., 2016).",
           13, False, DARK), line_spacing=1.15)
card(s, MARGIN, 2.45, CONTENT_W, 1.55)
add_text(s, MARGIN + 0.32, 2.55, CONTENT_W - 0.6, 0.3, ("RESEARCH QUESTION", 10, True, TEAL))
add_text(s, MARGIN + 0.32, 2.85, CONTENT_W - 0.6, 0.9,
          ("Does an LLM agent that selects actions via Pearl's do-calculus — P(outcome | do(action)) — "
           "generalise more robustly than standard correlational agents?", 16, False, NAVY), line_spacing=1.1)
add_text(s, MARGIN, 4.25, CONTENT_W, 0.5,
          [("Hypothesis.  ", 12, True, TEAL), ("Causal structure is more stable across distributions than statistical correlation, and an online counterfactual-reflection loop can close the gap between experience and causal belief.", 12, False, DARK)])

# ============================================================ SLIDE 4 — INTRO: OBJECTIVES & SCOPE
s = content_slide("Section 1 of 5", "Objectives & scope", 4, 19)
add_rect(s, MARGIN, 1.3, 4.9, 0.45, NAVY)
add_text(s, MARGIN, 1.3, 4.9, 0.45, ("Objectives", 14, True, WHITE), align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
objs = [
    "Causal Planning Layer using DoWhy for do-calculus action scoring",
    "Structural Causal Model for the software debugging domain",
    "Counterfactual Reflection Module for online belief update",
    "Distribution Shift Evaluation Suite on SWE-bench",
    "Beat ReAct / CoT / no-memory baselines, in- and out-of-distribution",
]
y = 1.95
for i, t in enumerate(objs, 1):
    numbered_row(s, MARGIN, y, 4.9, i, t, size=10.5)
    y += 0.5

add_rect(s, 5.6, 1.3, 3.9, 0.45, GREEN)
add_text(s, 5.6, 1.3, 3.9, 0.45, ("In scope", 14, True, WHITE), align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
add_multiline(s, 5.8, 1.9, 3.6, 1.5, [
    [("•  SCM for debugging domain", 11, False, DARK)],
    [("•  4-component Python system (hexagonal arch.)", 11, False, DARK)],
    [("•  Baselines + 6-arm ablation study", 11, False, DARK)],
    [("•  OOD evaluation suite across 4 axes", 11, False, DARK)],
], space_after=6)

add_rect(s, 5.6, 3.5, 3.9, 0.45, RED)
add_text(s, 5.6, 3.5, 3.9, 0.45, ("Out of scope", 14, True, WHITE), align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
add_multiline(s, 5.8, 4.1, 3.6, 1.1, [
    [("•  Pre-training new LLMs", 11, False, DARK)],
    [("•  Causal discovery from scratch", 11, False, DARK)],
    [("•  Domains beyond software debugging", 11, False, DARK)],
], space_after=6)

# ============================================================ SLIDE 5 — LIT REVIEW: HIERARCHY
s = content_slide("Section 2 of 5", "Literature review — Pearl's causal hierarchy", 5, 19)
picture_fit(s, f"{IMG}/pearl_ladder.png", 0.3, 1.35, 4.7, 3.0)
add_text(s, 5.15, 1.4, 4.35, 2.6, [
], )
tbl_box = s.shapes.add_table(4, 3, Inches(5.15), Inches(1.4), Inches(4.35), Inches(1.95)).table
headers = ["Level", "Query", "Who operates here"]
for j, h in enumerate(headers):
    c = tbl_box.cell(0, j)
    c.text = h
    c.text_frame.paragraphs[0].font.bold = True
    c.text_frame.paragraphs[0].font.size = Pt(11)
    c.text_frame.paragraphs[0].font.color.rgb = WHITE
    c.text_frame.paragraphs[0].font.name = FONT
    c.fill.solid()
    c.fill.fore_color.rgb = NAVY
rows = [
    ("1. Association", "P(Y | X)", "Standard LLMs"),
    ("2. Intervention", "P(Y | do(X))", "Causa: DoWhy scoring"),
    ("3. Counterfactual", "P(Y_x | X=x', Y=y)", "Causa: CRM"),
]
for i, row in enumerate(rows, 1):
    for j, val in enumerate(row):
        c = tbl_box.cell(i, j)
        c.text = val
        c.text_frame.paragraphs[0].font.size = Pt(10.5)
        c.text_frame.paragraphs[0].font.color.rgb = DARK
        c.text_frame.paragraphs[0].font.name = FONT
        c.fill.solid()
        c.fill.fore_color.rgb = WHITE if i % 2 else CARD_BG
add_text(s, 5.15, 3.55, 4.35, 1.4,
          ("Standard LLM agents operate at Level 1 only. Causa is, to the author's knowledge, the first "
           "LLM-agent design to operate across all three rungs inside the live decision loop.",
           11.5, False, DARK), line_spacing=1.15)

# ============================================================ SLIDE 6 — LIT REVIEW: RELATED WORK
s = content_slide("Section 2 of 5", "Literature review — related work & the gap", 6, 19)
tbl = s.shapes.add_table(6, 3, Inches(MARGIN), Inches(1.35), Inches(CONTENT_W), Inches(3.0)).table
tbl.columns[0].width = Inches(2.5)
tbl.columns[1].width = Inches(4.0)
tbl.columns[2].width = Inches(2.5)
heads = ["Work", "Contribution", "Gap Causa addresses"]
for j, h in enumerate(heads):
    c = tbl.cell(0, j)
    c.text = h
    c.text_frame.paragraphs[0].font.bold = True
    c.text_frame.paragraphs[0].font.size = Pt(11)
    c.text_frame.paragraphs[0].font.color.rgb = WHITE
    c.text_frame.paragraphs[0].font.name = FONT
    c.fill.solid(); c.fill.fore_color.rgb = NAVY
rows = [
    ("ReAct (Yao et al. 2023)", "Thought → Action → Observation loop; dominant production pattern", "Purely correlational action selection, no causal grounding"),
    ("CLadder (Jin et al. 2023) / Kıcıman et al. (2023)", "Show LLMs are brittle at Level-2/3 causal queries even when prompted", "Causa never asks the LLM to do causal inference — DoWhy does it"),
    ("DoWhy (Sharma & Kıcıman 2020)", "End-to-end causal identification + ATE estimation library", "Never before used as a live scorer inside an agent's decision loop"),
    ("SWE-bench (Jimenez et al. 2024)", "2,294 real GitHub issues; leaderboard 3.8%–35.2% resolution", "Prior work targets patch generation; Causa targets the planning layer upstream"),
    ("Peters et al. (2016)", "Causal mechanisms are invariant under distribution shift; correlations are not", "Theoretical basis for Causa's central hypothesis"),
]
for i, row in enumerate(rows, 1):
    for j, val in enumerate(row):
        c = tbl.cell(i, j)
        c.text = val
        c.text_frame.paragraphs[0].font.size = Pt(9.5)
        c.text_frame.paragraphs[0].font.color.rgb = DARK
        c.text_frame.paragraphs[0].font.name = FONT
        c.fill.solid()
        c.fill.fore_color.rgb = WHITE if i % 2 else CARD_BG
add_text(s, MARGIN, 4.55, CONTENT_W, 0.6,
          [("Positioning.  ", 11, True, TEAL), ("No existing LLM agent design combines interventional scoring with an online counterfactual belief-update loop — this is Causa's core novelty claim.", 11, False, DARK)])

# ============================================================ SLIDE 7 — METHODOLOGY: ARCHITECTURE
s = content_slide("Section 3 of 5", "Methodology — system architecture", 7, 19)
picture_fit(s, f"{IMG}/architecture_comparison.png", MARGIN, 1.35, CONTENT_W, 2.5)
add_text(s, MARGIN, 3.95, CONTENT_W, 0.9,
          ("Four components, hexagonal architecture (95 tests passing): Causal Graph Extractor → "
           "Causal Planning Layer (DoWhy ATE scoring) → Counterfactual Reflection Module (online belief update) "
           "→ Distribution Shift Evaluation Suite. Every port is swappable and independently testable.",
           12, False, DARK), line_spacing=1.15)

# ============================================================ SLIDE 8 — METHODOLOGY: SCM
s = content_slide("Section 3 of 5", "Methodology — the causal graph (SCM)", 8, 19)
picture_fit(s, f"{IMG}/debugging_scm.png", MARGIN, 1.3, 5.6, 3.4)
add_text(s, 6.3, 1.35, 3.2, 0.3, ("9 NODES, 9 EDGES", 10, True, TEAL))
add_multiline(s, 6.3, 1.7, 3.2, 2.9, [
    [("Inputs (observational):", 11, True, NAVY)],
    [("error_message_type, codebase_structure,\ncontext_available", 10, False, DARK)],
    [("Action / do-variable:", 11, True, NAVY)],
    [("tool_selected  ★", 10, False, DARK)],
    [("Mediators:", 11, True, NAVY)],
    [("hypothesis_space → information_gained →\nroot_cause_identified → patch_quality", 10, False, DARK)],
    [("Outcome:", 11, True, NAVY)],
    [("tests_passed", 10, False, DARK)],
], space_after=8)

# ============================================================ SLIDE 9 — METHODOLOGY: DECISION LOOP
s = content_slide("Section 3 of 5", "Methodology — decision loop & evaluation design", 9, 19)
code_lines = [
    "for a in candidate_actions:",
    "    score[a] = P(goal | do(a))   # via DoWhy",
    "chosen = argmax(score)",
    "outcome = execute(chosen)",
    "",
    "# counterfactual reflection",
    "for alt in alternatives:",
    "    est = LLM.counterfactual(alt)",
    "    if est > outcome + θ:",
    "        update_beliefs(alt)",
]
box = s.shapes.add_textbox(Inches(MARGIN), Inches(1.35), Inches(4.6), Inches(3.5))
box.fill.solid(); box.fill.fore_color.rgb = NAVY
tf = box.text_frame
tf.word_wrap = True
tf.margin_left = Inches(0.2); tf.margin_top = Inches(0.2)
for i, line in enumerate(code_lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    r = p.add_run(); r.text = line
    r.font.size = Pt(11.5); r.font.name = "Consolas"; r.font.color.rgb = LIGHT_BLUE

add_text(s, 5.9, 1.35, 3.6, 0.3, ("EVALUATION PLAN", 10, True, TEAL))
add_multiline(s, 5.9, 1.7, 3.6, 3.1, [
    [("Baselines:  ", 11, True, NAVY), ("No-memory, ReAct, CoT, LLM-Scorer", 10.5, False, DARK)],
    [("Metrics:", 11, True, NAVY)],
    [("  ★ Task success (ID and OOD)", 10.5, False, DARK)],
    [("  Recovery rate after first tool failure", 10.5, False, DARK)],
    [("  Explanation quality (LLM-judge + human)", 10.5, False, DARK)],
    [("Shift axes:  ", 11, True, NAVY), ("language, bug type,\nframework, codebase size", 10.5, False, DARK)],
], space_after=9)

# ============================================================ SLIDE 10 — PROGRESS: CHECKLIST
s = content_slide("Section 4 of 5", "Progress — what's built and tested", 10, 19)
checks = [
    "All 4 components implemented: Graph Spec, DoWhy Scorer, CausalPlanningAgent, Eval Suite",
    "95/95 unit + integration tests passing (hexagonal architecture, fully mockable ports)",
    "SWE-bench Lite loaded and partitioned along 4 distribution-shift axes",
    "140-task synthetic ablation suite — deterministic offline harness, fully reproducible at zero API cost",
    "Live GPT-4o-mini evaluation completed: 20-task synthetic run and 100-task real SWE-bench Lite run",
    "Live harness re-runnable end-to-end anytime via causa_demo.ipynb (Sections 6 and 7)",
]
y = 1.3
for t in checks:
    add_rect(s, MARGIN, y+0.01, 0.24, 0.24, GREEN)
    add_text(s, MARGIN, y+0.01, 0.24, 0.24, ("✓", 11, True, WHITE), align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, MARGIN + 0.38, y - 0.04, CONTENT_W - 0.38, 0.32, (t, 11, False, DARK), anchor=MSO_ANCHOR.MIDDLE)
    y += 0.42
picture_fit(s, f"{IMG}/swebench_distribution.png", MARGIN, y + 0.08, CONTENT_W, 5.15 - (y + 0.08))

# ============================================================ SLIDE 11 — DATA: INPUT / OUTPUT EXAMPLE
s = content_slide("Section 4 of 5", "Data — what goes in, what comes out", 11, 19)

add_rect(s, MARGIN, 1.3, 4.3, 0.4, NAVY)
add_text(s, MARGIN, 1.3, 4.3, 0.4, ("INPUT — one task instance", 12, True, WHITE),
          align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
add_multiline(s, MARGIN, 1.85, 4.3, 2.6, [
    [("Task ", 10.5, True, TEAL), ("synth/002", 10.5, False, DARK)],
    [("“Debugging task: type_error in a small_flat", 10, False, DARK)],
    [("codebase with rich context available.”", 10, False, DARK)],
    [("error_message_type  = ", 10, True, NAVY), ("type_error", 10, False, DARK)],
    [("codebase_structure   = ", 10, True, NAVY), ("small_flat", 10, False, DARK)],
    [("context_available    = ", 10, True, NAVY), ("rich", 10, False, DARK)],
    [("Real SWE-bench Lite issues map to the same 3", 9.5, False, FOOTER_GRAY)],
    [("fields via heuristics on the GitHub problem", 9.5, False, FOOTER_GRAY)],
    [("statement — identical interface either way.", 9.5, False, FOOTER_GRAY)],
], space_after=5)

add_rect(s, 5.4, 1.3, 4.1, 0.4, NAVY)
add_text(s, 5.4, 1.3, 4.1, 0.4, ("OUTPUT — decision trace", 12, True, WHITE),
          align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

trace_tbl = s.shapes.add_table(7, 3, Inches(5.4), Inches(1.85), Inches(4.1), Inches(1.9)).table
trace_tbl.columns[0].width = Inches(0.6)
trace_tbl.columns[1].width = Inches(2.1)
trace_tbl.columns[2].width = Inches(1.4)
for j, h in enumerate(["Step", "Tool selected (do)", "tests_passed"]):
    c = trace_tbl.cell(0, j); c.text = h
    c.text_frame.paragraphs[0].font.bold = True; c.text_frame.paragraphs[0].font.size = Pt(10)
    c.text_frame.paragraphs[0].font.color.rgb = WHITE; c.text_frame.paragraphs[0].font.name = FONT
    c.fill.solid(); c.fill.fore_color.rgb = NAVY
trace_rows = [
    ("1", "documentation_lookup", "0.443"),
    ("2", "documentation_lookup", "0.535"),
    ("3", "documentation_lookup", "0.466"),
    ("4", "documentation_lookup", "0.387"),
    ("5", "static_analyzer", "0.742"),
    ("6", "static_analyzer", "0.913  ✓"),
]
for i, row in enumerate(trace_rows, 1):
    for j, val in enumerate(row):
        c = trace_tbl.cell(i, j); c.text = val
        bold_last = (i == 6)
        c.text_frame.paragraphs[0].font.size = Pt(10)
        c.text_frame.paragraphs[0].font.bold = bold_last
        c.text_frame.paragraphs[0].font.color.rgb = GREEN if bold_last else DARK
        c.text_frame.paragraphs[0].font.name = FONT
        c.fill.solid(); c.fill.fore_color.rgb = CARD_BG if bold_last else (WHITE if i % 2 else CARD_BG)

add_multiline(s, 5.4, 3.8, 4.1, 0.65, [
    [("Result: ", 11, True, TEAL), ("SOLVED in 6 steps", 11, True, NAVY)],
    [("(tests_passed ≥ success_threshold 0.9)", 9.5, False, DARK)],
], space_after=2)
add_multiline(s, 5.4, 4.35, 4.1, 0.65, [
    [("Causal trace: ", 9.5, True, NAVY), ("E[tests_passed | do(tool=static_analyzer)]", 9, False, DARK)],
    [("≈ 0.80 via back-door adjustment on Z={hypothesis_space,", 9, False, DARK)],
    [("context_available, codebase_structure}", 9, False, DARK)],
], space_after=2)

add_text(s, MARGIN, 4.95, CONTENT_W, 0.35,
          ("This is a real, reproducible run of the CAUSAL agent (seed=42) — not a mocked-up example. "
           "Every task in the 140-task and live suites follows this exact input → tool-selection → outcome loop.",
           10, False, FOOTER_GRAY), line_spacing=1.1)

# ============================================================ SLIDE 12 — RESULTS: SYNTHETIC ABLATION
s = content_slide("Section 4 of 5", "Results — 140-task synthetic ablation", 12, 19)
picture_fit(s, f"{IMG}/ablation_results.png", MARGIN, 1.3, CONTENT_W, 2.85)
add_text(s, MARGIN, 4.2, CONTENT_W, 0.9,
          [("Full CAUSAL system: ", 12, True, NAVY), ("67.1% success (3.9× ReAct's 17.1%). Critically, DoWhy alone "
           "without the CRM (25.7%) underperforms a plain LLM scorer (32.9%) — the causal planning layer needs the "
           "reflection loop's synthetic observations to converge. (Large-N offline harness; live GPT-4o-mini "
           "validation on the same arms follows next.)", 11.5, False, DARK)], line_spacing=1.12)

# ============================================================ SLIDE 12 — RESULTS: REAL LLM FINDINGS
s = content_slide("Section 4 of 5", "Results — live GPT-4o-mini on synthetic tasks", 13, 19)
tbl = s.shapes.add_table(7, 4, Inches(MARGIN), Inches(1.3), Inches(CONTENT_W), Inches(1.95)).table
heads = ["Arm", "Success %", "Mean steps", "Time (s)"]
for j, h in enumerate(heads):
    c = tbl.cell(0, j); c.text = h
    c.text_frame.paragraphs[0].font.bold = True; c.text_frame.paragraphs[0].font.size = Pt(11)
    c.text_frame.paragraphs[0].font.color.rgb = WHITE; c.text_frame.paragraphs[0].font.name = FONT
    c.fill.solid(); c.fill.fore_color.rgb = NAVY
rows = [
    ("LLM_SCORER", "70.0%", "5.71", "201.5"),
    ("COT", "30.0%", "5.33", "218.5"),
    ("CAUSAL", "20.0%", "7.50", "424.8"),
    ("REACT", "20.0%", "5.00", "80.4"),
    ("NO_MEMORY", "10.0%", "1.00", "76.5"),
    ("CAUSAL_NO_REFLECTION", "5.0%", "9.00", "13.3"),
]
for i, row in enumerate(rows, 1):
    for j, val in enumerate(row):
        c = tbl.cell(i, j); c.text = val
        highlight = row[0] == "LLM_SCORER"
        c.text_frame.paragraphs[0].font.size = Pt(11)
        c.text_frame.paragraphs[0].font.bold = highlight
        c.text_frame.paragraphs[0].font.color.rgb = TEAL if highlight else DARK
        c.text_frame.paragraphs[0].font.name = FONT
        c.fill.solid(); c.fill.fore_color.rgb = CARD_BG if highlight else (WHITE if i % 2 else CARD_BG)
add_multiline(s, MARGIN, 3.45, CONTENT_W, 1.7, [
    [("Finding 1 — ", 11.5, True, TEAL), ("On real GPT-4o-mini, LLM_SCORER decisively beats CAUSAL (70% vs 20%) — the reverse of the synthetic ranking. Reproduced across 2 independent 20-task runs (75%/35% and 70%/20%).", 11, False, DARK)],
    [("Finding 2 — ", 11.5, True, TEAL), ("Diagnosis: the 40-row synthetic warm-start prior doesn't match GPT-4o-mini's real action/outcome distribution, so DoWhy's ATE ranking is miscalibrated on real tasks — a genuine prior-transfer problem, not a bug.", 11, False, DARK)],
    [("Finding 3 — ", 11.5, True, TEAL), ("CRM trigger rate = 0% at θ=0.15 (confirmed twice) — GPT-4o-mini's counterfactual estimates never clear the margin. CAUSAL_NO_REFLECTION still lands in 13.3s vs 201.5s for LLM_SCORER — the fast path holds even though accuracy needs work.", 11, False, DARK)],
], space_after=7)

# ============================================================ SLIDE 14 — RESULTS: REAL SWE-BENCH LITE
s = content_slide("Section 4 of 5", "Results — 100 real SWE-bench Lite issues (GPT-4o-mini)", 14, 19)
tbl = s.shapes.add_table(7, 4, Inches(MARGIN), Inches(1.3), Inches(CONTENT_W), Inches(1.95)).table
heads = ["Arm", "Success %", "Mean steps", "Time (s)"]
for j, h in enumerate(heads):
    c = tbl.cell(0, j); c.text = h
    c.text_frame.paragraphs[0].font.bold = True; c.text_frame.paragraphs[0].font.size = Pt(11)
    c.text_frame.paragraphs[0].font.color.rgb = WHITE; c.text_frame.paragraphs[0].font.name = FONT
    c.fill.solid(); c.fill.fore_color.rgb = NAVY
rows = [
    ("LLM_SCORER", "57.0%", "5.91", "450.0"),
    ("CAUSAL_NO_REFLECTION", "37.0%", "6.89", "84.3"),
    ("COT", "7.0%", "5.29", "744.7"),
    ("REACT", "1.0%", "2.00", "811.3"),
    ("NO_MEMORY", "0.0%", "—", "454.1"),
    ("CAUSAL", "10.0%", "4.70", "1106.7"),
]
for i, row in enumerate(rows, 1):
    for j, val in enumerate(row):
        c = tbl.cell(i, j); c.text = val
        highlight = row[0] in ("LLM_SCORER", "CAUSAL")
        c.text_frame.paragraphs[0].font.size = Pt(11)
        c.text_frame.paragraphs[0].font.bold = highlight
        c.text_frame.paragraphs[0].font.color.rgb = (TEAL if row[0] == "LLM_SCORER" else RED) if highlight else DARK
        c.text_frame.paragraphs[0].font.name = FONT
        c.fill.solid(); c.fill.fore_color.rgb = CARD_BG if highlight else (WHITE if i % 2 else CARD_BG)
add_multiline(s, MARGIN, 3.45, CONTENT_W, 1.7, [
    [("Finding 1 — ", 11.5, True, TEAL), ("At N=100 (statistically solid), CAUSAL scores 10% while LLM_SCORER scores 57% — reproducing the same reversal seen at N=20 (slide 13), now with real weight behind it.", 11, False, DARK)],
    [("Finding 2 — ", 11.5, True, TEAL), ("Surprising: CAUSAL_NO_REFLECTION (37%) beats CAUSAL (10%) by 27pp despite 0% CRM trigger rate — the two arms' decision logic is nominally identical. Points to the noisy prior making the system sensitive to real-observation ordering, not just volume.", 11, False, DARK)],
    [("Finding 3 — ", 11.5, True, TEAL), ("Root cause traced to code, not the SCM's graph: warm_start.py never conditions information_gained on tool_selected (Normal(0.5,0.1) noise); stubs.py's tool execution is a hash-based stub, identical for mock and real LLM. Efficiency still holds: 84.3s vs 450.0s for LLM_SCORER.", 11, False, DARK)],
], space_after=6)

# ============================================================ SLIDE 15 — ATE EVOLUTION OBSERVATION
s = content_slide("Section 4 of 5", "Observation — how the ATE ranking evolves", 15, 19)
picture_fit(s, f"{IMG}/ate_evolution.png", MARGIN, 1.3, CONTENT_W, 2.55)
add_multiline(s, MARGIN, 3.95, CONTENT_W, 1.2, [
    [("Top tool keeps flipping — ", 11, True, TEAL), ("documentation_lookup (warm-start) → test_runner (+5 tasks) → log_inspector (+10..20 tasks), never settling on one confident choice.", 10.5, False, DARK)],
    [("3 tools frozen despite being picked — ", 11, True, TEAL), ("code_search/patch_generator/regression_checker show flat ATE across all checkpoints despite 4-8 real picks each (vs 46 for the top tools) — a rich-get-richer effect from argmax selection with no exploration.", 10.5, False, DARK)],
    [("CRM θ tested live, not assumed — ", 11, True, TEAL), ("lowering θ from 0.15 to 0.02 still gives 0% trigger rate. The fix is the reflection prompt (\"be calibrated\"), not the threshold.", 10.5, False, DARK)],
], space_after=6)

# ============================================================ SLIDE 13 — ANALYSIS / CONTRIBUTION
s = content_slide("Section 4 of 5", "Analysis — the CRM is the load-bearing component", 16, 19)
picture_fit(s, f"{IMG}/component_contributions.png", MARGIN, 1.3, CONTENT_W, 2.7)
add_text(s, MARGIN, 4.1, CONTENT_W, 1.0,
          ("The 140-task ablation isolates the contribution chain: structured reasoning (+12.8pp) → correlational "
           "history (+15.8pp) → do-calculus alone actually costs −7.2pp → CRM adds +41.4pp. DoWhy + CRM together "
           "are necessary; DoWhy alone is insufficient. This reframes the dissertation's central claim: causal "
           "structure helps only when paired with an online belief-update mechanism.",
           12, False, DARK), line_spacing=1.12)

# ============================================================ SLIDE 14 — LEADERBOARD CONTEXT (mini)
s = content_slide("Section 4 of 5", "Scale — how hard is SWE-bench Lite?", 17, 19)
picture_fit(s, f"{IMG}/leaderboard_context.png", MARGIN, 1.3, CONTENT_W, 2.7)
add_text(s, MARGIN, 4.15, CONTENT_W, 1.0,
          ("Published SWE-bench Lite resolution rates range 3.8%–35.2% for end-to-end patch generation on real "
           "GitHub issues, verified by actually running the test suite — shown here for scale only. Causa has now "
           "been evaluated on real SWE-bench Lite issues too (slide 14), but its tool execution is still a "
           "synthetic simulator, not real static analysis / test running / patch application — so it remains "
           "not directly comparable to this leaderboard until a real execution harness exists (Plan of Work).",
           11, False, DARK), line_spacing=1.1)

# ============================================================ SLIDE 15 — PLAN OF WORK
s = content_slide("Section 5 of 5", "Plan of work — remaining semester", 18, 19)
tbl = s.shapes.add_table(6, 3, Inches(MARGIN), Inches(1.3), Inches(CONTENT_W), Inches(3.1)).table
tbl.columns[0].width = Inches(3.4); tbl.columns[1].width = Inches(2.1); tbl.columns[2].width = Inches(3.5)
heads = ["Phase", "Dates (2026)", "Deliverable"]
for j, h in enumerate(heads):
    c = tbl.cell(0, j); c.text = h
    c.text_frame.paragraphs[0].font.bold = True; c.text_frame.paragraphs[0].font.size = Pt(11)
    c.text_frame.paragraphs[0].font.color.rgb = WHITE; c.text_frame.paragraphs[0].font.name = FONT
    c.fill.solid(); c.fill.fore_color.rgb = NAVY
rows = [
    ("Causal planning + counterfactual module", "Jun 6 – Jun 19", "End-to-end demo, 95 tests ✓"),
    ("Mid-Semester Evaluation (30%)", "Jun 27 – Jul 3", "This viva — baseline vs causal results ✔"),
    ("Prior fix, exploration, CRM prompt (coded), execution harness", "Jul 4 – Jul 24", "3 fixes coded + unit-tested ✓; live re-validation, then OOD suite"),
    ("Dissertation writing & review", "Jul 25 – Aug 7", "Full draft, supervisor review"),
    ("Viva Voce (60%)", "Aug 8 – Aug 14", "Final oral defence"),
]
for i, row in enumerate(rows, 1):
    for j, val in enumerate(row):
        c = tbl.cell(i, j); c.text = val
        bold = (i == 2)
        c.text_frame.paragraphs[0].font.size = Pt(10.5); c.text_frame.paragraphs[0].font.color.rgb = TEAL if bold else DARK
        c.text_frame.paragraphs[0].font.bold = bold
        c.text_frame.paragraphs[0].font.name = FONT
        c.fill.solid(); c.fill.fore_color.rgb = CARD_BG if bold else (WHITE if i % 2 else CARD_BG)
add_text(s, MARGIN, 4.65, CONTENT_W, 0.5,
          [("Immediate next milestone:  ", 11.5, True, TEAL), ("all 3 fixes (warm-start, exploration, CRM prompt) coded and unit-tested (95/95); live re-validation blocked on today's OpenAI daily quota exhaustion, first task once it resets.", 11.5, False, DARK)])

# ============================================================ SLIDE 16 — THANK YOU
s = new_slide(bg=NAVY)
add_text(s, 0.8, 1.7, 8.5, 0.8, ("Thank you", 34, True, WHITE))
add_text(s, 0.8, 2.5, 8.5, 0.5, ("Questions & discussion", 16, False, LIGHT_BLUE))
add_text(s, 0.8, 3.4, 8.5, 0.3, ("KEY REFERENCES", 10, True, MUTED_BLUE))
add_text(s, 0.8, 3.7, 8.4, 1.2,
          ("Yao et al. (2023) ReAct  ·  Jin et al. (2023) CLadder  ·  Kıcıman et al. (2023) Causal LLMs  ·  "
           "Jimenez et al. (2024) SWE-bench  ·  Sharma & Kıcıman (2020) DoWhy  ·  Pearl (2009) Causality  ·  "
           "Peters et al. (2016) Distribution Shift",
           11.5, False, LIGHT_BLUE), line_spacing=1.3)

# ---- fix total page counts on footers (we used total=16 already) ----
out_path = "MID_SEM_VIVA_Arpan_Ghosh.pptx"
prs.save(out_path)
print(f"Saved {out_path} with {len(prs.slides.__iter__.__self__._sldIdLst)} slides")
