"""Generates END_SEM_VIVA_Arpan_Ghosh.pptx — End-Sem dissertation viva deck.

Matches the visual theme of MID_SEM_VIVA_Arpan_Ghosh.pptx (teal/navy, Calibri,
card layout). Charts are embedded from End Sem/DiagramsPlots/; the two causal
graphs are drawn as native PowerPoint shapes so they stay crisp and need no
Mermaid renderer.

Run: python make_endsem_slides.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

# ---------- palette (as mid-sem) ----------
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
AMBER = RGBColor(0xBF, 0x8F, 0x00)
GRAY = RGBColor(0xA8, 0xA7, 0xA1)
S2_ORANGE = RGBColor(0xEB, 0x68, 0x34)   # matches the charts' second series
INK2_ = RGBColor(0x52, 0x51, 0x4E)
FONT = "Calibri"

SLIDE_W, SLIDE_H = 10.0, 5.625
MARGIN = 0.5
CONTENT_W = SLIDE_W - 2 * MARGIN
EVENT_LABEL = "Arpan Ghosh  ·  End-Sem Viva  ·  Aug 2026"

FIG = Path(__file__).parent / "End Sem" / "DiagramsPlots"

prs = Presentation()
prs.slide_width = Emu(int(SLIDE_W * 914400))
prs.slide_height = Emu(int(SLIDE_H * 914400))
BLANK = prs.slide_layouts[6]
_pages = []


# ---------- primitives ----------
def new_slide(bg=WHITE):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = bg
    return s


def add_rect(slide, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE):
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_text(slide, x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=None, line_spacing=None):
    if isinstance(runs, tuple):
        runs = [runs]
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    if anchor:
        tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    p = tf.paragraphs[0]
    p.alignment = align
    if line_spacing:
        p.line_spacing = line_spacing
    for text, size, bold, color in runs:
        r = p.add_run()
        r.text = text
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, FONT
    return box


def add_multiline(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, space_after=5):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    for i, runs in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        for text, size, bold, color in runs:
            r = p.add_run()
            r.text = text
            r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, FONT
    return box


def footer(slide, n):
    add_text(slide, MARGIN, 5.3, 6.0, 0.25, (EVENT_LABEL, 9, False, FOOTER_GRAY))
    add_text(slide, SLIDE_W - MARGIN - 0.9, 5.3, 0.9, 0.25,
             (f"{n}", 9, False, FOOTER_GRAY), align=PP_ALIGN.RIGHT)


def content_slide(eyebrow, title, title_size=25):
    s = new_slide()
    add_text(s, MARGIN, 0.30, CONTENT_W, 0.3, (eyebrow.upper(), 10, True, TEAL))
    add_text(s, MARGIN, 0.60, CONTENT_W, 0.55, (title, title_size, True, NAVY))
    _pages.append(s)
    footer(s, len(_pages))
    return s


def card(slide, x, y, w, h, accent=TEAL, bg=CARD_BG):
    add_rect(slide, x, y, w, h, bg)
    add_rect(slide, x, y, 0.08, h, accent)


def picture_fit(slide, name, x, y, max_w, max_h):
    from PIL import Image
    path = FIG / name
    iw, ih = Image.open(path).size
    r = min(max_w / iw, max_h / ih)
    w, h = iw * r, ih * r
    slide.shapes.add_picture(str(path), Inches(x + (max_w - w) / 2),
                             Inches(y + (max_h - h) / 2), Inches(w), Inches(h))


def node(slide, x, y, w, h, label, fill, edge, bold=True, size=9.5, dashed=False):
    sh = add_rect(slide, x, y, w, h, fill, MSO_SHAPE.ROUNDED_RECTANGLE)
    sh.line.fill.solid()
    sh.line.fill.fore_color.rgb = edge
    sh.line.width = Pt(1.5)
    if dashed:
        sh.line.dash_style = 4  # MSO_LINE_DASH_STYLE.DASH
    # Build the label as real paragraphs: a newline inside a single run does not
    # centre per-line, which left two-line node labels ragged.
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    for i, line in enumerate(label.splitlines() or [label]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.CENTER
        para.space_after = Pt(0)
        r = para.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, DARK, FONT
    return sh


def arrow(slide, x1, y1, x2, y2, color=NAVY, width=1.5):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                   Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.fill.solid()
    c.line.fill.fore_color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


# ============================== SLIDES ==============================

# 1 — title
s = new_slide(NAVY)
add_rect(s, 0, 0, 0.14, SLIDE_H, TEAL)
add_multiline(s, 0.9, 1.5, 8.4, 2.2, [
    [("CAUSA", 40, True, WHITE)],
    [("Causal planning for LLM debugging agents", 19, False, LIGHT_BLUE)],
], space_after=8)
add_multiline(s, 0.9, 3.7, 8.4, 1.3, [
    [("Arpan Ghosh", 13, True, WHITE), ("   2024AA05807", 12, False, MUTED_BLUE)],
    [("BITS ZG628T  ·  M.Tech AI/ML", 11, False, MUTED_BLUE)],
    [("Supervisor: Karthik Dupakuntla, Wells Fargo Bengaluru", 11, False, MUTED_BLUE)],
], space_after=3)
_pages.append(s)

# 2 — problem + approach
s = content_slide("Motivation", "Correlation is the wrong basis for a decision")
add_multiline(s, MARGIN, 1.28, CONTENT_W * 0.47, 2.5, [
    [("The problem", 13, True, RED)],
    [("Given a bug report, the agent must choose which diagnostic tool to run next — "
      "search the code, run the tests, read the docs.", 12, False, DARK)],
    [("It chooses by pattern: which tools tended to precede a fix on bugs that looked "
      "like this one. But a past trace is not a controlled experiment, so a tool that "
      "merely accompanied a fix scores as well as one that caused it.", 12, False, DARK)],
    [("On a different codebase, that preference quietly stops working.", 12, False, DARK)],
], space_after=8)
add_multiline(s, MARGIN + CONTENT_W * 0.53, 1.28, CONTENT_W * 0.47, 2.5, [
    [("The approach", 13, True, TEAL)],
    [("Score each tool by what would happen if the agent ran it:", 12, False, DARK)],
    [("E[ tests_passed | do(tool = t), context ]", 13, True, NAVY)],
    [("Estimated from an explicit causal model of debugging, so every choice carries "
      "the reasoning that produced it.", 12, False, DARK)],
], space_after=9)
add_rect(s, MARGIN + CONTENT_W * 0.50 - 0.005, 1.35, 0.01, 2.3, RGBColor(0xDD, 0xDD, 0xDD))
card(s, MARGIN, 4.15, CONTENT_W, 0.75, accent=TEAL)
add_text(s, MARGIN + 0.28, 4.15, CONTENT_W - 0.6, 0.75,
         ("Four components: a causal graph, a planning layer over it, an evaluation suite, "
          "and a ports-and-adapters core that keeps every ablation ceteris paribus.",
          11.5, False, DARK), anchor=MSO_ANCHOR.MIDDLE)

# 3 — the task, concretely
s = content_slide("The task", "One real bug, seven tools, one choice")
add_text(s, MARGIN, 1.18, CONTENT_W, 0.28,
         ("SWE-bench — 1,000 real GitHub issues from Django, matplotlib, sympy, scikit-learn "
          "and others.", 10.5, False, FOOTER_GRAY))

# the issue
card(s, MARGIN, 1.55, CONTENT_W * 0.55, 1.62, accent=NAVY, bg=RGBColor(0xF7, 0xF8, 0xFA))
add_multiline(s, MARGIN + 0.24, 1.68, CONTENT_W * 0.55 - 0.5, 1.42, [
    [("django/django  ·  issue 11622", 9, True, TEAL)],
    [("“When a large model is updated and saved with invalid values, Django produces a "
      "traceback deep within the ORM, with no clue which field assignment caused the "
      "error…”", 10, False, DARK)],
    [("TypeError: int() argument must be a string, a bytes-like object or a "
      "number, not 'tuple'", 9, True, RED)],
], space_after=4)

# extracted features
add_text(s, MARGIN + CONTENT_W * 0.58, 1.58, CONTENT_W * 0.42, 0.25,
         ("READ OFF THE ISSUE", 8.5, True, TEAL))
for i, (k, v) in enumerate([("error type", "type_error"),
                            ("codebase structure", "medium_modular"),
                            ("context available", "none")]):
    y = 1.86 + i * 0.32
    add_text(s, MARGIN + CONTENT_W * 0.58, y, 1.6, 0.28, (k, 10, False, FOOTER_GRAY))
    add_text(s, MARGIN + CONTENT_W * 0.58 + 1.7, y, 1.9, 0.28, (v, 10, True, NAVY))
add_text(s, MARGIN + CONTENT_W * 0.58, 2.86, CONTENT_W * 0.42, 0.3,
         ("These three are the context the agent conditions on.", 9.5, False, FOOTER_GRAY))

# the action space
add_text(s, MARGIN, 3.35, CONTENT_W, 0.25, ("THE SEVEN TOOLS IT CHOOSES BETWEEN", 8.5, True, TEAL))
tools = [("code_search", "find definitions and references"),
         ("static_analyzer", "type-check / lint a file"),
         ("test_runner", "run the suite, return traces"),
         ("log_inspector", "read runtime logs"),
         ("documentation_lookup", "look up a symbol"),
         ("patch_generator", "propose a fix"),
         ("regression_checker", "check the fix breaks nothing")]
for i, (t, d) in enumerate(tools):
    col, row = i % 4, i // 4
    x = MARGIN + col * (CONTENT_W / 4)
    y = 3.62 + row * 0.62
    hl = (t == "static_analyzer")
    add_rect(s, x, y, CONTENT_W / 4 - 0.14, 0.52,
             LIGHT_BLUE if hl else CARD_BG)
    add_multiline(s, x + 0.14, y + 0.06, CONTENT_W / 4 - 0.4, 0.44,
                  [[(t, 9, True, NAVY)], [(d, 8, False, FOOTER_GRAY)]], space_after=0)
add_text(s, MARGIN + 3 * (CONTENT_W / 4), 4.24, CONTENT_W / 4 - 0.14, 0.52,
         ("static_analyzer suits a type_error —\nthe agent has to work that out from data",
          8.5, False, DARK), anchor=MSO_ANCHOR.MIDDLE)

# 4 — the SCM
s = content_slide("The model", "The debugging workflow, written as a causal chain")
node(s, 0.55, 1.32, 1.55, 0.42, "error type", CARD_BG, GRAY, bold=False)
node(s, 0.55, 1.88, 1.55, 0.42, "codebase structure", CARD_BG, GRAY, bold=False, size=8.5)
node(s, 2.40, 1.60, 1.45, 0.42, "hypothesis space", WHITE, GRAY, bold=False, size=8.5, dashed=True)
node(s, 4.20, 1.60, 1.45, 0.42, "tool selected", LIGHT_BLUE, NAVY)
node(s, 4.20, 2.55, 1.45, 0.42, "context available", CARD_BG, GRAY, bold=False, size=8.5)
node(s, 6.55, 1.32, 1.60, 0.42, "information gained", CARD_BG, GRAY, bold=False, size=8.5)
node(s, 6.55, 2.02, 1.60, 0.42, "root cause found", CARD_BG, GRAY, bold=False, size=8.5)
node(s, 6.55, 2.72, 1.60, 0.42, "patch quality", CARD_BG, GRAY, bold=False, size=8.5)
node(s, 6.55, 3.42, 1.60, 0.42, "tests passed", RGBColor(0xFC, 0xE4, 0xE4), RED)
arrow(s, 2.10, 1.53, 2.40, 1.72); arrow(s, 2.10, 2.09, 2.40, 1.90)
arrow(s, 3.85, 1.81, 4.20, 1.81)
arrow(s, 5.65, 1.75, 6.55, 1.58)
arrow(s, 5.65, 2.70, 6.55, 1.66, GRAY)
arrow(s, 7.35, 1.74, 7.35, 2.02)
arrow(s, 7.35, 2.44, 7.35, 2.72)
arrow(s, 7.35, 3.14, 7.35, 3.42)
add_text(s, MARGIN, 3.96, CONTENT_W, 0.28,
         ("Blue: the decision.   Red: the outcome.   Dashed: a latent belief state.",
          10, False, FOOTER_GRAY))
add_multiline(s, MARGIN, 4.30, CONTENT_W * 0.47, 0.8, [
    [("Reading it", 11, True, TEAL)],
    [("Observe the error → form a hypothesis → pick a tool → learn something → "
      "localise the cause → patch → verify.", 10, False, DARK)],
], space_after=4)
add_multiline(s, MARGIN + CONTENT_W * 0.53, 4.30, CONTENT_W * 0.47, 0.8, [
    [("Where it comes from", 11, True, MUTED_BLUE)],
    [("Hand-written from how debugging proceeds. Every edge states its reason in code. "
      "Learning the structure from data is out of scope.", 10, False, DARK)],
], space_after=4)
add_rect(s, MARGIN + CONTENT_W * 0.50 - 0.005, 4.36, 0.01, 0.68, RGBColor(0xDD, 0xDD, 0xDD))

# 4 — headline
s = content_slide("Result", "1,000 real SWE-bench issues")
picture_fit(s, "fig-7-1-arms.png", MARGIN, 1.10, CONTENT_W, 2.95)
add_multiline(s, MARGIN, 4.20, CONTENT_W, 0.85, [
    [("79.4% vs 73.6%", 16, True, GREEN),
     ("   p = 0.002, 95% CI [+2.1, +9.5] pp", 12, False, DARK),
     ("     4.63 steps vs 5.00", 12, False, DARK),
     ("     2.6× faster", 12, False, DARK)],
    [("Zero API errors. Both arms on the identical 1,000 tasks. No model call at the "
      "decision layer.", 10.5, False, FOOTER_GRAY)],
], space_after=4)

# 5b — what the arms are
s = content_slide("The comparison", "Only one line separates the top two arms")
hdr_y = 1.25
for lbl, x, w in [("ARM", MARGIN, 1.55), ("AGENT CLASS", MARGIN + 1.60, 1.95),
                  ("HISTORY", MARGIN + 3.60, 1.05), ("HOW IT PICKS", MARGIN + 4.70, 3.05),
                  ("LLM CALLS", MARGIN + 7.80, 1.20)]:
    add_text(s, x, hdr_y, w, 0.24, (lbl, 8, True, FOOTER_GRAY))

rows = [
    ("CAUSAL", "CausalPlanningAgent", "shared", "back-door estimate over history", "0", GREEN, True),
    ("LLM_SCORER", "CausalPlanningAgent", "shared", "asks the model to rank tools", "1 / step", S2_ORANGE, True),
    ("REACT", "ReActAgent", "scratchpad", "Thought → Action → Observation", "1 / step", GRAY, False),
    ("COT", "ChainOfThoughtAgent", "LLM context", "reasoning chain → boxed answer", "1 / step", GRAY, False),
    ("NO_MEMORY", "NoMemoryAgent", "none", "sees state and tool list only", "1 / step", GRAY, False),
]
for i, (arm, cls, hist, how, calls, col, matched) in enumerate(rows):
    y = 1.54 + i * 0.50
    add_rect(s, MARGIN, y, CONTENT_W, 0.44,
             RGBColor(0xEC, 0xF2, 0xF7) if matched else RGBColor(0xFA, 0xFA, 0xFA))
    add_rect(s, MARGIN, y, 0.06, 0.44, col)
    add_text(s, MARGIN + 0.18, y, 1.5, 0.44, (arm, 9.5, True, NAVY if matched else INK2_),
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, MARGIN + 1.60, y, 1.95, 0.44, (cls, 9, False, DARK), anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, MARGIN + 3.60, y, 1.05, 0.44, (hist, 9, False, DARK), anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, MARGIN + 4.70, y, 3.05, 0.44, (how, 9, False, DARK), anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, MARGIN + 7.80, y, 1.20, 0.44, (calls, 9.5, True, col), anchor=MSO_ANCHOR.MIDDLE)

card(s, MARGIN, 4.20, CONTENT_W, 0.92, accent=TEAL)
add_multiline(s, MARGIN + 0.28, 4.34, CONTENT_W - 0.6, 0.8, [
    [("The top two share everything — agent class, decision loop, the same warm-started "
      "history object, tools, step budget.", 11, True, DARK)],
    [("They differ in one constructor argument: the scorer. So +5.8 pp is attributable to "
      "how tools are ranked, not to the surrounding machinery. The lower three are separate "
      "agents with no structured history — they measure what memory is worth at all.",
      10, False, FOOTER_GRAY)],
], space_after=3)

# 5 — architecture
s = content_slide("Architecture", "Estimate offline, then look it up")
add_rect(s, MARGIN, 1.20, CONTENT_W, 1.55, RGBColor(0xEC, 0xF2, 0xF7))
add_rect(s, MARGIN, 2.90, CONTENT_W, 0.92, RGBColor(0xE7, 0xF3, 0xEA))
add_text(s, MARGIN + 0.12, 1.26, 3.2, 0.25, ("OFFLINE  ·  ONCE PER CONTEXT", 8.5, True, TEAL))
add_text(s, MARGIN + 0.12, 2.96, 3.2, 0.25, ("PER DECISION  ·  DURING THE RUN", 8.5, True, GREEN))
node(s, 0.72, 1.58, 2.5, 0.92,
     "① Baseline estimator\nwarm-start prior + observations\nas they accumulate",
     WHITE, NAVY, bold=False, size=9)
node(s, 3.62, 1.58, 2.6, 0.92,
     "② Causal adjustment\ncontrol set derived from the graph,\nstratified on current context",
     WHITE, TEAL, bold=False, size=9)
node(s, 6.62, 1.58, 2.6, 0.92,
     "Cached estimate\nE[Y | do(tool), context]\none number per (context, tool)",
     RGBColor(0xE8, 0xEE, 0xF9), NAVY, bold=False, size=9)
arrow(s, 3.22, 2.04, 3.62, 2.04)
arrow(s, 6.22, 2.04, 6.62, 2.04)
node(s, 3.62, 3.06, 2.6, 0.58, "③ Agent needs a tool", WHITE, GREEN, bold=True, size=10)
node(s, 6.62, 3.06, 2.6, 0.58, "look up → argmax → act", RGBColor(0xE7, 0xF3, 0xEA), GREEN,
     bold=True, size=10)
arrow(s, 6.22, 3.35, 6.62, 3.35, GREEN)
arrow(s, 7.92, 2.50, 7.92, 3.06, GRAY)
add_multiline(s, MARGIN, 4.00, CONTENT_W, 1.0, [
    [("The expensive work is amortised.", 12, True, GREEN),
     ("  Stages ① and ② run offline; the agent's hot path is a table lookup — which is "
      "where the speed-up comes from.", 11.5, False, DARK)],
    [("What stage ② contributes depends on the structure of the domain. The next slides "
      "measure it.", 11, False, FOOTER_GRAY)],
], space_after=6)

# 6 — collider + the two arms
s = content_slide("The experiment", "Sometimes controlling for a variable makes it worse")
node(s, 0.5, 1.30, 1.7, 0.44, "developer\nthoroughness", WHITE, GRAY, bold=False, size=8.5, dashed=True)
node(s, 0.5, 2.62, 1.7, 0.44, "repo\ninstrumentation", WHITE, GRAY, bold=False, size=8.5, dashed=True)
node(s, 2.75, 1.30, 1.45, 0.44, "tool selected", LIGHT_BLUE, NAVY)
node(s, 2.75, 1.98, 1.45, 0.44, "context available", RGBColor(0xFF, 0xF2, 0xCC), AMBER)
node(s, 5.05, 1.98, 1.45, 0.44, "tests passed", RGBColor(0xFC, 0xE4, 0xE4), RED)
arrow(s, 2.20, 1.52, 2.75, 1.52)
arrow(s, 2.20, 1.72, 2.75, 2.10, GRAY)
arrow(s, 2.20, 2.72, 2.75, 2.32, GRAY)
arrow(s, 2.20, 2.90, 5.05, 2.30)
arrow(s, 3.48, 1.74, 5.30, 1.98)
add_text(s, 2.75, 2.44, 1.45, 0.28, ("collider", 8.5, True, AMBER), align=PP_ALIGN.CENTER)
add_multiline(s, 6.75, 1.28, 2.7, 2.1, [
    [("Two things nobody records — how thorough the developer is, how well-instrumented "
      "the repo is — both drive how much context a ticket carries.", 10.5, False, DARK)],
    [("A university admits the talented OR the lucky. Among those admitted, the two look "
      "related. They aren't — the filter created that link.", 10, False, DARK)],
    [("Controlling for context creates exactly the same false link.", 10.5, True, AMBER)],
], space_after=7)
for i, (arm, z, count, verdict, col) in enumerate([
        ("Use the graph", "error type + codebase structure", "2 variables", "correct", GREEN),
        ("Rule of thumb: control for\neverything recorded beforehand",
         "error type + codebase structure + context", "3 variables", "biased", RED)]):
    y = 3.42 + i * 0.70
    card(s, MARGIN, y, CONTENT_W, 0.62, accent=col)
    add_text(s, MARGIN + 0.22, y, 2.7, 0.62, (arm, 10, True, NAVY), anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, MARGIN + 3.1, y, 3.5, 0.62, (z, 10, False, DARK), anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, MARGIN + 6.7, y, 1.1, 0.62, (count, 9.5, False, FOOTER_GRAY),
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, MARGIN + 7.9, y, 1.1, 0.62, (verdict, 10.5, True, col), anchor=MSO_ANCHOR.MIDDLE)
add_text(s, MARGIN, 4.80, CONTENT_W, 0.35,
         ("The correct method uses fewer variables. You cannot rig a benchmark to favour "
          "a method that sees less.", 10.5, True, DARK))

# 7 — estimand result + the null
s = content_slide("Findings", "9.7× better estimates, and not one decision changed")
picture_fit(s, "fig-7-3-kappa.png", MARGIN, 1.12, CONTENT_W * 0.58, 2.9)
bx = MARGIN + CONTENT_W * 0.60
add_multiline(s, bx, 1.18, CONTENT_W * 0.40, 1.7, [
    [("κ = how strongly the two hidden causes drive context.", 10, False, FOOTER_GRAY)],
    [("Three checks, fixed in advance", 11.5, True, NAVY)],
    [("At κ = 0 there is no collider, so both methods must agree — they do.", 10, False, DARK)],
    [("Error grows steadily as κ rises: 1.0 → 5.6 → 9.7×.", 10, False, DARK)],
    [("The graph-aware line stays flat — what an unbiased estimate looks like.", 10, False, DARK)],
], space_after=4)
card(s, bx, 3.05, CONTENT_W * 0.40, 1.25, accent=AMBER)
add_multiline(s, bx + 0.22, 3.18, CONTENT_W * 0.40 - 0.45, 1.1, [
    [("But no choice changed.", 12, True, AMBER)],
    [("The best tool beats the runner-up by 0.14. The worst bias is 0.07 — half the gap.",
      10, False, DARK)],
    [("Being wrong by less than the gap cannot change which tool wins.", 10, True, DARK)],
], space_after=3)
add_text(s, MARGIN, 4.38, CONTENT_W, 0.4,
         ("The gap was computed and written down before either method ran.",
          10.5, False, FOOTER_GRAY))

# 8 — the boundary
s = content_slide("Findings", "It matters only when the bias points the wrong way")
add_text(s, MARGIN, 1.10, CONTENT_W, 0.3,
         ("Narrowing the gap between the best tool and the runner-up, in both bias directions.",
          10.5, False, FOOTER_GRAY))
picture_fit(s, "fig-7-4-boundary.png", MARGIN, 1.38, CONTENT_W, 2.75)
add_multiline(s, MARGIN, 4.25, CONTENT_W, 0.85, [
    [("Bias pushes toward the best tool", 11, True, RED),
     ("  — it happens to help, and the graph-aware method is 12 points worse.",
      11, False, DARK)],
    [("Bias pushes away from the best tool", 11, True, GREEN),
     ("  — the graph-aware method picks right every time, the rule of thumb never does.",
      11, False, DARK)],
    [("Both directions are reported. Showing only the favourable one would be picking the "
      "answer after seeing which way it fell.", 10, False, FOOTER_GRAY)],
], space_after=3)

# 9 — contribution
s = content_slide("Contribution", "When back-door adjustment is worth its cost")
for i, (n, t, d) in enumerate([
    ("1", "A collider or confounder exists",
     "otherwise every control set works and the graph adds nothing"),
    ("2", "The bias is large relative to the decision margin",
     "otherwise the estimate moves but the choice does not"),
    ("3", "The bias points against the optimal action",
     "otherwise it is rank-preserving, or even helpful"),
]):
    y = 1.35 + i * 0.85
    add_rect(s, MARGIN, y, 0.34, 0.34, TEAL)
    add_text(s, MARGIN, y, 0.34, 0.34, (n, 13, True, WHITE),
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_multiline(s, MARGIN + 0.5, y - 0.04, CONTENT_W - 0.5, 0.78,
                  [[(t, 12.5, True, NAVY)], [(d, 10.5, False, FOOTER_GRAY)]], space_after=2)
card(s, MARGIN, 4.05, CONTENT_W, 0.92, accent=TEAL)
add_multiline(s, MARGIN + 0.28, 4.20, CONTENT_W - 0.6, 0.8, [
    [("Remove any one and the DAG-free heuristic performs as well, or better.", 12, True, DARK)],
    [("A boundary a practitioner can check before paying for the machinery — established "
      "with both the regime where the method wins and the regime where it loses.",
      10.5, False, FOOTER_GRAY)],
], space_after=3)

# 10 — corrections
s = content_slide("Rigour", "Corrections made during the work")
for i, (t, d, col) in enumerate([
    ("Retracted a published finding",
     "A θ-sweep reported as a negative result was measuring a parser bug — the comparison "
     "it tested never executed.", RED),
    ("Withdrew the stated primary novelty",
     "The counterfactual belief-update module measured 0.0 pp across four pre-registered "
     "conditions, and was removed from the system.", RED),
    ("Withdrew my own earlier ordering",
     "A 20-task run showed the opposite result. At n = 20 that is 13 versus 15 successes — "
     "noise treated as signal.", RED),
    ("Four defects found and repaired",
     "Three had invalidated reported numbers. Every one passed a green test suite, because "
     "the tests checked output shape rather than propagated signal.", GREEN),
]):
    y = 1.30 + i * 0.92
    card(s, MARGIN, y, CONTENT_W, 0.80, accent=col)
    add_multiline(s, MARGIN + 0.28, y + 0.09, CONTENT_W - 0.6, 0.68,
                  [[(t, 12, True, NAVY)], [(d, 10.5, False, DARK)]], space_after=2)

# 11 — limitations + conclusions
s = content_slide("Closing", "Where this stands")
add_multiline(s, MARGIN, 1.28, CONTENT_W * 0.47, 3.3, [
    [("Established", 13, True, GREEN)],
    [("Causal action selection wins at scale — 79.4% vs 73.6% on 1,000 real issues, "
      "in fewer steps and 2.6× faster.", 11, False, DARK)],
    [("Identification pays only inside a measured boundary: a collider must exist, the bias "
      "must exceed the decision margin, and it must oppose the optimal action.", 11, False, DARK)],
    [("Both regimes reported, including where the method loses.", 11, False, DARK)],
], space_after=8)
add_multiline(s, MARGIN + CONTENT_W * 0.53, 1.28, CONTENT_W * 0.47, 3.3, [
    [("Scope", 13, True, MUTED_BLUE)],
    [("What these numbers do and don't claim.", 10, False, FOOTER_GRAY)],
    [("The tools don't actually run.", 11, True, DARK),
     ("  Outcomes come from a simulator, so 79.4% means the agent chose well — not that "
      "794 GitHub bugs were fixed.", 11, False, DARK)],
    [("The causal graph is hand-drawn.", 11, True, DARK),
     ("  Written from domain knowledge, not learned from data. Everything downstream "
      "assumes it is right.", 11, False, DARK)],
    [("The collider study is synthetic by design.", 11, True, DARK),
     ("  Generating the data is what makes the true effect known — and the 9.7× "
      "measurable at all.", 11, False, DARK)],
], space_after=8)
add_rect(s, MARGIN + CONTENT_W * 0.50 - 0.005, 1.35, 0.01, 3.1, RGBColor(0xDD, 0xDD, 0xDD))

# 12 — closing
s = new_slide(NAVY)
add_rect(s, 0, 0, 0.14, SLIDE_H, TEAL)
add_multiline(s, 0.9, 2.0, 8.2, 1.6, [
    [("Thank you", 34, True, WHITE)],
    [("Questions", 16, False, LIGHT_BLUE)],
], space_after=10)
add_text(s, 0.9, 3.9, 8.2, 0.4,
         ("Every figure and result regenerates from the repository — "
          "python experiments/collider_study.py, no API key required.", 10.5, False, MUTED_BLUE))
_pages.append(s)

import os
# DECK_OUT lets the deck be written under a different name while PowerPoint
# holds a lock on the real one.
out = Path(__file__).parent / os.environ.get("DECK_OUT", "END_SEM_VIVA_Arpan_Ghosh.pptx")
prs.save(out)
print(f"wrote {out.name}  —  {len(prs.slides._sldIdLst)} slides")
