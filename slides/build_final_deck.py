"""Build the final presentation (15-minute talk plus Q&A backup slides) and its speaker script.

Usage: python slides/make_slide_figs.py && python slides/build_final_deck.py
Output: slides/Final_Slides_Group08.pptx                (export to PDF with export_pdf.ps1)
        slides/Presentation_Script_Group08.md and .pdf  (the spoken script, slide by slide, plus a Q&A map)
Design: white background, flat navy/orange, large type, no italics, no footers. Every chart is a figure of
the report (drawn by src/figures_report.py via make_slide_figs.py). The speaker notes hold the script.
"""
import os, re, html
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
EQ = os.path.join(FIG, "eq")
os.makedirs(EQ, exist_ok=True)
OUT = os.path.join(HERE, "Final_Slides_Group08.pptx")
SCRIPT_MD = os.path.join(HERE, "Presentation_Script_Group08.md")
SCRIPT_PDF = os.path.join(HERE, "Presentation_Script_Group08.pdf")

NAVY, ORANGE, INK, GRAY, LIGHT = "1F3A68", "EB6834", "222222", "6B7280", "EEF1F5"
FONT = "Calibri"
SW, SH = 13.333, 7.5
WPM = 140  # speaking pace used for the timings in the script
plt.rcParams["mathtext.fontset"] = "cm"


def rgb(h):
    return RGBColor.from_string(h)


# ---------- equations rendered once with matplotlib mathtext ----------
_eq_count = [0]


def eq_png(tex, size=30, color="#222222"):
    _eq_count[0] += 1
    path = os.path.join(EQ, f"eq{_eq_count[0]:02d}.png")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=size, color=color)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    return path


# ---------- text helpers ----------
def add_runs(p, text, size, color=INK, bold=False):
    """'**x**' marks a bold navy segment; everything else is plain."""
    for k, part in enumerate(re.split(r"\*\*", text)):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        f = r.font
        f.name = FONT
        f.size = Pt(size)
        f.italic = False
        hot = k % 2 == 1
        f.bold = bold or hot
        f.color.rgb = rgb(NAVY if hot and color == INK else color)


def textbox(slide, x, y, w, h, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tb, tf


def set_bullet(p, color=NAVY, indent=0.32, char="•"):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(-int(Inches(indent))))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(buClr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", char)


def bullets(slide, items, x, y, w, h, size=24, gap=14, color=INK, bullet=True):
    tb, tf = textbox(slide, x, y, w, h, "Body")
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.0
        add_runs(p, it, size, color)
        if bullet:
            set_bullet(p)
    return tb


def para(slide, text, x, y, w, h, size=24, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None):
    tb, tf = textbox(slide, x, y, w, h, name)
    tf.vertical_anchor = anchor
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        add_runs(p, line, size, color, bold)
    return tb


def title(slide, text, size=34):
    para(slide, text, 0.6, 0.42, SW - 1.2, 1.1, size=size, color=NAVY, bold=True, anchor=MSO_ANCHOR.TOP, name="Title")


def picture(slide, path, x, y, w=None, h=None, center=True):
    im = Image.open(path)
    ar = im.height / im.width
    if w is not None and h is None:
        h = w * ar
    elif h is not None and w is None:
        w = h / ar
    elif w is not None and h is not None:  # fit inside the box, keep aspect
        if h / w > ar:
            nh = w * ar; y += (h - nh) / 2 if center else 0; h = nh
        else:
            nw = h / ar; x += (w - nw) / 2 if center else 0; w = nw
    slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    return x, y, w, h


def equation(slide, tex, x, y, size=30, color="#222222", center_w=None):
    path = eq_png(tex, size, color)
    im = Image.open(path)
    w, h = im.width / 300, im.height / 300
    if center_w is not None:
        x = x + (center_w - w) / 2
    slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    return w, h


def box(slide, x, y, w, h, text, size=24, fill=LIGHT, color=NAVY):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.12
    s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    add_runs(p, text, size, color, bold=True)
    return s


def arrow(slide, x1, y1, x2, y2, color=NAVY, width=2.5, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        etree.SubElement(ln, qn("a:prstDash")).set("val", "dash")
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med")
    return c


def stat_rows(slide, rows, x, y, num_w=3.6, text_w=8.0, row_h=1.15, num_size=40, text_size=24):
    for k, (num, label) in enumerate(rows):
        yy = y + k * row_h
        para(slide, num, x, yy, num_w, row_h, size=num_size, color=NAVY, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        para(slide, label, x + num_w + 0.2, yy, text_w, row_h, size=text_size, anchor=MSO_ANCHOR.MIDDLE)


def table(slide, data, x, y, w, col_w, size=20, row_h=0.55, bold_cells=(), bold_rows=(), center_from=1):
    rows, cols = len(data), len(data[0])
    gt = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows))
    t = gt.table
    tblPr = t._tbl.tblPr
    for key in ("firstRow", "bandRow"):
        tblPr.set(key, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No Style, No Grid"; rules set below
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i in range(rows):
        t.rows[i].height = Inches(row_h)
        for j in range(cols):
            cell = t.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j < center_from else PP_ALIGN.CENTER
            add_runs(p, data[i][j], size, NAVY if i == 0 or i in bold_rows else INK,
                     bold=(i == 0) or (i in bold_rows) or (i, j) in bold_cells)
            # horizontal rules only: thick under the header and at the bottom, none vertical
            tcPr = cell._tc.get_or_add_tcPr()
            for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                for el in tcPr.findall(qn(side)):
                    tcPr.remove(el)

            def line(side, wpt, color="9CA3AF", on=True):
                ln = etree.Element(qn(side))
                tcPr.insert(["a:lnL", "a:lnR", "a:lnT", "a:lnB"].index(side), ln)
                if on:
                    ln.set("w", str(int(Pt(wpt))))
                    sf = etree.SubElement(ln, qn("a:solidFill"))
                    etree.SubElement(sf, qn("a:srgbClr")).set("val", color)
                else:
                    ln.set("w", "0")
                    etree.SubElement(ln, qn("a:noFill"))
            line("a:lnL", 0, on=False)
            line("a:lnR", 0, on=False)
            line("a:lnT", 1.5, color=NAVY, on=(i == 0))
            line("a:lnB", 1.5 if i in (0, rows - 1) else 0.75, color=NAVY if i in (0, rows - 1) else "D1D5DB")
    return gt


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
BLANK = prs.slide_layouts[6]
SCRIPT = []  # one entry per slide: number, title, speaker, script text, backup?
_section = {"backup": False}


def new():
    return prs.slides.add_slide(BLANK)


def notes(slide, text, ttl, speaker=None):
    """Speaker notes = the script for this slide; also collected for the script document."""
    slide.notes_slide.notes_text_frame.text = text
    SCRIPT.append(dict(n=len(prs.slides), title=ttl, speaker=speaker, text=text, backup=_section["backup"]))


def fig_side(ttl, fig, items, note, eq=None, eq_size=28, text_size=22, box_w=5.9, box_h=5.55, speaker=None, gap=12):
    """Figure on the left (fitted into the box, top-left aligned), equation and bullets on the right."""
    s = new()
    title(s, ttl)
    fx, fy, fw, fh = picture(s, os.path.join(FIG, fig), 0.45, 1.4, w=box_w, h=box_h, center=False)
    tx = fx + fw + 0.5
    tw = SW - tx - 0.5
    ty = 1.6
    if eq:
        ew, eh = equation(s, eq, tx, ty, size=eq_size, center_w=tw)
        ty += eh + 0.35
    bullets(s, items, tx, ty, tw, SH - ty - 0.35, size=text_size, gap=gap)
    notes(s, note, ttl, speaker)
    return s


def fig_wide(ttl, fig, items, note, max_h=4.6, text_size=21, eq=None, eq_size=26, speaker=None, gap=6):
    """Figure across the slide under the title, a short text strip below (optionally an equation on its left)."""
    s = new()
    title(s, ttl)
    path = os.path.join(FIG, fig)
    im = Image.open(path)
    ar = im.height / im.width
    w = min(SW - 1.0, max_h / ar)
    h = w * ar
    y = 1.3
    s.shapes.add_picture(path, Inches((SW - w) / 2), Inches(y), Inches(w), Inches(h))
    ty = y + h + 0.2
    tx = 0.75
    if eq:
        ew, eh = equation(s, eq, tx, ty - 0.05, size=eq_size)
        tx += ew + 0.55
    bullets(s, items, tx, ty, SW - tx - 0.6, SH - ty - 0.15, size=text_size, gap=gap)
    notes(s, note, ttl, speaker)
    return s


def eq_slide(ttl, eqs, items, note, eq_size=30, items_y=None, text_size=22):
    s = new()
    title(s, ttl)
    y = 1.7
    for tex in eqs:
        w, h = equation(s, tex, 0.6, y, size=eq_size, center_w=SW - 1.2)
        y += h + 0.25
    y = items_y if items_y else y + 0.2
    bullets(s, items, 0.8, y, SW - 1.6, SH - y - 0.3, size=text_size, gap=10)
    notes(s, note, ttl)
    return s


def table_slide(ttl, data, col_w, note, size=17, row_h=0.6, y=1.5, bold_rows=(), center_from=1, foot=None):
    s = new()
    title(s, ttl)
    table(s, data, 0.6, y, SW - 1.2, col_w, size=size, row_h=row_h, bold_rows=bold_rows, center_from=center_from)
    if foot:
        para(s, foot, 0.6, 6.7, SW - 1.2, 0.6, size=18, color=GRAY)
    notes(s, note, ttl)
    return s


# =====================================================================
# MAIN DECK (15 minutes). Speakers: A = slides 1-4, B = 5-9, C = 10-17 (a suggestion; reassign freely)
# =====================================================================

# 1. Title
s = new()
para(s, "Should the Second AI Reviewer See\nthe First One's Verdict?", 0.9, 1.7, SW - 1.8, 1.9, size=44, color=NAVY, bold=True)
para(s, "A game-theoretic model of multi-step LLM verification", 0.9, 3.65, SW - 1.8, 0.6, size=28, color=INK)
para(s, "Muhammad Farooq, Muhammad Usman Zahid, Hamid Ali Khan", 0.9, 4.85, SW - 1.8, 0.5, size=24, color=INK)
para(s, "CS-6315 Multi-Agent Systems, Group 08", 0.9, 5.4, SW - 1.8, 0.5, size=22, color=GRAY)
notes(s, "Hello everyone, we are Group 08. Our project asks one design question about AI pipelines in which one language "
         "model checks another's work: should the second checker see the first checker's verdict? We answer it with a game, "
         "with learning agents, and with experiments on real models.", "Title", "A")

# 2. The question
s = new()
TTL = "Many AI pipelines check an answer twice"
title(s, TTL)
y0 = 1.95
bw, bh = 2.35, 1.0
xs = [0.75, 3.85, 6.95, 10.05]
for x, lab in zip(xs, ["Solution", "Checker 1", "Checker 2", "Final verdict"]):
    box(s, x, y0, bw, bh, lab, size=24)
for k in range(3):
    arrow(s, xs[k] + bw + 0.05, y0 + bh / 2, xs[k + 1] - 0.05, y0 + bh / 2)
para(s, "show its verdict, or hide it?", xs[1] + 0.4, y0 - 0.62, 6.0, 0.5, size=22, color=ORANGE, bold=True)
arrow(s, xs[1] + bw / 2, y0 - 0.12, xs[2] + bw / 2, y0 - 0.12, color=ORANGE, width=2.0, dash=True)
para(s, "Showing can help", 0.75, 3.6, 5.6, 0.5, size=26, color=NAVY, bold=True)
para(s, "Checker 2 gets a second opinion for free.", 0.75, 4.15, 5.6, 1.0, size=24)
para(s, "Showing can hurt", 6.95, 3.6, 5.6, 0.5, size=26, color=NAVY, bold=True)
para(s, "Checker 2 may copy it and think less.", 6.95, 4.15, 5.6, 1.2, size=24)
para(s, "Hiding is not free either: LLMs share blind spots, so two blind checks are not independent.", 0.75, 5.0, SW - 1.5, 0.6, size=24)
para(s, "**Our question: when should the designer show the first verdict?**", 0.75, 5.9, SW - 1.5, 0.6, size=26)
notes(s, "Many AI systems now check an answer twice. An AI code-review tool proposes a bug and a second model verifies it; "
         "LLM-as-judge panels and AI-control monitors work the same way. Every one of these pipelines makes a choice, usually "
         "without testing it: does checker 2 see checker 1's verdict? Showing it can help, because checker 2 gets a second "
         "opinion for free. But it can also hurt: checker 2 may copy it and think less, and thinking is the compute we pay for. "
         "Hiding is not free either. LLMs share blind spots, so two blind checks are not two independent checks. So there is "
         "a real trade-off, and each checker decides for itself how hard to work. That is why we model it as a game. Our "
         "question: when should the designer show the first verdict?", TTL, "A")

# 3. Related work and the gap
s = new()
TTL = "Each ingredient is known; no prior work combines them"
title(s, TTL)
Y, P, N_ = "yes", "partly", "–"
table(s, [
    ["Prior work", "Anchoring", "Shared blind spots", "Effort free-riding", "Designer disclosure", "Learning"],
    ["LLM judges anchor (Kapetanovic 2026; Shu 2026)", Y, P, N_, N_, N_],
    ["Correlated LLM errors (Kim 2025; Goel 2025; Han 2026)", N_, Y, N_, P, N_],
    ["LLM agents' public-goods chain (Liang 2025; Zhang 2025)", P, N_, Y, P, Y],
    ["Two-stage human decisions (Klompenhouwer 2015; Donahue 2024)", Y, N_, N_, P, N_],
    ["Free-riding in teams (Holmström 1982; Bergstrom 1986; Ali 2018)", N_, N_, Y, N_, N_],
    ["Disclosure in teams (Gershkov & Szentes 2009; Winter 2010)", N_, N_, Y, Y, N_],
    ["This project", Y, Y, Y, Y, Y],
], 0.6, 1.4, SW - 1.2, [6.13, 1.2, 1.2, 1.2, 1.2, 1.2], size=17, row_h=0.6, bold_rows=(7,))
para(s, "No LLM verification paper lets the checker choose its own effort.", 0.6, 6.65, SW - 1.2, 0.5, size=22, color=INK)
notes(s, "Each ingredient of our question has been studied, but separately. LLM judges are known to move toward labels they "
         "are shown. LLM errors are known to be correlated, so stacking verifiers gains less than expected. Economics explains "
         "free-riding in teams, and when team members should see each other's work. And in breast screening, hiding the first "
         "radiologist's decision from the second raised the share of cancers found from 76 to 83 percent. As the table shows, "
         "no prior work we found fully models more than two of these five ingredients, and no LLM verification paper lets the "
         "checker choose its own effort. The interaction is our contribution: once a verdict is shown, the next checker can "
         "save compute by leaning on it, and anchoring and shared blind spots decide what that saving costs.", TTL, "A")

# 4. The model
s = new()
TTL = "We model the pipeline as a Stackelberg game"
title(s, TTL)
bullets(s, [
    "**Designer (leader)** chooses how often checker 2 sees the verdict (ρ), how checkers are graded (α), and how many to use",
    "**Each checker (follower)** chooses its effort τ, how much it reasons, at cost κτ",
    "Shown the verdict, checker 2 mixes it into its report with weight w (anchoring)",
    "Checkers play a Nash equilibrium; the designer picks the design with the best equilibrium",
], 0.6, 1.6, 6.9, 5.4, size=24, gap=16)
para(s, "Checker's loss", 8.0, 1.75, 4.8, 0.45, size=22, color=GRAY, bold=True)
equation(s, r"L_i=\alpha_i\,e_i+(1-\alpha_i)\,e+\kappa_i\tau_i", 8.0, 2.25, size=30)
para(s, "own error, pipeline error, cost of effort", 8.0, 2.95, 4.9, 0.45, size=20, color=GRAY)
para(s, "Designer's loss", 8.0, 3.85, 4.8, 0.45, size=22, color=GRAY, bold=True)
equation(s, r"W=e+\lambda\,\Sigma_i\,\kappa_i\tau_i", 8.0, 4.35, size=30)
para(s, "λ: price of compute relative to errors", 8.0, 5.25, 4.9, 0.45, size=20, color=GRAY)
para(s, "All checkers share a blind spot of size c that no effort removes.", 8.0, 6.0, 4.9, 1.0, size=20, color=GRAY)
notes(s, "Here is the game. The designer is the leader. It chooses how often checker 2 sees the verdict, rho; how each checker "
         "is graded, alpha, which mixes the checker's own error with the pipeline's error; and how many checkers to use. Each "
         "checker is a follower and chooses its effort tau, which stands for reasoning compute, at cost kappa times tau. Each "
         "checker reads the truth with noise. Effort shrinks its private noise, but there is a shared blind spot, c, that no "
         "effort removes. When checker 2 is shown the verdict, its report puts weight w on it: w measures anchoring. A "
         "checker's loss is its graded error plus its effort cost. The designer's loss is the pipeline's error plus lambda "
         "times total compute, where lambda is the price of compute relative to errors. We solve the checkers' Nash "
         "equilibrium for every design, and the designer picks the best one: a Stackelberg equilibrium. With many checkers "
         "in a row, we solve by backward induction.", TTL, "A")

# 5. Crowd-out and its accuracy cost (F1)
fig_wide("Showing the verdict makes checker 2 think less", "F1_crowdout.png", [
    "Lost effort raises the pipeline's error, even for a **rational** checker 2 (Result 3)",
    "At w = 0.8, always showing cuts checker 2's effort by **80%**",
], eq=r"\tau_2^*=\sqrt{\frac{1-\rho\,w\,(2-w)}{\kappa_2}}", eq_size=24, max_h=4.45, text_size=21, speaker="B",
    note="Our first result is the crowd-out law, the equation at the bottom left. In panel (a), checker 2's equilibrium "
         "effort falls as the verdict is shown more often, and it falls faster the more checker 2 anchors. With w equal to "
         "0.8 and the verdict always shown, its effort drops by 80 percent. The shown verdict acts like a public good: part "
         "of the answer comes for free, so checker 2 buys less of its own. Panel (b) is Result 3: showing raises the "
         "pipeline's error, even for a rational checker that weighs the verdict perfectly. The dotted lines hold effort "
         "fixed; the gap to the solid lines is the lost effort. So the accuracy cost does not come only from copying; it "
         "comes from thinking less.")

# 6. Deference law (F26 b)
fig_side("The costlier checking is, the more checker 2 defers", "F26b.png", [
    "Rational checker 2, always shown: its best trust in the verdict",
    "Lines: theory. Dots: RL agents learning trust and effort: 0.50, 0.70, 0.86 vs 0.50, 0.71, 0.87",
    "At equal cost they learn to **rubber-stamp**: trust near 1, effort near 0",
], eq=r"w^*=\min\left(1,\ \sqrt{\kappa_2/\kappa_1}\right)", speaker="B",
    note="The second law says how much a rational checker should trust the shown verdict. If checker 2 always sees it, its "
         "best weight is the square root of its own checking cost over checker 1's, capped at one. Costlier checking means "
         "more deference. The lines are the theory; the dots are reinforcement learners that learn both effort and trust "
         "from sampled rewards. They recover the law: 0.50, 0.70 and 0.86 against 0.50, 0.71 and 0.87. And once checking "
         "costs as much as checker 1's, they learn to rubber-stamp: trust near one, effort near zero. Later we test this law "
         "on real LLMs, using solution length as the cost of checking.")

# 7. The designer (F2)
fig_wide("The best disclosure depends on the price of compute", "F2_designer.png", [
    "Rational checker 2: **hide** if an error costs more than 4 units of checking (λ ≤ 1/4); **always show** if λ ≥ 1",
    "In between, show it part of the time: this alone buys exactly the first-best amount of checking",
], max_h=4.45, text_size=21, speaker="B",
    note="Now the designer's problem, Result 4. Panel (a) shows the designer's loss against disclosure for five compute "
         "prices; the dots mark the best disclosure. Panel (b) shows that the best disclosure rises with the price of "
         "compute. For a rational checker it has a closed form. If an error costs more than four units of checking, that is "
         "lambda at most one quarter, hide the verdict, because hiding buys two full checks. If compute is expensive, lambda "
         "at least one, always show it. In between, show it part of the time; this lets the designer buy exactly the "
         "first-best amount of checking. So disclosure works like a dial on how much checking you buy. At our baseline the "
         "equilibrium is only 2.5 percent worse than the first best.")

# 8. Panel vs chain (F26 f)
fig_side("With many checkers, structure beats size", "F26f.png", [
    "**Blind panel**: a potential game; checking grows with N when each checker is graded on its own verdict",
    "A grading weight α* buys exactly the first-best amount",
    "**Visible chain** (squares): one checker's worth at any length; only the last checker works",
    "Anchored chains have an error floor that two blind checkers already beat",
], text_size=21, speaker="B",
    note="With N checkers there are two structures. In a blind panel nobody sees anyone else. It is a weighted potential "
         "game with one equilibrium, and total checking grows with N when each checker is graded partly on its own "
         "verdict, the green line. Under a pure team reward, the blue line, the panel buys only one checker's worth. A "
         "closed-form grading weight, alpha star, buys exactly the first best. In a visible chain, which we solve by "
         "backward induction, the last checker tops the total up to one checker's worth, so everyone before it checks only "
         "as much as its own grade requires. The squares show it: one checker's worth at any length. Adding stages adds "
         "cost, not scrutiny. With anchoring, a chain also has an accuracy floor that two blind checkers already beat. The "
         "dots are learners, within one percent of the theory.")

# 9. Learning agents (F6)
fig_wide("Learning agents find these equilibria", "F6_learning.png", [
    "RL learners: 0.799 vs 0.791 predicted · all 7 ablation studies within a few % · paying marginal contributions restores the first best (1.421 vs 1.414)",
], max_h=5.0, text_size=19, speaker="B",
    note="Do agents actually find these equilibria? We used four learning rules. In panel (a), best responses, gradient play "
         "and log-linear learning all converge to the unique equilibrium, the star. In (b), independent reinforcement "
         "learners, which see only sampled rewards, reach the predicted efforts, the dotted lines; at the baseline they "
         "settle at 0.799 against the predicted 0.791. In (c), when checker 2 also learns how much to trust the verdict at "
         "equal costs, it learns to rubber-stamp: trust 0.99, effort 0.01. The fix comes from utility design: pay each "
         "checker its marginal contribution to accuracy, divided by lambda. Then the designer's loss becomes the potential "
         "of the game, and the learners reach the first-best total effort, 1.421 against 1.414. Across seven ablation "
         "studies the learners stay within a few percent of the theory.")

# 10. Experiments setup
s = new()
TTL = "We then tested the predictions on real LLM checkers"
title(s, TTL)
bullets(s, [
    "**Qwen3-8B** with reasoning on or off: same weights, only how much it thinks changes; **DeepSeek-R1-8B** as a second model",
    "Hard math solutions with hidden flaws (ProcessBench), olympiad problems, and 164 code functions",
    "Every item judged blind, shown “CORRECT”, and shown “INCORRECT”: a paired, causal design",
    "**Harmful flip**: right when blind, then switches to a wrong shown verdict.  **Effort**: tokens",
    "Final round **pre-registered**: 14 predictions, every test reported",
    "Shared blind spots are real: 8 public LLM judges on 50,000 solutions are worth only **1.95** independent ones",
], 0.6, 1.6, SW - 1.2, 5.5, size=22, gap=14)
notes(s, "Next we tested the predictions on real LLM checkers. Our main model is Qwen3-8B, where one switch turns "
         "step-by-step reasoning on or off with the same weights, so only how much the model thinks changes. The items are "
         "hard math solutions with hidden flaws, olympiad problems and code functions. Every item is judged blind, shown "
         "CORRECT, and shown INCORRECT, so what is shown does not depend on the truth: the effect is causal, and every "
         "comparison is paired within an item. The key outcome is the harmful flip: the checker was right when blind, then "
         "switches to a wrong shown verdict. Effort is measured in tokens. The final round was pre-registered. And shared "
         "blind spots are real: eight public LLM judges on 50,000 solutions are worth only 1.95 independent ones.", TTL, "C")

# 11. Regime (F14 a)
fig_wide("One switch decides it: reasoning checkers audit, others copy", "F14a_flips.png", [
    "**Reasoning on**: 4% harmful flips.  **Reasoning off**: 29% overall, 58% on olympiad solutions; reruns (black ticks) change 4–11%",
    "Reasoning off copies more on longer solutions (odds ×2.3 per doubling); on new sets (†) it predicted 45%, we saw 40%",
], max_h=4.5, text_size=20, speaker="C",
    note="This is our main empirical finding. Blue is reasoning on, orange is reasoning off, and the item sets are ordered by "
         "solution length. With reasoning on, the model audits: it abandons a correct verdict for a wrong shown one in 4 "
         "percent of trials. With reasoning off, the same weights copy: 29 percent overall, and 58 percent on olympiad "
         "solutions. The black ticks are plain reruns of the blind prompt, so this is not noise. Copying also grows with "
         "length, as the deference law predicts, because longer solutions cost more to check: each doubling of length "
         "multiplies the odds of a harmful flip by 2.3. We fitted that law, then collected new sets, marked with a dagger. "
         "It predicted 45 percent and we saw 40. Length was not manipulated, so this part is supporting evidence, not proof.")

# 12. Disagreement tax (F14 b)
fig_wide("When contradicted, a reasoning checker thinks longer", "F14b_tax.png", [
    "**Reasoning on**: 1.4–1.7× more reasoning when the shown verdict disagrees: it pays to audit",
    "**Reasoning off**: down to 0.4–0.7× on long material: it shortcuts by copying",
], max_h=4.35, text_size=21, speaker="C",
    note="The token counts tell the same story in terms of effort. This is reasoning length when the shown verdict "
         "contradicts the checker's own blind verdict, relative to blind. With reasoning on, it reasons 1.4 to 1.7 times "
         "longer: it pays a disagreement tax to audit. With reasoning off, on long material it writes less, 0.4 to 0.7 "
         "times its blind length: it shortcuts by copying. A note that someone checked the item, without the verdict, changes reasoning by "
         "only 0.92 to 1.03 times, so the extra cost comes from the disagreement itself.")

# 13. Rationale (F22)
fig_wide("A correct rationale helps; a bare verdict does little", "F22_rationale.png", [
    "Pointer to the true wrong step: **86%** of hidden flaws caught vs 68% for a bare verdict (same items), with 21% less reasoning",
    "A pointer to a valid step (decoy) erases the gain. Theory (Result 10): a rationale must make checking ~2.9× more efficient",
], max_h=4.45, text_size=20, speaker="C",
    note="Result 10 says a bare verdict substitutes for checking, and a rationale beats hiding only if it makes checking "
         "much more efficient. We tested what is shown, with reasoning on, pre-registered. A bare INCORRECT barely helps: "
         "68 percent of hidden flaws caught, against 60 blind. Adding a pointer to the true first wrong step raises it to 86 "
         "percent on the same items, with 21 percent less reasoning. A decoy pointer to a valid step erases the gain. So "
         "content matters: a specific, correct rationale is a complement; a bare verdict is a substitute.")

# 14. Role statements
fig_side("Telling a checker it is the last reviewer cuts copying", "rolecue.png", [
    "Pre-registered, reasoning off, 80 fresh hard items: all three predictions hold",
    "“Last reviewer”: copying **46% → 25%**, harmful flips 36% → 14%",
    "Expecting a later reviewer: no effect on hard math; on code, more copying",
    "Worth it when the first stage is right less than ~79% of the time",
], text_size=21, box_w=6.4, box_h=5.4, speaker="C",
    note="Result 7 predicts that a checker who expects someone after it will leave the work to them. On hard math, telling "
         "the checker that another reviewer comes after it changed nothing measurable: a pre-registered null. But any role "
         "statement seemed to reduce copying, so we pre-registered a fresh test on 80 new items. Telling a non-reasoning "
         "checker that it is the last reviewer cut copying of wrong verdicts from 46 to 25 percent, and harmful flips from "
         "36 to 14 percent. The cost: when the shown verdict is right, accuracy dipped from 93 to 88 percent, not "
         "significant. So it pays off when the first stage is right less than about 79 percent of the time.")

# 15. Scorecard
s = new()
TTL = "Scorecard of the 14 pre-registered predictions"
title(s, TTL)
stat_rows(s, [
    ("7 hold", "price cuts effort (H5); second model audits (H8); rationale (H9, H10); role statements (H12–H14)"),
    ("2 direction only", "a price raises copying slightly (H6); a pointed false alarm (H11)"),
    ("1 opposite", "a price made disagreements cost more, not less (H7)"),
    ("4 not supported", "anticipating a later reviewer, on hard math (H1–H4)"),
], 0.6, 1.65, num_w=4.0, text_w=7.9, row_h=1.2, num_size=36, text_size=24)
para(s, "All deviations from the plan are reported in the paper.", 0.6, 6.55, SW - 1.2, 0.5, size=22, color=GRAY)
notes(s, "Here is the honest scorecard of all fourteen pre-registered predictions. Seven hold. Two hold in direction only. "
         "One went the opposite way: a price on reasoning cut routine checking more than the work of resolving a "
         "disagreement, so disagreements became relatively more expensive. And the four anticipation predictions on hard "
         "math are not supported. Every deviation from the plan is reported in the paper.", TTL, "C")

# 16. Takeaways
s = new()
TTL = "What should a pipeline designer do?"
title(s, TTL)
tb, tf = textbox(s, 0.6, 1.7, SW - 1.2, 5.4, "Body")
for i, it in enumerate([
    "Expect a shown verdict to **replace** checking, not add to it",
    "Before deciding, **measure the regime**: a reasoning checker audits, a non-reasoning one copies",
    "Prefer a **blind panel** graded on own verdicts over a longer visible chain",
    "Use the levers: **when** to show (price of compute), **how** to grade, and **what** to show (a rationale, a role statement)",
]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(22)
    add_runs(p, it, 26)
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(0.5)))); pPr.set("indent", str(-int(Inches(0.5))))
    buClr = etree.SubElement(pPr, qn("a:buClr")); etree.SubElement(buClr, qn("a:srgbClr")).set("val", NAVY)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "+mj-lt")
    etree.SubElement(pPr, qn("a:buAutoNum")).set("type", "arabicPeriod")
para(s, "On hard math with a reasoning checker, hiding and accepting only if both accept caught 80% of hidden flaws vs 61% when shown.",
     0.6, 6.15, SW - 1.2, 0.9, size=22, color=GRAY)
notes(s, "So what should a pipeline designer do? First, expect a shown verdict to replace checking, not add to it. Second, "
         "measure the regime before deciding: a reasoning checker audits, a non-reasoning one copies. A small randomized "
         "test of 40 to 80 labelled items, judged blind and with both verdicts shown, tells them apart, and our tool does "
         "this. Third, prefer a blind panel graded partly on its own verdicts over a longer visible chain. Fourth, use the "
         "levers: when to show, set by the price of compute; how to grade; and what to show, such as a specific rationale "
         "or a role statement. In our pipeline test with a reasoning checker, hiding and accepting only if both accept "
         "caught 80 percent of hidden flaws, against 61 percent when shown, at similar accuracy.", TTL, "C")

# 17. Questions
s = new()
para(s, "Thank you", 0.9, 2.2, SW - 1.8, 1.0, size=48, color=NAVY, bold=True)
para(s, "Questions?", 0.9, 3.25, SW - 1.8, 0.8, size=32, color=INK)
para(s, "Code, data, raw LLM outputs and pre-registrations:\ngithub.com/hamidali-khan/MAS_Project", 0.9, 4.6, SW - 1.8, 1.2, size=24, color=GRAY)
notes(s, "Thank you. We are happy to take questions; we have backup slides for every proof, ablation and experiment.",
      "Thank you / Questions", "C")

# =====================================================================
# SUPPLEMENTARY SLIDES FOR Q&A (notes = what to say if asked)
# =====================================================================
_section["backup"] = True
s = new()
para(s, "Supplementary slides", 0.9, 2.6, SW - 1.8, 1.0, size=44, color=NAVY, bold=True)
para(s, "Related work, theory details, simulations, and each experiment", 0.9, 3.6, SW - 1.8, 0.7, size=26, color=INK)
notes(s, "Backup slides for the question session.", "Supplementary slides")

table_slide("Related work (1 of 3): LLM judges and their errors", [
    ["Paper", "What it found", "What we take"],
    ["Kapetanovic et al. 2026", "An earlier score in the prompt pulls ratings toward it in 7 of 8 judge models; no prompt fix works everywhere", "the anchoring weight w"],
    ["Shu 2026", "Showing peers' labels raised a 7-judge panel's unanimity from 39.5% to 95.2%; accuracy moved < 1 point", "agreement after disclosure is not independent checking"],
    ["Kim et al. 2025", "Errors of 350+ LLMs are correlated, more so for more accurate models", "the shared blind spot c"],
    ["Goel et al. 2025", "Model mistakes become more similar as capability rises", "c may grow as checkers improve"],
    ["Han 2026", "Correlated errors make serial verifier cascades fail polynomially, not exponentially", "structure beats size (Results 7–9)"],
    ["Saad-Falcon et al. 2025 (Weaver)", "Verdicts of 8 LLM judges on 50,000 MATH-500 solutions", "our real-judge data"],
    ["Zheng et al. 2025 (ProcessBench)", "Expert labels of the first wrong step in math solutions", "our hard items; the true pointer in E4"],
], [3.3, 5.6, 3.23], "If asked how we differ: these papers measure anchoring or error overlap, but none lets the checker choose its "
   "effort or lets a designer choose what is shown.", size=16, row_h=0.66, center_from=9)

table_slide("Related work (2 of 3): effort, disclosure and human checkers", [
    ["Paper", "What it found", "What we take"],
    ["Holmström 1982", "When a team's output is shared, members free-ride; a principal must change the rewards", "our grading weight α plays the principal"],
    ["Bergstrom, Blume & Varian 1986", "Equilibrium of voluntary contributions to a public good", "how we solve the blind panel (Result 6)"],
    ["Ali 2018", "Later players free-ride on public history when information is costly", "the Bayesian limit of checker 2"],
    ["Winter 2010", "The value of transparency depends on whether efforts are complements or substitutes", "checking efforts are substitutes"],
    ["Gershkov & Szentes 2009", "Ask committee members one at a time, without showing earlier reports", "supports hiding; we add anchoring, c and a compute price"],
    ["Klompenhouwer et al. 2015", "Blinding the second radiologist raised cancers found from 76% to 83%", "human evidence; it cannot separate deference from effort"],
], [3.3, 5.6, 3.23], "Our model separates two channels the screening study cannot: deference (w) and lower effort (tau).",
    size=16, row_h=0.72, center_from=9)

table_slide("Related work (3 of 3): multi-agent design", [
    ["Paper", "What it found", "What we take"],
    ["Donahue, Gollapudi & Kollias 2024 (baseline)", "With anchoring, a human choosing from an algorithm's shortlist does worse than the algorithm alone", "our baseline: we add effort, c, N stages and a designer"],
    ["Liang et al. 2025", "A reward design makes effort the unique subgame-perfect equilibrium in an LLM public-goods chain", "closest precedent: we show visibility creates free-riding and optimise disclosure"],
    ["Zhang et al. 2025", "A “lazy agent” emerges in two-agent LLM reinforcement learning", "our learners match the game's equilibrium, not an optimiser artefact"],
    ["Marden & Wierman 2013", "Utility design for distributed allocation via potential games", "paying marginal contributions"],
    ["Monderer & Shapley 1996", "Potential games", "the blind panel is a weighted potential game"],
], [3.6, 5.3, 3.23], "Donahue et al. is our baseline model: two stages with anchoring.", size=16, row_h=0.8, center_from=9)

eq_slide("Signals and the two error formulas", [
    r"X_i=Y+u+\varepsilon_i,\qquad \mathrm{Var}(u)=c,\quad \mathrm{Var}(\varepsilon_i)=1/\tau_i",
    r"m_2=(1-w)\,X_2+w\,m_1",
    r"e_{\mathrm{shown}}=c+\dfrac{(1-w)^2}{\tau_2}+\dfrac{w^2}{\tau_1},\qquad e_{\mathrm{blind}}=c+\dfrac{1}{\tau_1+\tau_2}",
], [
    "u is the blind spot shared by all checkers; effort only shrinks each checker's own noise ε",
    "Hidden, the pipeline pools both readings by precision; shown, checker 2's report is the output",
    "Baseline (ρ = 0.5, w = 0.5, c = 0.3): error 0.866 when shown, 0.858 when blind, 0.862 overall",
], "Each checker reads a noisy signal of the truth Y. The shared blind spot u has variance c and no effort removes it. "
   "Effort is the precision of the private noise. When checker 2 is shown the verdict its report is a mix with weight w.")

eq_slide("Result 1: one equilibrium, and learning reaches it", [
    r"L_i=f_i(\tau_i)+b_i/T+g_i(\tau_{-i}),\qquad \Phi(\tau)=\sum_i f_i(\tau_i)/b_i+1/T",
], [
    "Every loss is own-effort terms plus a stake bᵢ in the common term 1/T: a weighted potential game",
    "Φ is strictly convex, so its unique minimum is the unique equilibrium",
    "Sequential best responses and small-step gradient play converge; log-linear learning concentrates on it",
    "Exceptions: equal costs and no own-effort term (e.g. a team reward with the verdict hidden): every split of one total",
    "If some bᵢ = 0, that checker has a dominant strategy",
], "Existence and uniqueness come from the potential. The exceptions give a continuum of equilibria with the same total and the same W, "
   "so the price of anarchy is still well defined.")

eq_slide("Result 3: showing costs accuracy, even for a rational checker", [
    r"e_{\mathrm{shown}}-e_{\mathrm{blind}}=D\,(w-w^{\circ})^2\geq 0,\qquad w^{\circ}=\dfrac{\tau_1}{\tau_1+\tau_2},\quad D=\dfrac{1}{\tau_1}+\dfrac{1}{\tau_2}",
], [
    "Three parts: wrong weighting of the verdict, copying noise, and lost effort",
    "A rational checker removes the first two, but not the third",
    "With equal costs its excess error doubles at full disclosure: √κ/2 → √κ",
], "Completing the square shows that at fixed efforts a fixed weight is never better than Bayesian pooling. On top of that, effort "
   "falls with disclosure, and that part remains even for a rational checker.")

eq_slide("Result 4: the designer's best disclosure", [
    r"\rho^*=0\quad \mathrm{if}\ \lambda\leq 1/4,\qquad \rho^*=1\quad \mathrm{if}\ \lambda\geq 1",
    r"\rho^*=\dfrac{1-s^2}{1-\lambda s^2},\quad s=\dfrac{1}{\sqrt{\lambda}}-1\quad \mathrm{in\ between}",
], [
    "W = c + 1/T + λκT is smallest at T° = 1/√(λκ); disclosure moves T from 2/√κ (hidden) to 1/√κ (shown)",
    "Baseline: W = 1.758 vs first best 1.714, price of anarchy 1.025",
    "Best ρ* = 0.69 with anchoring w = 0.5; 0.906 with a rational checker (reaches the first best)",
], "The designer only cares about total precision for a rational checker. Disclosure moves the equilibrium total continuously, so in the "
   "middle band the designer can hit the first best exactly.", eq_size=28)

fig_side("Result 5: grading can reverse the effect", "F26c.png", [
    "Team reward, verdict hidden: the costlier checker 2 does nothing (a “lazy agent”)",
    "Shown, an anchoring checker 2 owns part of the output and checks (1 − w)/√κ₂",
    "Learned (κ₂ = 1.5): own-verdict grading 0.822 → 0.407; team reward 0.007 → 0.405 (theory 0 → 0.408)",
    "So “showing causes free-riding” holds only under some reward schemes",
], text_size=21, note="Whether disclosure lowers or raises effort depends on how checkers are graded, which is itself a design "
                      "choice. A rational checker 2 under a team reward stays idle at every rho.")

eq_slide("Results 6–8: blind panels and visible chains", [
    r"T^*=\dfrac{\sqrt{N^2\alpha+1-\alpha}}{\sqrt{\kappa}},\qquad \alpha^*=\dfrac{1/\lambda-1}{N^2-1}",
], [
    "Panel efforts are strategic substitutes; under a team reward each unit from others replaces one of yours",
    "Chain, by backward induction: the last checker tops up to 1/√κ; earlier ones check only √(αₖ/κ)",
    "Learned totals: panel 2.003, 3.006, 5.005 (own grading, N = 2, 3, 5); chain 0.996–1.006 in all six settings",
    "Five-checker panel with α* = 0.042: 1.420 against the first best 1.414",
], "The blind panel is the private provision of a public good. The chain total is one checker's worth for every length and grading, "
   "so no visible chain reaches the first best when lambda < 1.")

eq_slide("Result 9: anchored chains have an accuracy floor", [
    r"v_k=(1-w)\sqrt{\kappa}+w^2\,v_{k-1},\qquad v_k\ \downarrow\ \dfrac{\sqrt{\kappa}}{1+w}",
    r"v_N\ \geq\ \sqrt{\kappa}\,\dfrac{N+1}{2N}\ >\ \dfrac{\sqrt{\kappa}}{2}",
], [
    "Each anchored checker inherits w² of the error of the report it is shown",
    "Two blind checkers already reach √κ/2, so no number of anchored visible checkers matches them",
    "The bound holds for any pattern of anchoring weights and is tight",
], "Each anchored checker after the first checks (1 - w)/sqrt(kappa). The excess error converges from above to sqrt(kappa)/(1+w).")

eq_slide("Result 10: when a rationale beats hiding", [
    r"\theta^*(w)=\left(\dfrac{1-w}{1/2-w^2}\right)^2-1,\qquad \min_w\theta^*=1.914\ \ \mathrm{at}\ \ w=1-1/\sqrt{2}",
], [
    "A rationale raises checker 2's precision per unit of effort by (1 + θ); θ = 0 for a bare verdict",
    "Showing beats hiding on both error and compute only if w < 1/√2 and θ > θ*(w)",
    "So a rationale must make checking about 2.9× more efficient; a bare verdict is always a substitute",
    "E4 tested the direction: a true pointer raised detection and cut reasoning",
], "Showing always saves compute, but the output keeps w squared of checker 1's noise, so accuracy needs a large efficiency gain.")

eq_slide("Result 11: unequal costs, and verdicts without visible effort", [], [
    "(a) Any visible chain: total checking ≤ 1/√κₖ for the last working checker k, so no chain reaches the first best when λ < 1",
    "(b) Team reward, costs (1, 2): the chain buys 0.707 and the panel 1",
    "(c) If later checkers cannot see how much checking a verdict contains, total is still 1/√κ",
    "(c) means position changes who checks, not how much in total",
], "These relax the equal-cost and visible-effort assumptions of the chain result.", items_y=1.75, text_size=24)

fig_wide("Ablations A1–A3: disclosure, cost of checking, grading", "F26_row1.png", [
    "Lines: equilibrium. Dots: independent reinforcement learners (mean ± s.d., 3 seeds)",
    "A1: within 0.01 in all 15 settings · A2: the deference law · A3: grading decides the sign of the effect (κ₂ = 1.5)",
], max_h=4.5, text_size=20, note="Each study varies the listed parameters and keeps the rest of the baseline fixed. In every "
                                 "study the learners move in the predicted direction and settle close to the equilibrium.")

fig_wide("Ablations A4–A6: blind spot, compute price, N checkers", "F26_row2.png", [
    "A4: a second blind checker adds 4.7 points at c = 0 but 1.9 at c = 1 · A5: learned ρ* follows Result 4",
    "A6: panel totals follow T* (5 seeds); a visible chain (squares) stays at one checker's worth",
], max_h=4.5, text_size=20, note="A4 shows that hiding buys independent effort, not independent errors. A5 gaps come from the "
                                 "0.05 disclosure grid and the flat loss near its minimum.")

table_slide("Ablation studies A1–A7 in numbers", [
    ["Study", "What we vary", "Learned (theory)"],
    ["A1 disclosure", "ρ from 0 to 1; w = 0.2, 0.5, 0.8", "effort within 0.01 in all 15 settings; at w = 0.8, full disclosure cuts it 80%"],
    ["A2 cost of checking", "κ₂/κ₁ from 0.25 to 1.5", "trust 0.50, 0.70, 0.86 (0.50, 0.71, 0.87); equal cost: trust 0.97, effort 0.03"],
    ["A3 grading", "team reward vs own grade", "showing raises effort under a team reward (0.007 → 0.405)"],
    ["A4 shared blind spot", "c from 0 to 1", "a second blind checker adds 4.7 points at c = 0, 1.9 at c = 1"],
    ["A5 price of compute", "λ from 0.15 to 1.5", "ρ* = 0, 0.60, 0.90, 0.95, 1 (0, 0.63, 0.91, 0.99, 1)"],
    ["A6 number of checkers", "N = 2, 3, 5; panel or chain", "panel grows with N; chain stays at 1 (0.996–1.006)"],
    ["A7 learning settings", "batch size, exploration", "every setting within about 4% of the equilibrium"],
], [3.0, 3.6, 5.53], "Every ablation moves in the predicted direction and settles within a few percent of the equilibrium.",
    size=18, row_h=0.68)

fig_wide("Real LLM judges share blind spots", "F9_judges.png", [
    "8 judges, 50,000 MATH-500 solutions (Weaver): when one is wrong, another is wrong 54% of the time (3.3× independence)",
    "8 judges are worth **1.95** independent ones; Shapley gives 64% of the panel value to the two reasoning judges",
], max_h=4.55, text_size=20, note="This is the shared blind spot c in real data. The cooperative game values a panel by its "
                                  "balanced accuracy; the best panel stops improving at three judges, and the Shapley values "
                                  "show the two R1-distilled reasoning judges carry most of the value.")

fig_side("The length law: copying grows with the cost of checking", "length_law.png", [
    "Reasoning off: each doubling of length multiplies the odds of a harmful flip by 2.3 (p = 10⁻⁷)",
    "Plain reruns change a right verdict only 4–11%, with no trend in length",
    "New sets (hollow): predicted 45%, observed 40% (CI 31–51%); 29% if length did not matter (one-sided p = 0.02)",
    "Caveat: length was not manipulated and is tied to the source (within one source, p = 0.053)",
], text_size=20, box_w=6.4, box_h=5.4,
    note="Logistic regression with item-clustered errors. The new sets were 80 visible-flaw competition and 40 Omni-MATH "
         "hidden-flaw solutions. With reasoning on, the new Omni-MATH set showed 15 percent harmful flips (4 of 26).")

eq_slide("Measuring a checker's regime: two numbers per checker", [], [
    "A drift-diffusion model, with reasoning length as response time, gives an **anchoring** score (how far the shown verdict moves the starting belief) and an **auditing** score (extra evidence needed to overturn it)",
    "Anchoring 0.10–0.22 on code and MATH and 0.59 on olympiad solutions with reasoning off; 0.00–0.09 with reasoning on: w ≈ 0 for a reasoning checker",
    "Held-out items: an auditing model predicts best with reasoning on; a sometimes-copying model with reasoning off on MATH",
    "In practice: 40–80 labelled items, blind and with both verdicts shown; ~30 trials per cell (±17 points) tells an auditor (~4%) from a copier (~30%)",
    "tools/regime_test.py turns the test into the two scores and a disclosure recommendation",
], "On olympiad items no model beat plain averages, so we report that honestly.", items_y=1.7, text_size=21)

s = new()
TTL = "Pipelines compared (Qwen3-8B, 160 hard math items)"
title(s, TTL)
table(s, [
    ["Pipeline", "Checker 2 reasons", "Checker 2 does not reason"],
    ["", "accuracy / flaws caught / tokens", "accuracy / flaws caught / tokens"],
    ["First stage alone", "80.0% / 66% / 253", "80.5% / 72% / 271"],
    ["Hide; checker 2 decides", "80.7% / 55% / 1913", "76.0% / 70% / 565"],
    ["Hide; accept only if both accept", "85.9% / 80% / 1913", "78.6% / 77% / 565"],
    ["Show the first verdict", "83.7% / 61% / 1973", "80.5% / 69% / 413"],
], 0.6, 1.7, SW - 1.2, [4.6, 3.75, 3.78], size=20, row_h=0.72, bold_cells={(4, 1)})
para(s, "With a reasoning checker, hiding and requiring both to accept catches the most hidden flaws at similar accuracy and 3% less compute.",
     0.6, 6.25, SW - 1.2, 0.9, size=22, color=GRAY)
notes(s, "This is the direct answer to the title for a reasoning checker on hard math. Not pre-registered; n = 135 to 154 "
         "items per pipeline after excluding truncated runs.", TTL)

eq_slide("Price on reasoning (E2, pre-registered)", [], [
    "Prompt adds: “Your reasoning is billed per token. Spend only as much reasoning as you need.”",
    "H5 holds: blind reasoning −28% (math), −16% (code), no loss of blind accuracy",
    "H6 direction only: harmful flips 4% → 6% (math), 3% → 6% (code), not significant",
    "H7 opposite: the disagreement tax rose 20%, because the price cut routine checking more",
    "A price lowers a reasoning checker's effort but does not make it defer",
], "Reasoning on, 80 hard math items and 80 code functions, paired with unpriced runs.", items_y=1.75, text_size=24)

eq_slide("Anticipation (E1): no effect on hard math", [], [
    "Hard math, pre-registered: no measurable effect (H1–H4 not supported)",
    "Reasoning on: blind length 0.98× (CI 0.89–1.08); harmful flips 4% vs 8%",
    "Reasoning off: follows a wrong verdict 39% vs 36% (p = 0.75)",
    "Code review, planned extension: follows a wrong verdict 37% vs 23% (p = 0.003)",
    "Prompts change what a checker is told, not what it is paid: a clean test of Result 7 needs trained checkers",
], "The null on hard math rules out a cut of more than about 11 percent in reasoning.", items_y=1.75, text_size=24)

eq_slide("Second model (E3) and the role statement's trade-off", [], [
    "DeepSeek-R1-8B, 10,240-token limit (registered 16,384 did not fit our 8 GB GPU)",
    "22 of 40 items finished in all displays: 1 harmful flip in 21 trials, 1.79× more reasoning when contradicted (H8 holds; easier items)",
    "“Last reviewer” statement: +20.3 points when the shown verdict is wrong, −5.3 (n.s.) when it is right",
    "Break-even: (1 − q)·20.3 = q·5.3 gives q* ≈ 0.79; worth using when the first stage is right less often than that",
], "Both are reported with their caveats in the paper.", items_y=1.75, text_size=24)

table_slide("How the evidence fits together", [
    ["Result", "Simulation", "Real LLMs"],
    ["1: one equilibrium, learnable", "all four rules converge", "–"],
    ["2: crowd-out and deference laws", "A1: 15/15 within 0.01; A2: 0.700 vs 0.707", "reasoning off: flips rise with length (×2.3 per doubling); new items 40% vs 45%"],
    ["3: showing costs accuracy", "A1: error rises with ρ", "mixed: hiding catches more hidden flaws (80% vs 61%), similar accuracy"],
    ["4, 5: best disclosure; grading", "A5: 0.90 vs 0.906; A3: both signs", "–"],
    ["6–8: panel vs chain", "A6: within 1%; chain stays at 1", "8 judges worth 1.95; best panel stops at 3"],
    ["7, 11(c): anticipation", "A6: middle stages idle", "no effect on hard math; on code, not-last copies more (37% vs 23%)"],
    ["10: rationale vs verdict", "–", "true pointer 68% → 86% with 0.79× reasoning; decoy removes the gain"],
], [3.5, 3.7, 4.93], "Results 4 and 5 have no LLM test: we change prompts, not prices or rewards. That is the clearest "
   "next step (RL-trained checkers).", size=16, row_h=0.66, center_from=9)

table_slide("Scenarios: what happens, and what to do", [
    ["Scenario", "What happens", "What to do"],
    ["Reasoning checker, verdict shown", "audits: 4% harmful flips, 1.4–1.7× reasoning when contradicted", "hide; accept only if both blind checks accept"],
    ["Non-reasoning checker, long material", "copies: up to 58% harmful flips", "don't count it as independent; turn reasoning on or keep it blind"],
    ["Checker must see the verdict", "“last reviewer” sentence: copying 46% → 25%", "use it if the first stage is right < 79% of the time"],
    ["First checker's reasoning can be forwarded", "true pointer: 68% → 86% caught; a wrong pointer: no gain", "forward a specific rationale if its alarms are usually right"],
    ["Checkers told to save tokens", "16–28% less blind reasoning, no measurable accuracy loss", "a token budget is a reasonable saving"],
    ["More stages in a visible chain", "theory: still one checker's worth; LLMs: mixed", "add blind checkers with a private stake instead"],
    ["Panel of LLM judges", "8 judges worth 1.95; gains stop at 3", "about three diverse judges; prune by Shapley share"],
], [3.5, 4.5, 4.13], "If asked for one recommendation: measure the regime first, then use this table.", size=15, row_h=0.62,
    center_from=9)

eq_slide("Limitations and next steps", [], [
    "Most LLM evidence comes from one 8B open-weight model; frontier models are untested",
    "We change what a checker is told, not what it is paid; a null for a prompt does not refute the theory for trained checkers",
    "The first stage is a fixed sentence, and tokens measure effort only indirectly",
    "Continuous scores, quadratic loss, linear costs; some cells have tens of trials",
    "Next: frontier models, real first-stage outputs, RL-trained checkers, unequal-cost chains and binary verdicts, a larger replication",
], "Six departures from the pre-registered plan are all stated in the paper.", items_y=1.75, text_size=22)

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")


# =====================================================================
# THE SCRIPT DOCUMENT (Markdown + PDF) from the speaker notes
# =====================================================================
QA = [  # likely question -> backup slide title
    ("Where does prior work stop, and what exactly is new?", "Related work (1 of 3): LLM judges and their errors"),
    ("Derive the error formulas / what is u, c, w?", "Signals and the two error formulas"),
    ("Is the equilibrium unique? Why does learning converge?", "Result 1: one equilibrium, and learning reaches it"),
    ("Why does showing cost accuracy even for a rational checker?", "Result 3: showing costs accuracy, even for a rational checker"),
    ("Where does the formula for the best disclosure come from?", "Result 4: the designer's best disclosure"),
    ("Does showing always lower effort?", "Result 5: grading can reverse the effect"),
    ("Panel and chain formulas; what is α*?", "Results 6–8: blind panels and visible chains"),
    ("Why can't a long chain catch up with two blind checkers?", "Result 9: anchored chains have an accuracy floor"),
    ("When is showing a rationale better than hiding?", "Result 10: when a rationale beats hiding"),
    ("What if costs differ, or effort is not visible?", "Result 11: unequal costs, and verdicts without visible effort"),
    ("Show us the ablations", "Ablations A1–A3: disclosure, cost of checking, grading"),
    ("Are shared blind spots real? How did you value judges?", "Real LLM judges share blind spots"),
    ("Is the length effect causal?", "The length law: copying grows with the cost of checking"),
    ("How would a practitioner measure w?", "Measuring a checker's regime: two numbers per checker"),
    ("So should I show or hide? Which pipeline is best?", "Pipelines compared (Qwen3-8B, 160 hard math items)"),
    ("What did the price on reasoning do (H7 reversed)?", "Price on reasoning (E2, pre-registered)"),
    ("Why did anticipation fail on hard math?", "Anticipation (E1): no effect on hard math"),
    ("Does it hold for another model? Where does 79% come from?", "Second model (E3) and the role statement's trade-off"),
    ("Which results were tested on real LLMs?", "How the evidence fits together"),
    ("What should a practitioner do in situation X?", "Scenarios: what happens, and what to do"),
    ("What are the limitations?", "Limitations and next steps"),
]


def words(t):
    return len(t.split())


def mmss(sec):
    sec = int(round(sec / 5.0) * 5)
    return f"{sec // 60}:{sec % 60:02d}"


main = [e for e in SCRIPT if not e["backup"]]
backup = [e for e in SCRIPT if e["backup"]]
total_words = sum(words(e["text"]) for e in main)
by_title = {e["title"]: e["n"] for e in backup}
names = {"A": "Speaker A", "B": "Speaker B", "C": "Speaker C"}

md = ["# Presentation script: Should the Second AI Reviewer See the First One's Verdict?", "",
      "CS-6315 Multi-Agent Systems, Group 08. A 15-minute talk, then 15 minutes of questions.", "",
      f"The script below is also in the speaker notes of each slide (PowerPoint Presenter View). It has {total_words} words: "
      f"about {mmss(total_words / WPM * 60)} at {WPM} words a minute, which leaves room for pauses and slide changes. "
      "Suggested split (reassign freely): Speaker A, slides 1–4 (question, related work, model); Speaker B, slides 5–9 "
      "(theory results and learning); Speaker C, slides 10–17 (LLM experiments and takeaways).", "",
      "## The talk", ""]
cum = 0.0
for e in main:
    sec = words(e["text"]) / WPM * 60
    cum += sec
    who = names.get(e["speaker"], "")
    md += [f"### Slide {e['n']}. {e['title']}", "",
           f"{who} · about {mmss(sec)} · ends at about {mmss(cum)}", "", e["text"], ""]
md += ["## Questions: which backup slide to open", "",
       "| Likely question | Backup slide |", "|---|---|"]
for q, t in QA:
    md.append(f"| {q} | {by_title[t]}. {t} |")
md += ["", "## Backup slides: what to say", ""]
for e in backup[1:]:
    md += [f"**Slide {e['n']}. {e['title']}.** {e['text']}", ""]
md += ["## Numbers to have ready", "",
       "- Rationale (E4): the figure shows 87% caught with the true pointer over all 68 trials; the 86% vs 68% comparison uses "
       "the 65 items run with both displays (McNemar p = 0.004). Blind: 60%. Decoy: 63%.",
       "- Regime: 4% (13 of 294) vs 29% (85 of 289) harmful flips, one-sided Fisher exact p = 5 × 10⁻¹⁷.",
       "- Learning: RL effort 0.799 ± 0.011 vs 0.791; rubber-stamping trust 0.991, effort 0.012 (5 seeds); "
       "marginal-contribution pay 1.421 ± 0.007 vs first best 1.414.",
       "- Baseline: τ₁ = 1, τ₂ = 0.791; W = 1.758 vs first best 1.714 (price of anarchy 1.025).",
       "- Role statement: copying 46% → 25% (McNemar p = 0.0004), harmful flips 36% → 14% (p = 0.0013); break-even q* ≈ 0.79.", ""]
open(SCRIPT_MD, "w", encoding="utf-8").write("\n".join(md))
print("wrote", SCRIPT_MD, total_words, "words in the talk,", mmss(total_words / WPM * 60))


def md_to_html(lines):
    out, in_table = [], False
    for ln in lines:
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if set(ln) <= set("|-"):
                continue
            if not in_table:
                out.append("<table>"); in_table = True
                out.append("<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>"); in_table = False
        t = html.escape(ln)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        if ln.startswith("### "):
            out.append(f"<h3>{t[4:]}</h3>")
        elif ln.startswith("## "):
            out.append(f"<h2>{t[3:]}</h2>")
        elif ln.startswith("# "):
            out.append(f"<h1>{t[2:]}</h1>")
        elif ln.startswith("- "):
            out.append(f"<p class='li'>• {t[2:]}</p>")
        elif ln.strip():
            out.append(f"<p>{t}</p>")
    if in_table:
        out.append("</table>")
    return "\n".join(out)


CSS = """
body { font-family: sans-serif; font-size: 11pt; line-height: 1.4; color: #222; }
h1 { font-size: 17pt; color: #1F3A68; margin-bottom: 4pt; }
h2 { font-size: 14pt; color: #1F3A68; margin-top: 14pt; }
h3 { font-size: 12pt; color: #1F3A68; margin-top: 10pt; margin-bottom: 2pt; }
p { margin-top: 3pt; margin-bottom: 3pt; }
p.li { margin-left: 10pt; }
table { border-collapse: collapse; margin-top: 4pt; }
th, td { border-bottom: 0.5pt solid #bbb; padding: 3pt 5pt; text-align: left; vertical-align: top; font-size: 10pt; }
th { color: #1F3A68; }
"""
try:
    import pymupdf as fitz
    story = fitz.Story(html=md_to_html(md), user_css=CSS)
    writer = fitz.DocumentWriter(SCRIPT_PDF)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (54, 54, -54, -54)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    print("wrote", SCRIPT_PDF)
except Exception as exc:  # the Markdown is the source; the PDF is a convenience
    print("script PDF skipped:", exc)
