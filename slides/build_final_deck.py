"""Build the final presentation: 15-minute main deck plus supplementary Q&A slides.

Usage: python slides/make_slide_figs.py && python slides/build_final_deck.py
Output: slides/Final_Slides_Group08.pptx (export to PDF with PowerPoint; see export_pdf.ps1)
Design: white background, flat navy/orange, large type, no italics, no footers, speaker notes on every slide.
"""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
EQ = os.path.join(FIG, "eq")
os.makedirs(EQ, exist_ok=True)
OUT = os.path.join(HERE, "Final_Slides_Group08.pptx")

NAVY, ORANGE, INK, GRAY, LIGHT = "1F3A68", "D9622B", "222222", "6B7280", "EEF1F5"
FONT = "Calibri"
SW, SH = 13.333, 7.5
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
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        add_runs(p, line, size, color, bold)
    return tb


def title(slide, text, size=34):
    para(slide, text, 0.6, 0.42, SW - 1.2, 1.1, size=size, color=NAVY, bold=True, anchor=MSO_ANCHOR.TOP, name="Title")


def picture(slide, path, x, y, w=None, h=None):
    im = Image.open(path)
    ar = im.height / im.width
    if w is not None and h is None:
        h = w * ar
    elif h is not None and w is None:
        w = h / ar
    elif w is not None and h is not None:  # fit inside the box, keep aspect, centre
        if h / w > ar:
            nh = w * ar; y += (h - nh) / 2; h = nh
        else:
            nw = h / ar; x += (w - nw) / 2; w = nw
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


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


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


def table(slide, data, x, y, w, col_w, size=20, row_h=0.55, bold_cells=()):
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
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            add_runs(p, data[i][j], size, NAVY if i == 0 else INK, bold=(i == 0) or (i, j) in bold_cells)
            # horizontal rules only: thick under header and at bottom, none vertical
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


def new():
    return prs.slides.add_slide(BLANK)


def fig_slide(ttl, fig, items, eq=None, eq_size=30, note="", text_size=22, fig_w=7.6):
    s = new()
    title(s, ttl)
    fx, fy, fw, fh = picture(s, os.path.join(FIG, fig), 0.45, 1.55, w=fig_w)
    tx = 0.45 + fig_w + 0.45
    tw = SW - tx - 0.5
    ty = 1.75
    if eq:
        ew, eh = equation(s, eq, tx, ty, size=eq_size, center_w=tw)
        ty += eh + 0.35
    bullets(s, items, tx, ty, tw, SH - ty - 0.4, size=text_size, gap=12)
    notes(s, note)
    return s


# =====================================================================
# MAIN DECK (about 15 minutes)
# =====================================================================

# 1. Title
s = new()
para(s, "Should the Second AI Reviewer See\nthe First One's Verdict?", 0.9, 1.7, SW - 1.8, 1.9, size=44, color=NAVY, bold=True)
para(s, "A game-theoretic model of multi-step LLM verification", 0.9, 3.65, SW - 1.8, 0.6, size=28, color=INK)
para(s, "Muhammad Farooq, Muhammad Usman Zahid, Hamid Ali Khan", 0.9, 4.85, SW - 1.8, 0.5, size=24, color=INK)
para(s, "CS-6315 Multi-Agent Systems, Group 08", 0.9, 5.4, SW - 1.8, 0.5, size=22, color=GRAY)
notes(s, "Hello, we are Group 08. Our project asks a simple design question about AI pipelines in which one LLM checks "
         "another's work: should the second checker see the first checker's verdict? We answer it with a game-theoretic model, "
         "learning agents, and experiments on real LLMs. (About 20 seconds.)")

# 2. The question
s = new()
title(s, "Many AI pipelines check an answer twice")
y0 = 1.95
bw, bh = 2.35, 1.0
xs = [0.75, 3.85, 6.95, 10.05]
labels = ["Solution", "Checker 1", "Checker 2", "Final verdict"]
for x, lab in zip(xs, labels):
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
notes(s, "AI code review tools, LLM-as-judge panels and AI-control monitors all run one LLM after another. Every such pipeline makes a "
         "choice, usually without testing it: does the later checker see the earlier verdict? Showing it gives checker 2 extra "
         "information. But checker 2 may anchor on it and stop thinking, and hiding it does not give independent errors, because "
         "LLMs share blind spots. So it is a real trade-off, and we model it as a game. (About 1 minute.)")

# 3. The model
s = new()
title(s, "We model the pipeline as a Stackelberg game")
bullets(s, [
    "**Designer (leader)** chooses how often checker 2 sees the verdict (ρ), how checkers are graded, and how many to use",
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
notes(s, "The designer is the leader. It chooses the disclosure probability rho, the grading weight alpha, which mixes a checker's own "
         "grade with the pipeline's grade, and the structure. Each checker is a follower and chooses its effort tau, which stands for "
         "reasoning compute, at cost kappa times tau. When checker 2 sees the verdict, its report puts weight w on it: w is anchoring. "
         "Errors have a shared part c that no effort removes. We solve for the Nash equilibrium of the checkers for every design, and "
         "the designer picks the best one. That is a Stackelberg equilibrium. (About 1.5 minutes.)")

# 4. Crowd-out
fig_slide("Showing the verdict makes checker 2 think less", "crowdout.png", [
    "The shown verdict is a **public good**: part of the answer comes for free",
    "The more checker 2 anchors (w), the bigger the drop",
    "Learning agents (dots) land on the theory in all 15 settings",
], eq=r"\tau_2^*=\sqrt{\frac{1-\rho\,w\,(2-w)}{\kappa_2}}",
    note="Our first result, the crowd-out law. Checker 2's equilibrium effort falls as the verdict is shown more often, and it falls "
         "faster the more checker 2 anchors. With w = 0.8 and the verdict always shown, its effort drops by 80 percent. The lines are "
         "the closed form; the dots are independent reinforcement learners that only see sampled rewards, and they land on the line. "
         "Showing also raises the pipeline's error, even for a checker that weighs the verdict correctly, because it checks less. (About 1 minute.)")

# 5. Deference
fig_slide("The costlier checking is, the more checker 2 defers", "deference.png", [
    "A rational checker leans on the shown verdict when its own checking is expensive",
    "RL agents learn this law: 0.50, 0.70, 0.86 against 0.50, 0.71, 0.87",
    "At equal cost they learn to **rubber-stamp**: trust 0.97, effort 0.03",
], eq=r"w^*=\min\left(1,\ \sqrt{\kappa_2/\kappa_1}\right)",
    note="The second law is the deference law. If checker 2 is rational and always sees the verdict, the weight it puts on it is the "
         "square root of its cost over checker 1's cost, capped at one. Reinforcement learners that learn both effort and trust "
         "recover this law. At equal costs the law says full trust and no effort, and that is what the learners find: they "
         "rubber-stamp. Later we test the same law on real LLMs, using solution length as a natural cost of checking. (About 1 minute.)")

# 6. Designer
fig_slide("The best disclosure depends on the price of compute", "disclosure.png", [
    "Errors cost more than 4× a unit of checking (λ ≤ 1/4): **hide** the verdict",
    "Compute expensive (λ ≥ 1): **always show** it",
    "In between: show it part of the time; this alone reaches the first best",
    "Baseline: the equilibrium is only 2.5% worse than the first best",
], note="Now the designer's problem. For a rational checker we get the best disclosure in closed form. If errors are expensive "
        "relative to compute, hide the verdict, because hiding buys two full checks. If compute is expensive, always show it. In "
        "between, showing it part of the time lets the designer buy exactly the first-best amount of checking, so disclosure works "
        "like a dial on how much checking you buy. The dots are again learning agents. (About 1 minute.)")

# 7. Panel vs chain
fig_slide("With many checkers, structure beats size", "panel_chain.png", [
    "**Blind panel**: checking grows with N when each checker is graded on its own verdict",
    "A grading weight α* buys exactly the first-best amount",
    "**Visible chain**: one checker's worth at any length; only the last checker works",
    "Anchored chains have an error floor: no number of them matches two blind checkers",
], text_size=21,
    note="With N checkers there are two structures. In a blind panel nobody sees anyone else, and the game is a weighted potential game. "
         "Total checking grows with N when checkers are graded partly on their own verdict, and a closed-form grading weight alpha-star "
         "buys exactly the first best. In a visible chain we solve by backward induction: the last checker tops up to one checker's "
         "worth, so everyone before it checks only as much as its own grade requires. Adding stages adds cost, not scrutiny. With "
         "anchoring, a chain also has an accuracy floor that two blind checkers already beat. (About 1.25 minutes.)")

# 8. Learning agents
s = new()
title(s, "Learning agents find these equilibria")
stat_rows(s, [
    ("0.799 vs 0.791", "checker 2's effort learned by RL vs the equilibrium (24.6 million rounds)"),
    ("15 of 15", "disclosure settings where learned effort is within 0.01 of the theory"),
    ("4%", "largest gap to the equilibrium across learning settings (batch size, exploration)"),
    ("1.421 vs 1.414", "paying each checker its marginal contribution undoes rubber-stamping and restores the first-best effort"),
], 0.6, 1.6, num_w=3.7, text_w=8.0, row_h=1.25, num_size=40, text_size=24)
notes(s, "We used four learning rules: best response, gradient play, log-linear learning, and independent multi-agent REINFORCE. "
         "All reach the equilibria. The RL learners settle at 0.799 against the predicted 0.791. Across seven ablation studies they "
         "stay within a few percent. The rubber-stamping we saw is fixed by a reward from utility design: pay each checker its marginal "
         "contribution to the pipeline's accuracy, divided by lambda. Then the designer's loss becomes the potential of the game, and "
         "the learners find the first-best total effort. (About 1 minute.)")

# 9. Experiments setup
s = new()
title(s, "We then tested the predictions on real LLM checkers")
bullets(s, [
    "**Qwen3-8B** with reasoning on or off: same weights, only how much it thinks changes; **DeepSeek-R1-8B** as a second model",
    "Hard math solutions with hidden flaws (ProcessBench), olympiad problems, and 164 code functions",
    "Every item judged blind, shown “CORRECT”, and shown “INCORRECT”: a paired, causal design",
    "**Harmful flip**: right when blind, then switches to a wrong shown verdict.  **Effort**: tokens",
    "Final round **pre-registered**: 14 predictions, every test reported",
], 0.6, 1.65, SW - 1.2, 5.4, size=24, gap=18)
notes(s, "To test the model on real LLMs we used Qwen3-8B, where one switch turns step-by-step reasoning on or off with the same weights. "
         "Every item is judged three ways: blind, shown CORRECT, and shown INCORRECT. Because every item gets every display, what is "
         "shown is independent of the truth, so the effect is causal and all comparisons are paired. The key outcome is the harmful "
         "flip: the checker was right when blind but switches to the wrong shown verdict. The final round was pre-registered. (About 45 seconds.)")

# 10. Regime
fig_slide("One switch decides it: reasoning checkers audit, others copy", "regime_flips.png", [
    "**Reasoning on**: 4% harmful flips; when contradicted it reasons 1.4–1.7× longer",
    "**Reasoning off**: 29% overall, 58% on olympiad solutions",
    "Same weights, same items: the regime, not the model, is what to measure",
], note="This is our main empirical finding. With reasoning on, the model audits a shown verdict: it rarely abandons its own correct "
        "verdict, 4 percent, and when the shown verdict disagrees it thinks 1.4 to 1.7 times longer. With reasoning off, the same "
        "weights copy: 29 percent overall and 58 percent on olympiad solutions. In the model's terms, w is near zero in one regime and "
        "large in the other. So a designer should measure the regime of the checker before deciding what to show. (About 1.25 minutes.)")

# 11. Length law
fig_slide("Copying grows with the cost of checking", "length_law.png", [
    "Reasoning off: each doubling of length multiplies the odds of a harmful flip by 2.3 (p = 10⁻⁷), as the deference law predicts",
    "Plain reruns change a right verdict only 4–11% of the time",
    "New items: 45% predicted, 40% observed",
    "Caveat: length was not manipulated",
], note="Longer solutions cost more to check, so the deference law predicts more copying on them. With reasoning off, each doubling "
        "of length multiplies the odds of a harmful flip by 2.3. The black dashes show that simply rerunning the blind prompt rarely "
        "changes a verdict, so this is not noise. We fitted the law, then collected 120 new items: it predicted 45 percent and we "
        "observed 40. Length is tied to the problem source, so this is supporting evidence, not a manipulation. (About 1 minute.)")

# 12. Rationale
fig_slide("A correct rationale helps; a bare verdict does little", "rationale.png", [
    "Pointer to the true wrong step: **87%** of hidden flaws caught vs 68%, with 21% less reasoning",
    "A pointer to a valid step erases the gain: 63%",
    "Theory: a rationale beats hiding only if it makes checking about 2.9× more efficient",
], note="Result 10 says a shown verdict substitutes for the second checker's thinking, and a rationale beats hiding only if it makes "
        "checking much more efficient. We tested what is shown, with reasoning on. A bare INCORRECT barely helps, 68 against 60 "
        "blind. A pointer to the true first wrong step raises detection to 87 percent with 21 percent less reasoning. A decoy pointer "
        "to a valid step removes the gain. So content matters: a specific, correct rationale is a complement. (About 1 minute.)")

# 13. Role statements
fig_slide("Telling a checker it is the last reviewer cuts copying", "rolecue.png", [
    "Pre-registered, reasoning off, 80 fresh hard items: all three predictions hold",
    "“Last reviewer”: copying 46% → 25%, harmful flips 36% → 14%",
    "Expecting a later reviewer: no effect on hard math; on code, more copying (planned extension)",
], text_size=21,
    note="Result 7 predicts that a checker who expects a later checker will leave the work to it. On hard math, a sentence saying "
         "another reviewer comes after you changed nothing measurable. On code review, a planned extension, it did raise copying, 37 "
         "against 23 percent. A side finding was that any role statement reduced copying, so we pre-registered a fresh test: telling "
         "a non-reasoning checker it is the last reviewer cut copying of wrong verdicts from 46 to 25 percent. (About 1 minute.)")

# 14. Scorecard
s = new()
title(s, "Scorecard of the 14 pre-registered predictions")
stat_rows(s, [
    ("7 hold", "price cuts effort (H5); second model audits (H8); rationale (H9, H10); role statements (H12–H14)"),
    ("2 direction only", "a price raises copying slightly (H6); a pointed false alarm (H11)"),
    ("1 opposite", "a price made disagreements cost more, not less (H7)"),
    ("4 not supported", "anticipating a later reviewer, on hard math (H1–H4)"),
], 0.6, 1.65, num_w=4.0, text_w=7.9, row_h=1.2, num_size=36, text_size=24)
para(s, "All deviations from the plan are reported in the paper.", 0.6, 6.55, SW - 1.2, 0.5, size=22, color=GRAY)
notes(s, "Here is the honest scorecard. Seven of fourteen pre-registered predictions hold, two hold in direction only, one went the "
         "opposite way, and the four anticipation predictions on hard math are not supported. The opposite one is informative: a "
         "price on reasoning cut routine checking more than the work of resolving a disagreement, so the disagreement tax rose. "
         "(About 45 seconds.)")

# 15. Takeaways
s = new()
title(s, "What should a pipeline designer do?")
tb, tf = textbox(s, 0.6, 1.7, SW - 1.2, 5.4, "Body")
items = [
    "Expect a shown verdict to **replace** checking, not add to it",
    "Before deciding, **measure the regime**: a reasoning checker audits, a non-reasoning one copies",
    "Prefer a **blind panel** graded on own verdicts over a longer visible chain",
    "Use the levers: **when** to show (price of compute), **how** to grade, and **what** to show (a rationale, a role statement)",
]
for i, it in enumerate(items):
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
notes(s, "Four takeaways. First, a shown verdict replaces checking. Second, whether that hurts depends on the regime, so measure it with "
         "a small randomized test: judge 40 to 80 labelled items blind and with both verdicts shown. Third, structure beats size: a "
         "blind panel with a private stake buys checking, a visible chain does not. Fourth, the designer has levers: when to show, "
         "how to grade, and what to show. In our pipeline test with a reasoning checker, hiding and requiring both to accept caught "
         "80 percent of hidden flaws against 61 percent when shown, at similar accuracy. (About 1 minute.)")

# 16. Questions
s = new()
para(s, "Thank you", 0.9, 2.2, SW - 1.8, 1.0, size=48, color=NAVY, bold=True)
para(s, "Questions?", 0.9, 3.25, SW - 1.8, 0.8, size=32, color=INK)
para(s, "Code, data, raw LLM outputs and pre-registrations:\ngithub.com/hamidali-khan/MAS_Project", 0.9, 4.6, SW - 1.8, 1.2, size=24, color=GRAY)
notes(s, "Thank you. We are happy to take questions. Supplementary slides follow for the proofs, the ablations and each experiment.")

# =====================================================================
# SUPPLEMENTARY SLIDES FOR Q&A
# =====================================================================
s = new()
para(s, "Supplementary slides", 0.9, 2.6, SW - 1.8, 1.0, size=44, color=NAVY, bold=True)
para(s, "Theory details, simulations, and each experiment", 0.9, 3.6, SW - 1.8, 0.7, size=26, color=INK)
notes(s, "Backup slides for the question session.")


def eq_slide(ttl, eqs, items, note, eq_size=30, items_y=None, text_size=22):
    s = new()
    title(s, ttl)
    y = 1.7
    for tex in eqs:
        w, h = equation(s, tex, 0.6, y, size=eq_size, center_w=SW - 1.2)
        y += h + 0.25
    y = items_y if items_y else y + 0.2
    bullets(s, items, 0.8, y, SW - 1.6, SH - y - 0.3, size=text_size, gap=10)
    notes(s, note)
    return s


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

eq_slide("Result 5: grading can reverse the effect", [], [
    "Team reward, verdict hidden: the costlier checker 2 does nothing (a “lazy agent”)",
    "Shown, an anchoring checker 2 owns part of the output and checks (1 − w)/√κ₂",
    "A rational checker 2 under a team reward stays idle at every ρ",
    "Simulation (κ₂ = 1.5): own-verdict grading 0.822 → 0.407; team reward 0.007 → 0.405 (theory 0 → 0.408)",
    "So “showing causes free-riding” holds only under some reward schemes",
], "Whether disclosure lowers or raises effort depends on how checkers are graded, which is itself a design choice.", items_y=1.75, text_size=24)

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

s = new()
title(s, "Ablation studies A3–A7 in numbers")
table(s, [
    ["Study", "What we vary", "Result"],
    ["A3 grading", "team reward vs own grade", "showing raises effort under a team reward (0.007 → 0.405)"],
    ["A4 shared blind spot", "c from 0 to 1", "a second blind checker adds 4.7 points at c = 0, 1.9 at c = 1"],
    ["A5 price of compute", "λ from 0.15 to 1.5", "learned ρ* = 0, 0.60, 0.90, 0.95, 1 (theory 0, 0.63, 0.91, 0.99, 1)"],
    ["A6 number of checkers", "N = 2, 3, 5; panel or chain", "panel grows with N; chain stays at 1"],
    ["A7 learning settings", "batch size, exploration", "every setting within about 4% of the equilibrium"],
], 0.6, 1.7, SW - 1.2, [3.3, 3.5, 5.33], size=20, row_h=0.8)
notes(s, "Every ablation moves in the predicted direction and settles within a few percent of the equilibrium.")

fig_slide("Real LLM judges share blind spots", "judges.png", [
    "8 judges, 50,000 MATH-500 solutions (Weaver)",
    "When one is wrong, another is wrong 54% of the time: 3.3× independence",
    "8 judges are worth **1.95** independent ones",
    "Best panel stops improving at 3 judges; Shapley gives 64% of the value to the two reasoning judges",
], text_size=21, note="This is the shared blind spot c in real data. The cooperative game values panels by balanced accuracy; Shapley values "
                    "show the two R1-distilled reasoning judges carry most of the value.")

s = new()
title(s, "Pipelines compared (Qwen3-8B, 160 hard math items)")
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
notes(s, "This is the direct answer to the title for a reasoning checker on hard math.")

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
    "So it is worth using when the first stage is right less than about 79% of the time",
], "Both are reported with their caveats in the paper.", items_y=1.75, text_size=24)

fig_slide("A reasoning checker pays a disagreement tax", "regime_tax.png", [
    "Tokens when the shown verdict contradicts its own blind verdict, divided by blind tokens",
    "Reasoning on: 1.4–1.7× everywhere (it audits)",
    "Reasoning off: down to 0.6× on olympiad solutions (it copies)",
    "A note that a reviewer checked, without the verdict, changes reasoning by only 1.02×",
], text_size=21, note="This is where model and data differ: the model fixes effort before the verdict is seen, but a reasoning LLM spends "
                    "more after a contradiction.")

eq_slide("Limitations", [], [
    "Most LLM evidence comes from one 8B open-weight model; frontier models are untested",
    "We change what a checker is told, not what it is paid",
    "The first stage is a fixed sentence, and tokens measure effort only indirectly",
    "Continuous scores, quadratic loss, linear costs; some cells have tens of trials",
    "Next: frontier models, real first-stage outputs, RL-trained checkers, a larger replication",
], "Six departures from the pre-registered plan are all stated in the paper.", items_y=1.75, text_size=24)

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
