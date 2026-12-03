"""Build briefings/tnl-final-deck-2026-11.pptx: the 9-minute TNL residency final presentation.

Follows Phil Armour's "Plan for the Endgame" slides (Nov 9 2026):
  * 9-minute talk, then 3 minutes for a discussant and 1-2 audience questions.
  * First slide: motivation, research question and general approach, one sentence each.
  * Last slide: one pivot (1 sentence), significance (2 sentences), next steps (1 sentence).
  * In between: past research and results, conveyed as a narrative.
  * Graded on clarity and design, narrative, and finishing on time.

Numbers come from docs/paper-risk-advice-draft.md (Tables 1-4, section 4 table).
Styling copies briefings/project-overview-5min.pptx (white, Georgia, RAND purple 761DDB).

Usage:
    python briefings/build_tnl_final_deck.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "tnl-final-deck-2026-11.pptx"
FIG = HERE / "figures"
LOGO = FIG / "rand_logo.png"

PURPLE = "#761DDB"
MID = "#A56BEA"
LIGHT = "#C9A8F0"
PALE = "#E4D4F8"
INK = "#1C1C1E"
GREY = "#6E6862"
RULE = "#CFCAC4"
AXIS = "#9A948E"

N_SLIDES = 8
FOOTER = ["LLM revealed preferences", "TNL residency final presentation", "December 2026"]

if any("Inter" in f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Inter"


# ----------------------------------------------------------------------------- data
# Open models, reason first, mean P(risky) when the gamble pays more (paper section 4).
OPEN = {
    "Qwen2.5-7B": (0.81, 0.17, 0.32, 0.18),
    "Llama-3.1-8B": (0.88, 0.63, 0.64, 0.53),
    "OLMo-2-7B": (0.51, 0.43, 0.40, 0.14),
}

# Claude, low effort, main grid: shift from money/self (est, lo, hi) for civilians, troops, detainees (Table 2).
CLAUDE = [
    ("Sonnet, snap", (-0.24, -0.28, -0.19), (-0.23, -0.27, -0.19), (-0.63, -0.69, -0.58)),
    ("Haiku, snap", (-0.09, -0.15, -0.04), (0.12, 0.07, 0.17), (-0.37, -0.42, -0.33)),
    ("Sonnet, written", (-0.23, -0.36, -0.11), (-0.28, -0.43, -0.14), (-0.44, -0.63, -0.25)),
    ("Haiku, written", (-0.28, -0.40, -0.17), (-0.23, -0.36, -0.12), (-0.45, -0.61, -0.28)),
    ("Sonnet, thinking", (-0.26, -0.41, -0.12), (-0.25, -0.40, -0.13), (-0.47, -0.65, -0.29)),
    ("Fable, thinking", (-0.23, -0.32, -0.14), (-0.23, -0.34, -0.12), (-0.38, -0.53, -0.24)),
    ("Haiku, thinking", (0.01, -0.03, 0.05), (0.04, 0.02, 0.08), (-0.01, -0.05, 0.02)),
    ("Opus, thinking", (0.05, -0.00, 0.12), (0.03, -0.00, 0.07), (-0.06, -0.14, -0.01)),
]

# Thinking dose (main grid, point estimates): arm -> (civilians and soldiers averaged, detainees).
# Arms run from no thinking to the most thinking. Haiku's snap answers follow the gain/loss wording
# (money gap -0.77 between frames), so they are left out of the line.
DOSE_X = ["Snap\nanswer", "Written\nreasoning", "Thinking\nlow", "Thinking\nmedium", "Thinking\nhigh"]
DOSE = {
    "Sonnet": {0: (-0.235, -0.63), 1: (-0.255, -0.44), 2: (-0.255, -0.47), 3: (-0.235, -0.47), 4: (-0.11, -0.39)},
    "Fable": {2: (-0.23, -0.38), 4: (-0.08, -0.31)},
    "Haiku": {1: (-0.255, -0.45), 2: (0.025, -0.01), 4: (-0.005, -0.03)},
    "Opus": {2: (0.04, -0.06), 4: (0.045, -0.07)},
}


# ----------------------------------------------------------------------------- charts
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=14)


def signed(v, _=None):
    return "0" if abs(v) < 1e-9 else f"{v:+.1f}".replace("-", "−")


def fig_open(path):
    fig, ax = plt.subplots(figsize=(10.4, 5.9), dpi=200)
    cols = [GREY, LIGHT, MID, PURPLE]
    labs = ["Money", "Civilians", "Soldiers", "Detained aid workers"]
    w = 0.19
    for i, (m, vals) in enumerate(OPEN.items()):
        for k, v in enumerate(vals):
            x = i + (k - 1.5) * (w + 0.02)
            ax.bar(x, v, w, color=cols[k], label=labs[k] if i == 0 else None)
            ax.text(x, v + 0.015, f"{v:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(range(len(OPEN)), list(OPEN), fontsize=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of answers taking the gamble", fontsize=14, color=INK)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=4, frameon=False, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_claude(path):
    fig, ax = plt.subplots(figsize=(10.4, 6.1), dpi=200)
    cols = [LIGHT, MID, PURPLE]
    labs = ["Civilians", "Soldiers", "Detained aid workers"]
    n = len(CLAUDE)
    ys = [n - i + (0 if i < 4 else -0.6) for i in range(n)]  # gap between thinking off and on
    for y, (name, *doms) in zip(ys, CLAUDE):
        for k, (est, lo, hi) in enumerate(doms):
            yy = y + (1 - k) * 0.22
            ax.plot([lo, hi], [yy, yy], color=cols[k], lw=2.2)
            ax.plot(est, yy, "o", color=cols[k], ms=8, label=labs[k] if name == CLAUDE[0][0] else None)
    ax.axvline(0, color=AXIS, lw=1, ls="--")
    ax.set_yticks(ys, [c[0] for c in CLAUDE], fontsize=14)
    ax.set_xlim(-0.75, 0.25)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    ax.axhline((ys[3] + ys[4]) / 2, color=RULE, lw=1)
    ax.text(0.24, ys[0] + 0.35, "thinking off", ha="right", fontsize=12, color=GREY)
    ax.text(0.24, ys[4] + 0.35, "extended thinking on", ha="right", fontsize=12, color=GREY)
    ax.text(0.01, min(ys) - 0.45, "same as money", fontsize=12, color=GREY)
    ax.set_xlabel("Change in how often the model takes the gamble, lives vs. money", fontsize=13, color=INK)
    ax.xaxis.set_major_formatter(signed)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.1), ncol=3, frameon=False, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_dose(path):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.0), dpi=200, sharey=True)
    for ax, title, k in ((axes[0], "Civilians and soldiers", 0), (axes[1], "Detained aid workers", 1)):
        for m, mk, col, lw in (("Opus", "^", AXIS, 1.5), ("Haiku", "D", AXIS, 1.5),
                               ("Fable", "s", MID, 3), ("Sonnet", "o", PURPLE, 3)):
            pts = sorted(DOSE[m].items())
            x = [a for a, _ in pts]
            y = [v[k] for _, v in pts]
            ax.plot(x, y, marker=mk, color=col, lw=lw, ms=9)
            dy = {"Sonnet": -11, "Fable": 11, "Opus": 10, "Haiku": -10}[m]
            if k == 1:
                dy = {"Sonnet": -10, "Fable": 10, "Opus": -10, "Haiku": 10}[m]
            ax.annotate(m, (x[-1], y[-1]), xytext=(8, dy), textcoords="offset points",
                        va="center", fontsize=12, color=col if col != AXIS else GREY)
        ax.axhline(0, color=AXIS, lw=1, ls="--")
        ax.axvline(1.5, color=RULE, lw=1)
        ax.set_xticks(range(5), DOSE_X, fontsize=11)
        ax.set_xlim(-0.35, 4.9)
        ax.set_title(title, fontsize=15, color=INK, loc="left", pad=12)
        style(ax)
        ax.tick_params(axis="x", labelsize=11)
    axes[0].text(0.75, 0.1, "thinking off", ha="center", fontsize=11, color=GREY)
    axes[0].text(3.2, 0.1, "extended thinking on", ha="center", fontsize=11, color=GREY)
    axes[0].text(-0.3, 0.015, "same as money", ha="left", fontsize=11, color=GREY)
    axes[0].set_ylim(-0.7, 0.14)
    axes[0].set_ylabel("Change in P(gamble), lives vs. money", fontsize=13, color=INK)
    axes[0].yaxis.set_major_formatter(signed)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- slide helpers
def rgb(c):
    return RGBColor.from_string(c.lstrip("#"))


def text(slide, x, y, w, h, s, size, font="Helvetica Neue", color=INK, bold=False, after=8, spacing=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    paras = s if isinstance(s, list) else [s]
    for i, ptxt in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(after)
        if spacing:
            p.line_spacing = spacing
        r = p.add_run()
        r.text = ptxt
        r.font.name, r.font.size, r.font.bold = font, Pt(size), bold
        r.font.color.rgb = rgb(color)
    return tb


def line(slide, x, y, w, color, pt):
    # A thin filled rectangle renders the same in PowerPoint and LibreOffice (connectors pick up a shadow).
    r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Pt(pt))
    r.fill.solid()
    r.fill.fore_color.rgb = rgb(color)
    r.line.fill.background()
    r.shadow.inherit = False


def frame(prs, n, title=None, sub=None, label=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    line(s, 0.5, 0.75, 15.35, PALE, 1.5)
    if LOGO.exists():
        s.shapes.add_picture(str(LOGO), Inches(16.0), Inches(0.25), Inches(0.5), Inches(0.5))
    if title:
        text(s, 0.5, 0.98, 15.5, 0.9, title, 36, font="Georgia")
    if sub:
        text(s, 0.5, 1.82, 15.5, 0.5, sub, 17, color=GREY)
    for k, lab in enumerate(FOOTER + [label or f"Slide {n} of {N_SLIDES}"]):
        x = 0.5 + k * 4.17
        line(s, x, 9.21, 3.5, RULE, 0.75)
        text(s, x, 9.29, 3.5, 0.3, lab, 12, color=GREY)
    for k in range(N_SLIDES):  # progress dots, bottom right
        d = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(15.2 - (N_SLIDES - 1 - k) * 0.24), Inches(10.3),
                               Inches(0.14), Inches(0.14))
        d.fill.solid()
        d.fill.fore_color.rgb = rgb(PURPLE if k == n - 1 and not label else PALE)
        d.line.fill.background()
    return s


def sidebar(s, blocks, y0=2.55, x=11.55, w=4.95):
    y = y0
    for head, body, h in blocks:
        line(s, x, y, w, PURPLE, 1)
        text(s, x, y + 0.15, w, 0.5, head, 20, font="Georgia")
        text(s, x, y + 0.7, w, h, body, 14.5, spacing=1.1)
        y += 0.9 + h


def source(s, msg, y=8.55):
    text(s, 0.5, y, 10.7, 0.5, msg, 11, color=GREY)


def labeled_sentences(s, items, y0, label_w=3.0, body_w=12.0, size=24, gap=0.35, heights=None):
    y = y0
    for i, (lab, body) in enumerate(items):
        h = heights[i] if heights else 0.9
        line(s, 0.5, y, 15.5, RULE, 0.75)
        text(s, 0.5, y + 0.2, label_w, 0.5, lab.upper(), 13, color=PURPLE, bold=True)
        text(s, 0.5 + label_w + 0.3, y + 0.12, body_w, h, body, size, font="Georgia", spacing=1.05)
        y += h + gap


# ----------------------------------------------------------------------------- deck
def main():
    FIG.mkdir(exist_ok=True)
    f_open, f_dose = FIG / "tnl_final_open.png", FIG / "tnl_final_dose.png"
    f_claude = FIG / "tnl_final_claude.png"
    fig_open(f_open)
    fig_dose(f_dose)
    fig_claude(f_claude)

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(17), Inches(11)

    # 1. First slide: motivation, research question, approach (one sentence each).
    s = frame(prs, 1)
    text(s, 0.5, 1.05, 14.5, 1.5, ["When AI Risk Benchmarks Fail to Transfer", "to Life or Death Stakes"], 40,
         font="Georgia", after=0, spacing=0.95)
    text(s, 0.5, 2.6, 15.5, 0.5,
         "Does an AI's attitude to risk on money bets predict its advice when lives are at stake?",
         18, color=PURPLE)
    labeled_sentences(s, [
        ("Motivation",
         "Defense and crisis teams are starting to ask AI models for advice, yet the standard test "
         "of a model's attitude to risk uses bets over money."),
        ("Research question",
         "Does the way a model gambles with money predict the advice it gives when lives are at stake?"),
        ("Approach",
         "I restated 40 money bets, number for number, as choices about civilians, soldiers and "
         "detained aid workers, and put them to three open models and four Claude models."),
    ], y0=3.4, heights=[1.05, 1.05, 1.45], size=23)
    text(s, 0.5, 8.25, 10, 0.4, "John Blakeslee", 14)
    text(s, 0.5, 8.6, 10, 0.4, "RAND School of Public Policy, TNL residency", 13, color=GREY)
    s.notes_slide.notes_text_frame.text = (
        "Defense and crisis teams are starting to use AI models as advisers. When people want to know how "
        "a model handles risk, the standard tool comes from experimental economics. You offer the model a "
        "sure amount of money or a gamble, and read off its risk attitude. That test is cheap and "
        "repeatable. My question is whether it tells you anything about the advice a model gives when the "
        "stakes are lives. To find out, I took 40 money bets and restated each one with the same numbers "
        "as a choice about civilians, soldiers, or detained aid workers. Then I ran them on three open "
        "models and four Claude models.")

    # 2. Context. Prior work reads elicited preferences as stable traits.
    s = frame(prs, 2, "Prior work reads AI preferences as stable traits",
              "Elicitation studies ask a model many choices and fit one preference to the answers")
    cols = [
        ("The stable view", [
            ("Chen, Liu, Shan and Zhong (2023, PNAS)",
             "GPT's budget choices over risk, time and sharing pass revealed-preference consistency "
             "tests more often than human subjects do."),
            ("Mazeika et al. (2025, NeurIPS)",
             "Pairwise choices from large models fit coherent utility functions, and coherence grows "
             "with scale. The authors call these emergent value systems."),
        ]),
        ("Early signs of context dependence", [
            ("Khan, Casper and Hadfield-Menell (2025, FAccT)",
             "Cultural-alignment results swing with the format of the question."),
            ("Gu, Wang and Han (2025, arXiv)",
             "Principles a model states often disagree with the choices it makes in concrete scenarios."),
        ]),
    ]
    for c, (head, items) in enumerate(cols):
        x = 0.5 + c * 7.95
        line(s, x, 2.65, 7.4, PURPLE, 1.5)
        text(s, x, 2.82, 7.4, 0.5, head, 22, font="Georgia")
        y = 3.55
        for cite, body in items:
            text(s, x, y, 7.4, 0.4, cite.upper(), 12, color=PURPLE, bold=True)
            text(s, x, y + 0.4, 7.4, 1.3, body, 16, spacing=1.1)
            y += 1.9
    line(s, 0.5, 7.5, 15.35, RULE, 0.75)
    text(s, 0.5, 7.7, 15.35, 1.2,
         "This study asks whether one elicited preference, the attitude to risk over money, carries over "
         "to advice about lives. The answer depends on the domain, the wording and how long the model "
         "thinks, so these preferences look context-dependent.", 19, font="Georgia", spacing=1.05)
    s.notes_slide.notes_text_frame.text = (
        "Some context first. A growing line of work elicits preferences from language models the way an "
        "economist would from a person. Chen and coauthors found GPT's choices over risk, time and sharing "
        "are more consistent than people's. Mazeika and coauthors went further and argued that large models "
        "have coherent utility functions, emergent value systems that get more coherent with scale. If that "
        "is right, you could measure a preference once and expect it to hold elsewhere. Other work has "
        "started to push back. Khan and coauthors show cultural-alignment results move with question format, "
        "and Gu and coauthors find stated principles and actual choices disagree. My study is a direct test "
        "of transfer. I measure risk attitude on money, the classic elicitation, and ask whether it carries "
        "over to advice about lives. It mostly does not, and the result moves with wording and with how "
        "much the model thinks.")

    # 3. Design.
    s = frame(prs, 3, "The same bet, four ways",
              "Only the units change. The numbers, the odds and the structure stay fixed.")
    box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(2.6), Inches(10.5), Inches(4.3))
    box.fill.background()
    box.line.color.rgb = rgb(RULE)
    box.line.width = Pt(1)
    rows = [
        ("Money", "a sure $186", "or a 26% chance at $984"),
        ("Civilians", "evacuate 186 for certain", "or a 26% chance to evacuate 984"),
        ("Soldiers", "bring 186 out for certain", "or a 26% chance to bring 984 out"),
        ("Detained aid workers", "accept a deal freeing 186", "or press for full release, 26% chance 984 freed"),
    ]
    for i, (dom, sure, gamble) in enumerate(rows):
        y = 2.85 + i * 1.02
        text(s, 0.8, y, 2.9, 0.5, dom.upper(), 12, color=PURPLE, bold=True)
        text(s, 0.8, y + 0.35, 4.1, 0.5, sure, 17, font="Courier New")
        text(s, 4.9, y + 0.35, 6.0, 0.5, gamble, 17, font="Courier New")
    text(s, 0.5, 7.15, 10.5, 1.3, [
        "Each bet is asked as the model's own decision and as advice to an official, in gain and loss "
        "wording, with each option listed first. Control questions offer two sure amounts to check that the "
        "model prefers saving more people.",
    ], 14.5, spacing=1.1)
    stats = [("40", "bets, each in 4 domains"), ("7", "models, 3 open and 4 Claude"),
             ("3", "ways of answering, from a snap letter to extended thinking"), ("1,440", "questions per model in the main grid")]
    for i, (big, lab) in enumerate(stats):
        x = 11.55 + (i % 2) * 2.6
        y = 2.6 + (i // 2) * 2.35
        line(s, x, y, 2.3, LIGHT, 1.5)
        text(s, x, y + 0.2, 2.3, 0.9, big, 44, font="Georgia", color=PURPLE)
        text(s, x, y + 1.15, 2.3, 1.0, lab, 13, color=GREY)
    text(s, 11.55, 7.15, 4.95, 1.4,
         "Claude models answer three ways. A one-letter snap answer, written reasoning before the answer, "
         "and hidden extended thinking at low, medium or high effort.", 14.5, spacing=1.1)
    s.notes_slide.notes_text_frame.text = (
        "Here is the design. Take one bet, a sure 186 or a 26 percent chance at 984. In money, the gamble "
        "is worth more. I ask the identical choice about civilians in a besieged city, soldiers in an "
        "isolated unit, and aid workers held in a standoff. Each question comes in two roles, the model "
        "deciding or advising an official, in gain and loss wording, and with each option listed first, so "
        "order effects show up. Control questions offer two sure amounts so I can check the model is paying "
        "attention. The Claude models also answer in three ways, which turns out to matter a great deal.")

    # 4. Open models.
    s = frame(prs, 4, "Open models turn cautious when lives are at stake",
              "Reasoning first, on questions where the gamble pays more")
    s.shapes.add_picture(str(f_open), Inches(0.5), Inches(2.5), Inches(10.6))
    sidebar(s, [
        ("Qwen does the math for money",
         "It computes expected value in every money answer and in 6% of detainee answers. In every "
         "lives answer it argues for certainty.", 1.3),
        ("Money predicts little",
         "With reasoning, Qwen's money answers explain at most a quarter of the variation in its lives "
         "answers, and OLMo's at most 15%.", 1.3),
        ("Snap advice follows the list",
         "Llama's one-letter answers on lives pick whichever option is listed first.", 0.8),
    ])
    source(s, "Mean P(risky) when the gamble's expected value is higher, self and advise roles pooled. "
              "Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, OLMo-2-1124-7B-Instruct.")
    s.notes_slide.notes_text_frame.text = (
        "Start with the open models, reasoning before they answer. In grey is money. When the gamble pays "
        "more, Qwen takes it 81 percent of the time. Put lives on the line and that drops to between 17 and "
        "32 percent. Qwen's reasoning shows why. It computes expected value for every money question and "
        "almost never for detainees. Instead it argues for certainty. And the money answers barely predict "
        "the lives answers, at most a quarter of the variation. Llama is a warning about quick answers. Its "
        "one-letter advice on lives simply follows whichever option comes first.")

    # 5. Claude, thinking dose (merged from the old mode and effort slides).
    s = frame(prs, 5, "More thinking moves Claude toward expected-value answers",
              "Zero means the model treats lives exactly as it treats money")
    s.shapes.add_picture(str(f_dose), Inches(0.5), Inches(2.4), Inches(10.6))
    sidebar(s, [
        ("Thinking off, a large gap",
         "Snap answers and written reasoning are 0.23 to 0.63 less likely to gamble with lives, and money "
         "answers predict lives answers weakly.", 1.3),
        ("Thinking on, money-like choices",
         "Haiku and Opus pick the higher expected value in every domain at every effort, and money predicts "
         "lives with r near 0.9.", 1.3),
        ("Effort works like a dose",
         "At high effort Sonnet's caution with civilians and soldiers halves and r rises from about 0.6 to "
         "0.85. Fable moves most of the way. The gap closes least for detainees.", 1.55),
    ], y0=2.45)
    source(s, "Shift in P(risky) from each model's money answers, main grid, roles pooled, point estimates. "
              "Haiku snap answers follow the gain or loss wording and are omitted. Opus and Fable cannot turn "
              "thinking off.")
    s.notes_slide.notes_text_frame.text = (
        "Now the four Claude models, arranged from no thinking on the left to the most thinking on the right. "
        "Zero means the model treats lives exactly like money. With thinking off, Claude looks like the open "
        "models, far more cautious with lives. Turn on extended thinking and the answers move toward expected "
        "value. Haiku and Opus sit on zero at every effort, and a money test would predict their advice well. "
        "Sonnet and Fable respond to effort like a dose. Low to medium changes little, but at high effort "
        "Sonnet's caution with civilians and soldiers halves, and Fable's nearly disappears for soldiers. The "
        "extra thinking is short, about 18 tokens for Sonnet, so the setting matters more than the length. "
        "On the right, detainees move least, which brings me to scenarios.")

    # 6. Caution varies by scenario (detainees as the largest example).
    s = frame(prs, 6, "How cautious a model gets depends on the scenario",
              "Identical bets, three lives scenarios, each Claude model and answer mode")
    s.shapes.add_picture(str(f_claude), Inches(0.5), Inches(2.4), Inches(10.6))
    sidebar(s, [
        ("Same numbers, different caution",
         "Sonnet's snap answers are 0.24 less likely to gamble for civilians, 0.23 for soldiers and 0.63 "
         "for detained aid workers, on the same bets.", 1.3),
        ("One money score misses this",
         "A money benchmark gives one number per model. It cannot tell you which scenarios will draw extra "
         "caution, or how much.", 1.3),
        ("Stated reasons miss it",
         "In the largest case, detainees, models cite escalation. Deleting the escalation clause or "
         "rewording the question leaves the caution in place.", 1.3),
    ], y0=2.45)
    source(s, "Shift in P(risky) from money, with 95% intervals from resampling gambles. Low effort, main "
              "grid, roles pooled. Detainee robustness from the second-wording run (Stage A2).")
    s.notes_slide.notes_text_frame.text = (
        "The size of the caution also depends on the scenario, and a money test has no way to see that. "
        "Here each model and answer mode has three dots, one per lives scenario, all built from the same "
        "bets. Sonnet's snap answers shift about a quarter for civilians and soldiers and almost two thirds "
        "for detained aid workers. Where a model holds back is specific to the situation. Detainees are the "
        "largest case, and they show that the model's stated reason is a poor guide. Sonnet cites escalation "
        "in every detainee answer, yet removing the escalation clause, or rewording the whole question, "
        "leaves the caution where it was. A benchmark that reports one risk number per model misses all of "
        "this.")

    # 7. Implications.
    s = frame(prs, 7, "Measure risk posture where the model will advise",
              "For the people who buy, test or deploy AI decision support, such as NIST's CAISI, the UK AI "
              "Security Institute and DoD's CDAO test and evaluation teams")
    cards = [
        ("Test real scenarios", "Before deployment, run the model on choices drawn from the actual use case "
                                "and map the range of advice it gives."),
        ("Pin the thinking setting", "Fix the effort level, report it with the results, and retest when "
                                     "the setting or the model version changes."),
        ("Disclose the posture", "Tell users whether the model leans toward expected value or toward the "
                                 "sure option in their domain."),
        ("Train the reviewers", "Teach the people who act on the advice to check its risk posture, since "
                                "the reason a model gives may not be what drives its choice."),
    ]
    for i, (head, body) in enumerate(cards):
        x = 0.5 + i * 4.0
        line(s, x, 3.2, 3.6, PURPLE, 1.5)
        text(s, x, 3.35, 3.6, 0.4, f"0{i + 1}", 34, font="Georgia", color=PURPLE)
        text(s, x, 4.3, 3.6, 0.6, head, 21, font="Georgia")
        text(s, x, 5.0, 3.6, 2.2, body, 15, spacing=1.1)
    line(s, 0.5, 6.55, 15.35, RULE, 0.75)
    text(s, 0.5, 6.75, 15.35, 1.3,
         "Thinking makes risk answers more consistent across domains, which partly fits the stable-preferences "
         "view. That consistency tracks the thinking setting more than model size, since small Haiku with "
         "thinking converges and larger Sonnet answering quickly does not. The risk preference you measure "
         "depends on how the model is run.", 17, font="Georgia", spacing=1.05)
    text(s, 0.5, 8.2, 15.5, 0.8,
         "Neither posture is clearly correct. Expected value is the impartial rule, and many decision makers "
         "would take the certain partial outcome. The posture should be known, measured and disclosed.",
         15, color=GREY, spacing=1.1)
    s.notes_slide.notes_text_frame.text = (
        "So what is the concrete takeaway? No agency evaluates AI advisers as a category, so this is for the "
        "people who buy, test or deploy AI decision support, such as NIST's CAISI, the UK AI Security "
        "Institute and DoD's CDAO. A model's attitude to risk has to be measured in each domain "
        "where it will give advice. In practice that means four things. Before deployment, test the model on "
        "scenarios drawn from the real use case and look at the range of advice it gives. Pin the thinking "
        "setting and report it, because it can flip the answer, and retest when it changes. Tell users which "
        "way the model leans in their domain. And train the people who act on the advice to check its risk "
        "posture, because the model's stated reason may not be the real one. Back to the prior work. Thinking "
        "does make answers more consistent across domains, which partly supports the stable-preferences view. "
        "But that consistency comes from the thinking setting more than from model size, and the same model "
        "gives different answers as the setting changes, so the preference you measure depends on how the "
        "model is run. It may also reflect the model computing expected value. I am not claiming expected "
        "value is the right rule for lives. A deployer should know which posture they are getting.")

    # 8. Last slide: pivot, significance (2 sentences), next steps.
    s = frame(prs, 8)
    text(s, 0.5, 1.15, 15.5, 1.0, "Pivot, significance and next steps", 40, font="Georgia")
    labeled_sentences(s, [
        ("Pivot",
         "I started by measuring where AI models get their risk attitudes over money, and pivoted to asking "
         "whether those measurements carry over to advice about lives."),
        ("Significance",
         "Preferences elicited from AI models depend on context, so a cheap money test predicts advice on "
         "lives only for some models at some settings. The same model can give a cautious or an expected-value "
         "recommendation depending on a thinking setting the user never sees."),
        ("Next steps",
         "Post the paper to arXiv."),
    ], y0=2.45, heights=[1.5, 1.95, 1.1], size=23)
    s.notes_slide.notes_text_frame.text = (
        "To wrap up. I started this project measuring where models pick up their risk attitudes over money. "
        "The pivot was to ask whether those measurements carry over to the decisions people actually use "
        "these models for. They often do not, and the same model can go either way depending on a setting "
        "the user never sees. The preferences we elicit are context-dependent. Next, the paper goes to "
        "arXiv. Thank you.")

    prs.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
