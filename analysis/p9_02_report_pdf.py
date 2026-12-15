"""Phase 9b: the methodology report as a PDF (analyst request 2026-11-18: 'cover everything we have done fully').

Builds outputs/report/RR_pressure_methodology.pdf from
  - outputs/report/fig/*.png and outputs/report/facts.json (run p9_01_report_figures.py first),
  - outputs/final/*.csv (final rankings, checks, deep dives), outputs/phase*/... reports,
  - analysis/ASSUMPTIONS_LOG.md (decision index in Appendix A).
Narrative numbers quoted from the phase reports are cited by decision / test ID; key ones are asserted against
their source files in check_numbers() so the text cannot drift from the analysis.
Fonts: DejaVu Sans (shipped with matplotlib), so symbols like >=, x, - and arrows render.
Run: .venv/bin/python analysis/p9_01_report_figures.py && .venv/bin/python analysis/p9_02_report_pdf.py
"""
import json
import re
from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from common import OUT, ROOT, out_dir

REP = out_dir("report")
FIG = REP / "fig"
FACTS = json.loads((REP / "facts.json").read_text())
PDF = REP / "RR_pressure_methodology.pdf"

# ---------------------------------------------------------------- fonts and styles
TTF = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
for name, f in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"),
                ("DV-BI", "DejaVuSans-BoldOblique.ttf"), ("DVM", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(TTF / f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

INK, MUTED, ACCENT, ACCENT2, LIGHT, RULE = (colors.HexColor(c) for c in
                                            ["#1f2933", "#6b7280", "#1d4ed8", "#0f766e", "#eef2ff", "#d1d5db"])
WARN = colors.HexColor("#fff7ed")
S = {
    "title": ParagraphStyle("title", fontName="DV-B", fontSize=24, leading=30, textColor=INK, spaceAfter=10),
    "subtitle": ParagraphStyle("subtitle", fontName="DV", fontSize=12.5, leading=17, textColor=MUTED, spaceAfter=6),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=16, leading=21, textColor=ACCENT, spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=12, leading=16, textColor=INK, spaceBefore=10, spaceAfter=5),
    "h3": ParagraphStyle("h3", fontName="DV-B", fontSize=10, leading=14, textColor=ACCENT2, spaceBefore=7, spaceAfter=3),
    "body": ParagraphStyle("body", fontName="DV", fontSize=9.2, leading=13.6, textColor=INK, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", fontName="DV", fontSize=9.2, leading=13.4, textColor=INK, leftIndent=12,
                             bulletIndent=2, spaceAfter=2.5),
    "small": ParagraphStyle("small", fontName="DV", fontSize=7.8, leading=10.5, textColor=MUTED, spaceAfter=3),
    "caption": ParagraphStyle("caption", fontName="DV-I", fontSize=8, leading=11, textColor=MUTED, spaceBefore=2, spaceAfter=9),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=7.6, leading=9.8, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="DV-B", fontSize=7.6, leading=9.8, textColor=colors.white),
    "formula": ParagraphStyle("formula", fontName="DVM", fontSize=8.6, leading=12.5, textColor=INK, leftIndent=10,
                              backColor=colors.HexColor("#f3f4f6"), borderPadding=6, spaceBefore=4, spaceAfter=9),
    "callout": ParagraphStyle("callout", fontName="DV", fontSize=9.2, leading=13.4, textColor=INK, backColor=LIGHT,
                              borderPadding=7, spaceBefore=5, spaceAfter=10, leftIndent=4, rightIndent=4),
    "warn": ParagraphStyle("warn", fontName="DV", fontSize=9, leading=13, textColor=INK, backColor=WARN,
                           borderPadding=7, spaceBefore=5, spaceAfter=10, leftIndent=4, rightIndent=4),
    "toc1": ParagraphStyle("toc1", fontName="DV-B", fontSize=9.5, leading=15, leftIndent=0),
    "toc2": ParagraphStyle("toc2", fontName="DV", fontSize=8.6, leading=12, leftIndent=14, textColor=MUTED),
}
W = A4[0] - 36 * mm      # text width
N = {"fig": 0, "tab": 0}


# ---------------------------------------------------------------- building blocks
def p(text, st="body"):
    return Paragraph(text, S[st])


def bullets(items, st="bullet"):
    return [Paragraph(t, S[st], bulletText="•") for t in items]


def h1(text):
    return [CondPageBreak(60 * mm), Paragraph(text, S["h1"])]


def h2(text, need=35):
    """need = mm of space required below the heading (raise it when a figure follows)."""
    return [CondPageBreak(need * mm), Paragraph(text, S["h2"])]


def h3(text):
    return Paragraph(text, S["h3"])


def fig(name, caption, width=1.0):
    N["fig"] += 1
    path = FIG / f"{name}.png"
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    w = W * width
    img.drawWidth, img.drawHeight = w, w * ratio
    return KeepTogether([img, Paragraph(f"Figure {N['fig']}. {caption}", S["caption"])])


def table(rows, widths=None, caption=None, header=True, zebra=True, align_right=(), font=7.6, highlight=None):
    """rows: list of lists (first row = header). widths: fractions of W. highlight: {row_index: colour}."""
    st_c = ParagraphStyle("c", parent=S["cell"], fontSize=font, leading=font * 1.3)
    st_h = ParagraphStyle("h", parent=S["cellb"], fontSize=font, leading=font * 1.3)
    data = [[Paragraph(str(c), st_h if (header and i == 0) else st_c) for c in r] for i, r in enumerate(rows)]
    cw = [W * f for f in widths] if widths else None
    t = Table(data, colWidths=cw, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.25, RULE),
             ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), ACCENT))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f8fafc")))
    for i, c_ in (highlight or {}).items():
        style.append(("BACKGROUND", (0, i), (-1, i), c_))
    t.setStyle(TableStyle(style))
    out = [t]
    if caption:
        N["tab"] += 1
        out.append(Paragraph(f"Table {N['tab']}. {caption}", S["caption"]))
    else:
        out.append(Spacer(1, 6))
    return out


def fmt(v, d=2):
    if pd.isna(v):
        return "–"
    if isinstance(v, (int,)) or (isinstance(v, float) and float(v).is_integer() and d == 0):
        return f"{int(v)}"
    return f"{v:.{d}f}"


# ---------------------------------------------------------------- page templates
class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=20 * mm,
                         bottomMargin=18 * mm, title="Who performs under pressure? Methodology report",
                         author="B Aadarsh", subject="SupeRR Selector Season 2: top 10 T20 batters and bowlers under pressure")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("cover", [frame], onPage=self.cover),
                               PageTemplate("body", [frame], onPage=self.decor)])

    def cover(self, c, d):
        c.saveState()
        c.setFillColor(ACCENT)
        c.rect(0, A4[1] - 14 * mm, A4[0], 14 * mm, stroke=0, fill=1)
        c.setFillColor(ACCENT2)
        c.rect(0, 0, A4[0], 6 * mm, stroke=0, fill=1)
        c.restoreState()

    def decor(self, c, d):
        c.saveState()
        c.setStrokeColor(RULE)
        c.setLineWidth(0.5)
        c.line(18 * mm, A4[1] - 13 * mm, A4[0] - 18 * mm, A4[1] - 13 * mm)
        c.setFont("DV", 7.5)
        c.setFillColor(MUTED)
        c.drawString(18 * mm, A4[1] - 11 * mm, "SupeRR Selector S2 · Who performs under pressure? · Methodology report")
        c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {d.page}")
        c.drawString(18 * mm, 10 * mm, "Private: built from the supplied competition data")
        c.restoreState()

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            text = re.sub("<[^>]+>", "", f.getPlainText())
            key = f"h{abs(hash(text))}"
            self.canv.bookmarkPage(key)
            lvl = 0 if f.style.name == "h1" else 1
            self.notify("TOCEntry", (lvl, text, self.page, key))
            self.canv.addOutlineEntry(text, key, level=lvl, closed=lvl > 0)


# ---------------------------------------------------------------- data
def load():
    fin = {r: pd.read_csv(OUT / "final" / f"final_top10_{r}.csv") for r in ["batters", "bowlers"]}
    chk = {r: pd.read_csv(OUT / "final" / f"final_checks_{r}.csv") for r in ["batters", "bowlers"]}
    pick = {r: pd.read_csv(OUT / "final" / f"{r}_pick_table.csv") for r in ["batters", "bowlers"]}
    opp = {r: pd.read_csv(OUT / "final" / f"deep_dive_opponents_{r}.csv", index_col=0) for r in ["batters", "bowlers"]}
    return fin, chk, pick, opp


P31 = {"batters": ["Vaibhav Sooryavanshi", "Ashutosh Sharma", "Virat Kohli", "Heinrich Klaasen", "Shreyas Iyer",
                   "Abhishek Sharma", "Sai Sudharsan", "Phil Salt", "Suryakumar Yadav", "Tim David"],
       "bowlers": ["Rashid Khan", "Sunil Narine", "Mujeeb Ur Rahman", "Jasprit Bumrah", "Axar Patel", "Kuldeep Yadav",
                   "Nathan Ellis", "Josh Hazlewood", "Varun Chakravarthy", "Abrar Ahmed"]}
NOTES = {
    "Vaibhav Sooryavanshi": "Clear number 1: top 10 in 91% of resamples, still 4th without his best 3 matches. Pressure SR 246 (99th pct).",
    "Ashutosh Sharma": "Elite pressure hitter (pressure SR 207, 96th pct) who usually arrives at 5-6 down chasing. Flag: 55% of his total F comes from one innings (24 Mar 2025); about 13th without it.",
    "Virat Kohli": "Most stable batter after Sooryavanshi (range 2-19, 78% top 10). Hardest batter to dismiss under pressure (96th pct).",
    "Heinrich Klaasen": "Strong in middle and death overs; top 10 in 51% of resamples. Gets out more often under pressure (43rd pct).",
    "Shreyas Iyer": "Rising form (rank 4 in 2025-26). 58% of value from his best 3 matches, so 2nd most concentrated among the picks.",
    "Abhishek Sharma": "Powerplay pressure batter (85% of value in overs 1-6). Better against tough bowlers than against others; improving every season.",
    "Sai Sudharsan": "Low pressure SR for a top-10 batter (154, 42nd pct) but very hard to dismiss (95th pct).",
    "Phil Salt": "Flag: faced the weakest attacks of the top 10 and dipped in 2026 (F 1.2 in 11 matches). Opponent-adjusted rank still 8th.",
    "Suryakumar Yadav": "Long record (107 matches in window). Rank 48 in 2025-26 alone, so the pick leans on 2023-24.",
    "Tim David": "Finisher; 65% of value from his best 3 matches, drops to 16th without his best one. Top 10 in 28% of resamples.",
    "Rashid Khan": "Rises to 1st once small samples are shrunk (122 matches). Pressure economy 7.4 (94th pct).",
    "Sunil Narine": "Faced the toughest batting of anyone (average opponent strength 12.7). Pressure economy 7.1 (96th pct).",
    "Mujeeb Ur Rahman": "Most stable bowler (top 10 in 64% of resamples). Flag: faced weak batting (13% of balls vs the toughest quarter), but still positive against them under pressure.",
    "Jasprit Bumrah": "Economical with lots of dots under pressure (92nd pct), few pressure wickets (7th pct).",
    "Axar Patel": "Longest record (135 matches), range 5-58; pressure economy 7.6 (90th pct).",
    "Kuldeep Yadav": "Faced strong batting (11.6); pressure dots low (17th pct) but wickets average.",
    "Nathan Ellis": "Judgment pick (score rank 13) in place of Taskin Ahmed: faced strong batting (10.0), good recent form (rank 8 in 2025-26).",
    "Josh Hazlewood": "Highest observed F among long-record pacers; top 10 in 58% of resamples; pressure dots 44% (95th pct).",
    "Varun Chakravarthy": "Faced strong batting (11.4); steady across all checks (73rd-81st pct).",
    "Abrar Ahmed": "Judgment pick (score rank 11) in place of Wanindu Hasaranga: best pressure economy near the top (6.3, 98th pct), opponent-adjusted 8th. Flag: faced weak batting (16% vs the toughest quarter).",
}


def check_numbers(fin):
    """Key numbers quoted in the text must match their sources."""
    for role in ["batters", "bowlers"]:
        top = fin[role].head(10).name.tolist()
        overrides = {"Taskin Ahmed": "Nathan Ellis", "Wanindu Hasaranga": "Abrar Ahmed"}
        submitted = [overrides.get(n, n) for n in top]
        assert submitted == P31[role], (role, submitted)
    assert FACTS["balls_total"] == 201018
    assert FACTS["ashutosh"]["best_share_%"] == 55
    assert abs(FACTS["t32"]["Batters"]["T1 player halves"][1] - 0.411) < 1e-9
    log = (ROOT / "analysis" / "ASSUMPTIONS_LOG.md").read_text()
    assert "| P31 |" in log and "| T35 " in log
    print("number checks: PASS")


# ---------------------------------------------------------------- content
def cover(story):
    story += [Spacer(1, 40 * mm), p("SupeRR Selector · Season 2", "subtitle"),
              p("Who performs under pressure?", "title"),
              p("Ranking the top 10 T20 batters and top 10 T20 bowlers by how they perform when the match is on the line: "
                "methodology, evidence and results", "subtitle"), Spacer(1, 10 * mm)]
    rows = [["", ""], ["Data", "The 6 supplied CSVs: IPL 2022-2026, T20Is 2022-2026 and two A-team events; 201,018 deliveries in 867 matches"],
            ["Question", "Which T20 batters and bowlers perform best under pressure? (Not an auction or retention recommendation.)"],
            ["Answer", "Two top-10 lists (Section 12), each with a rank range, the evidence behind every pick and the two judgment calls we made"],
            ["Method in one line", "Pressure = how much each ball can change who wins (a win-probability model) plus five cricket rules; "
                                   "performance = the win chance a player adds per match on those balls, shrunk for sample size"],
            ["Analyst", "B Aadarsh"], ["Date", date.today().strftime("%d %B %Y")]]
    story += table(rows, widths=[0.22, 0.78], header=False, zebra=False)
    story += [Spacer(1, 12 * mm),
              p("Every number in this report is produced by re-runnable scripts in <b>analysis/</b> (listed in Appendix B) and every "
                "choice is recorded with its reason in <b>analysis/ASSUMPTIONS_LOG.md</b>. Decision IDs such as <b>P29</b> or test IDs "
                "such as <b>T32</b> point to that log (index in Appendix A).", "small"),
              NextPageTemplate("body"), PageBreak()]


def contents(story):
    toc = TableOfContents()
    toc.levelStyles = [S["toc1"], S["toc2"]]
    story += [Paragraph("Contents", ParagraphStyle("toctitle", parent=S["h1"])), toc, PageBreak()]


def executive(story, fin):
    story += h1("Executive summary")
    story.append(p("<b>The question.</b> Using only the supplied ball-by-ball data, rank the 10 T20 batters and 10 T20 bowlers who perform "
                   "best under pressure. The organisers judge three things: how pressure is defined, how performance is evaluated, "
                   "and the methodology. This report covers all three in full, including the tests that failed and the ideas we "
                   "dropped, so a reader can see why each choice was made."))
    story.append(p("<b>The answer.</b>"))
    rows = [["#", "Batters", "Bowlers"]] + [[i + 1, P31["batters"][i], P31["bowlers"][i] + (" *" if P31["bowlers"][i] in ("Nathan Ellis", "Abrar Ahmed") else "")]
                                           for i in range(10)]
    story += table(rows, widths=[0.06, 0.47, 0.47], caption="Final submitted top 10s (decision P31). * = judgment pick replacing a "
                   "higher-scored bowler after the final checks (Taskin Ahmed, Wanindu Hasaranga); see Section 12.4.")
    story.append(p("<b>How we defined pressure.</b> A ball is high-pressure when it can swing the result. We built a win-probability model "
                   "from runs, wickets, balls left and target (checked on matches it never saw), and measured each ball's "
                   "<i>leverage</i>: how far the win chance can move on that ball compared with an average ball. Five cricket rules "
                   "add what the model cannot see: knockouts, a debut batter's first balls, dot balls piling up in the powerplay of a "
                   "big chase, other powerplay dot build-ups, and a debut bowler who has just been hit. One ball can count at most 15 times an "
                   "ordinary ball."))
    hp = FACTS["high_pressure_share"]
    story.append(p(f"<b>How we measured performance.</b> For each ball we take the change in the batting side's win chance (win probability "
                   f"added, WPA), weighted by our pressure rules, and average it per match: the <b>F score</b>. High-pressure balls "
                   f"(weight 1.5+) are only {hp['bat']['balls_%']:.0f}% of balls faced but carry {hp['bat']['abs_F_%']:.0f}% of batters' F "
                   f"({hp['bowl']['balls_%']:.0f}% and {hp['bowl']['abs_F_%']:.0f}% for bowlers). Scores are shrunk towards the average "
                   "according to how much evidence each player has. Batters are scored on the last four years at half strength; bowlers on "
                   "all years at full strength, with 10% for bouncing back after conceding a boundary."))
    story.append(p("<b>What we found along the way</b>"))
    story += bullets([
        "<b>Pressure changes how everyone plays</b>: batters play about 1.1 more risky shots per 100 balls and bowlers send down about 1.2 "
        "more full tosses. But <b>doing better than your own normal under pressure is not a repeatable skill</b> in this data: the "
        "'clutch delta' has a true-skill spread of about zero (trust 0.00). So we rank pressure performance itself, not the gap to normal.",
        "Of nine ways to rank, <b>F (win % added per match) was the most repeatable</b> (0.38 batters, 0.39 bowlers on split halves). "
        "Every blend with other measures was less repeatable, so the others are shown as context only.",
        "Chases carry 62% of all batting pressure weight; leverage in a chase's death overs averages 2.05 against 0.78 when batting first.",
        "<b>Uncertainty is large and we show it.</b> Even good T20 rankings move a lot between samples: the past top 10 finds only 1-3 of the "
        "next period's top 10 under any method we tried. Every pick has a 90% rank range from 300 whole-match resamples.",
        "Two independent reviews (Astra 6.2 and Codex) re-ran the work. They found two real bugs (no-result matches inside F; "
        "super-over balls scored as zero). Both were fixed before the final ranking.",
        "Final checks (strike rate, economy, robustness to removing a player's best games, opposition strength) led to "
        "<b>two transparent judgment overrides</b> among the bowlers and four written flags.",
    ])
    story.append(fig("f01_pipeline", "The pipeline from raw deliveries to the final lists. Darker boxes are the core definitions."))


def s1_approach(story):
    story += h1("1. The brief and how we worked")
    story += h2("1.1 What was asked")
    story.append(p("The organisers' brief: identify the top 10 T20 batters and top 10 T20 bowlers who perform best under pressure, using the "
                   "supplied data. A clarifying email added: <i>you're not recommending players for Rajasthan Royals to retain or pick at the "
                   "auction</i>. So availability, salary and squad fit are out of scope. The only exclusions we made were players who have "
                   "retired from the IPL (Section 9). Submissions are judged on how pressure is defined, how performance is evaluated and "
                   "the methodology; the format is free."))
    story += h2("1.2 Principles we kept to")
    story += bullets([
        "<b>The supplied data ranks; outside data only checks.</b> External sources (Cricsheet) were used to validate scorecards, find true "
        "debut dates (exception E1) and recover two missing super overs (exception E2). They never fed the ranking (decisions P6, P18b).",
        "<b>Every number is re-runnable.</b> All work lives in scripts in analysis/ (Python, pandas, scikit-learn), writing to outputs/. "
        "No hand-edited tables.",
        "<b>Every choice is written down.</b> The assumptions log holds 17 data assumptions (D), 4 known data gaps (G), 50 analyst "
        "decisions (P) and 35 technical notes and tests (T), each with its reason and status.",
        "<b>Test before trusting.</b> Each candidate method was judged by how repeatable it is (does it rank the same players highly on "
        "different matches?) and whether it predicts later seasons, not by whether its top 10 looked right.",
        "<b>Flag surprises instead of hiding them.</b> Where something looked wrong (a typo in a result, a rain-ended chase with a "
        "misleading target, a player whose rank rests on one innings) it is reported here.",
        "<b>Independent review.</b> Two separate AI reviewers re-ran the pipeline from scratch and challenged the decisions (Section 10).",
    ])
    story += h2("1.3 How the work was organised")
    rows = [["Phase", "What it did", "Main outputs"],
            ["1  Data understanding", "Profiled every file, checked joins, cricket logic and coverage; reconciled results and a full scorecard with Cricsheet", "outputs/phase1/"],
            ["2  Match state", "Rebuilt the state before every ball: score, wickets, legal balls left on the (revised) schedule, target, required rate, phase", "phase2/match_state.csv"],
            ["3  Pressure", "Tested 60+ candidate pressure situations; built and validated a win-probability model; leverage; pressure rules; final weights", "phase3/, pressure/"],
            ["4  Ball value", "Expected runs and wickets per ball; value above expected; tested adding outside T20 leagues", "phase4/, compare/"],
            ["5  Ratings", "Skill vs luck (shrinkage); nine ranking methods; reliability tests; innings balance; clarity under pressure; eligibility", "phase5/"],
            ["Reviews", "Astra 6.2 full re-run and audit; Codex review of the opponent model", "review/, codex/"],
            ["6  Final scoring", "Bounce-back, watch-lists, recency, opponent strength, shrinkage, window, old-vs-new tests, final top 10, cricketer checks, deep dives", "final/"],
            ["7  Delivery", "Shortlist workbook (every column), this report", "final/*.xlsx, report/"]]
    story += table(rows, widths=[0.18, 0.6, 0.22], caption="Project phases.")


def s2_data(story):
    story += h1("2. The data")
    story.append(p("Six CSV files were supplied: competitions (141 rows), teams (353), matches (883), playing XIs (28,381), a "
                   "competition-team-player mapping (6,413) and ball-by-ball data (200,999 deliveries, 33 columns). After rebuilding the "
                   "match state and adding 19 recovered super-over balls (exception E2), the working table has 201,018 deliveries in "
                   "867 matches (16 abandoned matches have no balls)."))
    mt = FACTS["matches_by_type"]
    rows = [["Competition type", "Matches with balls", "Deliveries", "Notes"],
            ["IPL 2022-2026", mt["IPL"], "87,687", "5 seasons, ~74 matches each; 20 knockouts"],
            ["T20 Internationals", mt["T20I"], "106,346", "23 teams incl. associates (UAE, Netherlands, Hong Kong...); 5 knockouts"],
            ["A-team events", mt["A-team"], "6,985", "Emerging Teams Asia Cup 2024, Asia Cup Rising Stars 2025; used only for 'new' players (P1, P1b)"]]
    story += table(rows, widths=[0.22, 0.15, 0.13, 0.5], caption="What the data covers.")
    story.append(fig("f02_coverage", "Matches with ball-by-ball data per calendar year (year from match_date; split seasons such as '2022/23' ignored, D17).", 0.85))
    story.append(p("Players: 888 different batters and 647 different bowlers appear. Most have small samples: the median batter faced "
                   "52 balls. 189 batters and 199 bowlers reach 250 balls, the threshold we later used for the main ranking (Section 9)."))
    story += h2("2.1 How the columns were interpreted")
    rows = [["ID", "Interpretation", "Evidence"],
            ["D2", "runs = runs off the bat; total on a ball = runs + extras1_runs + extras_2_runs", "Rebuilt results: winner right in 795/795 plain matches, margin exact in 794/795"],
            ["D4", "Illegal balls = wide, Overstep (no-ball) and 'other' (also a no-ball)", "'other' as legal gives 235 seven-ball overs; as illegal leaves 1"],
            ["D5/D6", "Balls faced = legal + no-balls; bowler charged bat runs + wides/no-balls, not byes/leg-byes", "Match 40725 batting and bowling figures match Cricsheet exactly"],
            ["D7", "overid is 1-based; over_ball_num and innings_ball_num count every delivery", "innings_ball_num reaches 136; legal balls must be counted separately"],
            ["D8/D9", "Revised-overs fields are in balls (72 = 12 overs); revised_target is the DLS target", "All 22 revised-target results reconcile"],
            ["D10/D11", "12 dismissal rows without a type are retired hurt; run-outs, retired out and obstruction are not bowler wickets", "Samson retired hurt in match 40725 per Cricsheet"],
            ["D13", "Players are identified by ID, never by name", "7 names belong to 2 different players (e.g. two Rashid Khans, two Haider Alis)"],
            ["D16", "bowl_speed and delivery time are not used", "39% of speeds missing or zero, 20 above 170 km/h; placeholder times"]]
    story += table(rows, widths=[0.08, 0.5, 0.42], caption="Key column interpretations (data assumptions D1-D17 in the log).")


def s3_issues(story):
    story += h1("3. Data issues found and how we handled them")
    story.append(p("We treated the pack as possibly containing deliberate traps. Each issue below was found by a check script, "
                   "confirmed, and handled by a logged decision. None was silently fixed."))
    rows = [["Issue", "Scale", "How we handled it", "Ref"],
            ["Result typo: match 20190 says 'won by 6 wickets'", "1 match", "Ball data shows 5 wickets in the chase; ball data trusted", "D14"],
            ["Revised-overs columns hold balls, not overs", "34 matches", "Read as balls; schedule and phases rebuilt from them", "D8, T3, T4"],
            ["Rain-ended chase 48610: stored target 115 is the end-of-match DLS par (Cricsheet: live target 134)", "93 balls", "Chase excluded from win probability, leverage and pressure; kept for players' usual levels", "P9, P9b"],
            ["3 other rain-stopped chases decided by DLS", "3 matches", "Kept, flagged rain_stopped_chase", "P9"],
            ["DLS results with no revised target; short first innings with no revision recorded", "3 + 15 matches", "Schedule inferred from the data or flagged", "G3"],
            ["No-result matches with balls bowled", "21 matches, 1,753 balls", "Out of F (bug found by review, fixed); kept only for usual levels", "P3, P24"],
            ["Abandoned matches with no deliveries", "16", "Nothing to do", "G1"],
            ["Super overs: 38 balls in 6 matches; 3 tied matches have none", "9 super overs", "2 recovered from Cricsheet (E2); 1 unrecoverable (Afghanistan withheld); super overs shown separately, not in F", "P2, E2, P24"],
            ["Duplicate playing-XI rows (super-over XIs)", "75 rows, 3 matches", "De-duplicated on match, team, player", "G2"],
            ["Players in balls but not in the XI; one XI player not in the mapping", "2 + 1 players", "Ball data treated as the truth for who played", "G4"],
            ["'Retire Out' and two spellings of 'Obstructing the field'", "9 rows", "Counted as dismissals, not bowler wickets", "D11"],
            ["Retired hurt rows (no type, not a wicket)", "12 rows", "Not a wicket", "D10"],
            ["Overs with 5 or 7 legal balls", "4 of ~32,000", "Kept as recorded (scorer errors)", "D15"],
            ["Same name, different players; one player, two spellings", "7 names; 1 ID", "IDs only; the IPL player wins name matches (e.g. Rashid Khan 4722)", "D13"],
            ["bowl_speed and delivery times unreliable", "39% missing speed", "Not used", "D16"],
            ["A-team balls mix in younger, weaker opposition", "6,985 balls", "Used only for players with fewer than 10 IPL + T20I matches", "P1, P1b"],
            ["Bowling eligibility counted wides and no-balls (review finding)", "3 bowlers under 250 legal balls", "None near the top; noted", "T24"]]
    story += table(rows, widths=[0.36, 0.14, 0.38, 0.12], caption="Data issues register.", font=7.2)
    story += h2("3.1 Reconciliation")
    story.append(p("Results rebuilt from the deliveries match the stored winner in all 795 plainly decided matches and the stored margin in "
                   "794 (the exception is the 20190 typo). The full scorecard of match 40725 (Delhi Capitals v Rajasthan Royals, tied, "
                   "DC won the super over) matches Cricsheet line for line. The match-state rebuild was checked for impossible states: "
                   "zero innings differ from Phase 1 totals, zero balls are bowled after all wickets fall or after the schedule ends, and "
                   "the only balls bowled after a target was reached are in the excluded 48610 chase."))


def s4_state(story):
    story += h1("4. Rebuilding the match before every ball")
    story.append(p("Everything that follows needs to know the situation each ball was bowled in. The match-state table "
                   "(analysis/p2_01_match_state.py) records, for every delivery: score and wickets before the ball, legal balls bowled "
                   "and left on the <i>scheduled</i> innings (revised for rain), the target and runs needed, required and current run rate, "
                   "the run rate needed at the start of the chase, the phase, and flags for knockouts, no-results, rain and super overs."))
    story += bullets([
        "<b>Phases scale with the schedule</b> (T3, T4): in a shortened innings the powerplay is round(6 × scheduled overs / 20) and the "
        "death overs scale the same way, so a 10-over game has a 3-over powerplay and 2 death overs.",
        "<b>Balls left come from legal deliveries</b>, never from the ball counters in the file, which also count wides and no-balls (D7).",
        "<b>A-team balls</b> are kept only for 'new' players: 122 of 159 A-team batters and 86 of 112 bowlers qualify (P1b).",
        "Share of balls by phase: powerplay 31.5%, middle 46.1%, death 22.4%.",
    ])


def s5_pressure(story):
    story += h1("5. Defining pressure")
    story.append(p("Pressure is the central idea, so we built it in four layers: (1) test which cricket situations actually change "
                   "how players perform; (2) measure how much each ball can change the result with a win-probability model; (3) add "
                   "rules for situations the model cannot see; (4) cap extreme values."))
    story.append(p("<b>Our definition:</b> a ball is under pressure in proportion to how much its outcome can change who wins the match "
                   "(its leverage), raised for knockouts, debuts and powerplay dot-ball build-ups, and capped at 15 times an ordinary ball.", "callout"))
    story += h2("5.1 Which situations change how players perform? (candidate testing)")
    story.append(p("We listed more than 60 candidate situations: ideas from cricketers, from the analyst, and from the "
                   "numbers. Each was measured two ways (analysis/p3_01_pressure_candidates.py):"))
    story += bullets(["<b>Actual vs expected</b>: runs, dots, boundaries and wickets in the situation against the average for the same "
                      "innings and over number.",
                      "<b>Within-player change</b>: the same player in the situation against the same player on his other balls, both relative "
                      "to expected. This removes the fact that different players appear in different situations, and is the fairer test."])
    story.append(fig("f03_candidates", "Within-player change for a selection of candidates (full table of 60+ rows in "
                     "outputs/pressure/01_candidates.md). For batters, positive = scores more than his own normal. For bowlers, positive = "
                     "concedes more (worse)."))
    rows = [["Group", "Situations", "Use"],
            ["Accepted", "Chase with required rate 10+ (batters +13.6 runs/100 vs own normal, +0.9% wickets); close finish (last 30 balls, "
                         "0.8-2 runs/ball needed); new batter after a collapse (-34.7 vs own normal); close 19th over of a live chase; "
                         "super overs; knockouts; true debuts", "Feed the leverage model and the pressure rules"],
            ["Secondary", "Rest of the over after a boundary on balls 1-2 (bowlers concede +10.7); ball after conceding a boundary (+15.8); "
                          "after being hit on the stock ball; dot streak while partner scores", "Bounce-back score for bowlers (Section 7.6)"],
            ["Rejected", "Form (50+ last innings, 3+ wickets last match), spot at risk, a dot streak alone, captaincy, over number alone "
                         "(6th, 19th, 20th over: effect within 1-3 runs of zero once the over average is allowed for)", "Not used"],
            ["Not measurable", "'Too many opinions' / lack of clarity from team talk", "Stated as a limitation"]]
    story += table(rows, widths=[0.13, 0.62, 0.25], caption="Outcome of candidate testing (decisions P7, P8).")
    story.append(p("Over number on its own is not pressure: in the 19th over bowlers perform at exactly their own normal for that over. "
                   "Pressure in death overs comes from the match situation, which the leverage model captures directly (P8). A close "
                   "19th over in a live chase does raise runs conceded (+4.7), and leverage gives exactly those balls the weight."))
    story += h2("5.2 The win-probability model")
    wp = FACTS["wp"]
    story.append(p("For every ball we estimate the chance that the batting side wins, using only the match situation: runs, wickets in "
                   "hand, balls left and (in a chase) the target. Team strength, venue and players are deliberately left out (T6): "
                   "pressure should describe the situation, not who is playing. The model works backwards from the end of each innings "
                   "and is then calibrated per innings (temperature scaling, T9). It was tested on 5 folds grouped by match, so every "
                   "score comes from matches the model never saw."))
    rows = [["Innings", "Log loss (coin flip 0.693)", "Brier (coin flip 0.250)", "AUC (0.5 = guessing)", "Gradient boosting log loss"],
            ["Batting first", f"{wp['1']['log_loss']:.3f}", f"{wp['1']['brier']:.3f}", f"{wp['1']['auc']:.3f}", "0.640"],
            ["Chasing", f"{wp['2']['log_loss']:.3f}", f"{wp['2']['brier']:.3f}", f"{wp['2']['auc']:.3f}", "0.403"]]
    story += table(rows, widths=[0.2, 0.2, 0.2, 0.2, 0.2], caption="Win-probability model quality on unseen matches (lower log loss and Brier = better).")
    story.append(fig("f04_calibration", "Calibration: when the model says 70%, does that side win about 70% of the time? Points near the "
                     "diagonal mean yes. Batting-first predictions are harder (little is known early), so the model stays near 50%.", 0.95))
    rows = [["Situation", "Chasing side's win chance"], ["Target 160, start of chase", "67%"], ["Target 180", "48%"], ["Target 220", "20%"],
            ["Need 60 off 36, 7 wickets in hand", "61%"], ["Need 60 off 36, 2 wickets in hand", "10%"], ["Need 12 off 6, 5 wickets", "59%"],
            ["Need 12 off 6, 1 wicket", "28%"], ["Need 2 off 1, 3 wickets", "57%"]]
    story += table(rows, widths=[0.6, 0.4], caption="Sanity checks on situations every cricket fan understands.")
    story += h2("5.3 Leverage: how much is at stake on each ball")
    story.append(p("<b>Leverage index (LI)</b> = how far the win chance can swing on this ball (between its good and bad outcomes, weighted by "
                   "how likely each is), divided by the swing on an average ball. LI = 1 is an ordinary ball; LI = 3 means three times as much "
                   "is at stake. We use raw leverage (P10), so chases count more than batting first. That matches the analyst's view that "
                   "chasing a rising rate is where pressure peaks."))
    li = FACTS["li_share"]
    story.append(p(f"Leverage is concentrated: {li['LI>1']}% of balls have LI above 1, {li['LI>1.5']}% above 1.5, {li['LI>2']}% above 2, "
                   f"{li['LI>3']}% above 3 and only {li['LI>5']}% above 5. The highest single ball (LI 36) is the last ball of a "
                   "rain-shortened India chase needing 4 to win. Super-over balls get the 99th-percentile LI of regular balls (4.43, T8)."))
    story.append(fig("f05_leverage", "Average leverage by innings and phase. Bars = average ball; dash = 90th-percentile ball. A chase's "
                     "death overs average 2.05 (90th percentile 4.5); first-innings balls rarely exceed 1."))
    story += h2("5.4 Pressure rules: what the model cannot see")
    story.append(p("The win-probability model sees only the scoreboard. Cricketers told us some pressure does not show on it: a knockout, a "
                   "debut, a big chase where dot balls are piling up early. Each rule was tested on the data before it was accepted "
                   "(P11-P13). Boosts are not stacked: a ball that qualifies twice gets the larger, not the product (T10)."))
    rows = [["Rule", "Applies to", "Balls changed", "Evidence / reason"],
            ["Knockout ×1.5 where LI > 1", "both", "2,192 (1.1%)", "Playoffs and finals carry stakes the scoreboard cannot show; only high-stakes knockout balls are raised"],
            ["Debut batter: first 10 balls ×1.5 where LI > 1", "batting", "623", "True debutants score 20 runs/100 below expected on their first 10 balls"],
            ["Powerplay, 6+ team dots, big chase (start RRR ≥ 10): weight at least 1.5", "batting", "4,377", "Batters in this spot score +20 vs own normal: they are forced to attack"],
            ["Powerplay, 6+ team dots, other games (not low chases): weight at least 1.0", "batting", "22,596", "Analyst judgment: missed runs build pressure; small data effect"],
            ["Debut bowler hit for a boundary or 8+ in first 3 balls: next 3 balls at least 1.5", "bowling", "287", "Debut bowlers concede +22 runs/100 after being hit early"],
            ["Cap: no ball counts more than 15 × an ordinary ball", "both", "118 (0.06%)", "Stops single last-ball finishes dominating; rankings with no cap correlate 0.995"]]
    story += table(rows, widths=[0.36, 0.1, 0.13, 0.41], caption="The five pressure rules and the cap (P11, P12, P13, P15). Together the rules add only about 5% of all pressure weight, so leverage still does most of the work.")
    story += h2("5.5 What the final pressure weight looks like", need=105)
    story.append(fig("f06_heatmap", "Average batting pressure weight by over and wickets down (cells with 30+ balls). Batting first, "
                     "pressure is flat and low. In a chase it climbs towards the end, most of all with 3-7 wickets down: the "
                     "classic 'one more big over' finish."))
    story.append(p("61.8% of all batting pressure weight sits in chases and 38.1% in first innings (0.1% super overs). That lean is real cricket, "
                   "not a quirk: chases decide matches ball by ball. We checked it does not unfairly favour players who chase more "
                   "(Section 7.5)."))


def s6_value(story):
    story += h1("6. From pressure to performance")
    story += h2("6.1 First approach: runs above expected")
    story.append(p("Our first measure valued each ball in runs: runs scored minus the runs expected in that situation, minus a wicket "
                   "cost when a batter is out (T12, T13). Expected runs and wicket chances come from gradient-boosting models that beat the "
                   "simple 'same over' average on unseen matches. The wicket cost depends on the state of the game: losing a wicket "
                   "with 84 balls left and 4 in hand costs about 15 runs, with 6 balls left about 1 run."))
    story.append(p("From this we computed, for every player, a <b>normal</b> level (all balls), a <b>pressure</b> level (balls weighted by "
                   "pressure) and their difference, the <b>delta</b>: how much better or worse a player is under pressure than he usually is. "
                   "The original plan (P16) was to rank on an equal blend of pressure level and delta."))
    story += h2("6.2 Is 'clutch' a real, repeatable skill?")
    story.append(p("Before trusting any number we asked how much of it is skill and how much is luck. Empirical-Bayes shrinkage splits the "
                   "spread between players into true-skill spread and noise from small samples (analysis/p5_01_ratings.py, 500 resamples)."))
    story.append(fig("f09_delta", "True-skill spread vs noise for each measure (main-list players). Trust = the share of a player's own number "
                     "that survives shrinkage. Delta has essentially no skill spread, so every player's delta shrinks to the average."))
    story.append(p("<b>The key finding (T20).</b> Pressure level is partly skill (trust about 0.25). But <b>delta, performing better than "
                   "your own normal under pressure, has a true-skill spread of zero for batters and 0.5 runs/100 for bowlers, against "
                   "noise of about 7</b>. Split-half reliability is -0.04 and -0.06: a player who looks 'clutch' in half his matches is no "
                   "more likely to look clutch in the other half. This matches the wider sports-analytics finding that clutch is mostly not a "
                   "stable individual skill. It changed our plan: we rank how well players <i>perform in pressure situations</i>, "
                   "not how much they rise above their own normal. The blend in P16 was dropped (its delta half carried no information, and "
                   "z-scoring a near-constant column produced exploding scores in an early watch-list, a bug we caught here).", "callout"))
    story += h2("6.3 Nine ways to rank, tested for repeatability")
    rows = [["Method", "What it measures"],
            ["A  Pressure level", "Pressure-weighted runs above expected per 100 balls"],
            ["B  Pressure + normal", "50/50 blend of pressure level and normal level"],
            ["C  High-pressure only", "Runs above expected on balls with weight 1.5+ only"],
            ["D  Consistency", "Share of high-pressure matches where the player beat expected"],
            ["E  Total impact", "Sum of pressure-weighted value (rewards doing it often)"],
            ["F  Win % added per match", "Change in the batting side's win chance the player caused, per match"],
            ["G  Failure rate", "Share of high-pressure matches with a clearly bad outcome (lower = better)"],
            ["H, I  Combinations", "Standardised A+F; A+D+F"]]
    story += table(rows, widths=[0.28, 0.72], caption="The ranking methods compared (analysis/p5_02_ranking_options.py).")
    story.append(fig("f08_methods", "Repeatability of each method: rank players on odd matches and on even matches, correlate, and scale up "
                     "to full length (Spearman-Brown). Higher = more skill, less luck."))
    story.append(p("F was the most repeatable for both roles (0.38 batters, 0.39 bowlers). It also measures exactly what pressure means: "
                   "the change in who is likely to win. Small blends (80% F + 20% of A, B, D, E or G) were all <b>less</b> repeatable than F "
                   "alone (for example batters 0.42 to 0.36 with A), so the other methods became columns, not parts of the score (P19, P19b)."))
    story += h2("6.4 The F score: win probability added, with our pressure rules")
    story.append(p("Win probability added (WPA) already contains leverage: a ball with more at stake moves the win chance more. To apply our "
                   "rules (knockouts, debuts, dot build-ups, cap) without counting leverage twice, each ball's WPA is multiplied by "
                   "(capped pressure weight ÷ leverage). On a ball no rule touches, that ratio is 1 and the ball keeps its plain WPA."))
    story.append(p("F (per player, per match)  =  100 × Σ over the player's balls of  WPA × min(pressure weight, 15) ÷ LI<br/>"
                   "F (player)  =  average of F over his matches<br/>"
                   "Bowlers: WPA sign reversed (a wicket or dot that lowers the batting side's chance is good for the bowler)<br/>"
                   "Balls: regular innings (1-2) only, usable states only, no-result matches out, super overs shown separately", "formula"))
    hp = FACTS["high_pressure_share"]
    story.append(fig("f07_share", f"How much of F comes from high-pressure balls. Batting: {hp['bat']['balls_%']}% of balls carry "
                     f"{hp['bat']['abs_F_%']}% of the total size of F; bowling: {hp['bowl']['balls_%']}% and {hp['bowl']['abs_F_%']}%.", 0.85))
    story.append(p("Adding the rules made batting F slightly more repeatable (0.38 to 0.42) and left bowling unchanged (0.39 to 0.38); "
                   "rank agreement with raw WPA is 0.99. A worked example: a debut batter's first ball in a knockout chase with LI 2.0 "
                   "has pressure weight 3.0 (2.0 × 1.5), so his WPA on that ball counts 1.5 times its plain value."))


def s7_more(story):
    story += h1("7. Testing and refining the score")
    story += h2("7.1 How we tested reliability")
    story.append(p("A ranking is only useful if it reflects something that persists. We compared five tests (T21, "
                   "analysis/p5_04_reliability_tests.py), because the first one we used turned out to flatter one method:"))
    rows = [["Test", "How it works", "What it tells you"],
            ["T1 odd/even matches", "Rank on odd-numbered matches and on even ones, correlate", "Quick, but can flatter measures that move with season patterns"],
            ["T2 random halves (200×)", "Split each player's matches at random 200 times; average", "Main measure of repeatability"],
            ["T2b whole-fixture halves", "Split by match, so one match never sits in both halves", "Stricter; removes shared-match effects"],
            ["T3 early vs late", "First half of each player's career vs second half", "Does it persist over time?"],
            ["T4 past predicts future", "Score from matches before a date vs F after it", "Reality check: would it have picked the right players?"],
            ["T5 bootstrap", "Resample whole matches 300-500 times and re-rank", "How stable the top 10 / top 30 is; gives rank ranges"]]
    story += table(rows, widths=[0.22, 0.45, 0.33], caption="Reliability tests.")
    story.append(fig("f11_tests", "Reliability of the final score, F, D, A and E under four tests (T21). For batters, odd/even made D look as "
                     "good as F (0.41 vs 0.48); on random halves D fell to 0.25 against F's 0.44."))
    story.append(p("<b>A correction we made.</b> On the odd/even test, a 70% F + 30% D blend looked best for batters and was adopted "
                   "(P19). The wider tests showed odd/even had flattered D. On random halves, early-vs-late and future prediction, F alone "
                   "was better or equal, so the blend was reversed (P19b): batters and bowlers are both ranked on F, with D as a column.", "warn"))
    story += h2("7.2 Clarity under pressure: 'pressure affects clarity, not skill'")
    story.append(p("A cricketer's suggestion: pressure clouds decisions rather than removing ability. We tested it with decision "
                   "markers compared against the same situation (phase × innings × wickets × required-rate band) on balls with weight "
                   "1.5+ (T23, analysis/p5_06_clarity.py)."))
    story.append(fig("f10_clarity", "Left: how much each marker changes under pressure for players in general (90% range). Right: whether a "
                     "player's own change repeats (200 random match splits). Only batters' risky-shot choice is a repeatable trait."))
    story += bullets([
        "<b>The general effect is real.</b> Under pressure batters play about 1.1 more risky shots per 100 balls (slogs, scoops, reverses, "
        "switch hits, hooks, upper cuts, paddle sweeps); bowlers bowl about 1.2 more full tosses and 0.3 more wides/no-balls per 100 balls.",
        "<b>Who copes better is mostly not repeatable.</b> Only batters' risky-shot shift repeats (0.24). Run-outs, getting out after "
        "dots, wides and full tosses: about 0.",
        "<b>Conclusion.</b> The data supports the cricketer's idea (pressure changes how everyone plays) and refines 'clutch is luck': "
        "the change is universal; individual differences in it are mostly noise. Markers are shown as columns, not scored (P23).",
    ])
    story += h2("7.3 Shrinkage: trusting big samples more than small ones")
    tr = FACTS["trust"]
    story.append(p("A player with 12 matches and a great average may simply have been lucky. Empirical-Bayes shrinkage pulls each "
                   "player's F towards the pool average by an amount set by the data: the spread of true skill between players (tau) "
                   "against the noise in that player's own average (his match-to-match variance ÷ matches)."))
    story.append(p("trust  =  tau ÷ (tau + variance_i ÷ matches_i)<br/>"
                   "tau  =  max(0, variance of player means − average of (variance_i ÷ matches_i))<br/>"
                   "shrunk F  =  pool mean + trust × (player's F − pool mean)<br/>"
                   "half strength:  trust'  =  1 − 0.5 × (1 − trust)", "formula"))
    story.append(fig("f12_trust", f"How much of a player's own F is kept, by matches played, using the pool's actual tau and median "
                     f"variance. Batters (half strength): {tr['batters']['trust_at_25']:.2f} kept at 25 matches, {tr['batters']['trust_at_100']:.2f} at 100. "
                     f"Bowlers (full strength): {tr['bowlers']['trust_at_25']:.2f} and {tr['bowlers']['trust_at_100']:.2f}.", 0.85))
    story.append(p("Using each player's own variance matters: a steady player's average is trusted sooner than a boom-or-bust one's. Shrinkage "
                   "made bowler rankings more repeatable (0.357 to 0.372) and better at predicting the next seasons (0.211 to 0.254), so "
                   "bowlers use full shrinkage (P28). It moved Sufiyan Muqeem from 1st to 28th (12 matches, very high F) and Rashid Khan "
                   "from 13th to 1st (122 matches)."))
    story += h2("7.4 The batter window: last four years, half shrinkage")
    story.append(p("For batters, full shrinkage over all years did not predict better and was harsh on long careers. The analyst's view: "
                   "use the last four years (matches since 18 Nov 2022, dropping 18% of player-matches) with lighter shrinkage. We "
                   "tested all six combinations (T31):"))
    rows = [["Batters", "Repeatability", "Predicts 2025-26"],
            ["All years, observed (old score)", "0.388", "0.211"], ["All years, half shrink", "0.406", "0.212"],
            ["All years, full shrink", "0.453", "0.200"], ["Last 4 years, observed", "0.407", "–"],
            ["Last 4 years, half shrink (final)", "0.430", "–"], ["Last 4 years, full shrink", "0.463", "–"]]
    story += table(rows, widths=[0.5, 0.25, 0.25], caption="Batter window and shrinkage options (T31). Future prediction cannot be measured "
                   "for the window versions with this cut-off because the window overlaps the test period.", highlight={5: LIGHT})
    story.append(p("Full shrinkage was most repeatable but pushed Sooryavanshi (top 10 in 93% of resamples) down to 8th, against the clear "
                   "evidence of his exceptional output; half strength was the balance the analyst chose (P29). For bowlers the 4-year "
                   "window made rankings <b>less</b> repeatable (0.381 to 0.265), so bowlers keep all years."))
    story += h2("7.5 Does F favour chasers?")
    story.append(p("Chases give bigger swings both ways, not a higher average: per-match F averages 0.52 batting first and 0.70 chasing for "
                   "batters, but the spread doubles (7.8 vs 14.9). Players' chase share has a median of 48% and correlates 0.05 with F, so "
                   "careers balance out. An innings-balanced F agreed with F at 0.97 and kept 27 of the top 30, so we kept raw F, which "
                   "matches the view that chases carry more pressure (T22). Splits matched on innings mix gave the same reliability as "
                   "random splits, so match conditions are not distorting the tests."))
    story += h2("7.6 Bounce-back for bowlers (10%)")
    story.append(p("Bowlers concede about 11 more runs per 100 balls than expected for the rest of an over after being hit for a "
                   "boundary. The analyst's view: recovering from that is a real pressure skill. Bounce-back = runs above expected on "
                   "the rest of the over after conceding a boundary, minus the bowler's own normal. On its own it is weakly repeatable "
                   "(0.12), so it gets a small weight (P14d, P14e):"))
    rows = [["Bowler score", "Repeatability", "Top 10 same as F alone", "Top 40 same"],
            ["F alone", "0.39", "10", "40"], ["90% F + 10% bounce-back (final)", "0.36", "10", "40"],
            ["80% F + 20% bounce-back", "0.31", "9", "36"], ["Bounce-back alone", "0.12", "–", "–"]]
    story += table(rows, widths=[0.4, 0.2, 0.25, 0.15], caption="Bounce-back weight (outputs/final/08_bounce.md).", highlight={2: LIGHT})
    story += h2("7.7 Opponent strength (shown, not scored)")
    story.append(p("Hitting Bumrah should count for more than hitting a weak associate bowler. We fitted a ridge regression on every ball "
                   "(value ~ own player + opponent, alpha 300 chosen by match-grouped cross-validation) to estimate each opponent's "
                   "strength (T29). Batters' schedules barely differ (top 10 unchanged). Bowlers' differ a lot: IPL bowlers face much "
                   "stronger batting than associate bowlers."))
    story.append(p("An independent review (Codex, T30) reproduced the model and then refitted it inside each half of the data: the "
                   "adjusted bowler ranking became <b>less</b> repeatable (0.361 to 0.316) and the batter ranking gained nothing. Because a "
                   "bowler who always meets weak batting looks consistently good for a schedule reason, this is a fairness-versus-stability "
                   "judgment. We chose: opponent strength as a column and evidence for close calls, not part of the score (P26). It decided "
                   "one final pick (Section 12.4)."))
    story += h2("7.8 Outside leagues: tried and set aside")
    story.append(p("We tested adding other T20 leagues (SA20, BBL, CPL, PSL and others, from a local Cricsheet copy, read-only) to give "
                   "players bigger samples. The models did not get better on the supplied matches (changes of ±0.2%), the rankings "
                   "changed a lot (top-10 overlap 4/10), and the attempt to estimate how a league's balls translate to IPL/T20I level "
                   "failed its own check (T19). League data is therefore not used in the ratings (P18b); it appears only as a count of "
                   "'extraordinary clutch moments' in the last three years, as evidence (P18c)."))


def s8_final_tests(story):
    story += h1("8. Final score and its validation")
    story.append(p("The final scores (decisions P28, P29, P30):", "body"))
    story.append(p("Batters:  score = half-shrunk F over matches since 18 Nov 2022 (8+ matches in that window)<br/>"
                   "Bowlers:  score = 0.9 × z(full-shrunk F, all years) + 0.1 × z(bounce-back)      z clipped at ±3", "formula"))
    story += h2("8.1 Is the final score better than the earlier one?")
    story.append(p("Asked directly by the analyst, we compared the final scores with the earlier ones (batters: observed F, all years; "
                   "bowlers: observed F + 10% bounce-back) on every test, refitting shrinkage inside each half so neither version could "
                   "see the data it was tested on (T32, analysis/p6_10_old_vs_new.py)."))
    t32 = FACTS["t32"]
    rows = [["Test", "Batters old", "Batters new", "Bowlers old", "Bowlers new"]]
    for k, lab in [("T1 player halves", "Random player halves (200)"), ("T2 fixture halves", "Whole-fixture halves (200)"),
                   ("T3 early vs late", "Early vs late"), ("T4 2024-01-01 corr", "Predict after 1 Jan 2024"),
                   ("T4 2024-07-01 corr", "Predict after 1 Jul 2024"), ("T4 2025-01-01 corr", "Predict after 1 Jan 2025"),
                   ("T4 2024-07-01 top30 found", "Future top 30 found (Jul 2024)"), ("T5 top10 kept in resamples %", "Top 10 kept in 300 resamples (%)"),
                   ("T5 top30 kept in resamples %", "Top 30 kept in resamples (%)")]:
        b, w = t32["Batters"][k], t32["Bowlers"][k]
        d = 1 if "%" in k else (0 if "found" in k else 3)
        rows.append([lab, fmt(b[0], d), fmt(b[1], d), fmt(w[0], d), fmt(w[1], d)])
    story += table(rows, widths=[0.36, 0.16, 0.16, 0.16, 0.16], caption="Old vs new scores (T32).")
    story.append(fig("f13_oldnew", "Old vs final scores on the correlation tests."))
    story.append(p("<b>Reading.</b> For batters the new score is more repeatable on every split test and no worse at predicting. For "
                   "bowlers it predicts later seasons better at all three cut-offs (e.g. 0.252 to 0.306), the strongest test we have, but its exact "
                   "top 10 moves more when matches are resampled (51% to 41% kept). The analyst kept the new scores for both (P30) and treats "
                   "bowler places around 8-14 as close calls. Under every version, the past top 10 found only 1-3 of the future top 10."))
    story += h2("8.2 Uncertainty: rank ranges")
    story.append(p("Each player's rank was recomputed on 300 resamples of whole matches (a match is drawn with all its balls, so "
                   "players in the same match move together). The 90% range and the share of resamples in which the player is top 10 "
                   "are shown with every pick. Watch-list players with 10+ matches were scored in the same pool by the same rules (T33): "
                   "neither top 10 changed."))
    story.append(fig("f14_ranges_batters", "Batters: final combined-pool top 25, rank (dot) and 90% range (line). Percent = share of resamples in the top 10."))
    story.append(fig("f14_ranges_bowlers", "Bowlers: final combined-pool top 25. 'Not picked' / 'picked' mark the two judgment overrides (Section 12.4)."))


def s9_pool(story):
    story += h1("9. Who was eligible")
    story += bullets([
        "<b>Main ranking</b>: 250+ balls faced or bowled, and played in 2025 or 2026 (P5b, P17). 250 balls is about 15-20 innings: enough "
        "to estimate, without shutting out new players.",
        "<b>Watch-list</b>: 100-249 balls and active in 2025/26, labelled Emerging (debut 2024+) or Limited-chance veteran, scored the same "
        "way with half-strength shrinkage. Batting watch-list limited to players who usually bat 1-7 (an early bug had filled it with "
        "bowlers who rarely bat). 10+ matches needed (P25b).",
        "<b>Exclusions</b>: only players who have retired from the IPL: R Ashwin, Andre Russell, Mohit Sharma, MS Dhoni, Faf du Plessis "
        "(P22b). All countries are included. An earlier choice to drop Pakistan and Bangladesh players (an auction view) was reversed once the "
        "organisers confirmed this is not an auction exercise. Retained players were never removed.",
        "<b>Result</b>: 162 batters and 180 bowlers in the main pool; 45 batters and 36 bowlers added from the watch-lists for the combined check.",
    ])
    story.append(p("Two notes for readers: Glenn Maxwell and Moeen Ali skipped IPL 2026 but have not retired, so they stay eligible; Mark "
                   "Wood has retired from internationals only. Recency was checked separately (T28): a time-weighted version (half-life 2 years) "
                   "keeps 8/10 batters and 7/10 bowlers, and each pick's 2025-26 rank is shown in the workbook."))


def s10_reviews(story):
    story += h1("10. Independent reviews")
    story.append(p("Two reviews were run in separate copies of the project, with read-only data access and no network use."))
    story += h2("10.1 Astra 6.2: full re-run and audit (T24, T25, P24)")
    story.append(p("Reproduced 48 of 51 outputs byte for byte (the three differences were a legacy comparison report). Findings and what we did:"))
    rows = [["Finding", "Our response"],
            ["Bug: no-result matches were counted in F (a missing pressure weight fell back to 1)", "Fixed: no-results out of F everywhere (P3, P24)"],
            ["Bug: all 57 super-over balls had missing WPA, filled with zero, so 'super overs = maximum pressure' never reached F", "Super overs shown separately as evidence, not in F (P24)"],
            ["F more repeatable than 70F/30D for batters (0.39 vs 0.29 on random halves)", "Confirmed by our tests; batters moved to F only (P19b)"],
            ["Associate opposition inflates bowlers' F (+5.0, 95% interval 3.2 to 6.9)", "Led to the opponent model (T29) and the column (P26)"],
            ["Bowling eligibility counted wides and no-balls (3 bowlers under 250 legal balls)", "Noted; none near the top"],
            ["Run-outs of the non-striker and byes are credited to the striker / bowler in F", "Accepted limitation of a team-swing measure"],
            ["Recommended observed F with shrunk rank and rank ranges shown", "Rank ranges adopted; shrinkage later made part of the score (P28, P29)"]]
    story += table(rows, widths=[0.58, 0.42], caption="Astra review findings.")
    story += h2("10.2 Codex: opponent-strength review (T30)")
    story.append(p("Rebuilt F to within 0.005 and the adjusted F to within 0.0005; confirmed the player network is connected. Refitting the "
                   "opponent model inside each half showed lower repeatability for bowlers (0.361 to 0.316) and no gain for batters, and "
                   "noted that associates' strength rests on thin links (UAE: 16% of balls against IPL-linked batters). Recommendation, "
                   "adopted: opponent strength as a column."))


def s11_checks(story, chk, opp):
    story += h1("11. Final checks before picking")
    story.append(p("A cricketer the analyst consulted asked for traditional numbers as a last sense check, and for two specific "
                   "questions to be tested. These checks could change a pick; they did not change the score."))
    story += h2("11.1 Strike rate and economy")
    story.append(p("Pressure balls = weight 1.5+. Pressure stats are hidden below 60 pressure balls. Batters use the last four years "
                   "(their score window), bowlers all years. Percentile = position in the main pool (100 = best). These numbers are not "
                   "adjusted for the match situation, which is why they are checks, not the score (analysis/p6_12_final_checks.py, T34)."))
    b = chk["batters"].set_index("name").reindex(P31["batters"])
    rows = [["Batter", "Pressure balls", "SR", "Pressure SR (pct)", "Pressure balls per out (pct)", "Rank without best 1 / 2 / 3"]]
    for n, r in b.iterrows():
        rows.append([n, fmt(r.press_balls_4y, 0), fmt(r.SR_4y, 1), f"{r.press_SR_4y:.1f} ({r.press_SR_4y_pctile:.0f})",
                     f"{r.press_balls_per_out_4y:.1f} ({r.press_balls_per_out_4y_pctile:.0f})",
                     f"{fmt(r.rank_without_best_1, 0)} / {fmt(r.rank_without_best_2, 0)} / {fmt(r.rank_without_best_3, 0)}"])
    story += table(rows, widths=[0.22, 0.11, 0.08, 0.17, 0.2, 0.22], caption="Final batters: traditional checks. 'Rank without best k' "
                   "re-scores the whole pool after removing that player's own best k matches.")
    w = chk["bowlers"].set_index("name").reindex(P31["bowlers"])
    rows = [["Bowler", "Pressure balls", "Economy", "Pressure economy (pct)", "Pressure dot % (pct)", "Rank without best 1 / 2 / 3"]]
    for n, r in w.iterrows():
        rows.append([n, fmt(r.press_balls, 0), fmt(r.economy, 1), f"{r.press_economy:.1f} ({r.press_economy_pctile:.0f})",
                     f"{r['press_dot_%']:.1f} ({r['press_dot_%_pctile']:.0f})",
                     f"{fmt(r.rank_without_best_1, 0)} / {fmt(r.rank_without_best_2, 0)} / {fmt(r.rank_without_best_3, 0)}"])
    story += table(rows, widths=[0.22, 0.11, 0.1, 0.19, 0.17, 0.21], caption="Final bowlers: traditional checks.")
    story.append(fig("f17_checks_batters", "Final batters' percentiles on traditional numbers."))
    story.append(fig("f17_checks_bowlers", "Final bowlers' percentiles on traditional numbers."))
    story += h2("11.2 Is Ashutosh Sharma really that good?")
    a = FACTS["ashutosh"]
    story.append(p(f"His scoring under pressure is genuinely elite: pressure strike rate 206.9 (96th percentile), overall 169.8. He "
                   f"usually arrives at 5-6 down around the 15th over, mostly chasing, so almost all his batting is pressure batting. But his "
                   f"2nd place leans on one game: on 24 March 2025 he came in at the 7th over, 5 down, chasing, and won it. That match is "
                   f"{a['best_share_%']}% of his total F and his best three are {a['best3_share_%']}%. He has a positive F in 13 of 25 matches. "
                   f"Without his best match he would rank about 13th; without his best two, 26th."))
    story.append(fig("f15_ashutosh", "Ashutosh Sharma's F per match, best to worst. Red = 24 March 2025."))
    story.append(p("<b>Decision:</b> kept, because his pressure scoring is real, with the flag stated plainly. Tim David is the next most "
                   "concentrated pick (65% from his best three; 16th without his best match).", "callout"))
    story += h2("11.3 Phil Salt and Abhishek Sharma")
    ob = opp["batters"]
    story.append(p(f"Opposition strength for batters comes from the same ridge model; 'tough' = the toughest quarter of bowlers with 300+ balls. "
                   f"<b>Abhishek Sharma</b> faced mid-strength attacks ({ob.loc['Abhishek Sharma', 'avg_opp_strength']:.2f}) and did "
                   f"<i>better</i> against tough bowlers ({ob.loc['Abhishek Sharma', 'value_per_100_balls_vs_tough']:.1f} vs "
                   f"{ob.loc['Abhishek Sharma', 'value_per_100_balls_vs_others']:.1f} per 100 balls). He has improved every season "
                   f"(F per match -3.5, 2.7, 7.4, 5.5 for 2023-2026), and 85% of his value comes in the powerplay. Kept, no flag."))
    story.append(p(f"<b>Phil Salt</b> faced the weakest attacks of the top 10 ({ob.loc['Phil Salt', 'avg_opp_strength']:.2f}). He still added "
                   f"value against tough bowlers ({ob.loc['Phil Salt', 'value_per_100_balls_vs_tough']:.1f} vs "
                   f"{ob.loc['Phil Salt', 'value_per_100_balls_vs_others']:.1f}). His best games came against West Indies "
                   "(9 matches, 11.3 per match) and Ireland; against India he was flat. He dipped in 2026 (1.2 per match in 11). After the "
                   "opponent correction he is still 8th. Kept, with a flag."))
    story += h2("11.4 Did Taskin Ahmed play strong teams?")
    o = opp["bowlers"]
    rows = [["Bowler", "Score rank", "% balls vs tough batters", "Avg strength of batters faced", "Value per 100 pressure balls: vs tough / vs others"]]
    for n in ["Taskin Ahmed", "Nathan Ellis", "Krunal Pandya", "Abrar Ahmed", "Wanindu Hasaranga", "Mujeeb Ur Rahman", "Sunil Narine", "Jasprit Bumrah"]:
        r = o.loc[n]
        rows.append([n, fmt(r.final_rank, 0), f"{r['%_balls_vs_tough']:.0f}%", f"{r.avg_opp_strength:.2f}",
                     f"{r.pressure_value_vs_tough:+.1f} / {r.pressure_value_vs_others:+.1f}"])
    story += table(rows, widths=[0.22, 0.11, 0.18, 0.2, 0.29], caption="Opposition faced by Taskin Ahmed, the candidates to replace him, "
                   "and three top-10 bowlers for reference (analysis/p6_13_deep_dive.py, T35).", highlight={1: WARN})
    story.append(fig("f16_opponents", "Opposition strength (x) against value under pressure versus the toughest batters (y)."))
    story.append(p("The concern was right. Taskin played only T20Is, most often against Zimbabwe (8 matches, the weakest batting side in the "
                   "data), and was below par against India, New Zealand and Australia. Only 16% of his balls were against the toughest "
                   "batters, and against them under pressure he is the worst in the table (-168 per 100 pressure balls). His form fell "
                   "away (F per match 7.4 in 2024, 1.0 in 2025, 0.0 in 2026), and after the opponent correction he ranks 26th. "
                   "Mujeeb shows the same low-opposition pattern but stays positive against strong batters (+25) and is still 11th "
                   "after the correction, so he is kept with a flag."))


def s12_results(story, fin, chk, pick):
    story += h1("12. Results")
    story += h2("12.1 Final top 10 batters")
    f = fin["batters"].set_index("name")
    pk = pick["batters"].set_index("name")
    rows = [["#", "Batter", "Country", "Matches (4 yrs)", "Score", "90% range", "Top 10 in resamples"]]
    for i, n in enumerate(P31["batters"], 1):
        r = f.loc[n]
        rows.append([i, n, pk.loc[n, "country"] if n in pk.index else "–", fmt(r.matches_last_4y, 0), f"{r.score:.2f}",
                     r.rank_range_90, f"{r['top10_in_resamples_%']:.0f}%"])
    story += table(rows, widths=[0.05, 0.26, 0.17, 0.13, 0.1, 0.12, 0.17], caption="Final batters (score = half-shrunk F, last 4 years).")
    story += h2("12.2 Final top 10 bowlers")
    f = fin["bowlers"].set_index("name")
    pk = pick["bowlers"].set_index("name")
    rows = [["#", "Bowler", "Country", "Matches", "Score rank", "Score", "90% range", "Top 10 in resamples"]]
    for i, n in enumerate(P31["bowlers"], 1):
        r = f.loc[n]
        rows.append([i, n + (" *" if n in ("Nathan Ellis", "Abrar Ahmed") else ""), pk.loc[n, "country"] if n in pk.index else "–",
                     fmt(r.matches, 0), int(r["rank"]), f"{r.score:.2f}", r.rank_range_90, f"{r['top10_in_resamples_%']:.0f}%"])
    story += table(rows, widths=[0.05, 0.24, 0.17, 0.09, 0.1, 0.09, 0.11, 0.15], caption="Final bowlers (score = 0.9 z(shrunk F) + 0.1 z(bounce-back)). "
                   "* = judgment pick.", highlight={7: LIGHT, 10: LIGHT})
    story += h2("12.3 Why each player is there")
    rows = [["Player", "Evidence and flags"]] + [[n, NOTES[n]] for n in P31["batters"] + P31["bowlers"]]
    story += table(rows, widths=[0.22, 0.78], caption="One-line evidence for each pick.", font=7.3)
    story += h2("12.4 The two judgment calls")
    story.append(p("The score order was followed everywhere except two bowler places, where the final checks gave a clear, stated reason:"))
    rows = [["Out (score rank)", "In (score rank)", "Reason"],
            ["Taskin Ahmed (7)", "Nathan Ellis (13)", "Taskin's value came against weak batting (Section 11.4). Ellis faced strong batting (10.0), "
                                                     "is 8th on 2025-26 form, and is the next bowler in score order without a weak-opposition doubt."],
            ["Wanindu Hasaranga (10)", "Abrar Ahmed (11)", "Hasaranga had the worst pressure economy in the top 10 (9.3, 51st percentile), the "
                                                          "lowest pressure dot rate (23rd percentile) and was top 10 in only 11% of resamples. Abrar: "
                                                          "pressure economy 6.3 (98th percentile), 38% top 10, 8th after the opponent correction. "
                                                          "Caveat stated: Abrar also faced weaker batting (16% vs the toughest quarter)."]]
    story += table(rows, widths=[0.18, 0.18, 0.64], caption="Judgment overrides (P31).")
    story.append(p("Krunal Pandya, suggested by the cricketer, was the strongest of all against tough batters under pressure (+99 per 100 "
                   "pressure balls) but scores 20th and is unstable (top 10 in 8% of resamples; 31st without his best match), so he was not "
                   "picked."))


def s13_limits(story):
    story += h1("13. Limitations")
    story += bullets([
        "<b>The order inside a top 10 is uncertain.</b> Rank ranges are wide for everyone except the top two or three of each list. The past "
        "top 10 found only 1-3 of the next period's top 10 under any method. Read the lists as 'strong evidence of pressure performance', not "
        "as an exact order.",
        "<b>Must-win group games are invisible.</b> The data has no league tables or net run rate, so a dead rubber and a must-win league game "
        "look the same unless the scoreboard shows it.",
        "<b>Opponent quality is a column, not part of the score.</b> We showed it and used it for two close calls, but the score itself treats "
        "a run against an associate the same as one against a top side (Section 7.7).",
        "<b>Super overs are shown separately</b>, not in F: there are only 57 balls, and three tied matches are missing them.",
        "<b>Venue, conditions and toss</b> are not modelled; the win-probability model uses the scoreboard only.",
        "<b>Team credit for run-outs and byes.</b> F gives the striker or bowler the whole win swing of a ball, including a non-striker run-out.",
        "<b>The psychological side</b> ('too many opinions', clarity of plans) cannot be measured; the clarity markers are a proxy.",
        "<b>Stroke labels</b> used for risky-shot markers come from the data provider; their consistency is unchecked.",
        "<b>Two picks are judgment overrides</b> of the score order, made openly with evidence (Section 12.4).",
        "<b>Clutch is not measured as a separate skill</b>, because the data shows it is not a repeatable one (Section 6.2).",
    ])


def appendix_scripts(story):
    story += h1("Appendix B. How to reproduce everything")
    story.append(p("Environment: Python in .venv (pandas, duckdb, scikit-learn, matplotlib, openpyxl, reportlab) and .venv-statistics for "
                   "statistics. Inputs: the six supplied CSVs in the project root, read-only. Each script writes only to outputs/."))
    rows = [["Order", "Script(s)", "What it does"],
            ["1", "p1_01-p1_05", "Profile files, check joins and cricket logic, coverage, reconcile with Cricsheet"],
            ["2", "x1_link_cricsheet, x2_super_overs_external", "Link players to Cricsheet (debut dates, E1); recover 2 super overs (E2)"],
            ["3", "p2_01_match_state", "Ball-by-ball match state"],
            ["4", "p3_01-p3_03", "Candidate pressure situations; win probability and leverage; pressure weights"],
            ["5", "p4_01, p4_02, x3_external_leagues", "Expected-outcome models and ball value; league comparison (not used in ranking)"],
            ["6", "p5_01-p5_06, x4_auction_availability", "Ratings and shrinkage, ranking methods, F with rules, reliability tests, innings balance, clarity; eligibility and retirements"],
            ["7", "r_01-r_07, c_01-c_03", "Independent review scripts (Astra, Codex), re-run on our pool"],
            ["8", "p6_01-p6_13", "Pick tables, bounce-back, watch-lists, recency, shortlist, opponent model, bowler shrinkage, window tests, batter score, old vs new, final top 10, final checks, deep dives"],
            ["9", "p7_01_excel", "Shortlist workbook with every column and a checks sheet"],
            ["10", "p9_01_report_figures, p9_02_report_pdf", "This report"]]
    story += table(rows, widths=[0.08, 0.34, 0.58], caption="Scripts in run order (all in analysis/).")


SETTLED = {  # early rows still marked PENDING in the log, and the later decision that settled them
    "P6b": "P18b (league data not in ratings)", "P14c": "P14d / P14e (10% bounce-back)", "P18": "P18b",
    "P19": "P19 DECIDED → P19b → P28-P30", "P19 rules under F": "P19 DECIDED (F with rules)",
    "P19 blends tested": "P19 DECIDED (no blend)", "P19 shortlist depth": "P25 (top 30 + watch-list)",
    "P19 D and I tested": "P19b (D as a column)", "P20": "P23 / P27 (columns, not score)",
    "P21 auction availability": "P22b (only IPL retirees out)", "P21b brief clarified": "P22b",
    "T21 reliability tests compared": "P19b", "T22 first innings vs chase": "raw F kept (Section 7.5)",
    "T23 clarity under pressure": "P23", "T24 independent review (Astra 6.2)": "P24",
    "P14d bounce-back reinstated": "P14e", "T29 opponent strength (P26 question)": "P26",
    "T30 opponent review (Codex)": "P26", "T31 4-year window + lighter shrinkage": "P29"}


def appendix_log(story):
    story += h1("Appendix A. Decision and test index")
    story.append(p("Every row of analysis/ASSUMPTIONS_LOG.md, shortened. D = data assumption, G = known data gap, P = analyst decision, "
                   "T = technical note or test, E = exception. Later rows supersede earlier ones (e.g. P19 → P19b → P28-P30)."))
    rows = [["ID", "Subject", "Status"]]
    for line in (ROOT / "analysis" / "ASSUMPTIONS_LOG.md").read_text().split("\n"):
        m = re.match(r"^\| ([DGPTE]\d+[a-z]?(?: [^|]{0,60})?) \| (.*)\|", line)
        if not m:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        sid = cells[0]
        subj = re.sub(r"[*`]", "", cells[1])
        status = re.sub(r"[*`]", "", cells[-1])
        status = re.sub(r"\s+", " ", status)[:46]
        if sid in SETTLED and "PENDING" in status.upper():
            status = f"Settled: {SETTLED[sid]}"
        subj = subj[:150] + ("…" if len(subj) > 150 else "")
        rows.append([sid.replace("&", "&amp;").replace("<", "&lt;"), subj.replace("&", "&amp;").replace("<", "&lt;"),
                     status.replace("&", "&amp;").replace("<", "&lt;")])
    story += table(rows, widths=[0.16, 0.6, 0.24], caption=f"{len(rows) - 1} logged assumptions, decisions and tests.", font=6.8)


def glossary(story):
    story += h1("Appendix C. Glossary")
    rows = [["Term", "Meaning"],
            ["Win probability", "The chance the batting side wins, estimated from runs, wickets, balls left and target"],
            ["Leverage index (LI)", "How much the win chance can swing on this ball, relative to an average ball (average = 1)"],
            ["Pressure weight", "Leverage after the five cricket rules, capped at 15"],
            ["WPA", "Win probability added: the change in the batting side's win chance caused by one ball"],
            ["F", "Rule-adjusted WPA, summed per match and averaged over a player's matches; the core score"],
            ["Delta / clutch", "A player's pressure performance minus his normal performance"],
            ["Shrinkage", "Pulling a player's average towards the pool average, more strongly when he has few or erratic matches"],
            ["Trust", "Share of a player's own number kept after shrinkage (0 = all noise, 1 = all skill)"],
            ["Repeatability", "Correlation between rankings from two separate halves of the data, scaled to full length; 1 = all skill, 0 = luck"],
            ["Bootstrap / resample", "Re-drawing whole matches at random and re-ranking, to see how much ranks move by chance"],
            ["90% rank range", "The ranks a player falls between in 90% of resamples"],
            ["Percentile", "Share of the main pool a player is better than (100 = best)"],
            ["Bounce-back", "Runs above expected on the rest of an over after conceding a boundary, relative to the bowler's normal"],
            ["Opponent strength", "Average modelled quality of the batters a bowler faced (or bowlers a batter faced)"],
            ["Main pool / watch-list", "250+ balls and active 2025/26 / 100-249 balls, 10+ matches"]]
    story += table(rows, widths=[0.25, 0.75], caption="Glossary.")


def main():
    fin, chk, pick, opp = load()
    check_numbers(fin)
    story = []
    cover(story)
    contents(story)
    executive(story, fin)
    s1_approach(story)
    s2_data(story)
    s3_issues(story)
    s4_state(story)
    s5_pressure(story)
    s6_value(story)
    s7_more(story)
    s8_final_tests(story)
    s9_pool(story)
    s10_reviews(story)
    s11_checks(story, chk, opp)
    s12_results(story, fin, chk, pick)
    s13_limits(story)
    appendix_log(story)
    appendix_scripts(story)
    glossary(story)
    doc = Doc(PDF)
    doc.multiBuild(story)
    print(f"wrote {PDF} ({PDF.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
