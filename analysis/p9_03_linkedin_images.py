"""Phase 9c: LinkedIn carousel images (analyst request 2026-11-19).

Method-only graphics: no player names, no picks and no values from the private data pack, so they are safe to
post publicly. Three 1080x1350 (4:5) cards: the question, how it works, and the key finding.
Writes outputs/report/linkedin/card_{1,2,3}.png.
Run: .venv/bin/python analysis/p9_03_linkedin_images.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from common import out_dir  # noqa: E402

OUTD = out_dir("report") / "linkedin"
OUTD.mkdir(parents=True, exist_ok=True)
BG, INK, MUTED, BLUE, TEAL, PINK, LIGHT = "#0b1530", "#ffffff", "#aab4cf", "#4f8cff", "#2dd4bf", "#f472b6", "#16224a"
plt.rcParams["font.family"] = "DejaVu Sans"


def card():
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 125)
    ax.set_axis_off()
    ax.text(6, 119, "SUPERR SELECTOR · SEASON 2", color=TEAL, fontsize=15, fontweight="bold")
    ax.text(94, 4, "B Aadarsh", color=MUTED, fontsize=14, ha="right")
    return fig, ax


def box(ax, x, y, w, h, color=LIGHT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=2.2", fc=color, ec="none"))


def card1():
    fig, ax = card()
    ax.text(6, 96, "What does\n“performing under\npressure” actually\nmean in T20?", color=INK, fontsize=50,
            fontweight="bold", va="top", linespacing=1.15)
    items = [("1", "Define pressure", "How much can this ball change who wins?"),
             ("2", "Measure performance", "Win chance a player adds when it matters"),
             ("3", "Test everything", "Repeatable? Predictive? Honest about uncertainty?")]
    for i, (n, t, s) in enumerate(items):
        y = 44 - i * 13
        box(ax, 6, y, 88, 10)
        ax.text(11, y + 5, n, color=BG, fontsize=22, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.35", fc=TEAL, ec="none"))
        ax.text(18, y + 6.6, t, color=INK, fontsize=21, fontweight="bold", va="center")
        ax.text(18, y + 2.8, s, color=MUTED, fontsize=15, va="center")
    fig.savefig(OUTD / "card_1.png", facecolor=BG)
    plt.close(fig)


def card2():
    fig, ax = card()
    ax.text(6, 108, "How the ranking works", color=INK, fontsize=38, fontweight="bold")
    steps = [("Scoreboard", "runs · wickets · balls left · target", BLUE),
             ("Win-probability model", "chance the batting side wins, ball by ball", BLUE),
             ("Pressure weight", "leverage of each ball + cricket rules\n(knockouts, debuts, dot-ball build-up), capped", PINK),
             ("Win % added", "how much each player moved the match", TEAL),
             ("Trust the evidence", "small samples pulled to the average;\nrank ranges from hundreds of resamples", TEAL),
             ("Sense checks", "strike rate, economy, quality of opposition", TEAL)]
    for i, (t, s, c) in enumerate(steps):
        y = 88 - i * 14.2
        box(ax, 6, y, 88, 10.5)
        ax.add_patch(FancyBboxPatch((6, y), 1.6, 10.5, boxstyle="square,pad=0", fc=c, ec="none"))
        ax.text(11, y + 7.3, t, color=INK, fontsize=21, fontweight="bold", va="center")
        ax.text(11, y + 3.2, s, color=MUTED, fontsize=14.5, va="center", linespacing=1.25)
        if i < len(steps) - 1:
            ax.annotate("", xy=(50, y - 3.4), xytext=(50, y - 0.4), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=2))
    fig.savefig(OUTD / "card_2.png", facecolor=BG)
    plt.close(fig)


def card3():
    fig, ax = card()
    ax.text(6, 108, "The finding that\nsurprised me most", color=INK, fontsize=40, fontweight="bold", va="top", linespacing=1.15)
    box(ax, 6, 56, 88, 26, "#12324a")
    ax.text(11, 76, "✓  Pressure changes how everyone plays", color=TEAL, fontsize=23, fontweight="bold", va="center")
    ax.text(11, 66, "Batters take more risky shots.\nBowlers send down more full tosses.", color=INK, fontsize=18,
            va="center", linespacing=1.4)
    box(ax, 6, 22, 88, 26, "#3a1838")
    ax.text(11, 42, "✗  “Clutch” isn't a repeatable skill", color=PINK, fontsize=23, fontweight="bold", va="center")
    ax.text(11, 31, "Being better than your own normal under\npressure didn't hold up from one set of\nmatches to the next.",
            color=INK, fontsize=18, va="center", linespacing=1.4)
    ax.text(6, 12, "So I ranked how well players perform in pressure\nsituations, not how clutch they look against themselves.",
            color=MUTED, fontsize=16, va="center", linespacing=1.4)
    fig.savefig(OUTD / "card_3.png", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    card1()
    card2()
    card3()
    print(sorted(p.name for p in OUTD.glob("*.png")))
