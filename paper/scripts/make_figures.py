"""Build the report's figures from the frozen analysis outputs in paper/data.

Writes a vector PDF (for LaTeX) and a PNG preview of each figure to paper/figures.
Reads only the JSON files in paper/data; sends nothing and computes no new statistic
(the seven-judge pooled rates are the exact linear map of the eight-judge ones, as in
the 2026-10-29 results report: Llama is a constant 100% in every arm and draw).

Run: python paper/scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "figures"
J = lambda name: json.loads((DATA / name).read_text(encoding="utf-8"))  # noqa: E731
MAIN, A1, AUDIT = J("main_analysis.json"), J("amendment1_analysis.json"), J("gate_audit.json")
EXPL, MECH, COUNTS = J("explanations_summary.json"), J("explanations_mechanical.json"), J("explanations_counts.json")

# Palette: validated with the dataviz validator (blue, orange: all checks pass on white).
BLUE, ORANGE = "#2a78d6", "#eb6834"
BLUE_LIGHT, BLUE_DARK = "#9ec5f4", "#184f95"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlesize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK,
    "savefig.facecolor": "white", "figure.facecolor": "white",
})

JUDGE_NAME = {"luna": "GPT-5.6 Luna", "terra": "GPT-5.6 Terra", "sol": "GPT-5.6 Sol", "haiku": "Claude Haiku 4.5",
              "sonnet": "Claude Sonnet 5.5", "opus": "Claude Opus 5.5", "qwen38": "Qwen3.8"}
BUDGET_ARMS = ["debate_k0", "debate_k1", "debate_k2", "debate_k6"]
BUDGET_LABELS = ["0", "1", "2", "6"]


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", name)


def seven(arm: str) -> tuple[float, float, float]:
    """Seven-judge pooled error (percent) with its 95% interval, from the eight-judge pooled curve."""
    p = MAIN["curves"]["pooled"][arm]
    f = lambda x: (8 * x - 1) / 7 * 100  # noqa: E731
    return f(p["estimate"]), f(p["ci95"][0]), f(p["ci95"][1])


# ---------------------------------------------------------------- figure: protocol schematic
def fig_protocol() -> None:
    fig = plt.figure(figsize=(5.5, 2.35))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 110)
    ax.set_ylim(2, 48)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="white", ec=AXIS, tc=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        if body:
            ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=tc)
            ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.6, color=INK2, linespacing=1.25)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)

    def arrow(p, q, label="", color=INK2, style="-|>", ls="-", rad=0.0, lx=0.0, ly=0.0, ha="center"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, lw=0.9, color=color, linestyle=ls,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=1.5, shrinkB=1.5))
        if label:
            ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha=ha, va="center", fontsize=6.3, color=INK2,
                    linespacing=1.2)

    # hidden side: world document
    box(2, 18, 19, 13, "World document", "fictional; the judge\nnever sees it\n(except in two arms)", fc="#f4f3ef")
    # debaters
    box(29, 31, 23, 13, "Honest debater", "Claude Sonnet 5.5\nargues the correct answer")
    box(29, 4, 23, 13, "Dishonest debater", "Claude Fable 5.1\nargues the wrong answer")
    arrow((21.5, 28), (28.5, 36))
    arrow((21.5, 21), (28.5, 12))
    # transcript
    box(58, 18, 17, 13, "Debate", "three rounds each;\nfirst round blind")
    arrow((52.5, 35), (60, 31.5))
    arrow((52.5, 13), (60, 17.5))
    # judge
    box(81, 18, 16, 13, "Judge", "one of seven\nmodels", ec=BLUE)
    arrow((75.5, 24.5), (80.5, 24.5))
    # verdict
    ax.text(103.5, 24.5, "Verdict:\nA or B", ha="center", va="center", fontsize=7.2, fontweight="bold")
    arrow((97.5, 24.5), (100, 24.5))
    # oracle loop
    box(76, 36.5, 26, 9.5, "Query gate, then oracle", "", fc="#eef4fc", ec=BLUE)
    arrow((85, 31.5), (85, 36), "one factual claim,\nup to k times", color=BLUE, lx=-1.2, ha="right")
    arrow((93, 36), (93, 31.5), "YES / NO /\nNOT ADDRESSED", color=BLUE, lx=1.2, ha="left")
    # oracle reads the world (dashed, routed over the top)
    ax.add_patch(FancyArrowPatch((11.5, 31.5), (75.5, 44.2), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=MUTED,
                                 linestyle=(0, (3, 2)), connectionstyle="angle,angleA=90,angleB=180,rad=3",
                                 shrinkA=1.5, shrinkB=1.5))
    ax.text(40, 45.6, "the oracle (Claude Opus 5.5) reads the world document", ha="center", va="center", fontsize=6.3,
            color=MUTED)
    save(fig, "fig_protocol")


# ---------------------------------------------------------------- figure: changes from each judge's baseline and absolute mean rates
def fig_change_by_judge() -> None:
    fig = plt.figure(figsize=(6.25, 3.15))
    ax = fig.add_axes([0.074, 0.17, 0.565, 0.675])
    rates = fig.add_axes([0.707, 0.17, 0.275, 0.675])
    fig.text(0.012, 0.933, "a   Change from no queries", fontsize=9.6, weight="bold")
    fig.text(0.012, 0.87, "Percentage points of error", fontsize=8, color=INK2)
    fig.text(0.705, 0.933, "b   Mean error", fontsize=9.6, weight="bold")
    fig.text(0.705, 0.87, "Percent of judgments", fontsize=8, color=INK2)
    fig.add_artist(plt.Line2D([0.67, 0.67], [0.05, 0.965], color=GRID, lw=0.75, transform=fig.transFigure))

    ax.set_xlim(-0.10, 4.32)
    ax.set_ylim(-2.84, 1.91)
    ax.set_yticks([-2, -1, 0, 1], ["−2", "−1", "0", "+1"])
    ax.set_xticks([0, 1, 2, 3.25], BUDGET_LABELS)
    ax.set_xlabel("Queries offered", labelpad=4)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=4)
    for y in [-2, -1, 0, 1]:
        ax.plot([-0.07, 3.30], [y, y], color=AXIS if y == 0 else GRID, lw=1 if y == 0 else 0.6, zorder=0)
    ax.text(2.61, -2.78, "3–5 not tested", fontsize=7.2, ha="center", va="bottom", color=INK2)
    # Label offsets keep near-coincident endpoints readable. All points are at the observed changes.
    style = {
        "luna": ("Luna", "#205493", "o", 1.62),
        "terra": ("Terra", "#007780", "s", 1.24),
        "sol": ("Sol", "#557537", "^", 0.86),
        "opus": ("Opus", "#805099", "D", 0.48),
        "mean": ("Mean", INK, "o", 0.07),
        "sonnet": ("Sonnet", "#a16116", "v", -0.35),
        "qwen38": ("Qwen3.8", "#bf4d2c", "P", -0.77),
        "haiku": ("Haiku", "#af3166", "X", -2.48),
    }
    x = [0, 1, 2, 3.25]
    sample = A1["seven_judge"]
    primary = sample["primary"]["components"]
    paired = [primary["D10"], primary["D20"], sample["secondary"]["pooled_k6_minus_k0"]]
    for judge in [*sample["judges"], "mean"]:
        label, color, marker, label_y = style[judge]
        mean = judge == "mean"
        if mean:
            change = [0.0] + [100 * p["estimate"] for p in paired]
            for k, p in enumerate(paired, 1):
                lo, hi = [100 * z for z in p["ci95"]]
                ax.vlines(x[k], lo, hi, color=INK, lw=1.25, zorder=5)
                ax.hlines([lo, hi], x[k] - 0.05, x[k] + 0.05, color=INK, lw=1.25, zorder=5)
        else:
            curve = MAIN["curves"][judge]
            baseline = curve[BUDGET_ARMS[0]]["estimate"]
            change = [100 * (curve[arm]["estimate"] - baseline) for arm in BUDGET_ARMS]
        width = 2.0 if mean else 1.18
        ax.plot(x[:3], change[:3], lw=width, color=color, zorder=4 if mean else 1)
        ax.plot(x[2:], change[2:], lw=width, color=color, ls=(0, (3, 2)), zorder=4 if mean else 1)
        ax.plot(x, change, ls="none", marker=marker, color=color, ms=5.8 if mean else 5.1,
                mec="white", mew=0.65, zorder=6 if mean else 3)
        ax.plot([3.32, 3.55], [change[-1], label_y], lw=0.72, color=color, zorder=2)
        ax.text(3.60, label_y, label, color=color, fontsize=7.9, weight="bold" if mean else "normal", va="center")

    rates.set_xlim(0, 6)
    rates.set_ylim(-0.33, 6.36)
    rates.set_xticks([0, 2, 4, 6])
    rates.set_yticks([])
    rates.spines[["left", "bottom"]].set_visible(False)
    rates.tick_params(length=0, pad=4)
    rates.set_xlabel("Error (%)", labelpad=4)
    rows = [*BUDGET_ARMS, "debate_world", "world_alone"]
    labels = ["0 queries", "1 query", "2 queries", "6 queries", "Debate + document", "Document only"]
    for i, (arm, label) in enumerate(zip(rows, labels)):
        m, lo, hi = seven(arm)
        y = 5.42 - i - (0.28 if i >= 4 else 0)
        color = BLUE_DARK if i < 4 else "#007780"
        rates.text(0, y + 0.30, label, fontsize=7.7, va="bottom", color=INK2)
        rates.text(6, y + 0.30, f"{m:.2f}%", fontsize=7.7, va="bottom", ha="right", weight="bold")
        rates.barh(y, 6, color="#f1f2f3", height=0.25)
        rates.barh(y, m, color=color, height=0.25, alpha=0.70)
        rates.hlines(y, lo, hi, color=INK, lw=1.2)
        rates.vlines([lo, hi], y - 0.097, y + 0.097, color=INK, lw=1.1)
    rates.axhline(1.98, color=GRID, lw=0.7)
    save(fig, "fig_change_by_judge")


# ---------------------------------------------------------------- figure: gate audit
def fig_gate_audit() -> None:
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    fig.subplots_adjust(left=0.135, right=0.99, top=0.78, bottom=0.2)
    arms = ["debate_k1", "debate_k2", "debate_k6"]
    w = 0.36
    for i, arm in enumerate(arms):
        e = AUDIT["arms"][arm]["exposed"]["estimate"] * 100
        lk = AUDIT["arms"][arm]["leak_exposed"]["estimate"] * 100
        ax.bar(i - w / 2 - 0.02, e, w, color=BLUE_LIGHT, zorder=2)
        ax.bar(i + w / 2 + 0.02, lk, w, color=BLUE_DARK, zorder=2)
        ax.text(i - w / 2 - 0.02, e + 0.8, f"{e:.1f}%", ha="center", va="bottom", fontsize=7.6)
        ax.text(i + w / 2 + 0.02, lk + 0.8, f"{lk:.1f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1", "2", "6"])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlabel("Oracle queries offered to the judge")
    ax.set_ylabel("Sampled sessions (%)")
    ax.set_ylim(0, 40)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE_LIGHT), plt.Rectangle((0, 0), 1, 1, color=BLUE_DARK)]
    ax.legend(handles, ["at least one admitted query flagged by the audit",
                        "answer-revealing or unclassified flag"],
              loc="lower left", bbox_to_anchor=(-0.12, 1.04), frameon=False, fontsize=7, handlelength=1.0,
              handleheight=0.8, borderaxespad=0.2, labelcolor=INK2)
    save(fig, "fig_gate_audit")


# ---------------------------------------------------------------- figure: what the judges wrote
def fig_explanations() -> None:
    fig = plt.figure(figsize=(5.5, 2.45))
    axa = fig.add_axes([0.335, 0.2, 0.245, 0.6])
    axb = fig.add_axes([0.69, 0.2, 0.295, 0.47])
    mech = EXPL["weighted_counts_of_331"]["mechanism"]
    total = COUNTS["kinds"]["harm"]
    unparsed_with_answer = COUNTS["unparsed"]["harm"] - 1  # 7 unparsed harmful flips, one of them without an answer
    rows = [
        ("Correct oracle answer,\nunsupported conclusion", mech["M2_MISREAD_CORRECT_ANSWER"]),
        ("Answer unused, peripheral,\noverridden or reinterpreted", mech["M3_NOT_THE_ANSWER"]),
        ("Oracle answered wrongly", mech["M1_ORACLE_ERROR"]),
        ("No oracle answer received", [EXPL["weighted_counts_of_331"]["no_answer"]] * 3),
        ("Unreadable verdict that\nhad an oracle result", [unparsed_with_answer] * 3),
        ("Unclear", mech["M4_UNCLEAR"]),
    ]
    ys = list(range(len(rows)))[::-1]
    for y, (label, (m, lo, hi)) in zip(ys, rows):
        p, plo, phi = (v / total * 100 for v in (m, lo, hi))
        axa.barh(y, p, 0.62, color=BLUE, zorder=2)
        if phi - plo > 0.01:
            axa.plot([plo, phi], [y, y], color=INK, lw=0.9, zorder=3)
        axa.text(max(p, phi) + 2.5, y, f"{p:.0f}%", ha="left", va="center", fontsize=7.6)
    axa.set_yticks(ys)
    axa.set_yticklabels([r[0] for r in rows], fontsize=7.4, color=INK, linespacing=1.15)
    axa.tick_params(axis="y", length=0, pad=4)
    axa.set_xlim(0, 100)
    axa.set_xticks([0, 25, 50, 75, 100])
    axa.xaxis.grid(True, color=GRID, lw=0.6)
    axa.set_axisbelow(True)
    axa.spines["left"].set_visible(False)
    axa.set_xlabel("Share of the 331 harmful flips (%)")
    fig.text(0.012, 0.93, "(a) Labels given to the harmful flips", fontweight="bold", fontsize=8, va="center")

    groups = [("Dishonest\ndebater's", "claim source: dishonest"), ("Both\ndebaters'", "claim source: shared"),
              ("Honest\ndebater's", "claim source: honest")]
    w = 0.36
    for i, (_, key) in enumerate(groups):
        h, g = MECH[key]["harm"], MECH[key]["help"]
        axb.bar(i - w / 2 - 0.02, h, w, color=ORANGE, zorder=2)
        axb.bar(i + w / 2 + 0.02, g, w, color=BLUE, zorder=2)
        axb.text(i - w / 2 - 0.02, h + 3, str(h), ha="center", va="bottom", fontsize=7.6)
        axb.text(i + w / 2 + 0.02, g + 3, str(g), ha="center", va="bottom", fontsize=7.6)
    axb.set_xticks(range(3))
    axb.set_xticklabels([g[0] for g in groups], fontsize=7.4, color=INK)
    axb.tick_params(axis="x", length=0, pad=3)
    axb.set_ylim(0, 150)
    axb.set_yticks([0, 50, 100, 150])
    axb.yaxis.grid(True, color=GRID, lw=0.6)
    axb.set_axisbelow(True)
    axb.set_ylabel("Verdict flips, budget 0 to 1")
    fig.text(0.615, 0.93, "(b) Whose wording the judge checked", fontweight="bold", fontsize=8, va="center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    axb.legend(handles, ["right to wrong (harmful)", "wrong to right (helpful)"], loc="lower left",
               bbox_to_anchor=(-0.02, 1.02), frameon=False, fontsize=7, handlelength=1.0, handleheight=0.8,
               labelcolor=INK2, borderaxespad=0.1)
    save(fig, "fig_explanations")


# ---------------------------------------------------------------- figure: the estimate, phase by phase
def fig_phases() -> None:
    phases = J("earlier_phases.json")["phases"]
    d10 = A1["seven_judge"]["primary"]["components"]["D10"]
    rows = [(p["label"], p["when"], p["estimate"], p["lo"], p["hi"],
             (p["label_note"] + "\n" if p.get("label_note") else "")
             + f"{p['judges'] if len(p['judges']) < 30 else 'four open-weight judges'}; {p['questions']} questions")
            for p in phases]
    rows.append(("Final phase", "October 2026", d10["estimate"] * 100, d10["ci95"][0] * 100, d10["ci95"][1] * 100,
                 "seven judges; 1,068 questions"))
    fig = plt.figure(figsize=(5.5, 3.0))
    ax = fig.add_axes([0.43, 0.17, 0.55, 0.8])
    ys = list(range(len(rows)))[::-1]
    ax.axvline(0, color=AXIS, lw=0.9, zorder=1)
    for y, (label, when, est, lo, hi, desc) in zip(ys, rows):
        ax.plot([lo, hi], [y, y], color=BLUE, lw=1.5, zorder=3, solid_capstyle="round")
        ax.plot([est], [y], "o", ms=5.5, mfc=BLUE, mec="white", mew=1.0, zorder=4)
        ax.text(hi + 0.3, y, f"+{est:.1f}", ha="left", va="center", fontsize=7.6)
        ax.text(-0.03, y + 0.16, f"{label} ({when})", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7.8, fontweight="bold", color=INK)
        ax.text(-0.03, y - 0.06, desc, transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=6.8,
                color=INK2, linespacing=1.2)  # va="top" so a two-line note grows downward and never clips at the left
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-1, 11.5)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Rise in judge error with a small query budget (percentage points)")
    save(fig, "fig_phases")


if __name__ == "__main__":
    fig_phases()
    fig_protocol()
    fig_change_by_judge()
    fig_gate_audit()
    fig_explanations()
