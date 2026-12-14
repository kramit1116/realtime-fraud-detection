"""Draw the scenario timeline from a saved results file (needs matplotlib, a dev dependency)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, BLUE, ORANGE, RED = "#1f2933", "#6b7785", "#1f6feb", "#c2570c", "#b42318"


def draw(res: dict, out: Path) -> None:  # type: ignore[type-arg]
    tl = res["timeline"]
    day = [t["day"] for t in tl]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True, constrained_layout=True)
    ax[0].plot(day, [t["alert_rate"] * 100 for t in tl], color=BLUE, label="alert rate (served day)")
    ax[0].plot(day, [t["reference_alert_rate"] * 100 for t in tl], color=MUTED, ls="--", label="reference alert rate")
    ax[0].set_ylabel("alerts, % of payments")
    ax[1].plot(day, [100 * t["truth_fraud_caught_share"] for t in tl], color=ORANGE, label="fraud caught (truth)")
    ax[1].set_ylabel("% of fraud alerted")
    ax[2].plot(day, [t["truth_missed_fraud"] / 1000 for t in tl], color=RED, label="fraud amount missed")
    ax[2].set_ylabel("missed fraud, thousand")
    ax[2].set_xlabel("simulated day")
    names = {"retrain_triggered": "trigger", "start_shadow": "shadow", "start_canary": "canary", "promote": "promote",
             "rollback": "rollback"}  # fmt: skip
    for a in res["audit"]:
        if a["action"] in names:
            for x in ax:
                x.axvline(a["day"], color=MUTED, lw=0.8, alpha=0.7)
            ax[0].annotate(f'{names[a["action"]]} {a.get("version", "")}', (a["day"], ax[0].get_ylim()[1]),
                           rotation=90, va="top", ha="right", fontsize=7, color=INK)  # fmt: skip
    ax[0].axvline(res["change_day"], color=RED, lw=1.5)
    ax[0].annotate("fraud changes", (res["change_day"], ax[0].get_ylim()[0]), rotation=90, va="bottom", ha="right",
                   fontsize=7, color=RED)  # fmt: skip
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
        x.grid(alpha=0.2)
        x.legend(loc="upper left", frameon=False, fontsize=8)
    ax[0].set_title("Drift, retrain, release and rollback (synthetic data)", loc="left", fontsize=11, color=INK)
    fig.savefig(out, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/scenario.png"))
    a = ap.parse_args()
    draw(json.loads(a.results.read_text()), a.out)


if __name__ == "__main__":
    main()
