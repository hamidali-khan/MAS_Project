"""F13: regime map of LLM verifiers in (anchoring gamma, auditing eta) space, from results/structural.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import plt, C, INK, INK2

ROOT = os.path.join(os.path.dirname(__file__), "..")
S = json.load(open(os.path.join(ROOT, "results", "structural.json"), encoding="utf-8"))
fig, ax = plt.subplots(figsize=(6.6, 4.8))
ax.axvspan(0.15, 1.0, ymin=0, ymax=0.16, color=C[1], alpha=0.08)
ax.axhspan(0.15, 1.2, xmin=0, xmax=0.16, color=C[0], alpha=0.08)
ax.text(0.55, 0.04, "anchoring / free-riding regime\n(shorter on agreement, follows wrong displays)", fontsize=8, color=INK2, ha="center")
ax.text(0.0, 0.95, "auditing regime\n(disagreement tax)", fontsize=8, color=INK2)
for j, (name, d) in enumerate(S.items()):
    g, e = d["theta"]["gamma"], d["theta"]["eta"]
    ci = d.get("ci", {})
    gl, gh = ci.get("gamma", (g, g)); el, eh = ci.get("eta", (e, e))
    gh = min(gh, 0.95); eh = min(eh, 1.2)
    col = C[j % 8]
    ax.errorbar(g, e, xerr=[[max(g - gl, 0)], [max(gh - g, 0)]], yerr=[[max(e - el, 0)], [max(eh - e, 0)]],
                fmt="o", color=col, ms=8, mec="white", mew=1.5, capsize=3, label=f"{name} (n={d['n']})")
ax.set(xlabel="anchoring γ  (fraction of the way the display moves the starting belief)", ylabel="auditing η  (extra evidence needed to overturn it)",
       title="Where LLM verifiers sit: anchoring vs auditing", xlim=(-0.03, 0.95), ylim=(-0.05, 1.2))
ax.legend(fontsize=7, loc="upper right")
fig.savefig(os.path.join(ROOT, "figures", "F13_regime_map.png")); plt.close(fig)
print("ok")
