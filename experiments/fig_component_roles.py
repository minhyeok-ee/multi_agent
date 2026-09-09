# experiments/fig_component_roles.py
"""Section IV 삽화: 두 컴포넌트의 역할을 엔트로피 궤적으로 대비.
  - Full DELTA        : Fixed-Share floor + dynamic controller
  - No Fixed-Share    : controller only (floor 제거) -> 엔트로피 더 낮게 집중
  - Static rate       : Fixed-Share만, 동적 컨트롤러 제거 -> 회복 못 함
동일 스트림에서 세 구성을 돌려 H_norm(t) 를 겹쳐 그린다.
저장: saved_plots/fig_component_roles.png
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from environment.scenario_gen import PhishingScenario
from models.agents import SimulatedAgent
from models.delta_core import DeltaAggregator

plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

NAMES = ["Title", "URL", "Attach", "Body"]

def run(make_agg, seed=42):
    np.random.seed(seed)
    sc = PhishingScenario(config.TOTAL_STEPS)
    agents = [SimulatedAgent(n) for n in NAMES]
    agg = make_agg()
    H = []
    for _ in range(config.TOTAL_STEPS):
        tl, acc = sc.get_next_step_data()
        preds = [a.predict(tl, acc[i]) for i, a in enumerate(agents)]
        _, _, h = agg.update_weights(preds, tl)
        H.append(h)
    return np.array(H)

configs = [
    ("Full DELTA", lambda: DeltaAggregator(), '#1f6f3c', '-', 2.4),
    ("No Fixed-Share (floor removed)", lambda: DeltaAggregator(fixed_share=False), '#d08a2e', '--', 1.9),
    ("Static rate (controller removed)", lambda: DeltaAggregator(controller='static'), '#b33', ':', 1.9),
]

plt.figure(figsize=(7.0, 3.7))
steps = np.arange(config.TOTAL_STEPS)
for label, mk, c, ls, lw in configs:
    H = run(mk)
    # light smoothing for readability
    Hs = np.convolve(H, np.ones(8)/8, mode='same')
    plt.plot(steps, Hs, color=c, linestyle=ls, linewidth=lw, label=label)

plt.axvline(500, color='black', linestyle='-', alpha=0.35, linewidth=1.2)
plt.text(505, 0.03, 'zero-day shift', fontsize=8.5, color='0.3')
# annotate the floor
Hmin = 0.343
plt.axhline(Hmin, color='#1f6f3c', linestyle=(0,(2,3)), alpha=0.5, linewidth=1.0)
plt.text(760, Hmin+0.02, r'diversity floor $H_{\min}$ (Thm. 1)', fontsize=8, color='#1f6f3c')

plt.xlabel("Simulation step", fontsize=10)
plt.ylabel(r"Structural entropy $H_{\mathrm{norm}}(t)$", fontsize=10)
plt.ylim(-0.03, 1.05)
plt.legend(loc='upper right', fontsize=8.5, framealpha=0.9)
plt.tight_layout()
out = os.path.join(config.PROJECT_ROOT, "saved_plots", "fig_component_roles.png")
plt.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.04)
print("saved", out)
