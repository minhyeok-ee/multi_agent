# experiments/fig_pipeline.py
"""DELTA 한 스텝의 데이터 흐름(파이프라인) 개념도 — Section IV 삽화용.
저장: saved_plots/fig_delta_pipeline.png  (png_to_pdf로 tight PDF 변환)
"""
import os, sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(7.2, 3.9))
ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis('off')

# color palette
C_in   = '#dbe9f6'; E_in   = '#3b6fa0'   # inputs (blue)
C_ctrl = '#fde2c8'; E_ctrl = '#d08a2e'   # controller (orange)
C_upd  = '#dff0d8'; E_upd  = '#4a8f3c'   # update (green)
C_out  = '#f3d9e0'; E_out  = '#b34a68'   # output (magenta)

def box(x, y, w, h, text, fc, ec, fs=9.5, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                       linewidth=1.4, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', color='#1a1a1a', wrap=True)
    return (x, y, w, h)

def arrow(p1, p2, color='#555555', style='-|>', rad=0.0):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=13,
                        linewidth=1.5, color=color,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)

def rc(b, side):
    x, y, w, h = b
    return {'r': (x+w, y+h/2), 'l': (x, y+h/2), 't': (x+w/2, y+h),
            'b': (x+w/2, y)}[side]

# --- Row 1 (top): sensing / signals ---
b_pred = box(0.15, 4.5, 2.15, 1.15, "Detector\npredictions\n$p_i(t)$", C_in, E_in)
b_H    = box(3.05, 4.9, 1.95, 0.9, "Structural\nentropy $H_{norm}(t)$", C_in, E_in, fs=9)
b_E    = box(3.05, 3.55, 1.95, 0.9, "Leader error\nrate $E(t)$", C_in, E_in, fs=9)

# --- Middle: controller ---
b_S    = box(5.55, 4.15, 1.95, 1.05, "Hybrid stress\n$S=E(1{+}\\beta(1{-}H))$", C_ctrl, E_ctrl, fs=8.8)
b_a    = box(8.0, 4.15, 1.75, 1.05, "Logistic\nrate $\\alpha(t)$", C_ctrl, E_ctrl, bold=True)

# --- Row 2 (bottom): update / output ---
b_V    = box(0.15, 1.4, 2.15, 1.1, "Potential update\n$V_i \\leftarrow V_i + \\alpha r_i$", C_upd, E_upd, fs=8.8)
b_w    = box(2.95, 1.4, 2.15, 1.1, "Fixed-Share\nsoftmax $\\to w_i$", C_upd, E_upd, fs=8.8)
b_P    = box(5.75, 1.4, 2.0, 1.1, "Threat score\n$P=\\sum w_i p_i$", C_out, E_out, fs=8.8)
b_dec  = box(8.15, 1.4, 1.7, 1.1, "allow /\nblock /\nescalate", C_out, E_out, bold=True, fs=8.8)

# --- arrows: sensing to controller ---
arrow(rc(b_pred,'r'), rc(b_H,'l'))
arrow(rc(b_pred,'r'), rc(b_E,'l'))
arrow(rc(b_H,'r'), (rc(b_S,'l')[0], rc(b_S,'l')[1]+0.22))
arrow(rc(b_E,'r'), (rc(b_S,'l')[0], rc(b_S,'l')[1]-0.22))
arrow(rc(b_S,'r'), rc(b_a,'l'))
# controller alpha down into update
arrow(rc(b_a,'b'), rc(b_V,'t'), color=E_ctrl, rad=-0.15)
# update chain
arrow(rc(b_V,'r'), rc(b_w,'l'))
arrow(rc(b_w,'r'), rc(b_P,'l'))
arrow(rc(b_P,'r'), rc(b_dec,'l'))
# predictions also feed threat score
arrow((b_pred[0]+0.4, rc(b_pred,'b')[1]), (rc(b_P,'t')[0]-0.2, b_P[1]+b_P[3]),
      color=E_in, rad=-0.25)
# feedback: weights back to entropy (dashed)
fb = FancyArrowPatch(rc(b_w,'t'), rc(b_H,'b'), arrowstyle='-|>', mutation_scale=11,
                     linewidth=1.2, color='#999999', linestyle=(0,(4,3)),
                     connectionstyle="arc3,rad=0.35")
ax.add_patch(fb)
ax.text(2.7, 3.35, "feedback", fontsize=7.5, color='#888888', style='italic')

# region labels
ax.text(0.15, 5.95, "Sensing", fontsize=8.5, color=E_in, fontweight='bold')
ax.text(5.55, 5.42, "Adaptive controller", fontsize=8.5, color=E_ctrl, fontweight='bold')
ax.text(0.15, 2.72, "Trust update", fontsize=8.5, color=E_upd, fontweight='bold')
ax.text(5.75, 2.72, "Operational decision", fontsize=8.5, color=E_out, fontweight='bold')

plt.tight_layout()
out = os.path.join(config.PROJECT_ROOT, "saved_plots", "fig_delta_pipeline.png")
plt.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.05)
print("saved", out)
