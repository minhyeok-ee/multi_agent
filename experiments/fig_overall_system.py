# experiments/fig_overall_system.py
"""Fig. 1 재생성: Agent Ensemble -> Trust Aggregation -> Trust Update
   (Fixed-Share + Entropy-driven Logistic Scaling) -> Consensus -> Final Decision.
원본과 같은 블록 플로우, 폰트 확대(R2-5). 저장: saved_plots/fig_overall_system.png"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

plt.rcParams['font.family'] = 'DejaVu Sans'

fig, ax = plt.subplots(figsize=(10.2, 3.5))
ax.set_xlim(0, 20.4); ax.set_ylim(0, 7); ax.axis('off')

BLUE='#e8eef7'; BLUE_E='#4a6fa5'
GRAY='#eef1f5'; GRAY_E='#7a8699'
GREEN='#e3f1e0'; GREEN_E='#4a8f3c'
PURP='#efe6f5'; PURP_E='#7a4b9c'
YEL='#fdf3e2'; YEL_E='#d9a441'
NAVY='#2f4b7c'

TITLE=13.5; LAB=12

def rbox(x,y,w,h,fc,ec,lw=1.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.18",
                 linewidth=lw,facecolor=fc,edgecolor=ec,joinstyle='round'))

def arrow(x1,x2,y):
    ax.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle='-|>',mutation_scale=20,
                 linewidth=2.2,color='#3a3a3a'))

def node_icon(cx,cy,color):
    # central node + satellites (an 'agent')
    ang=np.linspace(0,2*np.pi,5)[:-1]+0.4
    for a in ang:
        px,py=cx+0.28*np.cos(a),cy+0.28*np.sin(a)
        ax.plot([cx,px],[cy,py],color=color,lw=1.1,zorder=3)
        ax.add_patch(Circle((px,py),0.075,color=color,zorder=4))
    ax.add_patch(Circle((cx,cy),0.11,color=color,zorder=5))

# ---------- 1. Agent Ensemble ----------
rbox(0.35,0.7,3.9,5.6,BLUE,BLUE_E)
ax.text(2.3,5.7,"Agent Ensemble",ha='center',va='center',fontsize=12.5,fontweight='bold',color=NAVY)
agent_c=['#3b6fa0','#4a8f3c','#c0632a']
labels=["Agent 1","Agent 2","Agent $N$"]
ys=[4.5,3.35,1.5]
for yy,c,lab in zip(ys,agent_c,labels):
    ax.add_patch(Circle((1.25,yy),0.5,facecolor='white',edgecolor=c,lw=1.8,zorder=2))
    node_icon(1.25,yy,c)
    ax.text(2.35,yy,lab,ha='left',va='center',fontsize=LAB,color='#222')
ax.text(1.25,2.45,r"$\vdots$",ha='center',va='center',fontsize=16,color='#555')

# ---------- 2. Trust Aggregation ----------
rbox(4.75,1.6,3.3,3.8,GRAY,GRAY_E)
ax.text(6.4,4.75,"Trust\nAggregation",ha='center',va='center',fontsize=TITLE,fontweight='bold',color=NAVY)
# mini bar chart
bx,by=5.3,2.05; bw=0.42; hs=[0.8,1.3,1.75,1.0]
bc=['#3b6fa0','#4a8f3c','#c0632a','#7a8699']
for k,(hh,cc) in enumerate(zip(hs,bc)):
    ax.add_patch(Rectangle((bx+k*0.55,by),bw,hh,color=cc))
ax.plot([bx-0.1,bx+4*0.55],[by,by],color='#555',lw=1.3)

# ---------- 3. Trust Update (container + 2 sub-blocks) ----------
rbox(8.9,0.55,4.7,5.9,YEL,YEL_E,lw=1.8)
ax.text(11.25,5.95,"Trust Update",ha='center',va='center',fontsize=TITLE,fontweight='bold',color='#8a5a10')
# 3a Fixed-Share
rbox(9.25,3.35,4.0,2.15,GREEN,GREEN_E)
ax.text(11.25,4.75,"1) Fixed-Share\nRedistribution",ha='center',va='center',fontsize=11.5,fontweight='bold',color=GREEN_E)
# four equal people-ish bars (redistribution)
for k in range(4):
    xx=10.05+k*0.62
    ax.add_patch(Circle((xx,3.95),0.16,color=GREEN_E,alpha=0.85))
    ax.add_patch(FancyBboxPatch((xx-0.17,3.5),0.34,0.32,boxstyle="round,pad=0.01,rounding_size=0.08",
                 facecolor=GREEN_E,edgecolor='none',alpha=0.85))
# 3b Entropy-driven Logistic Scaling
rbox(9.25,0.95,4.0,2.15,PURP,PURP_E)
ax.text(11.25,2.55,"2) Entropy-driven\nLogistic Scaling",ha='center',va='center',fontsize=11.5,fontweight='bold',color=PURP_E)
xs=np.linspace(-4,4,100); ss=1/(1+np.exp(-xs))
ax.plot(10.35+0.22*xs, 1.15+0.62*ss, color=PURP_E, lw=2.2)
ax.plot([10.35-0.9,10.35+0.9],[1.15+0.31,1.15+0.31],color='#999',lw=0.8,ls=(0,(2,2)))

# ---------- 4. Consensus Decision ----------
rbox(14.45,1.6,3.1,3.8,GRAY,GRAY_E)
ax.text(16.0,4.75,"Consensus\nDecision",ha='center',va='center',fontsize=TITLE,fontweight='bold',color=NAVY)
# step function glyph
sx,sy=15.2,2.05
ax.plot([sx,sx+0.7,sx+0.7,sx+1.55],[sy,sy,sy+0.95,sy+0.95],color='#333',lw=2.0)
ax.plot([sx-0.1,sx+1.7],[sy,sy],color='#999',lw=0.8)
ax.plot([sx,sx],[sy-0.1,sy+1.2],color='#999',lw=0.8)

# ---------- 5. Final Decision ----------
rbox(18.0,1.6,2.1,3.8,BLUE,BLUE_E)
ax.text(19.05,4.75,"Final\nDecision",ha='center',va='center',fontsize=TITLE,fontweight='bold',color=NAVY)
# shield with check
shx,shy=19.05,2.55
shield=Polygon([[shx-0.6,shy+0.75],[shx+0.6,shy+0.75],[shx+0.6,shy-0.15],
                [shx,shy-0.75],[shx-0.6,shy-0.15]],closed=True,facecolor=NAVY,edgecolor='none')
ax.add_patch(shield)
ax.plot([shx-0.28,shx-0.05,shx+0.32],[shy+0.05,shy-0.22,shy+0.38],color='white',lw=2.6,solid_capstyle='round')

# ---------- arrows ----------
arrow(4.3,4.7,3.5)
arrow(8.1,8.85,3.5)
arrow(13.65,14.4,3.5)
arrow(17.6,17.95,3.5)

plt.tight_layout()
out=os.path.join(config.PROJECT_ROOT,"saved_plots","fig_overall_system.png")
plt.savefig(out,dpi=300,bbox_inches='tight',pad_inches=0.06)
print("saved",out)
