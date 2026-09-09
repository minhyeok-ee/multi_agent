import os
import numpy as np
import matplotlib.pyplot as plt
import config

# DELTA 하이브리드 제어식 (config와 동기화)
#   S(t)     = E(t) * (1 + beta * (1 - H_norm))
#   alpha(t) = alpha_base + (alpha_max - alpha_base) / (1 + exp(-k * (S(t) - theta)))
# 학습률은 '리더 최근 오류율 E'가 트리거이고, '구조적 붕괴도 (1 - H_norm)'가 반응을 증폭한다.
alpha_base = config.BASE_LEARNING_RATE
alpha_max = config.MAX_LEARNING_RATE
k = config.S_CURVE_STEEPNESS
theta = config.TRIGGER_THRESHOLD
beta = config.COLLAPSE_GAIN

# X축: 현재 리더의 최근 오류율 E(t)
E = np.linspace(0, 1, 500)

def alpha_of(E, H):
    S = E * (1.0 + beta * (1.0 - H))
    return alpha_base + (alpha_max - alpha_base) / (1.0 + np.exp(-k * (S - theta)))

# 서로 다른 구조적 엔트로피(다양성) 수준에서의 S-곡선 계열
levels = [(0.9, 'tab:green',  r'$H_{norm}=0.9$ (Diverse)'),
          (0.5, 'tab:orange', r'$H_{norm}=0.5$ (Concentrating)'),
          (0.2, 'tab:red',    r'$H_{norm}=0.2$ (Collapsed)')]

plt.figure(figsize=(6, 4))
for H, color, label in levels:
    plt.plot(E, alpha_of(E, H), color=color, linewidth=2.5, label=label)

# 트리거가 발화하는 리더 오류율 지점(엔트로피별로 다름)을 시각적 배경으로 표시
plt.axhspan(alpha_base, alpha_base + 0.02, color='green', alpha=0.08)

# 영역 라벨링
plt.text(0.12, 0.10, 'Quiescent\n(leader reliable)', color='green', fontsize=10, ha='center')
plt.text(0.80, 0.40, 'Active Burst\n(leader failing)', color='red', fontsize=10, ha='center')

plt.xlabel(r'Leader Recent Error Rate $E(t)$', fontsize=11)
plt.ylabel(r'Dynamic Learning Rate $\alpha(t)$', fontsize=11)
plt.title('Hybrid Entropy-Amplified Logistic Modulation', fontsize=12, fontweight='bold')
plt.xlim(0, 1)
plt.ylim(0, alpha_max + 0.05)
plt.grid(axis='both', linestyle=':', alpha=0.6)
plt.legend(loc='upper left', fontsize=9)

plt.tight_layout()
_out = os.path.join(config.PROJECT_ROOT, 'theoretical_scurve.pdf')
plt.savefig(_out, dpi=300, bbox_inches='tight', pad_inches=0.02)
print(f"saved {_out} (hybrid controller: alpha vs leader-error at varying entropy)")
