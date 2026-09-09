import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config
from environment.scenario_gen import PhishingScenario
from models.agents import SimulatedAgent
from models.delta_core import DeltaAggregator
from models.baselines import SimpleCumulativeAggregator, FixedLRAggregator
from utils.logger import SimulationLogger

# 시각화 스타일을 논문 규격(IEEE/ACM 스타일)에 맞게 초기화
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

AGENT_NAMES = ["Title", "URL", "Attach", "Body"]


def _row_from_step(step, weights, alpha, entropy, is_correct, cum_err):
    return {'step': step, 'weights': np.asarray(weights, dtype=float),
            'alpha': alpha, 'entropy': entropy,
            'is_correct': is_correct, 'cumulative_error': cum_err}


def run_multimodel_simulation(seed=None):
    """DELTA와 모든 baseline을 '동일한' 예측 스트림 위에서 동시에 구동하여
    각 모델의 스텝별 상태를 실측한다. (그림 간 공정 비교 보장)
    반환: {model_name: DataFrame(step, weights, alpha, entropy, is_correct, cumulative_error)}"""
    if seed is not None:
        np.random.seed(seed)

    scenario = PhishingScenario(config.TOTAL_STEPS)
    agents = [SimulatedAgent(n) for n in AGENT_NAMES]
    models = {
        "DELTA (Proposed)": DeltaAggregator(),
        "Simple Cumulative": SimpleCumulativeAggregator(),
        "Fixed LR-Low (0.01)": FixedLRAggregator(alpha=0.01),
        "Fixed LR-High (0.50)": FixedLRAggregator(alpha=0.50),
    }
    data = {name: [] for name in models}
    cum_err = {name: 0 for name in models}

    for step in range(config.TOTAL_STEPS):
        true_label, accuracies = scenario.get_next_step_data()
        predictions = [agent.predict(true_label, accuracies[i]) for i, agent in enumerate(agents)]

        for name, aggregator in models.items():
            weights, alpha, entropy = aggregator.update_weights(predictions, true_label)
            weighted_signal = sum(w * p for w, p in zip(weights, predictions))
            system_pred = 1 if weighted_signal >= 0.5 else 0
            is_correct = (system_pred == true_label)
            if not is_correct:
                cum_err[name] += 1
            data[name].append(_row_from_step(step, weights, alpha, entropy,
                                             is_correct, cum_err[name]))

    return {name: pd.DataFrame(rows) for name, rows in data.items()}


def run_parameterized_delta(gamma_override=None, theta_override=None, seed=None):
    """민감도 실험용: DELTA를 지정 파라미터로 단독 구동하고 스텝별 데이터를 반환."""
    orig_gamma = config.GAMMA
    orig_theta = config.TRIGGER_THRESHOLD
    if gamma_override is not None:
        config.GAMMA = gamma_override
    if theta_override is not None:
        config.TRIGGER_THRESHOLD = theta_override

    if seed is not None:
        np.random.seed(seed)
    scenario = PhishingScenario(config.TOTAL_STEPS)
    agents = [SimulatedAgent(n) for n in AGENT_NAMES]
    aggregator = DeltaAggregator()
    rows = []
    cum_err = 0
    for step in range(config.TOTAL_STEPS):
        true_label, accuracies = scenario.get_next_step_data()
        predictions = [agent.predict(true_label, accuracies[i]) for i, agent in enumerate(agents)]
        weights, alpha, entropy = aggregator.update_weights(predictions, true_label)
        weighted_signal = sum(w * p for w, p in zip(weights, predictions))
        system_pred = 1 if weighted_signal >= 0.5 else 0
        is_correct = (system_pred == true_label)
        if not is_correct:
            cum_err += 1
        rows.append(_row_from_step(step, weights, alpha, entropy, is_correct, cum_err))

    config.GAMMA = orig_gamma
    config.TRIGGER_THRESHOLD = orig_theta
    return pd.DataFrame(rows)


def measure_ltrans(df, attack_step=None):
    """Phase 2에서 지배 에이전트를 다른 에이전트가 추월하는 데 걸린 스텝 수(L_trans)를 실측.
    반환: (L_trans 또는 None, dominant_idx, overtaking_idx, crossover_step 또는 None)"""
    if attack_step is None:
        attack_step = config.TOTAL_STEPS // 2
    W = np.array(df['weights'].tolist())
    dom = int(np.argmax(W[:attack_step].mean(axis=0)))
    for t in range(attack_step, len(W)):
        others = [j for j in range(W.shape[1]) if j != dom]
        j = int(np.argmax(W[t]))
        if j != dom and W[t, j] > W[t, dom]:
            return t - attack_step, dom, j, t
    return None, dom, None, None


def generate_comprehensive_plots(models_data):
    """모든 그림을 실제 시뮬레이션 산출로부터 생성한다."""
    output_dir = os.path.join(config.PROJECT_ROOT, "saved_plots")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[시각화] 논문용 그래프를 실측 데이터로 '{output_dir}'에 저장합니다...")

    delta = models_data["DELTA (Proposed)"]
    lr_high = models_data["Fixed LR-High (0.50)"]
    cumulative = models_data["Simple Cumulative"]

    steps = delta['step'].values
    w_matrix = np.array(delta['weights'].tolist())  # (T, N)
    alphas = delta['alpha'].values
    entropies = delta['entropy'].values
    errors = delta['cumulative_error'].values
    attack = config.TOTAL_STEPS // 2
    N = w_matrix.shape[1]

    L_delta, dom_idx, over_idx, cross_step = measure_ltrans(delta)

    # Plot 1: 시스템 정확도 추이 (Rolling)
    plt.figure(figsize=(7, 4))
    is_correct_arr = delta['is_correct'].astype(int).values
    rolling_acc = np.convolve(is_correct_arr, np.ones(20) / 20, mode='same')
    plt.plot(steps, rolling_acc, color='darkblue', linewidth=2, label='DELTA System')
    plt.axvline(x=attack, color='red', linestyle='--', alpha=0.7, label='Regime Shift (Zero-day)')
    plt.title("System Predictive Accuracy (20-step Rolling Mean)", fontsize=12, fontweight='bold')
    plt.xlabel("Simulation Steps", fontsize=10)
    plt.ylabel("Accuracy", fontsize=10)
    plt.ylim(0, 1.05)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig1_system_accuracy.png", dpi=300)
    plt.close()

    # Plot 2: 에이전트별 가중치 다이내믹스
    plt.figure(figsize=(7, 4))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    labels = ['Agent A (Title)', 'Agent B (URL)', 'Agent C (Attach)', 'Agent D (Body)']
    for i in range(N):
        plt.plot(steps, w_matrix[:, i], color=colors[i], linewidth=1.8, label=labels[i])
    plt.axvline(x=attack, color='black', linestyle='--', alpha=0.6)
    plt.title("Evolution of Agent Trust Weights", fontsize=12, fontweight='bold')
    plt.xlabel("Simulation Steps", fontsize=10)
    plt.ylabel("Trust Weight ($w_i$)", fontsize=10)
    plt.ylim(0, 1.05)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig2_weight_dynamics.png", dpi=300)
    plt.close()

    # Plot 3: 동적 학습률 alpha(t) 시계열
    plt.figure(figsize=(7, 4))
    plt.plot(steps, alphas, color='purple', linewidth=2, label=r'Dynamic Learning Rate $\alpha(t)$')
    plt.axvline(x=attack, color='red', linestyle='--', alpha=0.7)
    plt.title("Adaptive Velocity Calibration Profile", fontsize=12, fontweight='bold')
    plt.xlabel("Simulation Steps", fontsize=10)
    plt.ylabel(r"Learning Rate ($\alpha$)", fontsize=10)
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig3_learning_rate_trajectory.png", dpi=300)
    plt.close()

    # Plot 4: 구조적 엔트로피 변동
    plt.figure(figsize=(7, 4))
    plt.plot(steps, entropies, color='teal', linewidth=2, label=r'Structural Entropy $H_{norm}(t)$')
    plt.axvline(x=attack, color='red', linestyle='--', alpha=0.7)
    plt.title("System Structural Health Monitoring", fontsize=12, fontweight='bold')
    plt.xlabel("Simulation Steps", fontsize=10)
    plt.ylabel("Normalized Entropy", fontsize=10)
    plt.ylim(0, 1.05)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig4_entropy_evolution.png", dpi=300)
    plt.close()

    # Plot 5: 위상 전환 지연 정밀 시각화 (실측 crossover)
    plt.figure(figsize=(7, 4))
    plt.plot(steps, w_matrix[:, dom_idx], color='#1f77b4', linewidth=2,
             label=f'Failing Dominant ({AGENT_NAMES[dom_idx]})')
    if over_idx is not None:
        plt.plot(steps, w_matrix[:, over_idx], color='#ff7f0e', linewidth=2,
                 label=f'Emerging Survivor ({AGENT_NAMES[over_idx]})')
    plt.axvline(x=attack, color='red', linestyle=':', label='Attack Inception')
    if cross_step is not None:
        plt.axvline(x=cross_step, color='green', linestyle='--',
                    label=rf'Crossover ($L_{{trans}}={L_delta}$)')
    plt.xlim(attack - 20, attack + 40)
    plt.title("Phase Transition Latency ($L_{trans}$) Close-up Analysis", fontsize=12, fontweight='bold')
    plt.xlabel("Simulation Steps (Zoomed)", fontsize=10)
    plt.ylabel("Trust Weight", fontsize=10)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig5_latency_zoom_in.png", dpi=300)
    plt.close()

    # Plot 6: 정상 상태 불안정성 (실측 DELTA vs 실측 LR-High)
    plt.figure(figsize=(7, 4))
    W_lr = np.array(lr_high['weights'].tolist())
    lr_dom = int(np.argmax(W_lr[:attack].mean(axis=0)))
    steps_p1 = steps[:attack]
    plt.plot(steps_p1, W_lr[:attack, lr_dom], color='red', alpha=0.5, linewidth=1.0,
             label=r'Fixed LR-High ($\alpha=0.50$)')
    plt.plot(steps_p1, w_matrix[:attack, dom_idx], color='teal', alpha=0.9, linewidth=2.0,
             label='DELTA (Proposed)')
    plt.title(r"Stationary Weight Volatility in Phase 1 ($I_{stat}$ Comparison)", fontsize=12, fontweight='bold')
    plt.xlabel("Simulation Steps (Stationary Phase)", fontsize=10)
    plt.ylabel("Dominant Agent Trust Weight", fontsize=10)
    plt.ylim(0.0, 1.05)
    plt.legend(loc='lower center', ncol=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig6_stationary_instability_line.png", dpi=300)
    plt.close()

    # Plot 7: 구간별 정확도 (실측 DELTA vs LR-High)
    def phase_acc(df):
        p1 = df[df['step'] < attack]['is_correct'].mean() * 100
        p2 = df[df['step'] >= attack]['is_correct'].mean() * 100
        return p1, p2
    d_p1, d_p2 = phase_acc(delta)
    h_p1, h_p2 = phase_acc(lr_high)
    plt.figure(figsize=(6, 4))
    regimes = ['Phase 1 (Stationary)', 'Phase 2 (Attack)']
    delta_accs = [d_p1, d_p2]
    lr_high_accs = [h_p1, h_p2]
    x_indices = np.arange(len(regimes))
    width = 0.35
    plt.bar(x_indices - width / 2, delta_accs, width, label='DELTA', color='#2ca02c')
    plt.bar(x_indices + width / 2, lr_high_accs, width, label='Fixed LR-High', color='#7f7f7f')
    plt.xticks(x_indices, regimes)
    plt.ylabel("Accuracy (%)", fontsize=10)
    plt.ylim(0, 115)
    for idx, v in enumerate(delta_accs):
        plt.text(idx - width / 2, v + 2, f"{v:.1f}%", ha='center', fontweight='bold')
    for idx, v in enumerate(lr_high_accs):
        plt.text(idx + width / 2, v + 2, f"{v:.1f}%", ha='center')
    plt.title("Regime-Specific Accuracy Comparison", fontsize=12, fontweight='bold')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig7_regime_accuracy_bar.png", dpi=300)
    plt.close()

    # Plot 8: gamma 민감도 (실측 - Phase 1 엔트로피 하한)
    gammas = [0.05, 0.15, 0.25]
    colors_g = ['red', 'teal', 'blue']
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, g, c in zip(axes, gammas, colors_g):
        df_g = run_parameterized_delta(gamma_override=g, seed=100)
        ax.plot(df_g['step'][:attack], df_g['entropy'][:attack], color=c, alpha=0.9, linewidth=1.8)
        ax.set_title(rf'$\gamma = {g}$', fontsize=11, fontweight='bold', loc='left', color=c)
        ax.grid(True, linestyle=':', alpha=0.6)
    fig.suptitle(r"Impact of $\gamma$ on Minimum Entropy Bound (Stationary Phase)", fontsize=13, fontweight='bold')
    axes[1].set_ylabel("Normalized Entropy", fontsize=11)
    axes[2].set_xlabel("Simulation Steps", fontsize=11)
    plt.ylim(0.0, 1.05)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"{output_dir}/fig8_gamma_sensitivity_stacked.png", dpi=300)
    plt.close()

    # Plot 9: 트리거 임계값(theta) 민감도 (실측 L_trans)
    theta_samples = [0.15, 0.225, 0.30, 0.375, 0.45]
    latencies = []
    for th in theta_samples:
        trials = []
        for s in range(10):
            df_th = run_parameterized_delta(theta_override=th, seed=200 + s)
            L, *_ = measure_ltrans(df_th)
            if L is not None:
                trials.append(L)
        latencies.append(np.mean(trials) if trials else np.nan)
    plt.figure(figsize=(6, 4))
    plt.plot(theta_samples, latencies, marker='o', color='darkred', linewidth=2, linestyle='-')
    best_idx = int(np.nanargmin(latencies))
    plt.axhline(y=latencies[best_idx], color='green', linestyle='--', alpha=0.6,
                label=f'Min Latency ({latencies[best_idx]:.1f})')
    plt.title(r"Sensitivity Analysis: Trigger Threshold $\theta$ vs. $L_{trans}$", fontsize=12, fontweight='bold')
    plt.xlabel(r"Trigger Threshold ($\theta$)", fontsize=10)
    plt.ylabel(r"Recovery Latency ($L_{trans}$ steps)", fontsize=10)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig9_theta_sensitivity.png", dpi=300)
    plt.close()

    # Plot 10: 누적 오답 추이 (실측 DELTA vs 실측 Simple Cumulative)
    plt.figure(figsize=(7, 4))
    plt.plot(steps, errors, color='crimson', linewidth=2, label='DELTA Framework')
    plt.plot(cumulative['step'], cumulative['cumulative_error'], color='black', linestyle=':',
             label='Simple Cumulative')
    plt.axvline(x=attack, color='purple', linestyle='--')
    plt.title("Cumulative Operational Errors over Time", fontsize=12, fontweight='bold')
    plt.xlabel("Simulation Steps", fontsize=10)
    plt.ylabel("Cumulative Misclassifications", fontsize=10)
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig10_cumulative_errors.png", dpi=300)
    plt.close()

    # Plot 11: 이중 축 내부 결합 다이내믹스 (실측)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(steps, w_matrix[:, dom_idx], color='#1f77b4', linewidth=2.5,
             label=f'{AGENT_NAMES[dom_idx]} Weight')
    if over_idx is not None:
        ax1.plot(steps, w_matrix[:, over_idx], color='#ff7f0e', linewidth=2.5,
                 label=f'{AGENT_NAMES[over_idx]} Weight')
    ax1.set_xlabel("Simulation Steps (Zoomed around Regime Shift)", fontsize=10)
    ax1.set_ylabel("Agent Trust Weights", fontsize=10)
    ax1.set_ylim(0, 1.05)
    ax1.axvline(x=attack, color='black', linestyle='--', alpha=0.8, label='Attack Inception')
    ax2 = ax1.twinx()
    ax2.plot(steps, alphas, color='purple', linewidth=2.5, linestyle='-', label=r'Learning Rate $\alpha(t)$')
    ax2.fill_between(steps, 0, alphas, color='purple', alpha=0.15)
    ax2.set_ylabel(r"Adaptation Velocity ($\alpha$)", color='purple', fontsize=10)
    ax2.set_ylim(0.0, config.MAX_LEARNING_RATE + 0.05)
    ax2.tick_params(axis='y', labelcolor='purple')
    plt.xlim(attack - 20, attack + 40)
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center',
               bbox_to_anchor=(0.5, -0.15), ncol=2)
    fig.suptitle("Internal Dynamics: Coupled Weight Shift and Alpha Burst", fontsize=12, fontweight='bold')
    plt.tight_layout()
    fig.subplots_adjust(bottom=0.25)
    plt.savefig(f"{output_dir}/fig11_dual_axis_internal_dynamics.png", dpi=300)
    plt.close()


def run_simulation():
    print("DELTA 다중 에이전트 신뢰도 시뮬레이션 및 시각화 시작...\n")

    # 모든 모델을 동일 스트림에서 실측
    models_data = run_multimodel_simulation(seed=42)
    delta = models_data["DELTA (Proposed)"]

    for step in range(len(delta)):
        if (step + 1) % 200 == 0:
            entropy = delta.loc[step, 'entropy']
            weights = delta.loc[step, 'weights']
            print(f"Step {step + 1}/{config.TOTAL_STEPS} | 엔트로피: {entropy:.3f} | "
                  f"alpha: {delta.loc[step, 'alpha']:.3f} | 지분: [{weights[0]:.2f}, {weights[1]:.2f}]")

    print("\n시뮬레이션 로그 저장 중...")
    save_dir = os.path.join(config.PROJECT_ROOT, "saved_plots")
    os.makedirs(save_dir, exist_ok=True)
    logger = SimulationLogger()
    for _, row in delta.iterrows():
        logger.log_step(int(row['step']), row['weights'], row['alpha'], row['entropy'])
    logger.save_to_csv(os.path.join(save_dir, "delta_simulation_logs.csv"))

    generate_comprehensive_plots(models_data)
    print("\n모든 그림이 실측 데이터로 생성되었습니다.")


if __name__ == "__main__":
    run_simulation()
