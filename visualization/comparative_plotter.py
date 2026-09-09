# visualization/comparative_plotter.py
import matplotlib.pyplot as plt
import os

def plot_comparative_results(df, total_steps):
    os.makedirs('results', exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    attack_step = total_steps // 2
    models = df['Model'].unique()

    # 🌟 핵심: N번의 Run 데이터를 Step별 평균(Mean)으로 압축
    mean_df = df.groupby(['Model', 'Step']).mean().reset_index()

    # =========================================================
    # [그래프 1] 평균 가중치 변화 비교 (2x2 Grid)
    # =========================================================
    fig1, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    
    for i, model in enumerate(models):
        m_df = mean_df[mean_df['Model'] == model]
        ax = axes[i]
        
        ax.plot(m_df['Step'], m_df['Weight_Title'], label='Title', linewidth=2)
        ax.plot(m_df['Step'], m_df['Weight_URL'], label='URL', linewidth=2)
        ax.plot(m_df['Step'], m_df['Weight_Attach'], label='Attach', linestyle='--')
        ax.plot(m_df['Step'], m_df['Weight_Body'], label='Body', linestyle='--')
        
        ax.axvline(x=attack_step, color='red', linestyle=':', linewidth=2)
        ax.set_title(f"{model}", fontsize=14, fontweight='bold')
        if i >= 2: ax.set_xlabel('Simulation Step', fontsize=12)
        if i % 2 == 0: ax.set_ylabel('Average Trust Weight', fontsize=12)
        if i == 0: ax.legend(loc='upper right')
        
    plt.suptitle("Fig 1. Average Trust Weight Dynamics (Monte Carlo)", fontsize=18, fontweight='bold', y=0.95)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig('results/fig1_avg_weight_dynamics.png', dpi=300)
    plt.close()

    # =========================================================
    # [그래프 2] Phase별 평균 정답률 방어력 비교 (Bar Chart)
    # =========================================================
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    p1_accs, p2_accs = [], []
    
    for model in models:
        m_df = mean_df[mean_df['Model'] == model]
        p1_accs.append(m_df[m_df['Step'] < attack_step]['Is_Correct'].mean() * 100)
        p2_accs.append(m_df[m_df['Step'] >= attack_step]['Is_Correct'].mean() * 100)
        
    x = range(len(models))
    width = 0.35
    
    ax2.bar([pos - width/2 for pos in x], p1_accs, width, label='Phase 1 (Stationary)', color='skyblue')
    ax2.bar([pos + width/2 for pos in x], p2_accs, width, label='Phase 2 (Zero-day Attack)', color='salmon')
    
    ax2.set_ylabel('Average System Accuracy (%)', fontsize=12)
    ax2.set_title('Fig 2. Phase-wise Predictive Accuracy (Monte Carlo)', fontsize=16, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.legend()
    
    for i, (p1, p2) in enumerate(zip(p1_accs, p2_accs)):
        ax2.text(i - width/2, p1 + 1, f'{p1:.1f}%', ha='center', fontsize=10)
        ax2.text(i + width/2, p2 + 1, f'{p2:.1f}%', ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig('results/fig2_avg_accuracy_bar.png', dpi=300)
    plt.close()

    # =========================================================
    # [그래프 3] 평균 구조적 엔트로피 방어선 비교 (Line Chart)
    # =========================================================
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    for model in models:
        m_df = mean_df[mean_df['Model'] == model]
        smoothed_entropy = m_df['Entropy'].rolling(window=10, min_periods=1).mean()
        ax3.plot(m_df['Step'], smoothed_entropy, label=model, linewidth=2)
        
    ax3.axvline(x=attack_step, color='red', linestyle=':')
    ax3.set_title('Fig 3. Average Structural Entropy over Time', fontsize=16, fontweight='bold')
    ax3.set_xlabel('Simulation Step', fontsize=12)
    ax3.set_ylabel('Average System Entropy', fontsize=12)
    ax3.set_ylim(-0.05, 1.05)
    ax3.legend()
    
    plt.tight_layout()
    plt.savefig('results/fig3_avg_entropy_defense.png', dpi=300)
    plt.close()

    print("✅ 몬테카를로 평균 시각화 그래프 3종이 'results/' 폴더에 저장되었습니다.")