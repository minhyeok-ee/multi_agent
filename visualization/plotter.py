# visualization/plotter.py
import matplotlib.pyplot as plt
import os

def plot_simulation_results(df, total_steps):
    """로깅된 DataFrame을 받아 논문용 그래프 생성 및 저장"""
    os.makedirs('results', exist_ok=True)
    
    # 그래프 스타일 설정
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    
    # Phase 전환 시점 (제로데이 공격 발생 지점)
    attack_step = total_steps // 2

    # --- [그래프 1] 에이전트별 가중치 변화 추이 ---
    ax1.plot(df['Step'], df['Weight_Title'], label='Title Agent', linewidth=2)
    ax1.plot(df['Step'], df['Weight_URL'], label='URL Agent', linewidth=2)
    ax1.plot(df['Step'], df['Weight_Attach'], label='Attach Agent', linestyle='--')
    ax1.plot(df['Step'], df['Weight_Body'], label='Body Agent', linestyle='--')
    
    ax1.axvline(x=attack_step, color='red', linestyle=':', label='Zero-day Attack (Phase 2)')
    ax1.set_title('Trust Weight Dynamics over Time (DELTA Model)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Trust Weight (Softmax)', fontsize=12)
    ax1.set_ylim(0, 1.0)
    ax1.legend(loc='upper right')

    # --- [그래프 2] 엔트로피와 S-Curve 학습률(Alpha) 반응 ---
    ax2.plot(df['Step'], df['System_Entropy'], color='purple', label='System Entropy (Diversity)', linewidth=2)
    ax2.plot(df['Step'], df['Learning_Rate_Alpha'], color='orange', label=r'Dynamic Learning Rate ($\alpha$)', linewidth=2)
    
    ax2.axvline(x=attack_step, color='red', linestyle=':')
    ax2.set_title('System Entropy and S-Curve Logistic Response', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Simulation Step', fontsize=12)
    ax2.set_ylabel('Value (0.0 ~ 1.0)', fontsize=12)
    ax2.set_ylim(0, 1.0)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig('results/delta_simulation_plot.png', dpi=300)
    print("✅ 시각화 완료: 'results/delta_simulation_plot.png' 저장됨")
    plt.show()