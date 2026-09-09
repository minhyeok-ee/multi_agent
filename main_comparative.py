# # main_comparative.py
# import config
# from environment.scenario_gen import PhishingScenario
# from models.agents import SimulatedAgent
# from models.delta_core import DeltaAggregator
# from models.baselines import SimpleCumulativeAggregator, FixedLRAggregator
# from utils.evaluator import ComparativeEvaluator
# from visualization.comparative_plotter import plot_comparative_results

# def run_comparative_simulation():
#     print(f"🚀 {config.NUM_SIMULATIONS}회 반복 몬테카를로 시뮬레이션 시작...\n")
#     evaluator = ComparativeEvaluator()

#     for run_id in range(config.NUM_SIMULATIONS):
#         # 매 반복마다 환경과 모델을 '새로' 초기화하여 완벽한 독립 시행 보장
#         scenario = PhishingScenario(config.TOTAL_STEPS)
#         models = {
#             "DELTA (Proposed)": DeltaAggregator(),
#             "Simple Cumulative": SimpleCumulativeAggregator(),
#             "Fixed LR (Low=0.01)": FixedLRAggregator(alpha=0.01),
#             "Fixed LR (High=0.50)": FixedLRAggregator(alpha=0.50)
#         }
#         agents = [
#             SimulatedAgent("Title"), SimulatedAgent("URL"),
#             SimulatedAgent("Attach"), SimulatedAgent("Body")
#         ]

#         for step in range(config.TOTAL_STEPS):
#             true_label, accuracies = scenario.get_next_step_data()
#             predictions = [agent.predict(true_label, accuracies[i]) for i, agent in enumerate(agents)]

#             for model_name, aggregator in models.items():
#                 weights, alpha, entropy = aggregator.update_weights(predictions, true_label)
#                 # run_id를 추가하여 Evaluator에 기록
#                 evaluator.log_step(run_id, step, model_name, predictions, true_label, weights, alpha, entropy)

#         if (run_id + 1) % 5 == 0:
#             print(f"🔄 시뮬레이션 {run_id + 1}/{config.NUM_SIMULATIONS} 세트 완료...")

#     print("\n💾 전체 데이터 집계 및 평가 중...")
#     df = evaluator.generate_report(config.TOTAL_STEPS)
    
#     print("📊 몬테카를로 평균 그래프 생성 중...")
#     plot_comparative_results(df, config.TOTAL_STEPS)

# if __name__ == "__main__":
#     run_comparative_simulation()

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import config
from environment.scenario_gen import PhishingScenario
from models.agents import SimulatedAgent
from models.delta_core import DeltaAggregator
from models.baselines import SimpleCumulativeAggregator, FixedLRAggregator
from utils.evaluator import ComparativeEvaluator

# 시각화 스타일을 논문 규격에 맞게 초기화
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def generate_comparative_plots(df):
    """몬테카를로 평균 데이터를 바탕으로 대조군과의 성능 비교 그래프 5종 생성"""
    output_dir = os.path.join(config.PROJECT_ROOT, "saved_plots", "comparisons")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n📊 [비교 검증 시각화] 고해상도 비교 그래프를 '{output_dir}'에 저장합니다...")

    # 색상 팔레트 설정
    model_colors = {
        "DELTA (Proposed)": "teal",
        "Simple Cumulative": "black",
        "Fixed LR (Low=0.01)": "blue",
        "Fixed LR (High=0.50)": "red"
    }
    
    # 스타일 설정
    model_styles = {
        "DELTA (Proposed)": "-",
        "Simple Cumulative": ":",
        "Fixed LR (Low=0.01)": "--",
        "Fixed LR (High=0.50)": "-."
    }

    models = df['model'].unique()
    steps = np.arange(config.TOTAL_STEPS)

    # ----------------------------------------------------
    # Comp Plot 1: 지연 시간 정밀 비교 (Latency Zoom-in 480~550)
    # ----------------------------------------------------
    plt.figure(figsize=(8, 5))
    for model in models:
        model_df = df[df['model'] == model].sort_values('step')
        # URL 에이전트(Agent 1)의 가중치 추이 평균을 그림 (Phase 2의 승자)
        plt.plot(model_df['step'], model_df['weight_URL'], 
                 color=model_colors[model], linestyle=model_styles[model], 
                 linewidth=2.5 if "DELTA" in model else 1.5, label=model)
    
    plt.axvline(x=500, color='red', linestyle='-', alpha=0.5, linewidth=2, label='Zero-day Attack ($t=500$)')
    plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7, label='Leadership Crossover (0.5)')
    plt.xlim(480, 550)
    plt.ylim(0, 1.05)
    plt.title("Average Phase Transition Latency ($L_{trans}$) Comparison", fontsize=13, fontweight='bold')
    plt.xlabel("Simulation Steps", fontsize=11)
    plt.ylabel("Trust Weight of Correct Agent (URL)", fontsize=11)
    plt.legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/comp1_latency_zoom.png", dpi=300)
    plt.close()

    # ----------------------------------------------------
    # Comp Plot 2: 엔트로피 기반 붕괴 방어 비교 (Trust Collapse)
    # ----------------------------------------------------
    plt.figure(figsize=(8, 4))
    for model in models:
        model_df = df[df['model'] == model].sort_values('step')
        plt.plot(model_df['step'], model_df['entropy'], 
                 color=model_colors[model], linestyle=model_styles[model], 
                 linewidth=2 if "DELTA" in model else 1.5, label=model)
                 
    plt.axvline(x=500, color='red', linestyle='--', alpha=0.7)
    plt.title("Structural Entropy Evaluation: Preventing Trust Collapse", fontsize=13, fontweight='bold')
    plt.xlabel("Simulation Steps", fontsize=11)
    plt.ylabel("Average Normalized Entropy", fontsize=11)
    plt.legend(loc='lower left', fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/comp2_entropy_collapse.png", dpi=300)
    plt.close()

    # ----------------------------------------------------
    # Comp Plot 3: 누적 에러 비교 (Cumulative Error)
    # ----------------------------------------------------
    plt.figure(figsize=(8, 5))
    for model in models:
        model_df = df[df['model'] == model].sort_values('step')
        errors = (1 - model_df['accuracy']).cumsum() # 정확도 반전으로 에러 누적
        plt.plot(model_df['step'], errors, 
                 color=model_colors[model], linestyle=model_styles[model], 
                 linewidth=2.5 if "DELTA" in model else 1.5, label=model)
                 
    plt.axvline(x=500, color='red', linestyle='--', alpha=0.7)
    plt.title("System Robustness: Cumulative Operational Errors", fontsize=13, fontweight='bold')
    plt.xlabel("Simulation Steps", fontsize=11)
    plt.ylabel("Cumulative Misclassifications", fontsize=11)
    plt.legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/comp3_cumulative_error.png", dpi=300)
    plt.close()

    # ----------------------------------------------------
    # Comp Plot 4: 페이즈별 정확도 성능 (Regime-Specific Accuracy Bar Chart)
    # ----------------------------------------------------
    plt.figure(figsize=(8, 5))
    
    # Phase 1 (0~499) 및 Phase 2 (500~999) 평균 정확도 계산
    p1_accs, p2_accs = [], []
    for model in models:
        model_df = df[df['model'] == model]
        p1_accs.append(model_df[model_df['step'] < 500]['accuracy'].mean() * 100)
        p2_accs.append(model_df[model_df['step'] >= 500]['accuracy'].mean() * 100)
        
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(9, 5))
    rects1 = ax.bar(x - width/2, p1_accs, width, label='Phase 1 (Stationary)', color='skyblue', edgecolor='black')
    rects2 = ax.bar(x + width/2, p2_accs, width, label='Phase 2 (Zero-day Attack)', color='salmon', edgecolor='black')
    
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('Regime-Specific Accuracy by Model', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.legend()
    ax.set_ylim(0, 115)
    
    # 바 위에 값 표시
    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
                        
    fig.tight_layout()
    plt.savefig(f"{output_dir}/comp4_regime_accuracy_bar.png", dpi=300)
    plt.close()

def run_comparative_simulation():
    print(f"🚀 {config.NUM_SIMULATIONS}회 반복 몬테카를로 시뮬레이션 시작...\n")
    evaluator = ComparativeEvaluator()
    
    # 🌟 추가된 부분: 시각화용 시계열 데이터를 안전하게 직접 수집합니다.
    time_series_data = []

    for run_id in range(config.NUM_SIMULATIONS):
        scenario = PhishingScenario(config.TOTAL_STEPS)
        models = {
            "DELTA (Proposed)": DeltaAggregator(),
            "Simple Cumulative": SimpleCumulativeAggregator(),
            "Fixed LR (Low=0.01)": FixedLRAggregator(alpha=0.01),
            "Fixed LR (High=0.50)": FixedLRAggregator(alpha=0.50)
        }
        agents = [
            SimulatedAgent("Title"), SimulatedAgent("URL"),
            SimulatedAgent("Attach"), SimulatedAgent("Body")
        ]

        for step in range(config.TOTAL_STEPS):
            true_label, accuracies = scenario.get_next_step_data()
            predictions = [agent.predict(true_label, accuracies[i]) for i, agent in enumerate(agents)]

            for model_name, aggregator in models.items():
                weights, alpha, entropy = aggregator.update_weights(predictions, true_label)
                # 기존 평가기 로깅
                evaluator.log_step(run_id, step, model_name, predictions, true_label, weights, alpha, entropy)
                
                # 🌟 추가된 부분: 시각화를 위한 정확도 및 가중치 데이터 직접 계산 및 저장
                weighted_signal = sum(w * p for w, p in zip(weights, predictions))
                system_pred = 1 if weighted_signal >= 0.5 else 0
                acc = 1.0 if system_pred == true_label else 0.0
                
                time_series_data.append({
                    'run_id': run_id,
                    'step': step,
                    'model': model_name,
                    'weight_URL': weights[1], # Agent B (URL)의 가중치
                    'entropy': entropy,
                    'accuracy': acc
                })

        if (run_id + 1) % 5 == 0:
            print(f"🔄 시뮬레이션 {run_id + 1}/{config.NUM_SIMULATIONS} 세트 완료...")

    print("\n💾 전체 데이터 집계 및 평가 중...")
    # 요약 테이블 화면 출력용 (반환값은 무시)
    evaluator.generate_report(config.TOTAL_STEPS) 
    
    print("📊 몬테카를로 평균 비교 그래프 생성 중...")
    
    # 🌟 추가된 부분: 30회 반복된 데이터를 판다스로 만들고, '모델'과 '스텝'별로 평균(Mean)을 냅니다.
    raw_df = pd.DataFrame(time_series_data)
    df_avg = raw_df.groupby(['model', 'step']).mean().reset_index()
    
    # 평균이 계산된 완벽한 시계열 데이터를 그래프 함수에 전달
    generate_comparative_plots(df_avg)
    print("✅ 성공적으로 비교 그래프 출력을 완료했습니다!")

if __name__ == "__main__":
    run_comparative_simulation()