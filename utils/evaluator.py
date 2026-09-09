# utils/evaluator.py
import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class ComparativeEvaluator:
    def __init__(self):
        self.history = []

    def log_step(self, run_id, step, model_name, predictions, true_label, weights, alpha, entropy):
        # 가중치 기반 시스템 최종 결정 (Weighted Voting)
        vote_for_phish = sum(w for p, w in zip(predictions, weights) if p == 1)
        vote_for_benign = sum(w for p, w in zip(predictions, weights) if p == 0)
        system_pred = 1 if vote_for_phish > vote_for_benign else 0
        is_correct = 1 if system_pred == true_label else 0

        self.history.append({
            'Run_ID': run_id,
            'Step': step,
            'Model': model_name,
            'Weight_Title': weights[0], 'Weight_URL': weights[1],
            'Weight_Attach': weights[2], 'Weight_Body': weights[3],
            'Alpha': alpha, 'Entropy': entropy, 'Is_Correct': is_correct
        })

    def generate_report(self, total_steps):
        df = pd.DataFrame(self.history)
        attack_step = total_steps // 2
        models = df['Model'].unique()
        runs = df['Run_ID'].unique()
        
        print("\n" + "="*85)
        print(f"📊 [논문용 비교 실험 평가 결과 ({len(runs)}회 독립 시행 평균)]")
        print("="*85)
        print(f"{'Model Name':<20} | {'Phase 1 Acc':<12} | {'Phase 2 Acc':<12} | {'Avg L_trans':<13} | {'P1 Instability':<15}")
        print("-" * 85)
        
        for model in models:
            m_df = df[df['Model'] == model]
            l_trans_list, p1_acc_list, p2_acc_list, instab_list = [], [], [], []
            
            # 각 독립 시행(Run)별로 지표를 계산
            for run in runs:
                r_df = m_df[m_df['Run_ID'] == run]
                p1_acc_list.append(r_df[r_df['Step'] < attack_step]['Is_Correct'].mean() * 100)
                p2_acc_list.append(r_df[r_df['Step'] >= attack_step]['Is_Correct'].mean() * 100)
                instab_list.append(r_df[r_df['Step'] < attack_step]['Weight_Title'].std())
                
                recovery_df = r_df[(r_df['Step'] >= attack_step) & (r_df['Weight_URL'] > r_df['Weight_Title'])]
                if not recovery_df.empty:
                    l_trans_list.append(recovery_df.iloc[0]['Step'] - attack_step)
            
            # N회의 평균(Mean) 산출
            avg_p1_acc = np.mean(p1_acc_list)
            avg_p2_acc = np.mean(p2_acc_list)
            avg_instab = np.mean(instab_list)
            avg_l_trans = np.mean(l_trans_list) if len(l_trans_list) > 0 else "Infinity"
            
            l_trans_str = f"{avg_l_trans:.1f}" if isinstance(avg_l_trans, float) else avg_l_trans
            print(f"{model:<20} | {avg_p1_acc:>8.2f}%   | {avg_p2_acc:>8.2f}%   | {l_trans_str:>13} | {avg_instab:>13.4f}")
        
        print("="*85 + "\n")
        results_dir = os.path.join(config.PROJECT_ROOT, 'results')
        os.makedirs(results_dir, exist_ok=True)
        df.to_csv(os.path.join(results_dir, 'comparative_log_multiple.csv'), index=False)
        return df