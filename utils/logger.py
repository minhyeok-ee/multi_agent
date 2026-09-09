# utils/logger.py
import pandas as pd
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class SimulationLogger:
    def __init__(self):
        self.history = []

    def log_step(self, step, weights, alpha, entropy):
        """매 스텝의 시스템 상태를 딕셔너리로 기록"""
        record = {
            'Step': step,
            'Weight_Title': weights[0],
            'Weight_URL': weights[1],
            'Weight_Attach': weights[2],
            'Weight_Body': weights[3],
            'Learning_Rate_Alpha': alpha,
            'System_Entropy': entropy
        }
        self.history.append(record)

    def save_to_csv(self, filename=None):
        """기록된 데이터를 CSV로 저장하고 DataFrame 반환.
        filename이 None이면 프로젝트 루트의 results/simulation_log.csv에 저장한다."""
        if filename is None:
            filename = os.path.join(config.PROJECT_ROOT, 'results', 'simulation_log.csv')
        os.makedirs(os.path.dirname(filename), exist_ok=True)  # 폴더가 없으면 생성
        df = pd.DataFrame(self.history)
        df.to_csv(filename, index=False)
        return df