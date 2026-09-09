# models/agents.py
# 참고: 독립(uncorrelated) 예측용 레거시 에이전트. 상관 오류(E2)·Byzantine(E7)·
# 통신 실패(E6)가 필요한 확장 실험에서는 예측을 environment.scenario_gen.MultiAgentEnv.step()
# 이 직접 생성한다(에이전트 간 결합 샘플링이 필요하기 때문). 본 클래스는 하위호환용으로 유지.
import numpy as np

class SimulatedAgent:
    def __init__(self, name):
        self.name = name

    def predict(self, true_label, accuracy):
        """
        주어진 정확도(accuracy) 확률에 따라 정답을 맞히거나 틀리도록 시뮬레이션
        true_label: 실제 정답 (0: 정상, 1: 피싱)
        accuracy: 현재 시나리오에서 이 에이전트가 정답을 맞힐 확률 (0.0 ~ 1.0)
        """
        # accuracy 확률로 True(정답), 1-accuracy 확률로 False(오답) 반환
        is_correct = np.random.rand() < accuracy
        
        if is_correct:
            return true_label
        else:
            # 이진 분류이므로 틀렸다면 반대 라벨 반환
            return 1 - true_label