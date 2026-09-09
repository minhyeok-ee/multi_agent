# models/delta_core.py
import numpy as np
import sys
import os
from collections import deque

# 상위 디렉토리의 config를 불러오기 위한 경로 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class DeltaAggregator:
    """
    Dynamic Entropy-driven Logistic Trust Aggregation (DELTA).

    핵심 아이디어: 학습률 alpha(t)를 두 신호의 결합으로 구동한다.
      1) 트리거  E(t): 현재 리더(최고 신뢰 에이전트)의 최근 오류율.
                 리더가 갑자기 틀리기 시작하면(zero-day inverse failure) 즉시 상승하는
                 '선행(leading)' 신호로, 과거 순수-엔트로피 신호의 반응 지연(lag)을 해소한다.
      2) 증폭  (1 - H_norm(t)): 구조적 붕괴도. 신뢰가 한 에이전트로 고착(저엔트로피)될수록
                 독점 탈출이 어려우므로 리더 오류에 대한 반응을 증폭한다.

      S(t)     = E(t) * (1 + beta * (1 - H_norm(t)))          # 하이브리드 스트레스
      alpha(t) = alpha_base + (alpha_max - alpha_base) * sigmoid(k * (S(t) - theta))

    구조적 엔트로피 H_norm은 제어식 내부(증폭 항)에 그대로 사용되며, 동시에
    trust collapse 진단·모니터링 지표로도 반환된다.
    """
    def __init__(self, fixed_share=True, controller='hybrid'):
        """
        Ablation 지원 (기본값 = Full DELTA, 기존 동작과 동일):
          fixed_share : True=Fixed-Share floor 적용(A0/A1), False=floor 제거(A2)
          controller  : 'hybrid'  = 리더오류 × 붕괴증폭 (A0, 제안 기법)
                        'error'   = 리더오류 신호만 (A3)
                        'entropy' = 구조 엔트로피 신호만 (A3, 옛 순수-엔트로피 컨트롤러)
                        'static'  = 동적 스케일링 없음, alpha=alpha_base 고정 (A1)
        """
        self.fixed_share = fixed_share
        self.gamma = config.GAMMA if fixed_share else 0.0
        self.controller = controller
        # 에이전트의 잠재력(Potential) 초기화
        self.potentials = np.full(config.NUM_AGENTS, config.INITIAL_POTENTIAL, dtype=float)
        # 초기 가중치 할당 (Fixed-Share Softmax; 균등 분포)
        self.weights = self._softmax(self.potentials)
        self.current_entropy = 1.0  # 초기 엔트로피 (최대 다양성 상태)
        # 현재 리더의 최근 정오답 이력 (1=오답, 0=정답). E(t) 계산용 이동 윈도우.
        self.leader_error_hist = deque(maxlen=config.ERROR_WINDOW)

    def _softmax(self, x):
        """Fixed-Share가 적용된 Softmax: 독점 억제 및 최소 지분 보장"""
        # 1. 기본 Softmax 계산 (온도 스케일링 없음)
        e_x = np.exp(x - np.max(x))
        base_weights = e_x / e_x.sum()

        # 2. 🌟 핵심: 고정 지분(Fixed-Share) 재분배
        # 전체 가중치 파이에서 gamma 만큼을 떼어내어 균등 분배한다.
        # (self.gamma는 fixed_share 여부에 따라 config.GAMMA 또는 0. ablation A2에서 0.)
        gamma = self.gamma

        final_weights = base_weights * (1.0 - gamma) + (gamma / config.NUM_AGENTS)

        return final_weights

    def calculate_entropy(self):
        """현재 가중치 분포를 바탕으로 정규화된 섀넌 엔트로피 계산 (0 ~ 1 범위)"""
        epsilon = 1e-9  # log(0) 에러 방지
        entropy = -np.sum(self.weights * np.log(self.weights + epsilon))

        # 정규화를 위해 최대 가능 엔트로피(모든 가중치가 동일할 때)로 나눔
        max_entropy = np.log(config.NUM_AGENTS)
        normalized_entropy = entropy / max_entropy

        return normalized_entropy

    def get_dynamic_learning_rate(self, entropy, error_rate):
        """
        하이브리드 스트레스 신호를 S자 곡선(Logistic)에 통과시켜 동적 가속도를 반환.
          entropy    : 현재 정규화 구조 엔트로피 H_norm (증폭 항에 사용)
          error_rate : 현재 리더의 최근 오류율 E(t) (트리거)
        """
        base = config.BASE_LEARNING_RATE
        mx = config.MAX_LEARNING_RATE

        # A1: 동적 스케일링 없음 (고정 학습률)
        if self.controller == 'static':
            return base

        steepness = config.S_CURVE_STEEPNESS
        beta = config.COLLAPSE_GAIN

        if self.controller == 'entropy':
            # A3: 옛 순수-엔트로피 컨트롤러 (엔트로피 레벨을 임계값 H_th와 비교)
            z = steepness * (entropy - config.ENTROPY_THRESHOLD)
        elif self.controller == 'error':
            # A3: 리더 오류율 신호만
            z = steepness * (error_rate - config.TRIGGER_THRESHOLD)
        else:
            # A0(hybrid): 리더 오류(트리거) × 붕괴도(증폭)
            stress = error_rate * (1.0 + beta * (1.0 - entropy))
            z = steepness * (stress - config.TRIGGER_THRESHOLD)

        logistic_val = 1.0 / (1.0 + np.exp(-z))
        return base + (mx - base) * logistic_val

    def update_weights(self, predictions, true_label):
        """
        매 스텝마다 호출되어 잠재력을 업데이트하고 새 가중치를 반환.
        predictions: 각 에이전트의 예측값 (0/1)
        true_label : 실제 정답
        """
        # 1. 현재 시스템의 구조적 다양성(엔트로피) 측정
        self.current_entropy = self.calculate_entropy()

        # 2. 현재 리더(최고 신뢰 에이전트)의 최근 오류율 E(t) 산출
        leader = int(np.argmax(self.weights))
        error_rate = (sum(self.leader_error_hist) / len(self.leader_error_hist)
                      if self.leader_error_hist else 0.0)

        # 3. 하이브리드 신호(엔트로피 + 리더 오류율)를 S자 곡선에 통과시켜 가속도 획득
        alpha_t = self.get_dynamic_learning_rate(self.current_entropy, error_rate)

        # 4. 이번 스텝 리더의 정오답을 이력에 반영 (다음 스텝 E(t)에 사용)
        self.leader_error_hist.append(0.0 if predictions[leader] == true_label else 1.0)

        # 5. 잠재력(V) 업데이트: 동적 가속도가 곱해진 보상을 누적
        for i in range(config.NUM_AGENTS):
            reward = 1.0 if predictions[i] == true_label else -1.0
            self.potentials[i] += alpha_t * reward

        # 🌟 방어 기제: 잠재력 점수(V) 클리핑
        # 과거 점수가 무한히 쌓여 위상 전환 지연(L_trans)이 커지는 것을 방지한다.
        self.potentials = np.clip(self.potentials, -15.0, 15.0)

        # 6. Fixed-Share Softmax를 통해 최종 가중치 갱신
        self.weights = self._softmax(self.potentials)

        # 로깅을 위해 현재 사용된 학습률과 엔트로피를 함께 반환
        return self.weights, alpha_t, self.current_entropy
