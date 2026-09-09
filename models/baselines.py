# models/baselines.py
import numpy as np
import sys
import os
from collections import deque

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def normalized_entropy(weights):
    """가중치 분포의 정규화 섀넌 엔트로피(0~1). DELTA와 동일한 정의를 사용해
    baseline의 구조적 다양성을 공정하게 비교한다."""
    w = np.asarray(weights, dtype=float)
    epsilon = 1e-9
    entropy = -np.sum(w * np.log(w + epsilon))
    return entropy / np.log(config.NUM_AGENTS)

class SimpleCumulativeAggregator:
    """
    Baseline 1: 단순 누적 앙상블 (Simple Cumulative)
    과거부터 맞춘 횟수를 단순히 누적하여 가중치로 사용하는 고전적인 방식입니다.
    과거의 영광(고착화)에 갇혀 새로운 변화를 수용하지 못하는 치명적 단점이 있습니다.
    """
    def __init__(self):
        # 0으로 나누는 것을 방지하기 위해 1.0의 기본 점수로 시작
        self.scores = np.ones(config.NUM_AGENTS)
        self.weights = self.scores / np.sum(self.scores)

    def update_weights(self, predictions, true_label):
        for i in range(config.NUM_AGENTS):
            if predictions[i] == true_label:
                self.scores[i] += 1.0  # 맞추면 단순히 1점 추가
        
        # 총합으로 나누어 가중치 산출 (총합이 1이 되도록 정규화)
        self.weights = self.scores / np.sum(self.scores)

        # alpha는 이 모델에 정의되지 않으므로 0.0, 엔트로피는 실제 계산값 반환
        return self.weights, 0.0, normalized_entropy(self.weights)


class FixedLRAggregator:
    """
    Baseline 2: 고정 학습률 기반 소프트맥스 (Fixed LR Softmax)
    DELTA와 유사하게 잠재력(V)과 Softmax를 쓰지만, 엔트로피 기반의 S자 가속 없이
    고정된 학습률(alpha)만 사용하는 딥러닝의 일반적인 방식입니다.
    - 낮은 학습률: 전환이 너무 느림 (Agility 부족)
    - 높은 학습률: 평상시에 너무 요동침 (Stability 부족)
    """
    def __init__(self, alpha):
        self.potentials = np.full(config.NUM_AGENTS, config.INITIAL_POTENTIAL)
        self.weights = self._softmax(self.potentials)
        self.alpha = alpha  # 고정된 학습률 (예: 0.01 또는 0.5)

    def _softmax(self, x):
        """Fixed-Share(세금) 없이 순수한 Softmax만 적용하여 독점이 발생하게 둠"""
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

    def update_weights(self, predictions, true_label):
        for i in range(config.NUM_AGENTS):
            pred = predictions[i]
            reward = 1.0 if pred == true_label else -1.0
            
            # 고정된 가속도(alpha)로 점수 누적
            self.potentials[i] += self.alpha * reward
            
        # DELTA와 동일하게 무한 누적 방지용 클리핑 적용 (공정한 비교를 위함)
        self.potentials = np.clip(self.potentials, -15.0, 15.0)
        
        self.weights = self._softmax(self.potentials)

        return self.weights, self.alpha, normalized_entropy(self.weights)


# =====================================================================
# 확장 baseline (리뷰어 R1.1/R1.3/R3.1/R3.6 대응 — expert-advice / 확률 / 명시적 감지)
# 모든 aggregator 공통 인터페이스: update_weights(predictions, true_label) -> (weights, alpha, entropy)
# =====================================================================

class HedgeAggregator:
    """Hedge / Multiplicative Weights (전문가 조언의 정석).
    share>0 이면 Fixed-Share Hedge (Herbster-Warmuth) — DELTA의 Fixed-Share와 대비되는 정통 기법."""
    def __init__(self, eta=1.0, share=0.0):
        n = config.NUM_AGENTS
        self.eta = eta
        self.share = share
        self.weights = np.ones(n) / n

    def update_weights(self, predictions, true_label):
        n = config.NUM_AGENTS
        loss = np.array([0.0 if predictions[i] == true_label else 1.0 for i in range(n)])
        self.weights = self.weights * np.exp(-self.eta * loss)
        self.weights /= self.weights.sum()
        if self.share > 0:
            self.weights = (1 - self.share) * self.weights + self.share / n
        return self.weights, self.eta, normalized_entropy(self.weights)


class DiscountedTrustAggregator:
    """지수 할인(망각) 기반 신뢰. 최근 정확도에 가중 → regime 변화에 서서히 적응."""
    def __init__(self, discount=0.98):
        n = config.NUM_AGENTS
        self.discount = discount
        self.score = np.full(n, 0.5)
        self.weights = self.score / self.score.sum()

    def update_weights(self, predictions, true_label):
        n = config.NUM_AGENTS
        r = np.array([1.0 if predictions[i] == true_label else 0.0 for i in range(n)])
        self.score = self.discount * self.score + (1 - self.discount) * r
        self.weights = self.score / self.score.sum()
        return self.weights, 1 - self.discount, normalized_entropy(self.weights)


class BayesianAggregator:
    """온라인 Bayesian model averaging. 각 에이전트 신뢰도를 Beta-Bernoulli로 추정하고
    로그-가능도로 모델 가중치를 곱셈 갱신한다."""
    def __init__(self, prior_a=1.0, prior_b=1.0):
        n = config.NUM_AGENTS
        self.a = np.full(n, float(prior_a))
        self.b = np.full(n, float(prior_b))
        self.logw = np.zeros(n)
        self.weights = np.ones(n) / n

    def update_weights(self, predictions, true_label):
        n = config.NUM_AGENTS
        theta = self.a / (self.a + self.b)                      # 추정 정확도
        correct = np.array([predictions[i] == true_label for i in range(n)])
        lik = np.clip(np.where(correct, theta, 1 - theta), 1e-6, 1 - 1e-6)
        self.logw += np.log(lik)
        self.logw -= self.logw.max()
        w = np.exp(self.logw)
        self.weights = w / w.sum()
        self.a += correct
        self.b += ~correct
        return self.weights, 0.0, normalized_entropy(self.weights)


class ChangePointResetAggregator:
    """명시적 변화점 감지(windowed error) → shift 감지 시 신뢰 가중치를 균등으로 리셋."""
    def __init__(self, alpha=0.1, window=20, thresh=0.5):
        n = config.NUM_AGENTS
        self.alpha = alpha
        self.window = window
        self.thresh = thresh
        self.potentials = np.zeros(n)
        self.err_hist = deque(maxlen=window)
        self.weights = self._softmax(self.potentials)

    def _softmax(self, x):
        e = np.exp(x - np.max(x))
        return e / e.sum()

    def update_weights(self, predictions, true_label):
        n = config.NUM_AGENTS
        sig = sum(w * p for w, p in zip(self.weights, predictions))
        sys_pred = 1 if sig >= 0.5 else 0
        self.err_hist.append(0.0 if sys_pred == true_label else 1.0)

        if len(self.err_hist) == self.window and np.mean(self.err_hist) > self.thresh:
            # 변화점 감지: 리셋
            self.potentials = np.zeros(n)
            self.err_hist.clear()
        else:
            for i in range(n):
                r = 1.0 if predictions[i] == true_label else -1.0
                self.potentials[i] += self.alpha * r
            self.potentials = np.clip(self.potentials, -15.0, 15.0)

        self.weights = self._softmax(self.potentials)
        return self.weights, self.alpha, normalized_entropy(self.weights)