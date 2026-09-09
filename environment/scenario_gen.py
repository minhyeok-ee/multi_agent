# environment/scenario_gen.py
"""
확장 가능한 다중 에이전트 비정상 환경(Regime-switching) 생성기.

설계 원칙: 하위호환. 인자 없이 기본 구성으로 만들면 기존 4-에이전트 2-phase
시나리오를 '비트 단위로 동일하게' 재현한다(기존 main.py/main_comparative.py 무수정 동작).
확장 축(E1~E7)은 EnvConfig로 opt-in 한다.

  E1 규모 N          : cfg.n_agents
  E2 상관 에이전트    : cfg.correlation (0=독립 ~ 1=완전 공유 오류)
  E3 regime 동역학   : cfg.regimes(다중/반복 shift) + cfg.drift_steps(점진적 drift)
  E4 지연 피드백      : FeedbackChannel(delay=...)   ← 평가 루프에서 사용
  E5 결측 라벨        : FeedbackChannel(missing_prob=...)
  E6 통신 실패        : cfg.dropout_prob (예측 결측→직전값 stale)
  E7 Byzantine       : cfg.byzantine_ids, cfg.byzantine_mode
  (E8 실데이터는 별도 로더에서 EnvConfig.regimes로 매핑 예정)
"""
import numpy as np
import os
import sys
from dataclasses import dataclass, field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def canonical_regimes(n_agents, total_steps):
    """정규 'zero-day' 시나리오: 에이전트0가 P1 지배 → P2에서 실패, 에이전트1이 구원자로 부상.
    N=4는 기존 하드코딩 값과 정확히 일치시키고, 그 외 N은 동일 구조로 일반화한다."""
    switch = total_steps // 2
    if n_agents == 4:
        return [(0, [0.95, 0.60, 0.55, 0.65]),
                (switch, [0.10, 0.90, 0.55, 0.40])]
    # 일반 N: [지배, 구원자, 방해자*(N-2)]
    p1 = [0.95, 0.60] + [0.55] * (n_agents - 2)
    p2 = [0.10, 0.90] + [0.55] * (n_agents - 2)
    return [(0, p1), (switch, p2)]


@dataclass
class EnvConfig:
    """확장 환경 구성. 기본값 = 현재(N=4) 정규 시나리오와 동일."""
    n_agents: int = 4
    total_steps: int = 1000
    regimes: list = None            # list[(start_step:int, acc:list[float])], None => canonical
    drift_steps: int = 0            # >0: 이전 regime → 현재 regime 로 drift_steps 동안 선형 보간(E3 점진적)
    correlation: float = 0.0        # E2: 에이전트 오류 상관 (0=독립)
    byzantine_ids: tuple = ()       # E7: 적대적 에이전트 인덱스
    byzantine_mode: str = "invert"  # "invert"(항상 오답) | "random"(무작위) | "collude"(리더 교란)
    dropout_prob: float = 0.0       # E6: 스텝별 에이전트 예측 결측 확률(→직전값 사용)
    label_prior: float = 0.5        # P(y=1)

    def __post_init__(self):
        if self.regimes is None:
            self.regimes = canonical_regimes(self.n_agents, self.total_steps)


class MultiAgentEnv:
    """파라미터화된 환경. 두 가지 인터페이스 제공:
      - get_next_step_data() : (true_label, accuracies)  ← 하위호환(독립 예측은 SimulatedAgent가 수행)
      - step()               : predictions 포함 dict     ← 확장 축(상관/Byzantine/dropout)용 신규 경로
    """

    def __init__(self, total_steps=None, cfg: EnvConfig = None):
        if cfg is None:
            cfg = EnvConfig(n_agents=config.NUM_AGENTS,
                            total_steps=total_steps if total_steps is not None else config.TOTAL_STEPS)
        elif total_steps is not None:
            cfg.total_steps = total_steps
            if cfg.regimes is None:
                cfg.regimes = canonical_regimes(cfg.n_agents, cfg.total_steps)
        self.cfg = cfg
        self.total_steps = cfg.total_steps
        self.current_step = 0
        self._last_pred = [0] * cfg.n_agents

    # --- regime 스케줄 조회 ---
    def _regime_index(self, t):
        idx = 0
        for j, (start, _) in enumerate(self.cfg.regimes):
            if t >= start:
                idx = j
        return idx

    def _acc_at(self, t):
        regs = self.cfg.regimes
        idx = self._regime_index(t)
        start, acc = regs[idx]
        # E3 점진적 drift: 직전 regime에서 현재 regime로 선형 보간
        if self.cfg.drift_steps > 0 and idx > 0:
            prev_acc = regs[idx - 1][1]
            frac = min(1.0, (t - start) / float(self.cfg.drift_steps))
            acc = [(1 - frac) * pa + frac * a for pa, a in zip(prev_acc, acc)]
        return list(acc)

    # --- 하위호환 경로 ---
    def get_next_step_data(self):
        """(true_label, [각 에이전트의 목표 정확도]) 반환. 기존 파이프라인과 동일.
        기본 구성에서는 스텝당 np.random.choice 1회 호출로 원본과 비트 단위 동일."""
        true_label = np.random.choice([0, 1])
        acc = self._acc_at(self.current_step)
        self.current_step += 1
        return true_label, acc

    # --- 확장 경로: 예측을 직접 생성(상관/Byzantine/dropout 반영) ---
    def step(self):
        cfg = self.cfg
        y = 1 if np.random.random() < cfg.label_prior else 0
        acc = self._acc_at(self.current_step)
        shared = np.random.random()  # E2 상관용 공유 잠재 변수
        preds = []
        for i in range(cfg.n_agents):
            if i in cfg.byzantine_ids:                    # E7
                if cfg.byzantine_mode == "random":
                    p = int(np.random.randint(0, 2))
                else:                                     # invert / collude → 정답의 반대
                    p = 1 - y
            else:
                # E2: 상관계수만큼 공유 노이즈, 나머지는 독립 노이즈
                u = cfg.correlation * shared + (1 - cfg.correlation) * np.random.random()
                p = y if u < acc[i] else 1 - y
            if cfg.dropout_prob > 0 and np.random.random() < cfg.dropout_prob:  # E6
                p = self._last_pred[i]                     # 직전값(stale) 사용
            self._last_pred[i] = p
            preds.append(p)
        out = {"true_label": y, "accuracies": acc, "predictions": preds,
               "regime_id": self._regime_index(self.current_step)}
        self.current_step += 1
        return out


class FeedbackChannel:
    """E4 지연 피드백 / E5 결측 라벨 모델. 평가 루프에서 ground-truth 스트림을 감싼다.
    aggregator는 available()가 None을 반환한 스텝에서는 업데이트를 건너뛰도록 설계해야 한다(Phase C)."""

    def __init__(self, delay=0, missing_prob=0.0):
        self.delay = delay
        self.missing_prob = missing_prob
        self._buffer = {}

    def submit(self, step, true_label):
        """현재 스텝의 정답을 채널에 제출하고, 이 스텝에 '도착'하는 라벨을 반환(없으면 None)."""
        self._buffer[step] = true_label
        src = step - self.delay
        if src < 0:
            return None
        if self.missing_prob > 0 and np.random.random() < self.missing_prob:
            return None
        return self._buffer.get(src)


class PhishingScenario(MultiAgentEnv):
    """하위호환 이름. 기본 = 정규 N=4 2-phase zero-day 시나리오."""

    def __init__(self, total_steps):
        super().__init__(total_steps=total_steps)
