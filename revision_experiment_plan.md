# DELTA TNSM Revision — 확장 실험 스위트 설계

리뷰어 코멘트(TNSM-2026-11529)에 1:1로 답하기 위한 실험 설계 문서.
프레이밍: **분산 침입/이상탐지 앙상블**(IDS ensemble). 각 에이전트 = 서로 다른 관측 평면의 탐지기,
regime shift = 새 공격군(zero-day)/concept drift. 컨트롤러 = 하이브리드 `S=E·(1+β(1−H))` (구현 완료).

> 원칙: (1) 모든 실험은 최소 1개 리뷰어 코멘트에 매핑된다. (2) 튜닝 환경과 평가 환경을 분리한다(R3.6 tuning bias). (3) 모든 수치는 평균 ± 95% CI + 유의성 검정으로 보고한다.

---

## 1. 확장 환경/에이전트 모델 (현 `scenario_gen.py`·`agents.py` 일반화)

각 차원은 독립 토글. 기본값=현재 세팅, 확장 시 해당 축만 켠다.

| ID | 확장 축 | 내용 | 대응 리뷰어 |
|----|--------|------|------------|
| E1 | **규모(N)** | 에이전트 수 N ∈ {2,4,8,16,32} | R1.2, R3.2, R1.4 |
| E2 | **상관 에이전트** | 공유 feature space 그룹 → 공유 노이즈 성분으로 오류 상관 유도 | R3.2 |
| E3 | **regime 동역학** | 단일 급변 → 다중·반복 shift(랜덤 시점) + 점진적 drift 혼합 | R3.2, R3.6 |
| E4 | **지연 피드백** | 스텝 t의 라벨이 t+d에 도착 (d 가변) | R3.6, R3.5 |
| E5 | **결측 라벨** | 비율 ρ의 스텝에 ground truth 없음 → E(t)/reward 갱신 불가 | R3.6 |
| E6 | **통신 실패** | 에이전트 dropout 확률 p → 예측 결측/직전값(stale) 사용 | R3.2 |
| E7 | **Byzantine** | 비율 β의 적대적 에이전트(랜덤/반전/리더 교란 담합) | R3.2, R3.5 |
| E8 | **실데이터** | IDS 데이터셋(CIC-IDS2017 / UNSW-NB15 / NSL-KDD). 에이전트=feature subset 탐지기, regime=공격 클래스 전환 | R1.2, R3.6 |

## 2. 비교 baseline 확장 (현재 3종 → 확장)

| Baseline | 목적 | 대응 |
|----------|------|------|
| Simple Cumulative, Fixed LR-Low/High (기존) | 기본 trade-off 예시 | — |
| **Hedge / Multiplicative Weights** (+ fixed-share Hedge = Herbster–Warmuth) | 전문가 조언(expert-advice)의 정석, 참신성 대비군 | R1.1, R3.1, R3.6 |
| **Discounted / windowed trust** | 망각 기반 적응 | R3.6 |
| **Bayesian model averaging** | 확률적 앙상블 | R3.6 |
| **Change-point detection (BOCPD) + reset** | 명시적 regime 감지 | R3.6 |
| **Adaptive ensemble (Learn++.NSE / AddExp)** | 비정상 스트림 앙상블 | R1.3, R3.6 |
| **Softmax-potential, no Fixed-Share** | *진짜* 저엔트로피 붕괴 예시(comp2 발견 반영) | R3.6, 서사 보강 |

## 3. Ablation (R3.6 — 두 컴포넌트 분리)

| ID | 구성 | 확인 목적 |
|----|------|----------|
| A0 | Full DELTA (Fixed-Share + 하이브리드 로지스틱) | 기준 |
| A1 | Fixed-Share만 (α 고정) | 다양성 보존 단독 효과 |
| A2 | 로지스틱 스케일링만 (floor 제거) | 붕괴 취약성 확인 |
| A3 | 컨트롤러 신호 변형: 가중치-엔트로피 only / 리더-오류 only / **하이브리드** | 하이브리드 선택 정당화(R3.3) |

## 4. 지표

- **기존**: Acc(P1), Acc(P2, regime별), L_trans, I_stat(트렌드 캐비엇 명시), 평균 H_norm
- **추가**:
  - 반복 shift 하 평균/최악 L_trans
  - Byzantine 강건성: Acc vs β 곡선, 리더-오류 신호 교란 여부
  - 지연/결측 열화: Acc·L_trans vs d, ρ
  - 확장성: 스텝당 wall-clock, 메모리 vs N (R1.4)
  - **통계**: 50 seed, 평균 ± 95% CI, DELTA vs 각 baseline paired Wilcoxon 검정

## 5. 실험 매트릭스 (핵심)

| Exp | 질문 | 변수 | 지표 | 대응 리뷰어 |
|-----|------|------|------|------------|
| **X1** | N이 커져도 작동하나? 비용은? | N ∈ {2..32} (E1) | Acc, L_trans, runtime, memory | R1.2, R3.2, R1.4 |
| **X2** | 반복·다중 shift에서 매번 회복하나? | shift 횟수/시점 (E3) | shift별 L_trans, Acc | R3.2, R3.6 |
| **X3** | 급변 vs 점진적 drift | drift 속도 (E3) | L_trans, Acc | R3.2 |
| **X4** | 지연 피드백에서 견디나? | d ∈ {0,5,20,50} (E4) | L_trans, Acc, 오작동률 | R3.6, R3.5 |
| **X5** | 결측 라벨에서 견디나? | ρ ∈ {0,.2,.5,.8} (E5) | Acc, L_trans | R3.6 |
| **X6** | Byzantine 강건성 | β ∈ {0,.1,.25,.4} (E7) | Acc, 신호 교란 여부 | R3.2, R3.5 |
| **X7** | 상관 에이전트 영향 | 상관도 (E2) | Acc, 오탐 트리거율 | R3.2 |
| **X8** | 통신 실패/dropout | p (E6) | Acc, L_trans | R3.2 |
| **X9** | 확장 baseline 대비 우위 | 모델(§2) | 전 지표 + CI/검정 | R1.3, R3.6 |
| **X10** | 각 컴포넌트 기여 | ablation(§3) | 전 지표 | R3.6 |
| **X11** | 하이퍼파라미터 강건성 (튜닝/평가 분리) | γ,θ,β,k,window,α_max | L_trans, I_stat, Acc | R1.3, R3.6 |
| **X12** | 실 IDS 데이터에서 재현되나? | 데이터셋 (E8) | 전 지표 | R1.2, R3.6 |
| **X13** | 복잡도/확장성 정량화 | 이론 big-O + 실측 | 연산·메모리·통신비용 | R1.4 |

## 6. 통계 프로토콜 (R3.6)

- 시드 ≥ 50, 평균 ± 95% CI 표기(전 그림/표)
- DELTA vs 각 baseline: paired Wilcoxon signed-rank (유의수준 0.05)
- **튜닝 seeds/config ≠ 평가 seeds/config** (tuning bias 제거)

## 7. 진행 단계 (순서)

- **Phase A**: `scenario_gen.py`·`agents.py`를 파라미터화해 E1–E7(합성) 일반화. 하이브리드 컨트롤러 유지.
- **Phase B**: 확장 baseline(§2) + ablation(§3) + 통계 하네스 구축.
- **Phase C**: X1–X11(합성) 실행 → **컨트롤러 파손 지점 식별 → 보완 → 재평가**(루프).
- **Phase D**: 실 IDS 데이터(X12) + 복잡도(X13).
- **Phase E**: 통계 마감 + 최종 지표표/그림 확정.
- (이후 별도 트랙) 이론 증명(R3.5), NM 프레이밍(R2), 문헌(R3.4), 논문 정합(전 코멘트) — **논문은 맨 마지막**.

## 8. 사전 등록: 컨트롤러 예상 파손 지점 (Phase C에서 검증)

하이브리드 컨트롤러는 "리더 최근 오류율 E(t)"에 의존 → 다음에서 깨질 것으로 예상(=강건성 실험의 핵심 증거):

| 스트레스 | 예상 실패 | 완화 아이디어(가설) |
|---------|----------|-------------------|
| 지연/결측 라벨(X4,X5) | E(t) 최신화 지연 → 트리거 지연 | E 감쇠, 예측-발산 fallback 신호 병용 |
| Byzantine(X6) | 적대 에이전트가 리더 교란해 E 오작동 | 오류 신호의 강건 집계(중앙값/트림) |
| 상관 에이전트(X7) | (1−H) 증폭항 의미 왜곡 | 상관 보정 엔트로피 or 유효 에이전트 수 |

> 이 표의 "완화 아이디어"는 Phase C에서 실제로 필요해질 때 구현/검증한다. 지금은 예측만.

---

### 상태
- 설계 문서 작성 완료 (Phase 0 다음의 1단계).
- 다음: **Phase A** — 환경/에이전트 모델 파라미터화. 착수 시 이 문서의 E1–E8을 코드 토글로 구현.
