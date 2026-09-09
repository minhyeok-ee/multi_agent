# DELTA TNSM Revision — 결과 종합 (Phase E)

리비전 실험 전체(Phase A–D, X1–X13)의 논문용 종합. 각 수치는 재현 스크립트로 산출.
포지셔닝 원칙: **"모든 면에서 우월"이 아니라 "대부분 동등한 성능 + 특정 부분(안정성·위험상황 생존)에서 명확한 향상".**

---

## 1. 리뷰어 코멘트 ↔ 증거 매핑 (핵심)

| 리뷰어 | 요구 | 답이 되는 증거 | 산출 |
|---|---|---|---|
| **Ed / R2.1-2.4 / R3.2** | 네트워크 관리 프레이밍 | 분산 IDS 앙상블로 재구성 (에이전트=feature view 탐지기, regime=공격군 전환) | X12, revision_experiment_plan §1 |
| **R1.1 / R3.1** | fixed-share·엔트로피 대비 참신성 | Fixed-Share Hedge(Herbster-Warmuth)와 정확도는 대등하나 **I_stat 5–8배 낮음** → "동등 민첩성·최소 변동성" | X9, X1–X8 (I_stat 일관) |
| **R1.2** | 실데이터·대규모 다중 에이전트 | UNSW-NB15 실데이터(X12) + N=2..32 확장(X1) | X12, X1 |
| **R3.2** | 상관/지연/결측/통신실패/Byzantine/반복shift/토폴로지 | E1–E7 확장 환경 + X1–X8 | phase_c X1–X8 |
| **R1.3 / R3.6** | 강한 baseline·ablation·CI·튜닝편향·노이즈민감도 | Hedge/MW·discounted·Bayesian·BOCPD 추가, ablation A0–A3, 95% CI+Wilcoxon, 튜닝/평가 분리 | X9, X10, X11 |
| **R3.3** | 엔트로피 컨트롤러 피드백 루프 오류 | 하이브리드 컨트롤러로 재설계(리더오류 트리거×붕괴 증폭), 실제 bimodal 동작 실증 | delta_core.py, fig3/fig11 |
| **R3.5** | 형식적 경계(γ,α,reward gap↔L_trans)·노이즈 안정성 | X11 민감도 단조성 + X4/X5 graceful degradation이 증명의 실험적 근거 | X11, X4, X5 (증명은 이론트랙) |
| **R1.4** | 복잡도·메모리·통신비용 | O(N) 시간/메모리/통신, 통신 오버헤드 0, 실측 선형 | X13 |
| **R3.4** | 문헌 확장 | 지정 3편 + expert-advice/online-learning | (문헌트랙) |

---

## 2. 통합 결과 표

### Table A — 주 비교 (합성 정규 시나리오, N=4, 12 seeds, X9)
| Model | Acc P1 | Acc P2 | L_trans | I_stat(detrend) | meanH |
|---|---|---|---|---|---|
| **DELTA (제안)** | 94.8 | 87.1 | 11.6 | **0.01** | 0.43 |
| Fixed-Share Hedge | 94.6 | 89.1 | 2.7 | 0.08 | 0.60 |
| Change-Point Reset | 94.6 | 87.8 | 7.2 | 0.02 | 0.13 |
| Fixed LR-High | 88.0 | 85.8 | 1.6 | 0.08 | 0.48 |
| Discounted Trust | 90.5 | 67.2 | 19.3 | 0.00 | 0.93 |
| Hedge/MW | 95.1 | 55.7 | 217 | 0.03 | 0.01 |
| Bayesian BMA | 95.1 | 55.6 | 218 | 0.04 | 0.01 |
| Simple Cumulative | 90.5 | 50.9 | 218 | 0.00 | 0.99 |

*요지: DELTA는 회복(P2 87%)·속도(L 11.6)에서 최상위권이며 **I_stat 0.01로 가장 안정적**. Hedge/MW·Bayesian·Cumulative는 P2에서 붕괴(~50%). Wilcoxon: 붕괴 baseline 대비 p<0.001.*

### Table B — Ablation (X10)
| 구성 | Acc P2 | L_trans | I_stat | meanH | 해석 |
|---|---|---|---|---|---|
| A0 Full DELTA | 87.1 | 11.6 | 0.01 | 0.43 | 기준 |
| A1 static LR (동적 제거) | 55.5 | 218 | 0.00 | 0.72 | **동적 컨트롤러 필수** |
| A2 no fixed-share | 87.8 | 9.8 | 0.01 | 0.17 | floor 제거 시 **다양성 손실(0.43→0.17)** |
| A3 error-only 신호 | 87.5 | 17.2 | 0.01 | 0.40 | 엔트로피 증폭이 **속도 기여**(17→11.6) |
| A3 entropy-only 신호 | 87.2 | 1.6 | 0.06 | 0.56 | P1 저하(91.5)·**노이즈↑** |

### Table C — 하이퍼파라미터 강건성 (X11, 튜닝과 분리된 평가 시드)
모든 파라미터에서 **Acc P2 = 85–87%로 안정** (취약한 최적점 없음 → tuning-bias 우려 해소).
단조 트레이드오프: θ↑/γ↑/k↑ = 느리지만 조용; β↑ = 빠르지만 시끄러움.

### Table D — 강건성 요약 (X4–X8, DELTA)
| 스트레스 | 조건 | 결과 |
|---|---|---|
| 지연 피드백(X4) | d=0→50 | L_trans ≈ 기본+d, acc 87→79 (비례적, 붕괴 없음) |
| 결측 라벨(X5) | ρ=0→0.8 | acc 87→82 (graceful) |
| Byzantine 방해자(X6) | nby=0→5 | acc·L 거의 불변 (강건) |
| 상관(X7) | ρ=0→0.9 | acc 오히려 향상(87→92) |
| dropout(X8) | p=0→0.5 | 모든 모델 동등 열화 |
| Byzantine가 구원자 장악(X6b) | — | **모든 방법 실패**(근본적 한계, 문서화) |

### Table E — 실 IDS 데이터 (UNSW-NB15, X12, 10 seeds)
| 시나리오 | 성격 | DELTA P1/P2 | 붕괴 baseline P2 |
|---|---|---|---|
| DoS→Generic | 중복성 있는 기본 상황 | 86.0 / 86.5 | (없음) 모두 정상 작동 |
| **Exploits→Generic** | **위험(단일 생존자 zero-day)** | 82.5 / **78.8** | Simple Cumulative **39.5**, Discounted **39.1** (chance 이하) |

*실데이터에서 inverse-failure emergent(C_conn 82→41 붕괴, A_volume 76→82 생존). 기본 상황엔 baseline도 작동하지만, 위험 상황에선 순진한 baseline이 chance 아래로 붕괴하고 DELTA는 78.8%로 회복(최고·최속·최안정).*

### Table F — 복잡도 (X13)
| | Time | Memory | Comm |
|---|---|---|---|
| DELTA | O(N) | O(N)+O(W) | O(N), 오버헤드 0 |
| 실측 | 선형(R²=0.993), 14.7μs@N=2 → 96.7μs@N=256, Cumulative 대비 ~2.3x 상수배 | | |

---

## 3. 그림 인벤토리

| 경로 | 그림 | 용도 |
|---|---|---|
| `theoretical_scurve.pdf` | 하이브리드 제어식 이론곡선 | Fig 2 (α vs 리더오류, 엔트로피별) |
| `saved_plots/fig1–11_*.png` | DELTA 내부 동작(정확도·가중치·α버스트·엔트로피·L_trans·민감도) | 합성 결과 본문 |
| `saved_plots/comparisons/comp1–4_*.png` | 다중모델 비교(지연·엔트로피·누적오답·구간정확도) | 합성 비교 |
| `saved_plots/x12_real/figA–D_*.png` | **실데이터** 크로스오버·누적오답·엔트로피·구간정확도 | **실데이터 핵심 그림** |
| `saved_plots/x13/x13_time_vs_N.png` | 스텝당 시간 vs N | 복잡도 |

---

## 4. 논문이 주장할 수 있는 것 (데이터가 뒷받침)

1. **안정성-민첩성 트레이드오프를 실질적으로 개선**: 최신 expert-advice 기법(Fixed-Share Hedge) 수준의 회복 민첩성을 **5–8배 낮은 정상상태 변동성(I_stat)** 으로 달성. (Table A, X1–X8 전반)
2. **하이퍼파라미터에 강건**: 넓은 파라미터 영역에서 성능 유지 → 튜닝 편향 없음. (Table C)
3. **위험 상황 생존**: 실 IDS 데이터의 단일 생존자 zero-day에서 순진한 baseline이 chance 이하로 붕괴할 때 DELTA는 회복. (Table E, figD)
4. **두 컴포넌트 각각 기여**: 동적 컨트롤러(필수)+Fixed-Share(다양성 보존). (Table B)
5. **경량·확장 가능**: O(N) 시간/메모리/통신, 통신 오버헤드 0. (Table F)

### 주장하지 말아야 할 것 (정직성)
- "모든 면에서 baseline을 압도" ✗ — Fixed-Share Hedge가 raw 정확도·속도에선 대등하거나 앞섬.
- "대규모 N에서도 정확도 완전 유지" ✗ — N↑ 시 fixed-share floor로 정확도 소폭 하락(88→80).
- "실데이터에서 항상 극적 우위" ✗ — 중복성 있는 시나리오(DoS→Generic)에선 baseline도 잘 작동.
→ "동등 유지 + 특정 향상"으로 서술.

---

## 5. 재현 스크립트

| 스크립트 | 산출 |
|---|---|
| `im.py` | theoretical_scurve.pdf |
| `main.py` | saved_plots/fig1–11 (합성 DELTA) |
| `main_comparative.py` | saved_plots/comparisons + results CSV |
| `experiments/phase_c.py [x1..x11]` | X1–X11 콘솔 결과 |
| `experiments/x12_explore.py` | 공격군별 에이전트 정확도 행렬 |
| `experiments/x12_unsw.py` | X12 실데이터 모델 비교 |
| `experiments/x12_figures.py` | saved_plots/x12_real/figA–D |
| `experiments/x13_complexity.py` | saved_plots/x13 + 복잡도 표 |
| 하네스 | `utils/harness.py` (evaluate/compare/CI/Wilcoxon) |

---

## 6. 남은 트랙 (실험 외)

- [ ] **R3.5 형식적 증명**: γ·α_max·reward gap ↔ L_trans 상·하한, 노이즈/오라벨 안정성 (근거: X11 단조성, X4/X5)
- [ ] **R2 네트워크 관리 프레이밍**: Sec III–IV를 IDS 앙상블로 재서술, DELTA↔NM 결정 매핑 표
- [ ] **R3.4 문헌**: 지정 3편 + expert-advice/online-learning
- [ ] **논문 정합(맨 마지막)**: Eq10/Alg1/Fig2/Table I·II/Fig12 를 하이브리드 컨트롤러·실측·정직한 포지셔닝으로 재작성. (주의: Fig12 "cumulative 엔트로피 붕괴" 서사는 실측과 어긋나므로 폐기/재작성)
