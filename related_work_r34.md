# R3.4 — Literature Expansion (Related Work)

Reviewer 3.4: (a) 지정 3편을 논의에 포함, (b) 도메인 특화를 넘어 **넓은 방법론적 지형**에 본 연구를 위치.
아래는 Related Work에 삽입할 인용 + 논의 텍스트 초안. (**주의: 서지정보는 반드시 최종 확인**할 것.)

---

## A. 리뷰어 지정 3편 (AI 기반 네트워크 자원관리 지형 — R2.1과도 연결)

세 편 모두 비정상/불확실 네트워크에서 **학습 기반 적응적 자원관리**를 다룬다. DELTA는 이 지형에
"의사결정 융합의 신뢰 관리 계층"으로 상보적으로 위치한다(최적화가 아닌 신뢰 집계).

1. **[MEC/TD3]** A. Mohajer, J. Hajipour, V. C. M. Leung, "Dynamic Offloading in Mobile Edge Computing
   With Traffic-Aware Network Slicing and Adaptive TD3 Strategy," *IEEE Communications Letters*,
   vol. 29, no. 1, pp. 95–99, 2025. — 트래픽 인지 슬라이싱 + TD3로 시변 용량에 적응.
2. **[UAV/FL/NOMA]** Y. Song, Yang, A. Mohajer, "Multi-Objective Resource Optimization in UAV-Enabled
   Heterogeneous Cellular Networks Using Serverless Federated Learning and Power-Domain NOMA,"
   *Transactions on Emerging Telecommunications Technologies*, vol. 36, e70210, 2025. — 분산(FL) 다목적 자원 최적화.
3. **[SLA/GAT-MARL]** "Joint SLA-Aware Task Offloading and Adaptive Service Orchestration with
   Graph-Attentive Multi-Agent Reinforcement Learning" (예: PRONTO 계열, CTDE+TD3+graph-attention).
   *(⚠ 정확한 저자/venue/연도 확인 필요 — 검색상 ScienceDirect 게재로 추정.)* — 그래프 어텐션 기반 다중에이전트 오케스트레이션.

**논의 문구(초안):** "Recent network-management studies employ learning-based adaptation to cope with
non-stationary conditions: deep RL for traffic-aware offloading and slicing [MEC/TD3], serverless
federated optimization in UAV-enabled heterogeneous networks [UAV/FL/NOMA], and graph-attentive
multi-agent RL for SLA-aware orchestration [SLA/GAT-MARL]. These works optimize *resource allocation
or control policies*. Our work is complementary and operates at a different layer: rather than learning
an allocation policy, DELTA provides a lightweight **trust-management layer** that fuses heterogeneous
detectors' decisions and, crucially, governs *how fast and how stably* trust is re-allocated when the
environment shifts — a concern orthogonal to, and composable with, the above optimizers."

---

## B. 넓은 방법론적 지형 (R1.1/R3.1의 참신성 요구와 직결)

DELTA의 각 구성요소는 확립된 계열에 속한다 — 이를 명시하고 무엇이 새로운지 밝힌다(정직한 포지셔닝).

### B.1 Prediction with expert advice / online learning (핵심 계열)
- **Multiplicative Weights / Hedge**: Y. Freund, R. E. Schapire, "A decision-theoretic generalization of
  on-line learning and an application to boosting," *J. Comput. Syst. Sci.*, 55(1):119–139, 1997.
- **Fixed-Share (tracking the best expert)**: M. Herbster, M. K. Warmuth, "Tracking the Best Expert,"
  *Machine Learning*, 32(2):151–178, 1998. — DELTA의 Fixed-Share 재분배가 여기서 유래.
- Variable-share / discounted / windowed expert 변형 (망각 기반 비정상 적응).

### B.2 Concept drift / non-stationary ensembles
- **Change-point detection**: R. P. Adams, D. J. C. MacKay, "Bayesian Online Changepoint Detection,"
  arXiv:0710.3742, 2007.
- **Adaptive ensembles**: R. Elwell, R. Polikar, "Incremental Learning of Concept Drift in Nonstationary
  Environments," *IEEE Trans. Neural Netw.*, 22(10):1517–1531, 2011 (Learn++.NSE);
  J. Z. Kolter, M. A. Maloof, "Dynamic Weighted Majority," *ICDM* 2003 / *JMLR* 2007 (DWM/AddExp).

### B.3 Trust/reputation in multi-agent systems & entropy diagnostics
- 기존 원고 참고문헌 [12][13] (multi-agent trust) 유지·확장; Shannon-entropy 기반 구조 진단.

---

## C. 명시적 novelty 포지셔닝 (Related Work 마무리 문단)

"While fixed-share weighting [Herbster-Warmuth], multiplicative-weights aggregation [Freund-Schapire],
change-point resetting [Adams-MacKay], and entropy monitoring are individually well established, their
combination in DELTA yields a property none provides in isolation: a **stability-optimal** adaptive
aggregator. Concretely (i) we drive the learning rate by an entropy-amplified leader-error signal so
that the system stays quiescent under stationary traffic yet bursts on regime shift, achieving the
agility of aggressive expert-advice methods (e.g., fixed-share Hedge) at **5–8× lower stationary
volatility** (Sec. V, Thm 3); and (ii) we instantiate and validate this as a trust-management layer for
distributed intrusion detection on real network data (UNSW-NB15). Our comparison therefore includes
these standard expert-advice, Bayesian, change-point, and adaptive-ensemble baselines (Table IX),
against which DELTA is competitive in accuracy and superior in operational stability."

---

## D. 실험적 뒷받침 (이미 확보)
위 방법론적 대비군은 **실제 baseline으로 구현·비교됨**(X9): Hedge/MW, Fixed-Share Hedge, Discounted Trust,
Bayesian BMA, Change-Point Reset. 즉 문헌 인용이 말뿐이 아니라 정량 비교로 뒷받침된다(R3.6과 상승작용).

---

## 소스 (지정 3편 확인용)
- [Paper 1 — IEEE Xplore](https://ieeexplore.ieee.org/document/10756668/)
- [Paper 2 — Wiley (ETT)](https://onlinelibrary.wiley.com/doi/10.1002/ett.70210)
- [Paper 3 후보 — ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2352864826000210) *(확인 필요)*
