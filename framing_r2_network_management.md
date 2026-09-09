# R2 — Network-Management Framing

Reviewer 2 요구: (2.1) Intro에서 네트워크 관리를 중심에 두고 AI가 NM을 어떻게 돕는지 보일 것,
(2.2) 어떤 종류의 NM인지 구체화(Sec III.A의 generic 분류가 6G와 어떻게 연결되는지 불명),
(2.3) Sec IV(기술부)도 NM 문제와 명확히 매핑, (2.4) 삽화·예시·그림 보강.

핵심 전략: 논문 전체를 **분산 침입/이상탐지 앙상블 기반 네트워크 방어 관리(distributed IDS-ensemble
network defense management)** 로 프레이밍한다. 실험(X12, UNSW-NB15)이 이미 이 태스크이므로 정합.

---

## 1. 구체적 NM 문제 정의 (Sec III.A 재작성용)

**Problem: Adaptive trust management for distributed intrusion detection in non-stationary networks.**
현대 6G/IoT 네트워크의 보안 관리는 다수의 이질적 탐지기(detector)를 운용한다 — 흐름 통계 기반,
페이로드/DPI 기반, 연결 상태 기반, 타이밍 기반 등 서로 다른 **관측 평면(observation plane)** 을 감시한다.
네트워크 관리 시스템(NMS)은 이들의 경보를 **신뢰 가중 합의**로 융합해 운영 결정(차단/에스컬레이션/허용)을 내린다.
공격 지형은 비정상적으로 변한다: 새로운 공격 캠페인(zero-day)·트래픽 분포 변화(concept drift)가 발생하면
특정 탐지기의 신뢰도가 급락한다. 핵심 관리 문제는 **어떤 탐지기를 언제 얼마나 신뢰할지를 온라인으로
재조정**하되, (i) 평상시 오탐/불필요한 재구성(operational churn)을 억제하고 (ii) 새 위협에 신속히 재적응하는 것.

이로써 abstract의 6G/IoT/네트워크 서비스와 직접 연결된다: DELTA는 **자율 네트워크 방어의 신뢰 관리 계층**.

---

## 2. DELTA ↔ 네트워크 관리 매핑 표 (Sec IV 앞에 삽입 — R2.3의 "명확한 매핑" 요구)

| DELTA 요소 | 네트워크 관리 의미 |
|---|---|
| 에이전트 $a_i$ | 관측 평면별 IDS 탐지기 (flow-stat / DPI·content / connection-state / timing) |
| 확률 출력 $p_i(t)$ | 탐지기 $i$의 위협 스코어 |
| 신뢰 가중치 $w_i(t)$ | NMS가 탐지기 $i$에 부여하는 운영 신뢰도 |
| 합의 $P(t)$, 결정 $\hat y$ | 융합 위협 판정 → 차단/에스컬레이션/허용 |
| Regime shift $s(t){:}0{\to}1$ | 새 공격 캠페인/트래픽 분포 변화 (concept drift, zero-day) |
| Inverse failure | 기존 신뢰 탐지기가 새 공격을 놓치고(=blind spot), 다른 평면 탐지기가 유효해짐 |
| Trust collapse | **탐지 사각지대**: 한 탐지기에 신뢰가 고착되어 그것이 못 잡는 공격에 무방비 |
| Fixed-Share ($\gamma/N$) | 모든 관측 평면에 **최소 감시 지분 보장** (어떤 평면도 완전히 무시되지 않음) |
| 동적 $\alpha(t)$ (엔트로피×리더오류) | 신뢰 탐지기가 실패하기 시작할 때의 **재신뢰(재가중) 속도** |
| Phase Transition Latency $L_{\text{trans}}$ | **취약 창(window of vulnerability)**: 새 공격 후 올바른 탐지기를 다시 신뢰하기까지의 시간 |
| Stationary Instability $I_{\text{stat}}$ | 평상 트래픽에서의 **운영 churn / 불필요한 재구성 빈도** (거짓 재설정 비용) |

---

## 3. 왜 네트워크 관리에 특히 중요한가 (Intro 보강 — R2.1)

- **6G/O-RAN·IoT 서비스 보증**: 자율 네트워크는 사람 개입 없이 위협에 재적응해야 함. 느린 재적응($L_{\text{trans}}$↑)은
  서비스 중단·침해로, 잦은 오탐 재구성($I_{\text{stat}}$↑)은 제어 평면 불안정·자원 낭비로 직결된다.
  → 두 비용을 **동시에** 낮추는 것이 NM 고유의 요구.
- **참고문헌 [1]**(TNSM, NetFlow IIoT IDS + ensemble)과 직접 계열: 본 연구는 그 앙상블의 **신뢰 관리 동역학**을 다룸.
- 일반 ML 분류와 다른 점: 온라인·비정상·자원제약(경량 $O(N)$, 통신 오버헤드 0; X13) 환경에서의 **운영 안정성**이 목표.

---

## 4. 섹션별 재작성 가이드

- **Sec I (Intro)**: 첫 문단을 6G/IoT 네트워크 방어 관리로 시작 → "다수 탐지기의 신뢰를 비정상 환경에서 어떻게
  관리할 것인가"를 핵심 질문으로. 일반 multi-agent/AI 서술은 축소. 말미에 논문 구성 문단 추가(R2.5).
- **Sec III.A**: generic binary classification → 위 §1의 분산 IDS 신뢰관리 문제로 교체. 에이전트=관측 평면 탐지기로 명시.
- **Sec IV**: 각 메커니즘 설명에 §2 매핑을 붙여 "이 수식이 어떤 NM 결정에 대응하는가"를 명시. 실험을 UNSW-NB15
  실 IDS 데이터(X12)로 앵커링 → "generic이라 6G와 무관" 비판(R2.2) 해소.
- **Fig 1 재구성(R2.4)**: 아래 삽화.

---

## 5. 삽화 제안 (R2.4) — IDS 앙상블 신뢰관리 아키텍처

```mermaid
flowchart LR
  subgraph Network Traffic Stream (non-stationary)
    T[Flows / packets]
  end
  T --> D1[Flow-stat detector a1]
  T --> D2[Content/DPI detector a2]
  T --> D3[Conn-state detector a3]
  T --> D4[Timing detector a4]
  D1 -- p1 --> AGG
  D2 -- p2 --> AGG
  D3 -- p3 --> AGG
  D4 -- p4 --> AGG
  subgraph DELTA Trust Manager
    AGG[Trust-weighted consensus\nw_i·p_i] --> DEC{P(t) ≥ τ ?}
    ENT[Structural entropy H\n+ leader-error E] -->|dynamic α, Fixed-Share| AGG
  end
  DEC -->|block / escalate| NMS[Network Mgmt System]
  NMS -. feedback (ground truth) .-> ENT
```
설명 문구: 이질적 탐지기가 서로 다른 관측 평면을 감시 → DELTA 신뢰 관리자가 구조적 엔트로피와 리더 오류를
피드백으로 삼아 동적으로 재가중 → zero-day 시 신뢰를 유효 탐지기로 신속·안정적으로 이전.

---

## 6. 한 줄 정합 확인

- R2.1 ✓ Intro가 NM 중심 + AI의 NM 기여 명시  
- R2.2 ✓ NM 종류 구체화(분산 IDS 신뢰관리) + 실 IDS 데이터로 6G/IoT 연결  
- R2.3 ✓ §2 매핑 표로 Sec IV ↔ NM 문제 1:1 대응  
- R2.4 ✓ Fig 1을 IDS 앙상블 아키텍처로 재구성 + 매핑 삽화  
- R2.5(minor) → 논문 정합 단계에서 처리(구성 문단·bold 제거·인용부호·Eq15 마진)
