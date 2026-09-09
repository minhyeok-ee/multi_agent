# config.py
import os

# 프로젝트 루트(이 파일이 있는 디렉토리)의 절대경로.
# 모든 결과물(그림/CSV)을 실행 위치와 무관하게 항상 프로젝트 폴더에 저장하기 위해 사용한다.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# --- 에이전트 설정 ---
NUM_AGENTS = 4
INITIAL_POTENTIAL = 0.0  # 초기 잠재력(V). Softmax를 통과하면 모두 균등한 가중치를 가짐

# --- 🌟 로지스틱 S-곡선 (동적 제어) 파라미터 ---
# DELTA는 '리더 오류율(트리거) × 구조적 붕괴도(증폭)'를 결합한 하이브리드 스트레스
# 신호 S(t)를 로지스틱 S-곡선에 통과시켜 동적 학습률 alpha(t)를 산출한다.
#   S(t) = E(t) * (1 + BETA * (1 - H_norm(t)))
#   alpha(t) = BASE_LR + (MAX_LR - BASE_LR) / (1 + exp(-k * (S(t) - TRIGGER_THRESHOLD)))
# 여기서 E(t)는 현재 리더(최고 신뢰 에이전트)의 최근 오류율, H_norm은 정규화 구조 엔트로피.
S_CURVE_STEEPNESS = 10.0    # k: 클수록 스트레스 신호 변화에 급격히 반응
TRIGGER_THRESHOLD = 0.30    # theta: 하이브리드 스트레스 S(t)가 이 값을 넘어서면 S자 가속 시작
COLLAPSE_GAIN = 1.0         # beta: 구조적 붕괴(저엔트로피)가 리더 오류 반응을 증폭하는 이득
ERROR_WINDOW = 15           # 리더 최근 오류율 E(t)를 계산하는 이동 윈도우 길이

# (하위 호환용) 과거 순수-엔트로피 컨트롤러가 참조하던 임계값. 현재 제어식에서는 미사용.
ENTROPY_THRESHOLD = 0.45

BASE_LEARNING_RATE = 0.01   # 평상시(고착 상태)의 아주 작은 가중치 업데이트 보폭 (alpha_base)
MAX_LEARNING_RATE = 0.50    # 위기 상황(제로데이 공격 등) 시 허용되는 최대 업데이트 보폭 (alpha_max)

# --- Fixed-Share 재분배 파라미터 ---
GAMMA = 0.15                # 전체 신뢰 파이에서 균등 재분배되는 비율 (최소 지분 gamma/N 보장)

# --- 시뮬레이션 환경 설정 ---
TOTAL_STEPS = 1000          # 총 시뮬레이션 진행 횟수
NUM_SIMULATIONS = 30
