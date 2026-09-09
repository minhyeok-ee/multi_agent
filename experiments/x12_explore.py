# experiments/x12_explore.py
"""X12 탐색: UNSW-NB15을 feature view별 에이전트로 분할하고,
regime-1 공격군으로 학습한 에이전트들이 다른 공격군(regime-2)에서
어떻게 정확도가 뒤바뀌는지(inverse-failure) 행렬로 확인한다."""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = r"C:\Users\jmhye\.cache\kagglehub\datasets\dhoogla\unswnb15\versions\5"

VIEWS = {
    "A_volume":  ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload", "sloss", "dloss"],
    "B_timing":  ["sinpkt", "dinpkt", "sjit", "djit", "tcprtt", "synack", "ackdat"],
    "C_conn":    ["proto_freq", "swin", "stcpb", "dtcpb", "dwin", "is_sm_ips_ports",
                  "ct_src_dport_ltm", "ct_dst_sport_ltm"],  # + service/state one-hot 추가됨
    "D_content": ["smean", "dmean", "trans_depth", "response_body_len",
                  "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd"],
}


def load():
    tr = pd.read_parquet(os.path.join(BASE, "UNSW_NB15_training-set.parquet"))
    te = pd.read_parquet(os.path.join(BASE, "UNSW_NB15_testing-set.parquet"))
    df = pd.concat([tr, te], ignore_index=True)
    # 범주형 인코딩
    proto_freq = df["proto"].value_counts(normalize=True)
    df["proto_freq"] = df["proto"].map(proto_freq)
    oh = pd.get_dummies(df[["service", "state"]], prefix=["svc", "st"]).astype(float)
    df = pd.concat([df, oh], axis=1)
    VIEWS["C_conn"] = VIEWS["C_conn"] + list(oh.columns)
    return df


def view_matrix(df, view):
    cols = VIEWS[view]
    X = df[cols].astype(float).replace([np.inf, -np.inf], 0).fillna(0).values
    return X


def train_agents(df_train):
    """benign + (regime1 공격)으로 각 view 에이전트(LR) 학습."""
    agents = {}
    y = df_train["label"].values
    for v in VIEWS:
        X = view_matrix(df_train, v)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=200, C=1.0).fit(sc.transform(X), y)
        agents[v] = (sc, clf)
    return agents


def agent_acc(agents, df_eval):
    y = df_eval["label"].values
    out = {}
    for v, (sc, clf) in agents.items():
        X = view_matrix(df_eval, v)
        pred = clf.predict(sc.transform(X))
        out[v] = (pred == y).mean()
    return out


def balanced(df, attack, benign_pool, n, rng):
    a = df[df["attack_cat"] == attack]
    a = a.sample(min(n, len(a)), random_state=rng)
    b = benign_pool.sample(min(len(a), len(benign_pool)), random_state=rng)
    return pd.concat([a, b], ignore_index=True)


def main():
    df = load()
    attacks = [c for c in df["attack_cat"].unique() if c != "Normal"]
    benign = df[df["attack_cat"] == "Normal"]
    # benign train/eval 분리
    b_train = benign.sample(frac=0.5, random_state=1)
    b_eval = benign.drop(b_train.index)

    print("공격군:", attacks)
    print("\n=== regime-1 학습 공격군별: 각 공격군(regime-2)에서의 에이전트 정확도 & 최고 에이전트 ===")
    # 후보 regime-1: 큰 공격군들
    for r1 in ["Exploits", "Generic", "Fuzzers", "DoS", "Reconnaissance"]:
        tr_set = balanced(df, r1, b_train, 8000, 1)
        agents = train_agents(tr_set)
        print(f"\n[regime-1 학습 = benign + {r1}]")
        header = "  eval\\agent      " + "".join(f"{v:>12}" for v in VIEWS)
        print(header)
        for atk in attacks:
            ev = balanced(df, atk, b_eval, 4000, 2)
            acc = agent_acc(agents, ev)
            best = max(acc, key=acc.get)
            marker = " <-- " + best
            print(f"  {atk:<14}" + "".join(f"{acc[v]*100:>11.1f}" for v in VIEWS) + marker)


if __name__ == "__main__":
    main()
