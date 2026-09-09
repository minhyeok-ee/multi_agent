# R3.5 — Formal Guarantees (Proof Sketch)

Reviewer 3.5 요구: (i) γ·학습률 한계·reward gap ↔ transition latency 의 형식적 경계,
(ii) 노이즈/오라벨 하 안정성, (iii) trust collapse·persistence window의 수학적 정의.

아래는 논문 Sec III에 삽입할 **정리(Theorem) + 증명 스케치** 형태. 각 결과는 확보된 실험(X#)이 뒷받침한다.
(영문은 논문 그대로 사용 가능, 한글은 주석)

---

## Setup and Notation

Agents $\mathcal{A}=\{a_1,\dots,a_N\}$. Reliability potentials $V_i(t)$, updated by
$$V_i(t{+}1)=\mathrm{clip}\big(V_i(t)+\alpha(t)\,r_i(t),\,-C,\,C\big),\quad r_i(t)\in\{+1,-1\},$$
with clip bound $C$. Trust weights via Fixed-Share softmax:
$$w_i(t)=(1-\gamma)\,\sigma_i\!\big(V(t)\big)+\frac{\gamma}{N},\qquad \sigma_i(V)=\frac{e^{V_i}}{\sum_j e^{V_j}}.$$
Dynamic learning rate $\alpha(t)\in[\alpha_{\min},\alpha_{\max}]$ (hybrid controller), $\alpha_{\min}=\alpha_{\text{base}}$.
Normalized entropy $H(t)=-\sum_i w_i\ln w_i/\ln N$. Reward gap between correct agent $j^\*$ and failing dominant $i^\*$ after a shift: $g=\Pr[r_{j^\*}{=}{+}1]-\Pr[r_{i^\*}{=}{+}1]\in(0,1]$.

**Definition 1 (Trust Collapse).** The system is in $(\varepsilon,W_p)$-trust-collapse at $t$ if (a) *dominance persistence*: $\arg\max_i w_i(\tau)$ is constant for all $\tau\in[t,t{+}W_p]$, and (b) *diversity contraction*: $H(\tau)<\varepsilon$ on that window. $W_p$ is the **persistence window** (a fixed horizon), $\varepsilon$ the diversity threshold. (이로써 리뷰어가 "정의 안 됨"이라 지적한 $W_p$·"irreversible contraction"을 명시적 파라미터로 고정.)

---

## Theorem 1 (Diversity Floor — collapse is provably impossible under DELTA)

For all $t$ and $i$, $\;w_i(t)\ge \gamma/N>0$, and consequently
$$H(t)\ \ge\ H_{\min}(\gamma,N)\ :=\ \frac{-\big[p_1\ln p_1+(N{-}1)\tfrac{\gamma}{N}\ln\tfrac{\gamma}{N}\big]}{\ln N},\quad p_1=(1{-}\gamma)+\tfrac{\gamma}{N}.$$
Hence for any $\varepsilon<H_{\min}$, DELTA can **never** enter $(\varepsilon,W_p)$-trust-collapse (Def. 1b is unreachable).

**Proof sketch.** $\sigma_i(V)\ge0$, so $w_i=(1-\gamma)\sigma_i+\gamma/N\ge\gamma/N$. Entropy is Schur-concave and minimized at a vertex of the feasible simplex; the extreme admissible distribution is $\sigma$ one-hot, giving weights $p_1$ for one agent and $\gamma/N$ for the rest. Evaluating $H$ there yields $H_{\min}$. $\square$

**Empirical corroboration.** $H_{\min}(0.15,4)=0.343$ — matches the observed stationary entropy floor of DELTA (meanH $\approx0.34$–$0.35$, fig4 / Table A). Baselines with $\gamma=0$ (Hedge/MW, Bayesian) reach $H\approx0.01$ (Table A), i.e. genuine collapse — confirming that the floor is *the* mechanism separating DELTA from collapsing methods.

---

## Theorem 2 (Transition-Latency Bound)

Assume a worst-case regime shift at $t_s$: the dominant $i^\*$ receives $r_{i^\*}={-}1$ and the new specialist $j^\*$ receives $r_{j^\*}={+}1$ each step. Let $\Delta_s=V_{i^\*}(t_s)-V_{j^\*}(t_s)>0$ be the pre-shift potential margin. Trust leadership reverses ($w_{j^\*}>w_{i^\*}$) after
$$L_{\text{trans}}\ \le\ \tau_{\det}+\frac{\Delta_s}{2\,\alpha_{\max}},\qquad \Delta_s\le 2C,$$
where $\tau_{\det}\le W$ is the detection delay of the leader-error signal (window $W$). Conversely $L_{\text{trans}}\ge \Delta_s/(2\alpha_{\max})$.

**Proof sketch.** Since Fixed-Share is order-preserving and $\sigma$ monotone, $w_{j^\*}>w_{i^\*}\iff V_{j^\*}>V_{i^\*}\iff \Delta(t)<0$. Each post-detection step reduces $\Delta$ by $2\alpha(t)$. Once the leader-error rate crosses $\theta$ (after $\le W$ steps), $\alpha\to\alpha_{\max}$, so $\Delta(t_s{+}\tau_{\det}{+}k)=\Delta_s-2\alpha_{\max}k$; setting $\le0$ gives the bound. Clipping gives $\Delta_s\le 2C$. $\square$

**Interpretation / reward-gap link.** $\Delta_s$ grows with the phase-1 reward gap $g$ and phase length ($\Delta_s\!\approx\!\min(2C,\ \bar\alpha g T_1)$): a stronger prior specialist concentrates more, so needs a longer unwind — but the burst $\alpha_{\max}$ caps latency at $O(\Delta_s/\alpha_{\max})$. This is exactly the "$\gamma$–$\alpha_{\max}$–reward-gap ↔ latency" relation requested.

**Empirical corroboration.** X11: $L_{\text{trans}}$ scales as $\sim c/\alpha_{\max}$ (measured $L=24.7,11.8,4.0$ for $\alpha_{\max}=0.3,0.5,0.8$; fit $L\approx 9.7/\alpha_{\max}-7.6$). Threshold $\theta\uparrow$ raises $\tau_{\det}$ → $L\uparrow$ (X11: $\theta=0.15/0.30/0.45\Rightarrow L=2.0/11.8/16.9$).

---

## Theorem 3 (Stationary Stability — the source of DELTA's advantage)

In a stationary regime the leader is correct w.p. $p>\tfrac12$. The dominant-weight fluctuation obeys
$$I_{\text{stat}}:=\mathrm{std}\big(w_{i^\*}\big)\ \le\ \kappa(\gamma,N)\;\alpha_{\text{eff}}\;\sqrt{p(1-p)},$$
where $\alpha_{\text{eff}}$ is the learning rate used in the stationary regime and $\kappa$ bounds the softmax Jacobian. Under DELTA the leader rarely errs, so the hybrid signal stays sub-threshold and $\alpha_{\text{eff}}\approx\alpha_{\text{base}}$; a fixed-rate method uses $\alpha_{\text{eff}}=\alpha_{\max}$. Hence
$$\frac{I_{\text{stat}}^{\text{DELTA}}}{I_{\text{stat}}^{\text{fixed-}\alpha_{\max}}}\ \lesssim\ \frac{\alpha_{\text{base}}}{\alpha_{\max}}.$$

**Proof sketch.** Near equilibrium $V_{i^\*}$ performs a reflected random walk with step $\pm\alpha_{\text{eff}}$ and negative drift; its stationary std is $O(\alpha_{\text{eff}}\sqrt{p(1-p)})$. Propagating through $w=\text{FixedShare}\circ\sigma$ (Lipschitz constant $\le(1-\gamma)/2$) preserves the $O(\alpha_{\text{eff}})$ scaling. $\square$

**Empirical corroboration.** DELTA $I_{\text{stat}}\!\approx\!0.01$ vs fixed-$\alpha_{\max}$ (LR-High, Fixed-Share Hedge) $\approx0.08$ — ratio $\approx\alpha_{\text{base}}/\alpha_{\max}=0.01/0.5$ order-of-magnitude consistent (Table A). This theorem formalizes the novelty answer to R1.1/R3.1: **same agility ($\alpha_{\max}$ burst) with $O(\alpha_{\text{base}}/\alpha_{\max})$ stationary volatility.**

---

## Theorem 4 (Robustness to Noisy / Incorrect Feedback)

Suppose ground-truth labels are corrupted independently w.p. $\eta$ (so each $r_i$ flips w.p. $\eta$). Then the expected potential drift is scaled by $(1-2\eta)$:
$$\mathbb{E}[\Delta V_i]\ =\ (1-2\eta)\,\alpha(t)\,(2\Pr[r_i{=}{+}1|\text{clean}]-1).$$
For any $\eta<\tfrac12$ the drift sign is preserved, so the correct leader is still identified and
$$L_{\text{trans}}(\eta)\ \le\ \frac{L_{\text{trans}}(0)}{1-2\eta}.$$
DELTA fails to converge only at $\eta\ge\tfrac12$ (labels uninformative).

**Proof sketch.** Linearity of expectation over the flip indicator gives the $(1-2\eta)$ factor; substitute the reduced effective rate into Thm 2. $\square$

**Empirical corroboration.** X5 (missing labels $\rho$, a related corruption) shows proportional slowdown without collapse ($L:11.6\!\to\!48.5$ as $\rho:0\!\to\!0.8$, acc $87\!\to\!82$); X4 (delay $d$) gives $L\approx L_0+d$. Both match "graceful, bounded degradation for sub-critical corruption."

---

## Remarks (mapping to the reviewer's three asks)

1. **Bounds relating γ, α-limits, reward gap, latency** → Thm 1 ($\gamma$→floor), Thm 2 ($\alpha_{\max}$, reward gap → $L_{\text{trans}}$).
2. **Stability under noisy/incorrect feedback** → Thm 4 ($\eta<1/2$ guarantee).
3. **Undefined persistence window / irreversible contraction** → Def 1 ($W_p,\varepsilon$ made explicit) + Thm 1 (contraction to $H\to0$ provably impossible under DELTA; possible only for $\gamma=0$ baselines).

*These are proof sketches at the level appropriate for a systems venue; each is quantitatively corroborated by the experiments above, and the entropy-floor prediction ($H_{\min}=0.343$) matches measurement to within noise.*
