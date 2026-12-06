## 6. C1 — Multi-scale behavioural drift kinematics
For user $u$, feature $f$ and day $t$ (log-counts and hour-of-day features):

* **Adaptive self-baseline** $\mu_{u,t},\sigma^2_{u,t}$: exponentially weighted mean and variance (half-life 30 days) that only absorbs days older than a 7-day guard band, so a fresh drift is never absorbed into "normal".
* **Drift gating**: a day whose mean $|z|$ exceeds `GATE_Z` is *not* absorbed, so a slow malicious drift cannot teach the baseline that it is normal.
* **Role-change reset**: for 14 days after an LDAP role/department change the baseline adapts fast (half-life 3 days), so legitimate re-assignment is absorbed quickly.
* **Deviation** $z_{u,t,f}=(x_{u,t,f}-\mu_{u,t,f})/(\sigma_{u,t,f}+0.1)$, and a **department-corrected** deviation $\tilde z$ that removes the same-day median of the user's department (organisation-wide shifts are not insider drift).
* **Multi-scale drift** $S^{(s)}$ = causal EWMA of $\tilde z$ with half-life $s\in\{7,28\}$ days; **velocity** $V^{(s)}_t=S^{(s)}_t-S^{(s)}_{t-s}$; **acceleration** $A^{(7)}_t=V^{(7)}_t-V^{(7)}_{t-7}$.
* **Modality drift** $D_{m,t}=\max_{f\in m}|\tilde z_{t,f}|$, used by the attribution module.

Everything is strictly causal (day $t$ uses only days $\le t$) and label-free. Three variants are computed: **full**, **static** (baseline frozen after the first 60 days; ablation) and **plain** (no gating, no role reset, no department correction; ablation).
