## 9. C3 — Cross-modal causal attribution, narratives and drift signatures
For an insider (or an alert) the **modality drift** $D_{m,t}=\max_{f\in m}|\tilde z_{t,f}|$, divided by its benign 99th percentile on training users ($>1$ = outside the normal range), is analysed (**primary**, chosen on r4.2 by trigger accuracy). The **feature-normalised** variant $\max_{f\in m}|\tilde z_{t,f}|/q^{99}_f$ is reported as an ablation (explainers with suffix `-feat`). Three explainers:

* **TP (temporal precedence):** each modality's first day with $A_{m,t}>1$ gives the order of the cascade.
* **GC (Granger causality):** for every pair $i\to j$ a lag-2 Granger F-test compares $D_j$ predicted from its own past with $D_j$ predicted from its own and $D_i$'s past; the trigger is the modality with the largest net causal out-flow.
* **CMAN (proposed):** a cascade edge $i\to j$ is kept only when $i$ drifted no later than $j$ **and** $i$ Granger-causes $j$; the trigger is the earliest drifting modality with an outgoing causal edge.

They are compared with the model's own modality-attention weights and with a majority prior learned from training insiders. **Ground truth** is the order in which each modality first appears in the insider's events in the CERT answer key. Metrics: trigger accuracy, Kendall's $\tau$ of the order, cascade-edge F1, and Jaccard overlap of the involved modalities. Two windows are scored: *retrospective* (28 days before onset to the end of the attack, forensic use) and *at-alert* (the 56 days up to the first alert, operational use).

The **coordinated-vs-coincidental** test asks whether the strength of cross-modal Granger coupling separates malicious multi-modality drift bursts from benign ones better than simply counting drifting modalities. The **faithfulness** test masks the inputs of the identified trigger modality and checks that the alert score (and, separately, the early-warning score) falls more than when another involved modality is masked.
