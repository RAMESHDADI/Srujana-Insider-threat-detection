## 10. C7: Dual-stream trait-FiLM Transformer
Inputs per window of 8 weeks:
* **Behaviour stream**: raw behaviour, C2 peer deviation, self-history deviation, C3 mismatch
* **Semantic stream**: C6 SemOT features and prototype histograms (from the C5 encoder)

Both streams are FiLM-modulated by OCEAN traits plus the soft peer-group membership. Bidirectional cross-attention is followed by a sigmoid **gate**, attention pooling, and two focal-loss heads: **detection** (malicious activity this week) and **prediction** (onset in the next 1–4 weeks).
