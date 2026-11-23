## 7. C5: Persona-Contrastive Domain Adaptation (PCDA) of the text encoder
A transformer sentence encoder (all-MiniLM-L6-v2) is fine-tuned **without labels** on documents from the first `CALIB_DAYS` days only, so no attack-period text is used:

$\mathcal{L} = \text{InfoNCE}(x, x^{+}_{\text{dropout}}) + \lambda\,\text{InfoNCE}(x, y_{\text{same user}})$

Anchors in a batch come from different users, and the positive is another document by the same user, so all negatives are other people. The encoder learns each employee's *semantic persona*, which makes later deviations from that persona measurable. The cell also prints example documents, so you can see what CERT text looks like.
