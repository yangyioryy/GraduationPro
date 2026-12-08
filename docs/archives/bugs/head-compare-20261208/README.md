# HEAD-COMPARE-20261208

Authorized isolated comparison of three classifier heads with identical initial revision-2 backbone weights and fixed Adam/.001/.1. Full software suite: 72 passed. Same-state author adapter vs local upstream head has identical eval logits and input gradients.

After 400 updates on eight real training ECGs, current/pooled/author losses were 0.912565/0.903934/0.930021 against constant optimum 0.902143. All arms still predict nearly constant vectors; no successful arm was expanded. Production model was not replaced and optimizer settings were not changed.

See [report](../../../reproduction/head-comparison-2026-12-08.md) and [protocol audit](audit.md).
