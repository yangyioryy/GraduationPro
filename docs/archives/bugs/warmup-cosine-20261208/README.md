# WARMUP-COSINE-20261208

User requested the author-code warmup/cosine scheduler and an updated Linux guide for a short server trial. Implemented 3-epoch linear warmup from .01 times the base learning rate, then cosine to 1e-6. Fixed scheduler horizon=100 remains separate from stop epoch=5.

Validation: 94 tests passed; continuous five-epoch CPU training and two-epoch plus resumed-to-five training yielded identical model tensors, losses, used learning rates and next learning rates. Old none/step checkpoints remain compatible. This verifies scheduling, not recovery from the model's previous collapse.

See [validation report](../../../reproduction/warmup-cosine-validation-2026-12-08.md) and [server guide](../../../reproduction/全量训练复现指令.md).
