# PRIOR-CENTER-20261208

User authorized only frozen prior centering/normalization. Adam, learning rate 0.001, weight decay 0.1, batch 8 and H+Q were held fixed. Optional raw/centered mode implemented and checkpoint-safe; 57 tests passed.

Matched 400-update CPU experiment: raw loss 0.912565, centered loss 0.903463, constant optimum 0.902143. Both modes still produce nearly constant predictions. This authorized experiment is complete; the training collapse is not resolved. No lower-decay experiment was performed.

See the [result report](../../../reproduction/prior-centering-experiment-2026-12-08.md) and the [audit](audit.md).
