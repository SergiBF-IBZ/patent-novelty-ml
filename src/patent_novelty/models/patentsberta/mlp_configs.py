"""Shared text-model configurations; historical scores are not recomputed on import."""

REFERENCE = dict(widths=(256, 64), dropout=0.45, weight_decay=0.03, learning_rate=0.001)

CONFIGS = {
    "reference": REFERENCE,
    "slower": dict(REFERENCE, learning_rate=0.0003),
    "faster": dict(REFERENCE, learning_rate=0.002),
    "lower_dropout": dict(REFERENCE, dropout=0.3),
    "higher_dropout": dict(REFERENCE, dropout=0.6),
    "compact": dict(REFERENCE, widths=(128, 32)),
}
