"""Consistent labels and units for sentiment reports, including pre-Non0 archives."""

POLARITY = ("Acc2_non0", "F1_non0", "Acc2_has0", "F1_has0")
SENTIMENT = (*POLARITY, "Acc7", "MAE", "Corr")
LABELS = dict(zip(POLARITY, ("Acc2 Non0", "F1 Non0", "Acc2 Has0", "F1 Has0")))


def metric_value(scores, key):
    """Read past runs where the Non0 pair was named Acc2 and F1."""
    if key in ("Acc2_non0", "F1_non0"):
        legacy = key.split("_")[0]
        return scores[key] if key in scores else scores[legacy]
    if key in ("Acc2_has0", "F1_has0"):
        return scores.get(key)  # A missing aggregate cannot be recovered from Non0.
    return scores[key]


def report_values(scores):
    """Percentages for classification and original units for regression."""
    row = {}
    for key in SENTIMENT:
        value = metric_value(scores, key)
        if value is not None and key not in ("MAE", "Corr"):
            value *= 100
        row[key] = value
    return row


def polarity_line(scores):
    """Binary metrics as fractions, matching the scores in the JSON logs."""
    return "  ".join(f"{LABELS[key]} {metric_value(scores, key):.4f}" for key in POLARITY)
