# Project Report Review

Reviewed file: `SPSA_Vehicle_Uncertainty_Project_Report.pdf` (23 pages).

The report's experiment results and most of its interpretation agree with the
repository artifacts. Resolve the two items below before treating the PDF as a
final submission copy.

## Calibration temperature wording

In Section 8.3, the report says that temperatures below 1 mean the original
probabilities were over-confident and that scaling softens them. For
temperature scaling, probabilities are computed as `softmax(logits / T)`. When
`T < 1`, division increases the logit magnitudes and sharpens the probability
distribution; `T > 1` softens it. A fitted temperature below 1 indicates that
the validation NLL objective selected sharper predictions. It does not, on
its own, establish that the unscaled model was over-confident. Explain the
calibration effect from the validation fit and held-out ECE/Brier/NLL results.

Suggested replacement:

> All fitted temperatures are below 1, so the validation NLL fit sharpens the
> predicted distributions. The effect on calibration is evaluated on held-out
> data: scaling improves clean ResNet-50 ECE from 0.1729 to 0.0144, but raises
> resolution-56 ECE from 0.1100 to 0.3031.

## Cover institution field

The cover currently reads `Institution / Department: [IIITB]`. Confirm whether
the brackets are intended and whether the final copy should name a department
as well as the institution. The PDF is the only report source currently in the
repository, so this field cannot be updated reliably without the intended
text or an editable source document.
