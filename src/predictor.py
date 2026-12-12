from typing import Literal
import dspy

class PredictEarningsReturn(dspy.Signature):
    """
    Predict the unexpected stock return following an earnings call.

    You are given two inputs: a pre-earnings preview report, written shortly
    before the results were released, covering consensus expectations, the key
    metrics to watch, scenarios, and positioning; and key facts from the
    company's earnings call transcript. Use the preview to understand what the
    market expected going into the release, then judge the call's facts
    against those expectations. If no preview report is available for an
    event, rely on the call's facts alone. Predict the stock's unexpected
    return as a class and percentile.

    Base rates — calibrate your predictions to these proportions:
      - ~25% of stocks go UP (price increases 5%+ after the call)
      - ~50% of stocks are NEUTRAL (price moves less than 5%)
      - ~25% of stocks go DOWN (price decreases 5%+ after the call)

    Consistency constraints between class and percentile:
      - "down"    → percentile in [0.00, 0.25]
      - "neutral" → percentile in [0.25, 0.75]
      - "up"      → percentile in [0.75, 1.00]

    Your rationale must reference substantive evidence directly
    (e.g., "Revenue grew 18% year-over-year…"). Never reference fact
    numbers (e.g., never say "fact 3 shows…" or "according to fact 7"),
    and never reference section numbers of the preview report.
    """

    pre_earnings_preview_report = dspy.InputField(
        desc="Market expectations before the earnings release"
    )

    key_facts_discussed_in_earnings_call = dspy.InputField(
        desc="Key financial and business facts from the earnings call"
    )

    predict_class: Literal["up", "neutral", "down"] = dspy.OutputField()

    predict_percentile = dspy.OutputField(
        desc="Expected abnormal return percentile from 0 to 1"
    )

    rationale = dspy.OutputField(
        desc="Brief justification in 2-3 sentences"
    )


