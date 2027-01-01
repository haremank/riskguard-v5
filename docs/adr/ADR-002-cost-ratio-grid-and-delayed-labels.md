# ADR-002: Cost-Ratio Sensitivity Grid for Delayed Fraud Labels

- **Status**: Accepted
- **Context**: Feedzai BAF is a public benchmark without real bank dollar-profit margins; production fraud/chargeback labels also arrive with 30–90 day delay.
- **Decision**: Rather than inventing arbitrary profit ROI numbers, we tune a dimensionless `FN:FP` cost-ratio sensitivity grid (`10:1`, `20:1`, `50:1`) plus a Neyman-Pearson `FPR <= 5%` constraint exclusively on `M4–M5`, freeze thresholds, and evaluate once on `M7` with IPW weighting and 95% Wilson CIs.
- **Consequences**: Transparent operating-point tradeoffs for a risk committee; zero threshold leakage into `M7`.
