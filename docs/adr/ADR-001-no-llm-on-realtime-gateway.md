# ADR-001: Keep the Real-Time Decision Path 0-LLM

- **Status**: Accepted
- **Context**: Bank account-opening fraud scoring requires sub-20ms P95 latency, deterministic replay, and strict auditability under SR 26-2 / NIST AI RMF 1.0.
- **Decision**: `decide_single()` executes strictly with hard rules (`zen_rules.py`), a calibrated PDO scorecard (Champion), monotone LightGBM + Platt (Challenger), and Mondrian conformal sets. LLMs are restricted exclusively to asynchronous gray-zone triage and one-way relaxation veto (`gray_zone_loop.py`).
- **Consequences**: Zero LLM latency/hallucination risk on the hot path; the Agent only fires on high-value ambiguous cases where human review already occurs.
