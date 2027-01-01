"""Domain-isolated bounded contexts (Phase 4 modular monolith: Credit Origination, Collections, Content Safety).

Invariant: Domain packages NEVER import riskguard.gateway.* or mutate BAF hot-path tables.
"""
