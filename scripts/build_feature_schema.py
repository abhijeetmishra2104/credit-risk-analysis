"""Regenerate artifacts/feature_schema.json from the training data.

Thin wrapper kept for the documented command; the logic lives in
credit_risk.schema_builder (also run by python -m credit_risk.train).
"""

from credit_risk.schema_builder import main

if __name__ == "__main__":
    main()
