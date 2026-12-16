"""Models expose a flat parameter vector so every FL component (aggregation,
clipping, noise, secure aggregation, compression) is model-agnostic."""
from fedpriv.models.base import Model
from fedpriv.models.logistic import LogisticRegression

__all__ = ["Model", "LogisticRegression", "build_model"]


def build_model(name: str, n_features: int, **kwargs) -> Model:
    key = name.lower()
    if key in ("logreg", "logistic", "logistic_regression"):
        return LogisticRegression(n_features)
    if key == "mlp":
        from fedpriv.models.mlp import MLP

        return MLP(n_features, **kwargs)
    raise ValueError(f"Unknown model '{name}'. Choose from: logreg, mlp.")
