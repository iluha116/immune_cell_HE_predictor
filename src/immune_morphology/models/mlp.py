"""Configurable multilayer perceptron architecture."""

from dataclasses import dataclass

from torch import Tensor, nn


@dataclass(frozen=True)
class MLPConfig:
    """Architecture parameters for an immune-state MLP."""

    input_dim: int = 1024
    output_dim: int = 6
    hidden_dims: tuple[int, ...] = (256, 128)
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if self.input_dim <= 0 or self.output_dim <= 0:
            raise ValueError("MLP input and output dimensions must be positive")
        if not self.hidden_dims or any(
            dimension <= 0 for dimension in self.hidden_dims
        ):
            raise ValueError("MLP hidden dimensions must be non-empty and positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("MLP dropout must be in [0, 1)")


class ImmuneStatePredictor(nn.Module):
    """Feed-forward multi-output regression architecture."""

    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        input_dim = config.input_dim
        for hidden_dim in config.hidden_dims:
            layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                ]
            )
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, config.output_dim))
        self._network = nn.Sequential(*layers)

    def forward(self, features: Tensor) -> Tensor:
        return self._network(features)
