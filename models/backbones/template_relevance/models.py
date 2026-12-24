import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


def get_activation(name: str) -> nn.Module:
    _activations = {
        "relu": nn.ReLU(),
        "elu": nn.ELU(),
        "gelu": nn.GELU(),
        "leakyrelu": nn.LeakyReLU(),
        "sigmoid": nn.Sigmoid(),
        "tanh": nn.Tanh()
    }

    return _activations[name]


class Dense(nn.Module):
    def __init__(self, in_features: int, out_features: int,
                 hidden_act: nn.Module):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)
        self.hidden_act = hidden_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hidden_act(self.linear(x))


class Highway(nn.Module):
    def __init__(self, in_features: int, out_features: int,
                 hidden_act: nn.Module, gating_act: nn.Module):
        super().__init__()
        self.dense = nn.Linear(in_features, out_features, bias=True)
        self.gate = nn.Linear(in_features, out_features, bias=True)
        self.hidden_act = hidden_act
        self.gating_act = gating_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        transform = self.hidden_act(self.dense(x))
        transform_gate = self.gating_act(self.gate(x))
        carry_gate = 1 - transform_gate
        output = transform * transform_gate + x * carry_gate

        return output


class TemplRel(nn.Module):
    def __init__(self, args):
        super().__init__()

        if isinstance(args.hidden_sizes, str):
            args.hidden_sizes = [int(size) for size in args.hidden_sizes.split(",")]

        self.args = args
        self.layers = self._build_layers(args)
        self.output_layer = nn.Linear(
            args.hidden_sizes[-1], args.n_templates, bias=True)


        self.dropout = nn.Dropout(args.dropout)
        self.criterion = nn.CrossEntropyLoss(ignore_index=-1, reduction="mean")

    @staticmethod
    def _build_layers(args) -> nn.ModuleList:
        hidden_act = get_activation(args.hidden_activation)

        layers = nn.ModuleList([
            Dense(args.fp_size, args.hidden_sizes[0], hidden_act=hidden_act)
        ])

        for layer_i in range(len(args.hidden_sizes) - 1):
            in_features = args.hidden_sizes[layer_i]
            out_features = args.hidden_sizes[layer_i + 1]

            if args.skip_connection == "none":
                layer = Dense(in_features, out_features, hidden_act=hidden_act)
            elif args.skip_connection == "highway":
                layer = Highway(
                    in_features,
                    out_features,
                    hidden_act=hidden_act,
                    gating_act=get_activation(args.gating_activation)
                )
            else:
                raise ValueError(
                    f"Unsupported skip_connection: {args.skip_connection}"
                )

            layers.append(layer)

        return layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
            x = self.dropout(x)

        logits = self.output_layer(x)

        return logits

    def get_loss(self, logits: torch.Tensor, target: torch.Tensor,
                 weights: Optional[torch.Tensor] = None
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
        if weights is None:
            loss = self.criterion(input=logits, target=target)
        else:



            losses = F.cross_entropy(
                input=logits, target=target, ignore_index=-1, reduction="none")
            mask = (target != -1).float()
            loss = (losses * weights * mask).sum() / mask.sum().clamp(min=1)

        predictions = torch.argmax(logits, dim=1)
        accs = (predictions == target).float()
        acc = accs.mean()









        return loss, acc
