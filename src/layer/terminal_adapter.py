import torch
import torch.nn as nn


EPS = 1e-7


class TerminalAdapter(nn.Module):
    """Lightweight residual adapter for the reverse-chain initial state."""

    def __init__(self, channels: int, hidden_dim: int = 64):
        super().__init__()
        self.channels = channels
        last = nn.Conv1d(hidden_dim, channels, kernel_size=3, padding=1)
        self.net = nn.Sequential(
            nn.Conv1d(3 * channels, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            last,
        )
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, y_t_prior, fx, gx):
        adapter_input = torch.cat(
            [
                y_t_prior,
                fx,
                torch.sqrt(gx.clamp_min(EPS)),
            ],
            dim=-1,
        )
        raw_delta = self.net(adapter_input.transpose(1, 2)).transpose(1, 2)
        return torch.sqrt(gx.clamp_min(EPS)) * torch.tanh(raw_delta)


class PriorTerminalBridge(nn.Module):
    """Map the inference prior endpoint to the finite-time training terminal state."""

    def __init__(self, channels: int, hidden_dim: int = 64):
        super().__init__()
        self.channels = channels
        last = nn.Conv1d(hidden_dim, channels, kernel_size=3, padding=1)
        self.net = nn.Sequential(
            nn.Conv1d(3 * channels, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            last,
        )
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, y_prior, fx, gx):
        bridge_input = torch.cat(
            [
                y_prior,
                fx,
                torch.sqrt(gx.clamp_min(EPS)),
            ],
            dim=-1,
        )
        raw_delta = self.net(bridge_input.transpose(1, 2)).transpose(1, 2)
        delta = torch.sqrt(gx.clamp_min(EPS)) * torch.tanh(raw_delta)
        return y_prior + delta


class MeanCorrector(nn.Module):
    """Residual correction for the conditional prior mean f(x)."""

    def __init__(self, channels: int, hidden_dim: int = 64, max_scale: float = 1.0):
        super().__init__()
        self.channels = channels
        self.max_scale = float(max_scale)
        last = nn.Conv1d(hidden_dim, channels, kernel_size=3, padding=1)
        self.net = nn.Sequential(
            nn.Conv1d(3 * channels, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            last,
        )
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, fx, gx, x_context):
        last_x = x_context[:, -1:, :].expand(-1, fx.shape[1], -1)
        corr_input = torch.cat(
            [
                fx,
                last_x,
                torch.sqrt(gx.clamp_min(EPS)),
            ],
            dim=-1,
        )
        raw_delta = self.net(corr_input.transpose(1, 2)).transpose(1, 2)
        delta = self.max_scale * torch.sqrt(gx.clamp_min(EPS)) * torch.tanh(raw_delta)
        return fx + delta, delta
