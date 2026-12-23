"""BiLSTM v2: a dual-path BiLSTM that predicts a complex mask for the STFT."""

import torch
from torch import nn

N_FFT, HOP = 512, 256


def window(device=None):
    return torch.hann_window(N_FFT, device=device).sqrt()


def stft(y):
    return torch.stft(y, N_FFT, HOP, window=window(y.device), return_complex=True)


def istft(spec, length):
    return torch.istft(spec, N_FFT, HOP, window=window(spec.device), length=length)


class DualPath(nn.Module):
    """One BiLSTM along frequency, then one along time."""

    def __init__(self, channels, freq_hidden, time_hidden):
        super().__init__()
        self.freq = nn.LSTM(channels, freq_hidden, batch_first=True, bidirectional=True)
        self.freq_out = nn.Linear(2 * freq_hidden, channels)
        self.freq_norm = nn.LayerNorm(channels)
        self.time = nn.LSTM(channels, time_hidden, batch_first=True, bidirectional=True)
        self.time_out = nn.Linear(2 * time_hidden, channels)
        self.time_norm = nn.LayerNorm(channels)

    def forward(self, x):   # (batch, time, freq, channels)
        b, t, f, c = x.shape
        y = self.freq(x.reshape(-1, f, c))[0]
        x = self.freq_norm(x + self.freq_out(y).reshape(b, -1, f, c))
        y = self.time(x.transpose(1, 2).reshape(b * f, -1, c))[0]
        return self.time_norm(x + self.time_out(y).reshape(b, f, -1, c).transpose(1, 2))


class Enhancer(nn.Module):
    """
    Input and output are (batch, time, 257, 2): the real and imaginary parts of
    the noisy STFT, and of the mask it should be multiplied with.
    """

    def __init__(self, channels=64, freq_hidden=48, time_hidden=128, blocks=2):
        super().__init__()

        def down(i, o):
            return nn.Sequential(nn.Conv2d(i, o, (3, 5), (1, 2), (1, 2)), nn.BatchNorm2d(o), nn.PReLU(o))

        def up(i, o):
            return nn.Sequential(nn.ConvTranspose2d(i, o, (3, 5), (1, 2), (1, 2)), nn.BatchNorm2d(o), nn.PReLU(o))

        # 257 -> 129 -> 65 -> 33 frequency bands
        self.down = nn.ModuleList([down(3, 24), down(24, 48), down(48, channels)])
        self.blocks = nn.ModuleList(DualPath(channels, freq_hidden, time_hidden) for _ in range(blocks))
        self.up = nn.ModuleList([
            up(2 * channels, 48), up(2 * 48, 24),
            nn.ConvTranspose2d(2 * 24, 2, (3, 5), (1, 2), (1, 2)),
        ])

    def forward(self, spec):
        power = spec.square().sum(-1, keepdim=True) + 1e-8
        # Compress the magnitude to |X|^0.3 so quiet sounds are visible.
        x = torch.cat([spec * power ** -0.35, power ** 0.15], -1).permute(0, 3, 1, 2)
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
        x = x.permute(0, 2, 3, 1)
        for block in self.blocks:
            x = block(x)
        x = x.permute(0, 3, 1, 2)
        for layer in self.up:
            x = layer(torch.cat([x, skips.pop()], 1))
        return 2 * torch.tanh(x).permute(0, 2, 3, 1)


def enhance(model, y):
    """Enhance waveforms (batch, samples) that are already at the model's level."""
    spec = stft(y)
    mask = torch.view_as_complex(model(torch.view_as_real(spec.transpose(1, 2))).contiguous())
    return istft(spec * mask.transpose(1, 2), y.shape[-1])
