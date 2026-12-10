import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(width)
        self.up = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)

    def forward(self, x):
        z = self.ln1(x)
        mask = torch.ones(z.shape[1], z.shape[1], dtype=torch.bool, device=z.device).triu(1)
        x = x + self.attn(z, z, z, attn_mask=mask, need_weights=False)[0]
        gate = F.gelu(self.up(self.ln2(x)))
        write = self.down(gate)
        return x + write, gate, write


class LM(nn.Module):
    def __init__(self, vocab, window, width=256, heads=4, layers=4, hidden=256):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(window, width)
        self.blocks = nn.ModuleList([Block(width, heads, hidden) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab, bias=False)
        self.output.weight = self.token.weight
        self.apply(self.initialize)

    @staticmethod
    def initialize(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        if isinstance(m, nn.MultiheadAttention):
            nn.init.normal_(m.in_proj_weight, std=0.02)
            nn.init.zeros_(m.in_proj_bias)

    def forward(self, tokens, capture=False):
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        states = {}
        for i, block in enumerate(self.blocks, 1):
            x, gate, write = block(x)
            if capture:
                states[f'gate_{i}'] = gate
                states[f'write_{i}'] = write
        logits = self.output(self.norm(x))
        return (logits, states) if capture else logits
