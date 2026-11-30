"""
predictor.py
LSTM queue predictor: given the last `history` ticks of halting-vehicle counts
on the four approaches, predicts the counts `horizon` ticks ahead.

Train it with train_predictor.py. The environment only uses it when
trained weights exist, so the agent never sees untrained (random) outputs.
"""

from collections import deque

import numpy as np
import torch
import torch.nn as nn


class LSTMNet(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=4, hidden_size=hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden, 4)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class QueuePredictor:
    def __init__(self, history=10, horizon=30, hidden=32, scale=10.0):
        self.history = history
        self.horizon = horizon
        self.hidden = hidden
        self.scale = scale  # simple fixed scaling so inputs are roughly 0-1
        self.net = LSTMNet(hidden)
        self.net.eval()
        self.buffer = deque(maxlen=history)

    # runtime use inside the environment
    def reset(self):
        self.buffer.clear()

    def push(self, queues):
        self.buffer.append(np.asarray(queues, dtype=np.float32))

    def predict(self):
        hist = list(self.buffer)
        if not hist:
            return np.zeros(4, dtype=np.float32)
        while len(hist) < self.history:  # left-pad with the oldest value
            hist.insert(0, hist[0])
        x = torch.tensor(np.stack(hist)[None] / self.scale, dtype=torch.float32)
        with torch.no_grad():
            y = self.net(x).numpy()[0] * self.scale
        return np.maximum(y, 0.0).astype(np.float32)

    # persistence
    def save(self, path, extra=None):
        torch.save({
            'state_dict': self.net.state_dict(),
            'history': self.history, 'horizon': self.horizon,
            'hidden': self.hidden, 'scale': self.scale,
            'extra': extra or {},
        }, path)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        p = cls(ckpt['history'], ckpt['horizon'], ckpt['hidden'], ckpt['scale'])
        p.net.load_state_dict(ckpt['state_dict'])
        p.net.eval()
        p.extra = ckpt.get('extra', {})
        return p
