"""Packet-sequence encoders for IoT device identification (arm 2).

forward(x) -> (class_logits, penultimate_feature z).  DG methods in dg.py
operate on z.  Input x: (B, seq_len, feat_dim) float32 tensor.
"""
import torch.nn as nn


class PacketCNN(nn.Module):
    def __init__(self, feat_dim=5, seq_len=128, n_classes=4, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(feat_dim, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x):
        x = x.transpose(1, 2)            # (B, feat_dim, seq_len)
        z = self.encoder(x).squeeze(-1)  # (B, 64)
        return self.classifier(z), z


class PacketLSTM(nn.Module):
    def __init__(self, feat_dim=5, hidden=64, n_classes=4):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, batch_first=True)
        self.classifier = nn.Linear(hidden, n_classes)

    def forward(self, x):
        out, (h, c) = self.lstm(x)       # x: (B, seq_len, feat_dim)
        z = h[-1]                        # (B, hidden)
        return self.classifier(z), z
