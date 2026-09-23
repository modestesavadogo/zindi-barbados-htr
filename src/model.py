"""CRNN: CNN feature extractor + BiLSTM + CTC head, for line-level HTR."""
import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, num_classes: int, img_height: int = 64, rnn_hidden: int = 256):
        super().__init__()
        # Downsamples height by 16x (64 -> 4), keeps width mostly intact (only /4 via two 2x2 pools).
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),      # H/2
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),    # H/4
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)), # H/8
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)), # H/16
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(inplace=True),
        )
        cnn_out_h = img_height // 16 - 1
        assert cnn_out_h >= 1, "img_height too small for this CNN stack"
        self.rnn = nn.LSTM(512 * cnn_out_h, rnn_hidden, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, H, W)
        feat = self.cnn(x)               # (B, C, H', W')
        b, c, h, w = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(b, w, c * h)  # (B, W', C*H')
        rnn_out, _ = self.rnn(feat)      # (B, W', 2*hidden)
        logits = self.fc(rnn_out)        # (B, W', num_classes)
        return logits.permute(1, 0, 2)   # (T, B, num_classes) for CTCLoss
