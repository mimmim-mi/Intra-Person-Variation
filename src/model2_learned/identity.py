from torch import nn


class IdentityEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128))
