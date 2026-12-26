import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

CAM_DIM, EGO_DIM, LIDAR_DIM = 128, 64, 128
PAST, FUTURE = 16, 20          # 4 s and 5 s at 4 Hz
SCALARS, NODE_FEATURES = 6, 8


def ego_features(pos, vel, acc):
    """(16,2) arrays in the car frame (x forward, y LEFT, as in Waymo) -> (96,)."""
    pos = np.asarray(pos, np.float32)
    pos = pos - pos[-1]
    return np.concatenate([pos / 50, np.asarray(vel, np.float32) / 30,
                           np.asarray(acc, np.float32) / 5], axis=1).astype(np.float32).ravel()


def conv_stack(channels_in, out):
    layers, c = [], channels_in
    for n in (24, 48, 96, 128):
        layers += [nn.Conv2d(c, n, 3, stride=2, padding=1), nn.GroupNorm(8, n), nn.SiLU()]
        c = n
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(),
                         nn.Linear(c * 6, out), nn.SiLU())


class Encoder(nn.Module):
    """ResNet-18 camera + ego history. Pretrained on Waymo, frozen during CARLA training.

    The network predicts a correction to the constant-velocity path, so an
    untrained model already starts at the constant-velocity error.
    """

    def __init__(self):
        super().__init__()
        net = resnet18(weights=None)
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        self.neck = nn.Sequential(nn.Conv2d(512, 64, 1), nn.SiLU(),
                                  nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(64 * 15, CAM_DIM), nn.SiLU())
        self.ego = nn.Sequential(nn.Linear(PAST * 6 + 4, 128), nn.SiLU(), nn.Dropout(0.1),
                                 nn.Linear(128, EGO_DIM), nn.SiLU())
        self.trajectory = nn.Sequential(nn.Linear(CAM_DIM + EGO_DIM, 256), nn.SiLU(),
                                        nn.Dropout(0.2), nn.Linear(256, FUTURE * 2))
        nn.init.zeros_(self.trajectory[-1].weight)
        nn.init.zeros_(self.trajectory[-1].bias)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("times", torch.arange(1, FUTURE + 1).view(1, FUTURE, 1) / 4)

    def load_imagenet(self):
        """Copy ImageNet weights into the backbone (downloads them once)."""
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.load_state_dict(nn.Sequential(*list(net.children())[:-2]).state_dict())

    def train(self, mode=True):
        super().train(mode)
        for m in self.backbone.modules():     # keep the ImageNet BatchNorm statistics
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, image, history, intent):
        """image: (B,3,H,W) floats 0..1, or None when the camera is switched off."""
        onehot = nn.functional.one_hot(intent, 4).float()
        noisy = history + 0.005 * torch.randn_like(history) if self.training else history
        e = self.ego(torch.cat([noisy, onehot], 1))
        c = (self.neck(self.backbone((image - self.mean) / self.std)) if image is not None
             else e.new_zeros(e.shape[0], CAM_DIM))
        emb = torch.cat([c, e], 1)
        velocity = history[:, -4:-2] * 30                       # latest vx, vy in m/s
        correction = self.trajectory(emb).view(-1, FUTURE, 2) * 10
        return emb, velocity[:, None, :] * self.times + correction


class QNetwork(nn.Module):
    """One shared scorer Q(state, node): picks the target AND guides A*."""

    def __init__(self):
        super().__init__()
        self.lidar = conv_stack(2, LIDAR_DIM)
        self.fuse = nn.Sequential(
            nn.Linear(CAM_DIM + EGO_DIM + LIDAR_DIM + SCALARS, 128), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(128 + NODE_FEATURES, 128), nn.SiLU(),
                                  nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, emb, bev, scalars, nodes):
        z = self.fuse(torch.cat([emb, self.lidar(bev), scalars], 1))
        z = z[:, None, :].expand(-1, nodes.shape[1], -1)
        return self.head(torch.cat([z, nodes], 2))[..., 0]
