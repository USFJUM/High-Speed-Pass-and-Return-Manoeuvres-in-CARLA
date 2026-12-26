# Checkpoints

Model files are not stored in git. Put them here.

| File | Content |
|---|---|
| `carla_encoder.pt` | camera and ego-history encoder |
| `carla_dqn.pt` | goal Double DQN |
| `bezier_dqn.pt` | curve selector trained without CARLA |
| `bezier_dqn_carla.pt` | curve selector trained in CARLA (used first if present) |
| `curriculum_*.json` | saved training speed level |
