# Task 2.3 — Optical Flow, Collision Prediction & Feature Mapping

Sparse **Lucas–Kanade optical flow** implemented from scratch (without `cv2.calcOpticalFlowPyrLK`), tracking two moving subjects, plotting their trajectories with predicted collision point, and visualizing feature correspondences between two frames/images.

## Folder Structure
```text
task2_Optical_Flow/
├── inputs/                          # Source video / frames (if large, keep git-ignored)
├── outputs/
│   ├── lk_demo.mp4                  # Tracked features & optical flow vectors overlay
│   ├── trajectories_collision.png   # Subject trajectories + predicted collision point
│   └── feature_matches.png          # Feature correspondences between two images
├── lucas_kanade.py                  # From-scratch Lucas-Kanade & collision prediction
└── feature_matching.py              # Feature detection & matching visualization
