# CIFAR-10 CNN & Grad-CAM

PyTorch CNN (`AdvancedCNN`) on **CIFAR-10** with data augmentation, confusion matrix, and Grad-CAM heatmaps.

- **Best Val Accuracy:** 84.11% (Epoch 30, NVIDIA T4 GPU)
- **Setup:** 3 conv blocks + dynamic `fc1`, Adam (`lr=1e-3`), `ReduceLROnPlateau`, batch size 128
- **Outputs:** `best_model.pth`, `training_history.json`, loss/accuracy curves, confusion matrix, Grad-CAM overlays

## Run
Run the notebook cells in order (GPU recommended). Note: run one forward pass before loading `best_model.pth` in a fresh session since `fc1` is initialized dynamically.
