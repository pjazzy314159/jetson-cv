## Source
- [wheel for PyTorch 1.7, Python 3.8 by Jetson Nano](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048/711)
- [Jetson Nano Pytorch Wheel files for latest Python 3.8/3.9 versions with CUDA 10.2 support](https://forums.developer.nvidia.com/t/jetson-nano-pytorch-wheel-files-for-latest-python-3-8-3-9-versions-with-cuda-10-2-support/195868)

- Experiment stack *maybe*:

Jetson Nano
├── JetPack 4.6.1
├── CUDA 10.2
├── cuDNN 8.2.1
├── TensorRT 8.0.1.6
│
└── uv .venv-yolo
    ├── Python 3.8.20
    ├── PyTorch 1.7.0a0  ← CUDA 10.2 / sm_53
    └── Ultralytics 8.0.20

- First thing first: [Download wheel](https://drive.google.com/file/d/1lMSZu_hARJDpfZuJHc64Hb3OXntlRO--/view)