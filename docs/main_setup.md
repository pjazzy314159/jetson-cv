## Overview Software stack
Jetson Nano A02
├── L4T             32.6.1
├── CUDA            10.2.300
├── cuDNN           8.2.1
├── TensorRT        8.0.1 ()
├── PyTorch         1.10.0
├── Python          3.6.9
├── cv2             4.1.
└── GPU             NVIDIA Tegra X1


```ssh
pjazzy@mattng:~$ /usr/local/cuda-10.2/bin/nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2021 NVIDIA Corporation
Built on Sun_Feb_28_22:34:44_PST_2021
Cuda compilation tools, release 10.2, V10.2.300
Build cuda_10.2_r440.TC440_70.29663091_0
```
## System
- CSI Camera: Sony IMX219
- Network:
    * Tailscale
    * Jetson -> Laptop
- Camera pipeline:
    * CSI -> GStreamer -> OpenCV
    * Flask streaming
----
### Taking notes
- Everything has been setup already, the environment is compatible for the device either the framework, cuda version.
- The above frameworks are based before adding any.

### Setting up
- Download Python 3.8.20
```cmd
uv python install 3.8.20
uv python list
```

- Create environment
```cmd
cd Projects/thesis
uv venv --python 3.8.20 .venv-yolo
```

- Output should be:
```
Using CPython 3.8.20
Creating virtual environment at: .venv-yolo
Activate with: source .venv-yolo/bin/activate
```

- Activating environment:
```cmd
source .venv-yolo/bin/activate
```

## Issue facing
- **uv** resolves with **torch==2.4.1** for Python 3.8/aarch64. This one is for PyPI resolution, not Jetson/CUDA 10.2

- Solution
    * Path 1: Python 3.8 + build PyTorch from source (LOL)
        * Python 3.8 -> PyTorch 1.10.x -> CUDA 10.2 -> Tegra X1 -> YOLOv8
        * A guy on the community built this aready and he said that this was a pain: super long compile, need patch/ build dependencies and need to guarantee **sm_53**

    * Path 2: Python 3.6 + PyTorch 1.10, but use YOLOv8 old version
        * NVIDIA has the source for it: [torch-1.10.0-cp36-cp36m-linux_aarch64.whl](https://forums.developer.nvidia.com/t/pytorch-for-jetson-nano-version-1-4-0-now-available/72048/?utm_source=chatgpt.com)
        * YOLOv8 official package requires Python >= 3.8 in every release.

- Path 1: docs/path1.md
- Path 2: docs/path2.md
- If I successed in path1, there would be no path 2 