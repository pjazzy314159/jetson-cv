## Source
- [wheel for PyTorch 1.7, Python 3.8 by Jetson Nano](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048/711)
- [Jetson Nano Pytorch Wheel files for latest Python 3.8/3.9 versions with CUDA 10.2 support](https://forums.developer.nvidia.com/t/jetson-nano-pytorch-wheel-files-for-latest-python-3-8-3-9-versions-with-cuda-10-2-support/195868)

- Experiment stack *maybe*:

Jetson Nano A02
│
├── JetPack / L4T 32.6.1
├── CUDA 10.2
├── cuDNN 8.2.1
├── TensorRT 8.0.1.6
│
├── System Python 3.6.9
│   └── PyTorch 1.10.0          [NVIDIA]
│
└── .venv-yolo
    └── Python 3.8.20
        └── PyTorch 1.7.0a0
            ├── CUDA 10.2
            ├── cuDNN 8.2.1
            └── sm_53             ← Tegra X1

- First thing first: [Download wheel](https://drive.google.com/file/d/1lMSZu_hARJDpfZuJHc64Hb3OXntlRO--/view) or
```bash 
cd ~/Downloads

wget -O torch-1.7.0a0-cp38-cp38-linux_aarch64.whl \
  https://github.com/pjazzy314159/thesis/releases/download/torch-wheel/torch-1.7.0a0-cp38-cp38-linux_aarch64.whl
  ```

Then install 
```bash
cd ~/Projects/thesis
source .venv-yolo/bin/activate

uv pip install ~/Downloads/torch-1.7.0a0-cp38-cp38-linux_aarch64.whl
```

After install, test:
```
python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

python -c "import torch; x=torch.randn(1024,1024,device='cuda'); y=x@x; torch.cuda.synchronize(); print('CUDA matmul OK:', y.shape, y.device)"
```

Python 3.8.20                 ✅
ARM64                         ✅
PyTorch 1.7.0a0+cdf93b0       ✅
CUDA 10.2                     ✅
Tegra X1 / sm_53              ✅
GPU available                 ✅
Actual CUDA kernel execution  ✅
1024×1024 GPU matmul          ✅

## Test environment 
- Test if this PyTorch build is complied with which
```bash
python -c "import torch; print(torch.__config__.show())"
```
// Output //
// PyTorch built with:
//  - GCC 7.5
//   - C++ Version: 201402
//  - OpenMP 201511 (a.k.a. OpenMP 4.5)
//  - NNPACK is enabled
//  - CPU capability usage: NO AVX
//  - CUDA Runtime 10.2
//  - NVCC architecture flags: -gencode;arch=compute_53,code=sm_53
//  - CuDNN 8.2.1
//    - Built with CuDNN 8.0
//  - Build settings: BLAS=MKL, BUILD_TYPE=Release, CXX_FLAGS= -Wno-deprecated -fvisibility-inlines-hidden -DUSE_PTHREADPOOL -fopenmp -DNDEBUG -DUSE_QNNPACK -DUSE_PYTORCH_QNNPACK -DUSE_XNNPACK -DUSE_VULKAN_WRAPPER -O2 -fPIC -Wno-narrowing -Wall -Wextra -Werror=return-type -Wno-missing-field-initializers -Wno-type-limits -Wno-array-bounds -Wno-unknown-pragmas -Wno-sign-compare -Wno-unused-parameter -Wno-unused-variable -Wno-unused-function -Wno-unused-result -Wno-unused-local-typedefs -Wno-strict-overflow -Wno-strict-aliasing -Wno-error=deprecated-declarations -Wno-stringop-overflow -Wno-psabi -Wno-error=pedantic -Wno-error=redundant-decls -Wno-error=old-style-cast -fdiagnostics-color=always -faligned-new -Wno-unused-but-set-variable -Wno-maybe-uninitialized -fno-math-errno -fno-trapping-math -Werror=format -DMISSING_ARM_VST1 -DMISSING_ARM_VLD1 -Wno-stringop-overflow, FORCE_FALLBACK_CUDA_MPI=1, USE_CUDA=ON, USE_EIGEN_FOR_BLAS=ON, USE_EXCEPTION_PTR=1, USE_GFLAGS=OFF, USE_GLOG=OFF, USE_MKL=OFF, USE_MKLDNN=OFF, USE_MPI=ON, USE_NCCL=ON, USE_NNPACK=ON, USE_OPENMP=ON, 


``` bash
python -c "import torch; print(torch.backends.cudnn.version()); print(torch.cuda.get_device_capability())"
```
// Output //
// 8201
// (5, 3) -> This is Maxwell GM20B / Tegra X1

## Install torchvision wheel
- On [NVIDIA forum](https://forums.developer.nvidia.com/t/the-instruction-of-installing-pytorch-and-torchvision-by-python3-8-on-ubuntu-20-04-on-jetson-device/169211?utm_source=chatgpt.com), there is recipe for this setup already: torch 1.7 + torchvision 0.8.1-rc2 + CUDA 10.2
```bash 
sudo apt update
sudo apt install -y libjpeg-dev zlib1g-dev
```
- Then clone repo

```bash
git clone --branch v0.8.1-rc1 --depth 1 https://github.com/pytorch/vision.git torchvision-src
```

- Checking if the tag is v0.8.1
```bash
cd torchvision-src
git describe --tags
```

- Before build, checking setup metadata of source because torchvision 0.8.1 need to match API with PyTorch 1.7.0a0 - which is fine.
```bash
export PYTORCH_VERSION=1.7.0a0
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

nvcc --version
```

- The source is missing setuptools, so lets install and check
```bash 
uv pip install "setuptools<60" wheel
python -c "import setuptools, wheel; print('setuptools:', setuptools.__version__); print('wheel:', wheel.__version__)"
```

- When setup bdist_wheel, I recognized `FFmpeg found: True` - this causes to instal but not fully, so it is better to migrate this file to a temp file, then move it back. Also, I have to uninstall bdist and install it again

```bash
rm -rf build dist
export FORCE_CUDA=1
export TORCHVISION_USE_FFMPEG=0

sudo mv /usr/bin/ffmpeg /usr/bin/ffmpeg.disabled
```

- FFmpeg should turn to False by running build bdist
```bash
python setup.py bdist_wheel
```

- If build wheel is completed, install it in the env
```bash
uv pip install dist/torchvision-0.8.0a0+45f960c-cp38-cp38-linux_aarch64.whl
```

- Dont forget to move the ffmpeg back to the original
```bash
sudo mv /usr/bin/ffmpeg.disabled /usr/bin/ffmpeg
```

- Testing.
``` bash
cd ~/Projects/thesis

python -c "import torchvision; print('TorchVision:', torchvision.__version__)"
python - <<'PY'
import torch
import torchvision

print("Torch:", torch.__version__)
print("TorchVision:", torchvision.__version__)
print("CUDA:", torch.cuda.is_available())

boxes = torch.tensor([
    [0., 0., 100., 100.],
    [10., 10., 90., 90.],
    [200., 200., 300., 300.]
], device="cuda")

scores = torch.tensor([0.95, 0.80, 0.90], device="cuda")

keep = torchvision.ops.nms(boxes, scores, 0.5)

print("NMS:", keep)
print("Device:", keep.device)
```