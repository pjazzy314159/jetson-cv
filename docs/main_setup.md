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

----
After the torchwheel, following up steps: 
## Checkpoint 1
- Making checkpoint, install when installing YOLO dependency will crash environment so we can revert.

```bash
cd ~/Projects/thesis

uv pip freeze > requirements-jetson-yolo-base.txt
cat requirements-jetson-yolo-base.txt
```

- Save metadata hardware/software:
```bash
{
    echo "=== Jetson ==="
    cat /etc/nv_tegra_release
    echo
    echo "=== Python ==="
    python --version
    echo
    echo "=== Torch ==="
    python -c "import torch; print(torch.__version__); print(torch.version.cuda)"
    echo
    echo "=== TorchVision ==="
    python -c "import torchvision; print(torchvision.__version__)"
    echo
    echo "=== CUDA ==="
    /usr/local/cuda-10.2/bin/nvcc --version
} | tee docs/jetson-yolo-base.txt
```

## Test with install YOLOv8
- Using version 8.0.20 for stableness (8.0.0 - 8.0.26) to compatible with torch>=1.7.0 because after 8.0.26, it supports with torch >=1.8.0
```bash
uv pip install "ultralytics==8.0.20" --no-deps
```

- Install dependencies, but first, build opencv 4.5.5 SEPARATELY from the uv add opencv==4.5.5 because I have a bunch of time - why not? 

```bash
sudo apt update
sudo apt install -y \
    build-essential \
    pkg-config \
    libgtk-3-dev \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libopenexr-dev \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libgstreamer-plugins-good1.0-dev \
    gstreamer1.0-tools \
    libeigen3-dev
```

If in the end of the output is like:
// E: Unable to correct problems, you have held broken packages.
which means you have to run these first or downgrade all of the above's package but I would prefer this
-> Download opencv 4.5.5 and customize it - based on the idea that [they](https://forums.developer.nvidia.com/t/error-compiling-for-opencv4-5-5-with-cuda-acceleration-on-jetsonnano-cudavideocodec-av1-was-not-declared/200496?utm_source=chatgpt.com) have. 4.5.5 is absolutely better than 4.1.1 that the Jetson already got (at least from my Jetson) 
```bash
wget -O opencv-4.5.5.tar.gz \
  https://github.com/opencv/opencv/archive/4.5.5.tar.gz

tar -xzf opencv-4.5.5.tar.gz

mv opencv-4.5.5 opencv-4.5.5-src
```

- Get the right path of venv then hoping that everything point into .venv-yolo ỏ uv-managed Python 3.8
```bash
cd ~/Projects/thesis/opencv-4.5.5-src

PYTHON_EXEC=$(realpath ../.venv-yolo/bin/python)

PYTHON_INCLUDE=$(python -c \
'import sysconfig; print(sysconfig.get_paths()["include"])')

PYTHON_SITE=$(python -c \
'import site; print(site.getsitepackages()[0])')

NUMPY_INCLUDE=$(python -c \
'import numpy; print(numpy.get_include())')

echo "Python:  $PYTHON_EXEC"
echo "Include: $PYTHON_INCLUDE"
echo "Site:    $PYTHON_SITE"
echo "NumPy:   $NUMPY_INCLUDE"
```

- Create build directory
```bash
mkdir -p build
cd build
```

- Run with CMake config
```bash
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/Projects/thesis/.venv-yolo" \
  -DWITH_CUDA=ON \
  -DWITH_CUDNN=ON \
  -DWITH_CUBLAS=ON \
  -DCUDA_ARCH_BIN=5.3 \
  -DCUDA_ARCH_PTX="" \
  -DENABLE_FAST_MATH=ON \
  -DCUDA_FAST_MATH=ON \
  -DWITH_GSTREAMER=ON \
  -DWITH_LIBV4L=ON \
  -DWITH_FFMPEG=OFF \
  -DBUILD_opencv_python2=OFF \
  -DBUILD_opencv_python3=ON \
  -DPYTHON3_EXECUTABLE="$PYTHON_EXEC" \
  -DPYTHON3_INCLUDE_DIR="$PYTHON_INCLUDE" \
  -DPYTHON3_NUMPY_INCLUDE_DIRS="$NUMPY_INCLUDE" \
  -DPYTHON3_PACKAGES_PATH="$PYTHON_SITE" \
  -DBUILD_TESTS=OFF \
  -DBUILD_PERF_TESTS=OFF \
  -DBUILD_EXAMPLES=OFF \
  -DBUILD_DOCS=OFF \
  -DBUILD_opencv_apps=OFF \
  -DBUILD_opencv_java=OFF \
  -DBUILD_opencv_js=OFF \
  -DBUILD_opencv_ts=OFF \
  -DWITH_GTK=OFF \
  -DWITH_QT=OFF \
  -DWITH_OPENEXR=OFF \
  -DWITH_TIFF=OFF \
  -DWITH_WEBP=OFF \
  -DWITH_OPENJPEG=OFF \
  -DOPENCV_GENERATE_PKGCONFIG=ON
```

The reason why we use this config: 
* CUDA 10.2, CUDA_ARCH_BIN = 5.3, cuDNN, cuBLAS are suitable for Tegra X1, this is the recipe for Jetson Nano with opencv 4.5.5 [source-trust-me-bro](https://github.com/opencv/opencv/issues/21419?utm_source=chatgpt.com) and [this-too](https://gist.github.com/bedilbek/83b4e6e888b9c34a2213037ea43c0b5d?utm_source=chatgpt.com)

- If there is any bugs, Im not responsible for that, but here I got:
// Output
```bash
...
ModuleNotFoundError: No module named 'numpy'
...
--   No package 'libdc1394-2' found
CUDA: OpenCV require enabled 'cudev' module from 'opencv_contrib'
repository: https://github.com/opencv/opencv_contrib
```

- Fix: download opencv_contrib at ver 4.5.5.
```bash
cd ~/Projects/thesis

wget -O opencv_contrib-4.5.5.tar.gz \
  https://github.com/opencv/opencv_contrib/archive/4.5.5.tar.gz

tar -xzf opencv_contrib-4.5.5.tar.gz

mv opencv_contrib-4.5.5 opencv_contrib-4.5.5-src
ls ~/Projects/thesis/opencv_contrib-4.5.5-src/modules/cudev
```

If it appears: CMakeLists.txt  include  src  test 
then you are fine at this stage

- Numpy issue: 
Check where does python point to
```bash
python -c "import numpy; print(numpy.__version__)"
"$PYTHON_EXEC" -c "import numpy; print(numpy.__version__)"
```
// Output
```
/home/pjazzy/Projects/thesis/.venv-yolo/bin/python
1.24.4
```

- If the output with numpy version is 1.24.4. Then continue delete the old CMake cache, CMke again with OPENCV_EXTRA_MODULES_PATH
```bash
cd ~/Projects/thesis/opencv-4.5.5-src
rm -rf build
mkdir build
cd build
```
CMAKE config

```bash
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/Projects/thesis/.venv-yolo" \
  \
  -DWITH_CUDA=ON \
  -DWITH_CUDNN=ON \
  -DWITH_CUBLAS=ON \
  -DCUDA_ARCH_BIN=5.3 \
  -DCUDA_ARCH_PTX="" \
  -DENABLE_FAST_MATH=ON \
  -DCUDA_FAST_MATH=ON \
  \
  -DWITH_GSTREAMER=ON \
  -DWITH_LIBV4L=ON \
  -DWITH_FFMPEG=OFF \
  \
  -DOPENCV_EXTRA_MODULES_PATH="$HOME/Projects/thesis/opencv_contrib-4.5.5-src/modules" \
  \
  -DBUILD_opencv_python2=OFF \
  -DBUILD_opencv_python3=ON \
  -DPYTHON3_EXECUTABLE="$PYTHON_EXEC" \
  -DPYTHON3_INCLUDE_DIR="$PYTHON_INCLUDE" \
  -DPYTHON3_NUMPY_INCLUDE_DIRS="$NUMPY_INCLUDE" \
  -DPYTHON3_PACKAGES_PATH="$PYTHON_SITE" \
  \
  -DBUILD_TESTS=OFF \
  -DBUILD_PERF_TESTS=OFF \
  -DBUILD_EXAMPLES=OFF \
  -DBUILD_DOCS=OFF \
  -DBUILD_opencv_apps=OFF \
  -DBUILD_opencv_java=OFF \
  -DBUILD_opencv_js=OFF \
  -DBUILD_opencv_ts=OFF \
  \
  -DWITH_GTK=OFF \
  -DWITH_QT=OFF \
  -DWITH_OPENEXR=OFF \
  -DWITH_TIFF=OFF \
  -DWITH_WEBP=OFF \
  -DWITH_OPENJPEG=OFF \
  \
  -DOPENCV_GENERATE_PKGCONFIG=ON
```

If you get up to the result with 
```bash
-- Configuring done
-- Generating done
-- Build files have been written to: /home/pjazzy/Projects/thesis/opencv-4.5.5-src/build
```
**GOOD**

- Then if you have extra 3-4 hour free from the jetson/pc/laptop, run below because you have to wait for so long
```bash
make -j1
```

### Important: OpenCV CMake cache issue with Python 3

If CMake shows:

```text
--   Python 3:
--     Interpreter: .../.venv-yolo/bin/python (ver 3.8.20)
--     Libraries:                   NO
```
do NOT install python3.8-dev immediately
The Python 3.8 development files from uv are already available:
```text
~/.local/share/uv/python/cpython-3.8.20-linux-aarch64-gnu/include/python3.8
~/.local/share/uv/python/cpython-3.8.20-linux-aarch64-gnu/lib/libpython3.8.so
```
Reset PYTHON3INTERP_FOUND and PYTHON3LIBS_FOUND varieables:
```bash
PYTHON_LIBRARY=$(python -c \
'import sysconfig; print(sysconfig.get_config_var("LIBDIR") + "/libpython" + sysconfig.get_python_version() + ".so")')

cmake -U PYTHON3INTERP_FOUND -U PYTHON3LIBS_FOUND ..
```

Success configuration if the output show: 
```text
......
-- Found PythonLibs: .../libpython3.8.so
......
--   Python 3:
--     Interpreter: .../.venv-yolo/bin/python (ver 3.8.20)
--     Libraries:   .../libpython3.8.so (ver 3.8.20)
--     numpy:       .../.venv-yolo/lib/python3.8/site-packages/numpy/core/include
```

- Then "make -j2" 
- If build complete:
```bash
sudo make install
```

- Checking if opencv runs at the right version: 
```bash
python3 -c "import cv2; print('OpenCV:', cv2.__version__); print('cv2:', cv2.__file__)"
```
If it shows 4.5.5 then it is good.
