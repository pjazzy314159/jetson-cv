import sys
print("py " + sys.version.split()[0])
try:
    import torch
    print("torch " + torch.__version__ + " cuda=" + str(torch.cuda.is_available()))
except Exception as e:
    print("torch FAIL " + str(e)[:200])
try:
    import torchvision
    print("torchvision " + torchvision.__version__)
except Exception as e:
    print("torchvision FAIL " + str(e)[:200])
try:
    import cv2
    print("cv2 " + cv2.__version__)
except Exception as e:
    print("cv2 FAIL " + str(e)[:200])
try:
    import tensorrt
    print("tensorrt " + tensorrt.__version__)
except Exception as e:
    print("tensorrt FAIL " + str(e)[:200])
try:
    import numpy
    print("numpy " + numpy.__version__)
except Exception as e:
    print("numpy FAIL " + str(e)[:200])
try:
    import ultralytics
    print("ultralytics " + ultralytics.__version__)
except Exception as e:
    print("ultralytics FAIL " + str(e)[:200])
