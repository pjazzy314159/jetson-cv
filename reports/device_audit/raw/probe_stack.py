import sys
print("py", sys.version.split()[0])
try:
    import cv2
    print("cv2", cv2.__version__)
except Exception as e:
    print("cv2 FAIL", str(e)[:120])
try:
    import torch
    print("torch", torch.__version__, "cuda=" + str(torch.cuda.is_available()))
except Exception as e:
    print("torch FAIL", str(e)[:120])
try:
    import numpy
    print("numpy", numpy.__version__)
except Exception as e:
    print("numpy FAIL", str(e)[:120])
