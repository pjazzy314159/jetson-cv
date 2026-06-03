import cv2

sensor_id = 0
dispW = 960
dispH = 720
flip = 0
capW = 1280
capH = 720
framerate = 30
camSet = f"nvarguscamerasrc sensor-id={sensor_id} ! \
        video/x-raw(memory:NVMM), width={capW}, height={capH}, framerate={framerate}/1 ! \
        nvvidconv flip-method={flip} ! \
        video/x-raw, width={dispW}, height={dispH}, format=BGRx ! \
        videoconvert ! video/x-raw, format=BGR ! appsink drop=1"
cam = cv2.VideoCapture(camSet)

while True:
    ret, frame = cam.read()
    cv2.imshow('nano', frame)
    if cv2.waitKey(1) == ord('q'):
        break
cam.release()
cv2.destroyAllWindows()