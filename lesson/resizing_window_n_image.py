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
    cv2.moveWindow('nano', 700,0)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    frameSmall = cv2.resize(frame, (320,240))
    graySmall = cv2.resize(gray, (320,240))

    cv2.moveWindow('BW', 0, 265)
    cv2.moveWindow('nanoSmall', 0,0)

    cv2.imshow('BW', graySmall)
    cv2.imshow('nanoSmall', frameSmall)

    cv2.moveWindow('BW2',385,265)
    cv2.moveWindow('nanoCam2', 385,0)
    
    cv2.imshow('BW2', graySmall)
    cv2.imshow('nanoCam2',frameSmall)
    if cv2.waitKey(1) == ord('q'):
        break
cam.release()
cv2.destroyAllWindows()