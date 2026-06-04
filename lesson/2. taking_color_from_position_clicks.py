import numpy as np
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

img = np.zeros((250,250,3), np.uint8)

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(x,',',y)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, str(x)+','+str(y), (x,y), font, 1, (255,0,0), 2)
        cv2.imshow('nano', frame)
    if event == cv2.EVENT_RBUTTONDOWN:
        print(f"location: {x},{y}")
        blue = frame[y,x,0]
        green = frame[y,x,1]
        red = frame[y,x,2]
        color_string = f"B:{blue} G:{green} R:{red}"
        img[:] = [blue, green, red]
        bg_color = (255-blue, 255-green, 255-red)
        font = cv2.FONT_HERSHEY_PLAIN
        cv2.putText(img, color_string, (10,20), font, 0.5, bg_color, 2)
        cv2.imshow('color', img)


while cv2.waitKey(1) != ord('q'):
    ret, frame = cam.read()
    cv2.imshow('nano', frame)
    cv2.setMouseCallback('nano', click_event)

cam.release()
cv2.destroyAllWindows()