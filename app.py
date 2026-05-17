import cv2
import cvzone
import time
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

classNames = model.names

prev_frame_time = 0
new_frame_time = 0

CONF_THRESHOLD = 0.5

while True:
    success, img = cap.read()
    if not success:
        print("Failed to grab frame.")
        break

    results = model.track(img, persist=True, stream=True, verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue

            cls = int(box.cls[0])
            currentClass = classNames[cls]

            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1

            track_id = int(box.id[0]) if box.id is not None else 0

            color_id = hash(str(track_id)) % 3
            if color_id == 0:
                box_color = (0, 255, 0)
                text_color = (0, 0, 0)
            elif color_id == 1:
                box_color = (255, 0, 255)
                text_color = (255, 255, 255)
            else:
                box_color = (0, 255, 255)
                text_color = (0, 0, 0)

            cvzone.cornerRect(
                img, 
                (x1, y1, w, h), 
                l=20, rt=2, t=4, 
                colorR=box_color, 
                colorC=box_color
            )

            display_text = f"ID: {track_id} | {currentClass} {round(conf * 100)}%"
            cvzone.putTextRect(
                img, 
                display_text, 
                (max(0, x1), max(35, y1 - 10)), 
                scale=0.8, 
                thickness=1,
                colorR=box_color,
                colorT=text_color,
                offset=6,
                border=1,
                colorB=box_color
            )

    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time)
    prev_frame_time = new_frame_time
    
    cv2.putText(
        img, 
        f"FPS: {int(fps)}", 
        (20, 50), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        1, 
        (0, 255, 0), 
        2, 
        cv2.LINE_AA
    )

    cv2.imshow("Advanced AI Object Analytics", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()