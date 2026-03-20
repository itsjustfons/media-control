import cv2
import mediapipe as mp
import numpy as np
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(1)

def set_volume(vol):
    vol = int(np.clip(vol, 0, 100))
    os.system(f"osascript -e 'set volume output volume {vol}'")


while True:
    success, img = cap.read()
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    h, w, _ = img.shape
    active = False

    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[idx].classification[0].label
            wrist_y = int(hand_landmarks.landmark[0].y * h)
            #Right hand: Activation
            if hand_label == "Right":
                if wrist_y < h * 0.3:
                    active = True
                    
                if active: 
                    cv2.putText(img, "ACTIVE", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,225), 3)
                else:
                    active = False
                    cv2.putText(img, "IDLE", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,225), 3)
            print(active)
            #Left hand: Volume Control
            
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                hand_label = results.multi_handedness[idx].classification[0].label

                if hand_label == "Left" and active:
                        
                    # Thumb tip = 4
                    # Index tip = 8
                    x1 = int(hand_landmarks.landmark[4].x * w)
                    y1 = int(hand_landmarks.landmark[4].y * h)
                    x2 = int(hand_landmarks.landmark[8].x * w) 
                    y2 = int(hand_landmarks.landmark[8].y * h)

                    distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

                    # Map distance to volume range
                    volume = np.interp(distance, [30, 200], [0, 100])
                    set_volume(volume)

                    # Draw
                    cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
                    cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
                    cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

    cv2.imshow("Volume Control", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()