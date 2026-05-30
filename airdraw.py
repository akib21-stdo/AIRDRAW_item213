import cv2
import mediapipe as mp
import numpy as np

print("Air Draw AI Start Hocche...")

# Camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open hocche na!")
    exit()

# Mediapipe
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8,
    max_num_hands=1
)

mp_draw = mp.solutions.drawing_utils

# Canvas
canvas = np.ones((480, 640, 3), dtype=np.uint8) * 255

# Previous Points
xp, yp = 0, 0

# Default Color = Deep Red
draw_color = (0, 0, 180)

# Brush Thickness
brush_thickness = 8

while True:

    success, frame = cap.read()

    if not success:
        break

    # Flip
    frame = cv2.flip(frame, 1)

    h, w, c = frame.shape

    # RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Hand Process
    result = hands.process(rgb)

    # =========================
    # MENU BAR
    # =========================

    cv2.rectangle(frame, (0, 0), (640, 70), (230, 230, 230), -1)

    # RED
    cv2.rectangle(frame, (10, 10), (60, 60), (0, 0, 255), -1)

    # BLUE
    cv2.rectangle(frame, (80, 10), (130, 60), (255, 0, 0), -1)

    # GREEN
    cv2.rectangle(frame, (150, 10), (200, 60), (0, 255, 0), -1)

    # ERASER
    cv2.rectangle(frame, (220, 10), (270, 60), (0, 0, 0), -1)

    # CLEAR
    cv2.putText(
        frame,
        "CLEAR",
        (320, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2
    )

    # =========================
    # HAND DETECTION
    # =========================

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            # Index Finger
            ix = int(hand_landmarks.landmark[8].x * w)
            iy = int(hand_landmarks.landmark[8].y * h)

            # Middle Finger
            mx = int(hand_landmarks.landmark[12].x * w)
            my = int(hand_landmarks.landmark[12].y * h)

            # Pointer
            cv2.circle(frame, (ix, iy), 10, (255, 0, 255), -1)

            # ====================================
            # DRAW ONLY WHEN INDEX UP
            # ====================================

            drawing_mode = iy < my

            # =========================
            # MENU SELECT
            # =========================

            if iy < 70:

                xp, yp = 0, 0

                # RED
                if 10 < ix < 60:
                    draw_color = (0, 0, 180)

                # BLUE
                elif 80 < ix < 130:
                    draw_color = (180, 0, 0)

                # GREEN
                elif 150 < ix < 200:
                    draw_color = (0, 180, 0)

                # ERASER
                elif 220 < ix < 270:
                    draw_color = (255, 255, 255)

                # CLEAR
                elif 320 < ix < 450:
                    canvas = np.ones(
                        (480, 640, 3),
                        dtype=np.uint8
                    ) * 255

            # =========================
            # DRAW AREA
            # =========================

            else:

                # ONLY DRAW WHEN INDEX FINGER IS UP
                if drawing_mode:

                    if xp == 0 and yp == 0:
                        xp, yp = ix, iy

                    # Smooth Line
                    cv2.line(
                        canvas,
                        (xp, yp),
                        (ix, iy),
                        draw_color,
                        brush_thickness,
                        cv2.LINE_AA
                    )

                    xp, yp = ix, iy

                else:
                    # STOP DRAW
                    xp, yp = 0, 0

            # Hand Landmark
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    else:
        xp, yp = 0, 0

    # =========================
    # MERGE
    # =========================

    final = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)

    # Show
    cv2.imshow("Air Draw AI", final)

    # Keyboard
    key = cv2.waitKey(1)

    # Quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()