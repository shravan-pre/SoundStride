import cv2

PHONE_IP_URL = "http://10.103.68.57:8080/video"

print(f"Connecting to Phone Camera Stream at {PHONE_IP_URL}...")
cap = cv2.VideoCapture(PHONE_IP_URL)

if not cap.isOpened():
    print("Error: Could not connect. Check that phone and laptop are on the same Wi-Fi!")
    exit()

print("Connected! Press 'q' on the video window to stop.")

while True:
    grabbed= cap.grab()
    if not grabbed:
        print("Failed to grab packet.")
        break
    ret, frame = cap.retrieve()
    if not ret:
        print("Failed to receive frame from phone.")
        break

    frame = cv2.resize(frame, (640, 480))

    # Crosshair in center
    h, w, _ = frame.shape
    cv2.circle(frame, (w // 2, h // 2), 5, (0, 255, 0), -1)

    cv2.imshow("SoundStride - Phone Camera Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()