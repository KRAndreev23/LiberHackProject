import cv2

# Opens the default camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not access the camera.")
    exit()

print("Camera successfully connected!")

while True:
    success, frame = camera.read()

    if not success:
        print("Failed to capture image.")
        break

    cv2.imshow("Webcam Test", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()