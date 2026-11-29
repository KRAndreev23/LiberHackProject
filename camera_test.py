
import cv2


class Camera:

    def __init__(self):
        self.camera = None

    def start(self):

        #activated the camera; 0 is the default camera index
        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():
            raise RuntimeError("Could not access the camera.")

        print("Camera successfully connected!")

    def read(self):
        return self.camera.read()

    def stop(self):

        if self.camera is not None:
            self.camera.release()

        cv2.destroyAllWindows()
