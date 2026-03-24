import cv2

camara = cv2.VideoCapture(0)

while True:
    ret, frame = camara.read()

    if not ret:
        break

    cv2.imshow("Camara funcionando", frame)

    if cv2.waitKey(1) == 27:  # tecla ESC
        break

camara.release()
cv2.destroyAllWindows()