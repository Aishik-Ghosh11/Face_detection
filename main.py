import cv2

# Use cv2.data.haarcascades to build absolute paths
face_cascade_path   = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
eye_cascade_path    = cv2.data.haarcascades + 'haarcascade_eye.xml'
smile_cascade_path  = cv2.data.haarcascades + 'haarcascade_smile.xml'
# nose_cascade_path   = cv2.data.haarcascades + 'haarcascade_nose.xml'

face_cascade  = cv2.CascadeClassifier(face_cascade_path)
eye_cascade   = cv2.CascadeClassifier(eye_cascade_path)
smile_cascade = cv2.CascadeClassifier(smile_cascade_path)
# nose_cascade = cv2.CascadeClassifier(nose_cascade_path)

# Quick sanity check on cascade loading
if face_cascade.empty():
    raise IOError(f"Failed to load face cascade at {face_cascade_path}")
if eye_cascade.empty():
    raise IOError(f"Failed to load eye cascade  at {eye_cascade_path}")
if smile_cascade.empty():
    raise IOError(f"Failed to load smile cascade at {smile_cascade_path}")
# if nose_cascade.empty():
#     raise IOError(f"Failed to load nose cascade at {nose_cascade_path}") 
def detect(gray, frame):
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        roi_gray  = gray[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]

        # Eyes
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

        # Smile
        smiles = smile_cascade.detectMultiScale(roi_gray, 1.7, 22)
        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(roi_color, (sx, sy), (sx + sw, sy + sh), (0, 0, 255), 2)

        # Nose
        # noses = nose_cascade.detectMultiScale(roi_gray, 1.3, 5)
        # for (nx, ny, nw, nh) in noses:
        #     cv2.rectangle(roi_color, (nx, ny), (nx + nw, ny + nh), (0, 255, 0), 2)
        #     cv2.putText(frame, 'Nose', (x + nx, y + ny - 10),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return frame  

video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    output = detect(gray, frame)

    cv2.imshow('Face & Nose Detection', output)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()

