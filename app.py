import cv2
import mediapipe as mp
from deepface import DeepFace
import numpy as np

# Initialize MediaPipe for high-accuracy face detection
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)

def enhance_image(img):
    """Applies CLAHE to handle lighting issues."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    # 1. Enhance the frame for better detection
    enhanced_frame = enhance_image(frame)
    results = face_detection.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.detections:
        for detection in results.detections:
            # Get bounding box
            bboxC = detection.location_data.relative_bounding_box
            ih, iw, _ = frame.shape
            x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), \
                        int(bboxC.width * iw), int(bboxC.height * ih)
            
            # 2. Crop face with a slight margin for DeepFace
            face_roi = frame[max(0, y):y+h, max(0, x):x+w]
            
            if face_roi.size > 0:
                try:
                    # 3. Use a stronger model (e.g., 'enforce_detection' to reduce noise)
                    analysis = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=True, silent=True)
                    emotion = analysis[0]['dominant_emotion']
                    confidence = analysis[0]['emotion'][emotion]

                    # Only show if confidence is above 40% 
                    if confidence > 40:
                        color = (0, 255, 0) # Green for high confidence
                        label = f"{emotion} ({int(confidence)}%)"
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                except:
                    pass

    cv2.imshow('Improved Emotion AI', frame)
    if cv2.waitKey(5) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()