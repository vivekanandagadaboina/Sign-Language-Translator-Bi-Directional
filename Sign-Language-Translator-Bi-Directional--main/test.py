import pickle
import mediapipe as mp
import numpy as np
import time
import pyttsx3
import speech_recognition as sr
import cv2

# Load the gesture recognition model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# Setup webcam
cap = cv2.VideoCapture(0)

# Setup MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# Setup text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # speech rate

# Setup speech recognizer
recognizer = sr.Recognizer()
mic = sr.Microphone()

# Variables for gesture detection and sentence building
sentence = ''
current_gesture = None
last_gesture_time = 0
gesture_hold_time = 4  # seconds to hold gesture steady
last_added_time = 0

while True:
    data_aux = []
    x_, y_ = [], []

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    gesture_detected = False
    current_time = time.time()

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Extract normalized landmark positions
        for lm in hand_landmarks.landmark:
            x_.append(lm.x)
            y_.append(lm.y)

        for lm in hand_landmarks.landmark:
            data_aux.append(lm.x - min(x_))
            data_aux.append(lm.y - min(y_))

        # Bounding box coordinates for display
        x1 = int(min(x_) * W) - 10
        y1 = int(min(y_) * H) - 10
        x2 = int(max(x_) * W) + 10
        y2 = int(max(y_) * H) + 10

        # Predict gesture using trained model
        prediction = model.predict([np.asarray(data_aux)])
        predicted_char = str(prediction[0])

        # Map "space" label to actual space character
        if predicted_char.lower() == 'space':
            predicted_char = ' '

        gesture_detected = True

        # Draw bounding box and predicted character on frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
        display_char = 'SPACE' if predicted_char == ' ' else predicted_char
        cv2.putText(frame, display_char, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)

        # Gesture holding logic: must hold the same gesture for 4 seconds
        if predicted_char != current_gesture:
            current_gesture = predicted_char
            last_gesture_time = current_time
        elif current_time - last_gesture_time > gesture_hold_time:
            if current_time - last_added_time > 0.5:  # small cooldown between additions
                # Add character to sentence
                sentence += predicted_char
                last_added_time = current_time
                last_gesture_time = current_time  # reset hold timer after adding

    # Display the full accumulated sentence
    cv2.putText(frame, f"Sentence: {sentence}", (10, H - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    # Display instructions
    cv2.putText(frame, "Press 's' for Speech-to-Text, 'r' to Read sentence, 'c' to Clear, 'q' to Quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow('Hand Gesture Recognition', frame)

    key = cv2.waitKey(1) & 0xFF  # safer key read

    if key == ord('s'):
        # Speech-to-text (microphone listening)
        try:
            with mic as source:
                print("🎙️ Listening...")
                recognizer.adjust_for_ambient_noise(source)
                audio = recognizer.listen(source, timeout=5)
            recognized_text = recognizer.recognize_google(audio)
            print(f"🗣️ You said: {recognized_text}")
            engine.say(recognized_text)
            engine.runAndWait()
        except Exception:
            print("⚠️ Could not recognize speech. Please try again.")

    elif key == ord('r'):
        # Read aloud the current gesture sentence
        if sentence.strip():  # only if sentence is not empty
            print(f"🔊 Reading sentence: {sentence}")
            engine.say(sentence)
            engine.runAndWait()
        else:
            print("⚠️ No sentence to read.")

    elif key == ord('c'):
        # Clear the gesture sentence
        sentence = ''
        current_gesture = None

    elif key == ord('q'):
        # Quit the program
        break

cap.release()
cv2.destroyAllWindows()
