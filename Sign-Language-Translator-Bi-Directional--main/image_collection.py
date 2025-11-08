import os
import cv2
import time

DATA_DIR = './data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 27  # A-Z (26) + space (1)
dataset_size = 100

# Labels: A-Z + Space
labels = [chr(i) for i in range(ord('A'), ord('Z') + 1)] + ['space']

cap = cv2.VideoCapture(0)  # Use your camera index here

for j in range(number_of_classes):
    label = labels[j]
    class_path = os.path.join(DATA_DIR, label)
    if not os.path.exists(class_path):
        os.makedirs(class_path)

    print(f'\n📷 Ready to collect data for class "{label}"')
    print('👉 Position your hand and press "Q" to start capturing...')

    # Wait for user to press 'q' to start capturing
    while True:
        ret, frame = cap.read()
        cv2.putText(frame, f'Class: {label} - Press "Q" to start!', (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 3)
        cv2.imshow('frame', frame)
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    print(f'✅ Capturing 100 images for "{label}"...')

    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        cv2.putText(frame, f'Capturing {counter+1}/{dataset_size} for {label}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        cv2.imshow('frame', frame)
        cv2.imwrite(os.path.join(class_path, f'{counter}.jpg'), frame)
        counter += 1
        cv2.waitKey(10)

    print(f'✅ Done collecting for "{label}"! 🎉\n')
    time.sleep(1)

cap.release()
cv2.destroyAllWindows()
