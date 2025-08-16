import cv2
import mediapipe as mp
import numpy as np
import os
from utils.preprocess import preprocess_landmarks

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands = 1, min_detection_confidence = 0.7)

# Initialize lists to store data
landmarks_list = []
labels_list = []

# Define gesture labels
gesture_labels = {
    'Fist' : 0,
    'Pointing Up' : 1,
    'Victory' : 2
}

# Path to the dataset
dataset_path = 'C:/Users/Admin/Downloads/Gesture Recognition System/dataset'

# Process each image in the dataset
for gesture_name in os.listdir(dataset_path):
    gesture_folder = os.path.join(dataset_path, gesture_name)
    for image_name in os.listdir(gesture_folder):
        image_path = os.path.join(gesture_folder, image_name)

        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            continue

        # Convert the BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process the image with MediaPipe Hands
        results = hands.process(rgb_image)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract landmarks
                landmarks = preprocess_landmarks(hand_landmarks.landmark)
                landmarks_list.append(landmarks)
                labels_list.append(gesture_labels[gesture_name]) # assigning correct labels

# Save the dataset
np.save('data/hand_landmarks.npy', np.array(landmarks_list))
np.save('data/gesture_labels.npy', np.array(labels_list))

print("Dataset adaptation complete. Landmarks and labels saved.")

