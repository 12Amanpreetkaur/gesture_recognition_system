import cv2
import mediapipe as mp
import streamlit as st
import numpy as np
from utils.preprocess import preprocess_landmarks
import pyautogui
import torch 

# Define the model
class GestureModel(torch.nn.Module):
    def __init__(self, input_size, num_classes):
        super(GestureModel, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, 256)
        self.fc2 = torch.nn.Linear(256, 128)
        self.fc3 = torch.nn.Linear(128, 64)
        self.fc4 = torch.nn.Linear(64, num_classes)
        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x
 
# Load the trained model
input_size = 63 # 21 landmarks x 3 coordinates
num_classes = 3 # Number of gestures
model = GestureModel(input_size, num_classes)
model.load_state_dict(torch.load('models/gesture_model.pth'))
model.eval()

# Define the gesture names
gesture_names = {
    0: 'Fist',
    1: 'Pointing Up',
    2: 'Victory'
}

# Device control function
def control_device(gesture_name):
    '''
    Control devices based on the detected gestures.
    :param gesture_name : Name of the detected gesture
    '''
    if gesture_name == 'Pointing Up':
        pyautogui.press('volumeup') # Increase volume
    elif gesture_name == 'Fist':
        pyautogui.hotkey('alt', 'tab') # Switch windows
    elif gesture_name == 'Victory':
        pyautogui.scroll(100) # Scroll Up
    
    # Add more gestures and controls as needed

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands = 1, min_detection_confidence = 0.7)
mp_drawing = mp.solutions.drawing_utils

# Streamlit app
def main():
    st.set_page_config(page_title="Gesture Recognition System")
    st.title("Welcome to Gesture Recognition System")
    st.write("Show your hand to the webcam to control your device using gestures.")

    # Start webcam
    cap = cv2.VideoCapture(0)
    frame_placeholder = st.empty()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.write("Failed to capture video.")
            break

        # Flip the image horizontally for a later selfie-view display
        frame = cv2.flip(frame, 1)

        # Convert the BGR image to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame with MediaPipe Hands
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw the hand landmarks on the frame
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Preprocess the landmarks for the model
                landmarks = preprocess_landmarks(hand_landmarks.landmark)
                landmarks = torch.tensor(landmarks, dtype = torch.float32).unsqueeze(0)
                
                # Predict the gesture
                with torch.no_grad():
                    outputs = model(landmarks)
                    _, predicted = torch.max(outputs, 1)
                    gesture_id = predicted.item()
                    gesture_name = gesture_names.get(gesture_id, "Unknown Gesture.")

                # Display the gesture name on the frame
                cv2.putText(frame, gesture_name, (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)

                # Control devices based on the detected gesture
                control_device(gesture_name)

        # Display the frame in the Streamlit app
        frame_placeholder.image(frame, channels="BGR")

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()            