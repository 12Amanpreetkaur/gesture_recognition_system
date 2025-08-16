import numpy as np

def preprocess_landmarks(landmarks):
    '''
    Convert MediaPipe landmarks to a flat array
    :param landmarks : MediaPipe hand landmarks
    :return : Flattened array of shape(63,)
    '''
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks]).flatten()
