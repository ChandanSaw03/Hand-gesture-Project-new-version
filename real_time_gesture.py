"""
Real-Time Gesture Recognition using Trained CNN
Live camera se gestures detect karo
"""

import cv2
import numpy as np
import tensorflow as tf
import pickle
import pyautogui

class RealTimeGestureRecognition:
    def __init__(self, model_path='models/gesture_cnn_model.h5', 
                 labels_path='models/gesture_labels.pkl'):
        
        # Load model
        print("Loading model...")
        self.model = tf.keras.models.load_model(model_path)
        print("✅ Model loaded")
        
        # Load labels
        with open(labels_path, 'rb') as f:
            self.class_names = pickle.load(f)
        print(f"✅ Labels loaded: {self.class_names}")
        
        # Camera
        self.cap = cv2.VideoCapture(0)
        
        # Gesture actions mapping
        self.gesture_actions = {
            'thumbs_up': self.volume_up,
            'thumbs_down': self.volume_down,
            'peace': self.screenshot,
            'palm': self.play_pause,
            'fist': self.stop_media,
            'pointing': self.mouse_control,
            'ok_sign': self.minimize_window
        }
        
        # Prediction smoothing
        self.prediction_history = []
        self.history_size = 5
        
    def preprocess_frame(self, frame):
        """Frame ko model ke liye prepare karo"""
        # Resize to 64x64
        img = cv2.resize(frame, (64, 64))
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Normalize
        img = img / 255.0
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        return img
    
    def predict_gesture(self, frame):
        """Gesture predict karo"""
        processed = self.preprocess_frame(frame)
        predictions = self.model.predict(processed, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        return self.class_names[predicted_class], confidence
    
    def smooth_prediction(self, gesture):
        """Predictions ko smooth karo"""
        self.prediction_history.append(gesture)
        
        if len(self.prediction_history) > self.history_size:
            self.prediction_history.pop(0)
        
        # Most common gesture
        from collections import Counter
        most_common = Counter(self.prediction_history).most_common(1)
        return most_common[0][0] if most_common else gesture
    
    # Action functions
    def volume_up(self):
        pyautogui.press('volumeup')
    
    def volume_down(self):
        pyautogui.press('volumedown')
    
    def screenshot(self):
        pyautogui.press('printscreen')
    
    def play_pause(self):
        pyautogui.press('playpause')
    
    def stop_media(self):
        pyautogui.press('stop')
    
    def mouse_control(self):
        pass  # Implement if needed
    
    def minimize_window(self):
        pyautogui.hotkey('win', 'down')
    
    def run(self):
        """Real-time detection chalu karo"""
        
        print("\n" + "="*60)
        print("REAL-TIME GESTURE RECOGNITION")
        print("="*60)
        print("\nGestures and Actions:")
        for gesture in self.class_names:
            print(f"  - {gesture}")
        print("\nPress 'q' to quit")
        print("="*60)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # ROI for gesture
            roi = frame[100:400, 100:400]
            
            # Predict
            gesture, confidence = self.predict_gesture(roi)
            
            # Smooth prediction
            smooth_gesture = self.smooth_prediction(gesture)
            
            # Perform action (only if confidence > 0.8)
            if confidence > 0.8 and smooth_gesture in self.gesture_actions:
                self.gesture_actions[smooth_gesture]()
            
            # Display
            cv2.rectangle(frame, (100, 100), (400, 400), (0, 255, 0), 2)
            
            # Show prediction
            cv2.putText(frame, f"Gesture: {smooth_gesture}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Confidence: {confidence*100:.1f}%", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, (0, 255, 0), 2)
            
            cv2.imshow('Gesture Recognition', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    recognizer = RealTimeGestureRecognition()
    recognizer.run()