"""
Gesture-Based Virtual Background
Background remove karne ke liye gestures use karein
"""

import cv2
import mediapipe as mp
import numpy as np

class GestureBackgroundRemover:
    def __init__(self):
        # MediaPipe Selfie Segmentation
        self.mp_selfie = mp.solutions.selfie_segmentation
        self.mp_hands = mp.solutions.hands
        self.selfie_segmentation = self.mp_selfie.SelfieSegmentation(model_selection=1)
        self.hands = self.mp_hands.Hands(min_detection_confidence=0.7)
        
        # Camera
        self.cap = cv2.VideoCapture(0)
        
        # Background options
        self.bg_mode = 0  # 0=blur, 1=solid color, 2=original
        self.bg_colors = [
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 0, 255),    # Red
            (255, 255, 255) # White
        ]
        self.current_color = 0
    
    def count_fingers(self, hand_landmarks):
        """Count fingers"""
        fingers = []
        
        # Thumb
        if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)
        
        # Other fingers
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        
        for tip, pip in zip(tips, pips):
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
                fingers.append(1)
            else:
                fingers.append(0)
        
        return sum(fingers)
    
    def run(self):
        print("=" * 50)
        print("Gesture-Based Virtual Background")
        print("=" * 50)
        print("\nGestures:")
        print("1 finger → Blur background")
        print("2 fingers → Solid color background")
        print("3 fingers → Change color")
        print("5 fingers → Original (no effect)")
        print("\nPress 'q' to quit")
        print("=" * 50)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process segmentation
            results_seg = self.selfie_segmentation.process(rgb_frame)
            
            # Process hands
            results_hands = self.hands.process(rgb_frame)
            
            # Check for gestures
            if results_hands.multi_hand_landmarks:
                for hand_landmarks in results_hands.multi_hand_landmarks:
                    finger_count = self.count_fingers(hand_landmarks)
                    
                    if finger_count == 1:
                        self.bg_mode = 0  # Blur
                    elif finger_count == 2:
                        self.bg_mode = 1  # Solid color
                    elif finger_count == 3:
                        self.current_color = (self.current_color + 1) % len(self.bg_colors)
                    elif finger_count == 5:
                        self.bg_mode = 2  # Original
            
            # Apply background effect
            if self.bg_mode == 2:
                # Original
                output_frame = frame
            else:
                # Create mask
                condition = np.stack((results_seg.segmentation_mask,) * 3, axis=-1) > 0.1
                
                if self.bg_mode == 0:
                    # Blur background
                    bg_image = cv2.GaussianBlur(frame, (55, 55), 0)
                else:
                    # Solid color background
                    bg_image = np.zeros(frame.shape, dtype=np.uint8)
                    bg_image[:] = self.bg_colors[self.current_color]
                
                output_frame = np.where(condition, frame, bg_image)
            
            # Display mode
            mode_text = ["BLUR", "SOLID COLOR", "ORIGINAL"][self.bg_mode]
            cv2.putText(
                output_frame,
                f"Mode: {mode_text}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            
            cv2.imshow('Gesture Virtual Background', output_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = GestureBackgroundRemover()
    app.run()
