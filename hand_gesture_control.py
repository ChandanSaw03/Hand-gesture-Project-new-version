"""
Hand Gesture Recognition System
Windows 11 ke liye complete gesture control
Author: AI Assistant
"""

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
from enum import Enum

class GestureType(Enum):
    """Different gesture types"""
    NONE = 0
    THUMBS_UP = 1
    THUMBS_DOWN = 2
    PEACE = 3
    FIST = 4
    OPEN_PALM = 5
    POINTING = 6
    PINCH = 7

class HandGestureController:
    def __init__(self):
        """Initialize MediaPipe and camera"""
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        self.cap = cv2.VideoCapture(0)
        self.screen_width, self.screen_height = pyautogui.size()
        
        # Smoothing parameters
        self.prev_x, self.prev_y = 0, 0
        self.smooth_factor = 0.5
        
        # Gesture state
        self.current_gesture = GestureType.NONE
        self.pinch_start = False
        
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)
    
    def count_fingers(self, hand_landmarks):
        """Count number of extended fingers"""
        fingers = []
        
        # Thumb (different logic for thumb)
        if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)
            
        # Other fingers
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        
        for tip, pip in zip(finger_tips, finger_pips):
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
                fingers.append(1)
            else:
                fingers.append(0)
                
        return sum(fingers)
    
    def detect_gesture(self, hand_landmarks):
        """Detect specific hand gestures"""
        finger_count = self.count_fingers(hand_landmarks)
        
        # Get key landmarks
        thumb_tip = hand_landmarks.landmark[4]
        index_tip = hand_landmarks.landmark[8]
        middle_tip = hand_landmarks.landmark[12]
        ring_tip = hand_landmarks.landmark[16]
        pinky_tip = hand_landmarks.landmark[20]
        wrist = hand_landmarks.landmark[0]
        
        # Thumbs Up (thumb extended, others closed)
        if finger_count == 1 and thumb_tip.y < wrist.y:
            return GestureType.THUMBS_UP
        
        # Thumbs Down
        if finger_count == 1 and thumb_tip.y > wrist.y:
            return GestureType.THUMBS_DOWN
        
        # Peace sign (index and middle fingers up)
        if finger_count == 2:
            return GestureType.PEACE
        
        # Fist (all fingers closed)
        if finger_count == 0:
            return GestureType.FIST
        
        # Open Palm (all fingers extended)
        if finger_count == 5:
            return GestureType.OPEN_PALM
        
        # Pointing (only index finger up)
        if finger_count == 1 and index_tip.y < hand_landmarks.landmark[6].y:
            return GestureType.POINTING
        
        # Pinch (thumb and index finger close)
        pinch_distance = self.calculate_distance(thumb_tip, index_tip)
        if pinch_distance < 0.05:
            return GestureType.PINCH
        
        return GestureType.NONE
    
    def perform_action(self, gesture, hand_landmarks):
        """Perform system actions based on gestures"""
        
        if gesture == GestureType.POINTING:
            # Mouse control with index finger
            index_finger = hand_landmarks.landmark[8]
            x = int(index_finger.x * self.screen_width)
            y = int(index_finger.y * self.screen_height)
            
            # Smooth movement
            smooth_x = self.prev_x + (x - self.prev_x) * self.smooth_factor
            smooth_y = self.prev_y + (y - self.prev_y) * self.smooth_factor
            
            pyautogui.moveTo(smooth_x, smooth_y)
            self.prev_x, self.prev_y = smooth_x, smooth_y
            
        elif gesture == GestureType.PINCH:
            # Click action
            if not self.pinch_start:
                pyautogui.click()
                self.pinch_start = True
        else:
            self.pinch_start = False
            
        if gesture == GestureType.THUMBS_UP:
            # Volume up
            pyautogui.press('volumeup')
            
        elif gesture == GestureType.THUMBS_DOWN:
            # Volume down
            pyautogui.press('volumedown')
            
        elif gesture == GestureType.PEACE:
            # Take screenshot
            pyautogui.press('printscreen')
            
        elif gesture == GestureType.OPEN_PALM:
            # Pause/Play
            pyautogui.press('playpause')
    
    def run(self):
        """Main loop for gesture recognition"""
        print("=" * 50)
        print("Hand Gesture Control System")
        print("=" * 50)
        print("\nGestures:")
        print("👆 POINTING - Mouse Control")
        print("🤏 PINCH - Left Click")
        print("👍 THUMBS UP - Volume Up")
        print("👎 THUMBS DOWN - Volume Down")
        print("✌️ PEACE - Screenshot")
        print("✋ OPEN PALM - Play/Pause")
        print("\nPress 'q' to quit")
        print("=" * 50)
        
        while True:
            success, image = self.cap.read()
            if not success:
                print("Camera read failed!")
                break
            
            # Flip image for mirror view
            image = cv2.flip(image, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process image
            results = self.hands.process(image_rgb)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks
                    self.mp_drawing.draw_landmarks(
                        image,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )
                    
                    # Detect and perform gesture
                    gesture = self.detect_gesture(hand_landmarks)
                    self.current_gesture = gesture
                    
                    if gesture != GestureType.NONE:
                        self.perform_action(gesture, hand_landmarks)
                    
                    # Display gesture name
                    cv2.putText(
                        image,
                        f"Gesture: {gesture.name}",
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )
            
            # Display FPS
            cv2.putText(
                image,
                "Press 'q' to quit",
                (10, image.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )
            
            # Show image
            cv2.imshow('Hand Gesture Control', image)
            
            # Exit condition
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        controller = HandGestureController()
        controller.run()
    except KeyboardInterrupt:
        print("\nProgram stopped by user")
    except Exception as e:
        print(f"Error: {e}")
