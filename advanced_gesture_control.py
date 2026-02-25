"""
Advanced Hand Gesture Recognition
More gestures and features ke saath
"""

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
import time

class AdvancedGestureControl:
    def __init__(self):
        # MediaPipe initialization
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,  # Support 2 hands
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Camera
        self.cap = cv2.VideoCapture(0)
        self.screen_w, self.screen_h = pyautogui.size()
        
        # State tracking
        self.prev_x, self.prev_y = 0, 0
        self.last_gesture_time = time.time()
        self.gesture_cooldown = 0.5  # seconds
        
        # Gesture history for smoothing
        self.gesture_history = []
        self.history_size = 5
        
    def get_finger_state(self, landmarks):
        """Get state of each finger (1=up, 0=down)"""
        fingers = []
        
        # Thumb
        if landmarks.landmark[4].x < landmarks.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)
        
        # Other fingers
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        
        for tip, pip in zip(tips, pips):
            if landmarks.landmark[tip].y < landmarks.landmark[pip].y:
                fingers.append(1)
            else:
                fingers.append(0)
        
        return fingers
    
    def calculate_distance(self, p1, p2):
        """Calculate distance between two landmarks"""
        return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)
    
    def detect_advanced_gesture(self, landmarks):
        """Detect advanced gestures"""
        fingers = self.get_finger_state(landmarks)
        finger_count = sum(fingers)
        
        # Get landmarks
        thumb = landmarks.landmark[4]
        index = landmarks.landmark[8]
        middle = landmarks.landmark[12]
        ring = landmarks.landmark[16]
        pinky = landmarks.landmark[20]
        wrist = landmarks.landmark[0]
        
        # Swipe detection (hand movement)
        hand_center_x = landmarks.landmark[9].x
        
        # Gestures
        gesture = "NONE"
        action = None
        
        # 1. Fist (0 fingers)
        if finger_count == 0:
            gesture = "FIST"
            action = "stop_media"
        
        # 2. Thumbs Up (only thumb)
        elif finger_count == 1 and fingers[0] == 1:
            if thumb.y < wrist.y:
                gesture = "THUMBS_UP"
                action = "volume_up"
            else:
                gesture = "THUMBS_DOWN"
                action = "volume_down"
        
        # 3. Pointing (index only)
        elif finger_count == 1 and fingers[1] == 1:
            gesture = "POINTING"
            action = "mouse_control"
        
        # 4. Peace / Victory (index + middle)
        elif finger_count == 2 and fingers[1] == 1 and fingers[2] == 1:
            gesture = "PEACE"
            action = "screenshot"
        
        # 5. Three fingers
        elif finger_count == 3:
            gesture = "THREE"
            action = "show_desktop"
        
        # 6. Four fingers
        elif finger_count == 4:
            gesture = "FOUR"
            action = "task_view"
        
        # 7. Open Palm (all 5)
        elif finger_count == 5:
            gesture = "OPEN_PALM"
            action = "play_pause"
        
        # 8. Pinch (thumb + index close)
        pinch_distance = self.calculate_distance(thumb, index)
        if pinch_distance < 0.05:
            gesture = "PINCH"
            action = "left_click"
        
        # 9. OK Sign (thumb + index circle, others up)
        if pinch_distance < 0.08 and finger_count >= 3:
            gesture = "OK_SIGN"
            action = "maximize_window"
        
        # 10. Rock (pinky + index up, others down)
        if fingers[1] == 1 and fingers[4] == 1 and finger_count == 2:
            gesture = "ROCK"
            action = "next_track"
        
        return gesture, action, landmarks
    
    def perform_advanced_action(self, action, landmarks=None):
        """Execute actions based on gesture"""
        current_time = time.time()
        
        # Check cooldown
        if current_time - self.last_gesture_time < self.gesture_cooldown:
            return
        
        if action == "mouse_control" and landmarks:
            # Mouse movement
            index = landmarks.landmark[8]
            x = int(index.x * self.screen_w)
            y = int(index.y * self.screen_h)
            
            # Smooth movement
            smooth_x = self.prev_x + (x - self.prev_x) * 0.5
            smooth_y = self.prev_y + (y - self.prev_y) * 0.5
            
            pyautogui.moveTo(smooth_x, smooth_y)
            self.prev_x, self.prev_y = smooth_x, smooth_y
            return  # No cooldown for mouse
        
        elif action == "left_click":
            pyautogui.click()
        
        elif action == "volume_up":
            pyautogui.press('volumeup')
        
        elif action == "volume_down":
            pyautogui.press('volumedown')
        
        elif action == "screenshot":
            pyautogui.press('printscreen')
        
        elif action == "play_pause":
            pyautogui.press('playpause')
        
        elif action == "next_track":
            pyautogui.press('nexttrack')
        
        elif action == "stop_media":
            pyautogui.press('stop')
        
        elif action == "show_desktop":
            pyautogui.hotkey('win', 'd')
        
        elif action == "task_view":
            pyautogui.hotkey('win', 'tab')
        
        elif action == "maximize_window":
            pyautogui.hotkey('win', 'up')
        
        # Update last gesture time
        self.last_gesture_time = current_time
    
    def run(self):
        """Main loop"""
        print("=" * 60)
        print("Advanced Hand Gesture Control System")
        print("=" * 60)
        print("\n🎯 Available Gestures:\n")
        print("👆 POINTING → Mouse Control")
        print("🤏 PINCH → Left Click")
        print("👍 THUMBS UP → Volume Up")
        print("👎 THUMBS DOWN → Volume Down")
        print("✌️ PEACE → Screenshot")
        print("✋ OPEN PALM → Play/Pause")
        print("🤟 ROCK → Next Track")
        print("👌 OK SIGN → Maximize Window")
        print("✊ FIST → Stop Media")
        print("🖖 THREE FINGERS → Show Desktop")
        print("🤚 FOUR FINGERS → Task View")
        print("\nPress 'q' to quit")
        print("=" * 60)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            gesture_text = "No Hand Detected"
            
            if results.multi_hand_landmarks:
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Draw landmarks
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
                        self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
                    )
                    
                    # Detect gesture
                    gesture, action, landmarks = self.detect_advanced_gesture(hand_landmarks)
                    gesture_text = f"Hand {idx+1}: {gesture}"
                    
                    # Perform action
                    if action:
                        self.perform_advanced_action(action, landmarks)
                    
                    # Display gesture
                    cv2.putText(
                        frame,
                        gesture_text,
                        (10, 50 + idx * 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )
            
            # Instructions
            cv2.putText(
                frame,
                "Press 'q' to quit",
                (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )
            
            cv2.imshow('Advanced Gesture Control', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        controller = AdvancedGestureControl()
        controller.run()
    except KeyboardInterrupt:
        print("\n\nProgram stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure camera is connected and libraries are installed!")
