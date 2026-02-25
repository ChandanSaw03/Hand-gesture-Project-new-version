"""
Data Collection for Gesture Recognition
Har gesture ke liye 500+ images collect karo
"""

import cv2
import os
import time
import csv

class DataCollector:
    def __init__(self, dataset_path='data'):
        # Ensure data is saved in the script's directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.dataset_path = os.path.join(script_dir, dataset_path)
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            print("Warning: Camera could not be opened. Fix camera connection.")
        
        # Gesture names
        self.gestures = [
            'thumbs_up',
            'thumbs_down', 
            'peace',
            'fist',
            'palm',
            'pointing',
            'ok_sign'
        ]
        
        # Create folders
        for split in ['train', 'test']:
            for gesture in self.gestures:
                path = os.path.join(dataset_path, split, gesture)
                os.makedirs(path, exist_ok=True)
    
    def collect_gesture_data(self, gesture_name, num_samples=500, split='train'):
        """Ek gesture ke liye images collect karo"""
        
        save_path = os.path.join(self.dataset_path, split, gesture_name)
        csv_file_path = os.path.join(self.dataset_path, split, f"{gesture_name}.csv")
        
        # Initialize CSV file with headers if it doesn't exist
        file_exists = os.path.isfile(csv_file_path)
        
        with open(csv_file_path, mode='a', newline='') as f_csv:
            writer = csv.writer(f_csv)
            if not file_exists:
                # 64x64 = 4096 pixels
                headers = [f"pixel_{i}" for i in range(4096)] + ["label"]
                writer.writerow(headers)
                
            count = 0
            
            print(f"\n{'='*60}")
            print(f"Collecting data for: {gesture_name.upper()}")
            print(f"Target: {num_samples} images")
            print(f"{'='*60}")
            print("\nInstructions:")
            print(f"1. Show '{gesture_name}' gesture")
            print("2. Click the camera window and Press 's' to start collecting")
            print("3. Move your hand around slowly")
            print("4. Press 'q' to stop early")
            print("\nReady? Press 's' to start...")
            
            collecting = False
            
            while count < num_samples:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                
                # Display info
                if collecting:
                    cv2.putText(frame, f"COLLECTING: {gesture_name}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f"Count: {count}/{num_samples}", 
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, f"Press 's' to start: {gesture_name}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.7, (0, 0, 255), 2)
                
                # Show ROI (Region of Interest)
                cv2.rectangle(frame, (100, 100), (400, 400), (255, 0, 0), 2)
                
                cv2.imshow('Data Collection', frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('s'):
                    collecting = True
                    print("\nStarted collecting...")
                
                elif key == ord('q'):
                    print(f"\nStopped early. Collected {count} images.")
                    break
                
                # Collect image
                if collecting:
                    # Extract ROI
                    roi = frame[100:400, 100:400]
                    
                    # Convert to grayscale for better CSV features (optional but recommended)
                    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    
                    # Resize to 64x64
                    roi_resized_color = cv2.resize(roi, (64, 64))
                    roi_resized_gray = cv2.resize(gray, (64, 64))
                    
                    # Save image as JPG too
                    filename = f"{gesture_name}_{count}.jpg"
                    filepath = os.path.join(save_path, filename)
                    cv2.imwrite(filepath, roi_resized_color)
                    
                    # Save normalized flattened pixels to CSV row
                    row_data = roi_resized_gray.flatten().tolist()
                    row_data.append(gesture_name) # Label column
                    writer.writerow(row_data)
                    f_csv.flush() # Ensure it's saved immediately
                    
                    count += 1
                    
                    # Small delay
                    time.sleep(0.05)
            
        print(f"\n✅ Completed! Collected {count} images for {gesture_name}")
        print(f"Saved images in: {save_path}")
        print(f"Saved CSV in: {csv_file_path}")
    
    def collect_all_gestures(self):
        """Sare gestures ke liye data collect karo"""
        
        print("\n" + "="*60)
        print("GESTURE DATA COLLECTION")
        print("="*60)
        
        for gesture in self.gestures:
            # Train data - 500 images
            self.collect_gesture_data(gesture, num_samples=500, split='train')
            
            print("\nTake a 5 second break...")
            time.sleep(5)
            
            # Test data - 100 images
            print(f"\nNow collecting TEST data for {gesture}...")
            self.collect_gesture_data(gesture, num_samples=100, split='test')
            
            print("\nTake a 10 second break before next gesture...")
            time.sleep(10)
        
        print("\n" + "="*60)
        print("✅ DATA COLLECTION COMPLETE!")
        print("="*60)
    
    def __del__(self):
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    collector = DataCollector()
    
    print("\n🎥 Welcome to Gesture Data Collection!")
    print("\nOptions:")
    print("1. Collect all gestures automatically")
    print("2. Collect single gesture")
    
    choice = input("\nEnter choice (1/2): ")
    
    if choice == '1':
        collector.collect_all_gestures()
    else:
        print("\nAvailable gestures:")
        for i, gesture in enumerate(collector.gestures, 1):
            print(f"{i}. {gesture}")
        
        gesture_idx = int(input("\nSelect gesture number: ")) - 1
        gesture_name = collector.gestures[gesture_idx]
        
        collector.collect_gesture_data(gesture_name, num_samples=500, split='train')
        collector.collect_gesture_data(gesture_name, num_samples=100, split='test')
    
    print("\n✅ Done! Ready for training.")