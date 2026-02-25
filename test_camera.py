"""
Camera Test Script
Apne camera ko test karne ke liye
"""

import cv2

def test_camera():
    print("=" * 50)
    print("Camera Test Script")
    print("=" * 50)
    print("\nTesting camera connection...")
    
    # Try to open camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Camera nahi mila!")
        print("\nSolutions:")
        print("1. Camera properly connected hai check karein")
        print("2. Dusre apps camera use kar rahe hain toh band karein")
        print("3. Camera permissions check karein")
        return
    
    print("✅ Camera successfully connected!")
    print("\nCamera details:")
    print(f"Width: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
    print(f"Height: {cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
    print(f"FPS: {cap.get(cv2.CAP_PROP_FPS)}")
    
    print("\n📸 Camera feed dikhayi de raha hai...")
    print("Press 'q' to quit\n")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Frame read nahi ho paya!")
            break
        
        # Display frame
        cv2.putText(
            frame,
            "Camera Working! Press 'q' to quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        cv2.imshow('Camera Test', frame)
        
        # Exit on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Camera test complete!")

if __name__ == "__main__":
    test_camera()
