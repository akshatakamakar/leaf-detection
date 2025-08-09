from keras.models import load_model  # TensorFlow is required for Keras to work
import cv2  # Install opencv-python
import numpy as np
import time

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load the model
model = load_model("keras_Model.h5", compile=False)

# Load the labels
class_names = open("labels.txt", "r").readlines()

def initialize_camera(max_attempts=3, camera_index=None):
    """
    Initialize camera with proper error handling and multiple attempts.
    
    Args:
        max_attempts: Maximum number of attempts to open camera
        camera_index: Specific camera index to try (None for auto-detection)
    
    Returns:
        cv2.VideoCapture object or None if failed
    """
    # Try specific camera index first if provided
    if camera_index is not None:
        camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # Use DirectShow backend
        if camera.isOpened():
            print(f"Successfully opened camera at index {camera_index}")
            return camera
        else:
            print(f"Failed to open camera at index {camera_index}")
    
    # Auto-detect available cameras
    print("Attempting to detect available cameras...")
    
    # Try different camera indices (0-5 should cover most systems)
    for index in range(6):
        print(f"Trying camera index {index}...")
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # Use DirectShow backend
        
        if camera.isOpened():
            # Test if we can actually read a frame
            ret, frame = camera.read()
            if ret and frame is not None:
                print(f"Successfully detected and opened camera at index {index}")
                return camera
            else:
                camera.release()
    
    # Try with different backends if DirectShow fails
    backends = [
        cv2.CAP_ANY,      # Auto-detect
        cv2.CAP_MSMF,     # Media Foundation (Windows)
        cv2.CAP_VFW,      # Video for Windows
    ]
    
    for backend in backends:
        print(f"Trying backend {backend}...")
        camera = cv2.VideoCapture(0, backend)
        if camera.isOpened():
            ret, frame = camera.read()
            if ret and frame is not None:
                print(f"Successfully opened camera with backend {backend}")
                return camera
            else:
                camera.release()
    
    return None

def check_camera_permissions():
    """Check if camera permissions are available."""
    try:
        # Try to open camera briefly to test permissions
        test_camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if test_camera.isOpened():
            test_camera.release()
            return True
    except Exception as e:
        print(f"Camera permission check failed: {e}")
    return False

# Initialize camera with enhanced error handling
print("Initializing camera...")
camera = initialize_camera()

if camera is None:
    print("\n=== CAMERA ACCESS TROUBLESHOOTING ===")
    print("1. Check if camera is physically connected")
    print("2. Ensure no other application is using the camera")
    print("3. Check Windows camera privacy settings:")
    print("   - Go to Settings > Privacy > Camera")
    print("   - Enable 'Allow apps to access your camera'")
    print("   - Ensure Python/IDE has camera access")
    print("4. Try different camera indices by modifying camera_index parameter")
    print("5. Update camera drivers")
    print("\nTrying fallback camera index...")
    
    # Try one more time with different approach
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Failed to open camera. Exiting...")
        exit(1)

# Set camera properties for better performance
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 30)

# Warm up camera
print("Warming up camera...")
for i in range(5):
    ret, _ = camera.read()
    if ret:
        break
    time.sleep(0.1)

if not ret:
    print("Failed to get frames from camera after warm-up")
    exit(1)

print("Camera initialized successfully!")

while True:
    # Grab the webcamera's image.
    ret, image = camera.read()
    
    # Check if frame was successfully captured
    if not ret or image is None:
        print("Warning: Failed to capture frame, retrying...")
        time.sleep(0.1)
        continue

    # Resize the raw image into (224-height,224-width) pixels
    image_resized = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)

    # Show the image in a window
    cv2.imshow("Webcam Image", image_resized)

    # Make the image a numpy array and reshape it to the models input shape.
    image_array = np.asarray(image_resized, dtype=np.float32).reshape(1, 224, 224, 3)

    # Normalize the image array
    image_array = (image_array / 127.5) - 1

    # Predicts the model
    prediction = model.predict(image_array)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = prediction[0][index]

    # Print prediction and confidence score
    print("Class:", class_name[2:], end="")
    print("Confidence Score:", str(np.round(confidence_score * 100))[:-2], "%")

    # Listen to the keyboard for presses.
    keyboard_input = cv2.waitKey(1)

    # 27 is the ASCII for the esc key on your keyboard.
    if keyboard_input == 27:
        break

# Release camera and close windows
camera.release()
cv2.destroyAllWindows()
print("Camera released successfully.")
