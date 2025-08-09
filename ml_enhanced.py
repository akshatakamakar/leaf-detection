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

def setup_camera_focus(camera):
    """Setup camera properties for better image quality and focus."""
    print("Setting up camera for optimal image quality...")
    
    # Set higher resolution for better quality
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Set focus to auto
    camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    
    # Try to set manual focus if auto doesn't work
    camera.set(cv2.CAP_PROP_FOCUS, 0)
    
    # Set exposure and brightness for better clarity
    camera.set(cv2.CAP_PROP_EXPOSURE, -3)  # Adjust exposure
    camera.set(cv2.CAP_PROP_BRIGHTNESS, 128)
    camera.set(cv2.CAP_PROP_CONTRAST, 128)
    camera.set(cv2.CAP_PROP_SATURATION, 128)
    
    # Set sharpness
    camera.set(cv2.CAP_PROP_SHARPNESS, 128)
    
    # Set FPS
    camera.set(cv2.CAP_PROP_FPS, 30)
    
    # Print current settings
    print(f"Resolution: {int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"FPS: {camera.get(cv2.CAP_PROP_FPS)}")
    print(f"Auto Focus: {camera.get(cv2.CAP_PROP_AUTOFOCUS)}")
    print(f"Focus: {camera.get(cv2.CAP_PROP_FOCUS)}")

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

# Setup camera for optimal image quality
setup_camera_focus(camera)

# Warm up camera
print("Warming up camera...")
for i in range(10):  # Increased warm-up time
    ret, _ = camera.read()
    if ret:
        break
    time.sleep(0.1)

if not ret:
    print("Failed to get frames from camera after warm-up")
    exit(1)

print("Camera initialized successfully with enhanced focus!")

# Create a window for camera controls
cv2.namedWindow("Webcam Image", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Webcam Image", 800, 600)

# Add focus adjustment instructions
print("\n=== CAMERA CONTROLS ===")
print("ESC: Exit")
print("F: Toggle auto focus")
print("M: Toggle manual focus")
print("+/-: Adjust focus (manual mode)")
print("R: Reset to default settings")

focus_mode = "auto"
manual_focus_value = 0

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
    elif keyboard_input == ord('f') or keyboard_input == ord('F'):
        # Toggle auto focus
        current_auto = camera.get(cv2.CAP_PROP_AUTOFOCUS)
        camera.set(cv2.CAP_PROP_AUTOFOCUS, 1 - current_auto)
        print(f"Auto focus {'enabled' if 1 - current_auto else 'disabled'}")
    elif keyboard_input == ord('m') or keyboard_input == ord('M'):
        # Toggle manual focus
        camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        camera.set(cv2.CAP_PROP_FOCUS, 0)
        print("Manual focus enabled")
    elif keyboard_input == ord('+') or keyboard_input == ord('='):
        # Increase focus (manual mode)
        manual_focus_value = min(manual_focus_value + 5, 255)
        camera.set(cv2.CAP_PROP_FOCUS, manual_focus_value)
        print(f"Focus increased to: {manual_focus_value}")
    elif keyboard_input == ord('-') or keyboard_input == ord('_'):
        # Decrease focus (manual mode)
        manual_focus_value = max(manual_focus_value - 5, 0)
        camera.set(cv2.CAP_PROP_FOCUS, manual_focus_value)
        print(f"Focus decreased to: {manual_focus_value}")
    elif keyboard_input == ord('r') or keyboard_input == ord('R'):
        # Reset to default settings
        camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        camera.set(cv2.CAP_PROP_EXPOSURE, -3)
        camera.set(cv2.CAP_PROP_BRIGHTNESS, 128)
        camera.set(cv2.CAP_PROP_CONTRAST, 128)
        print("Camera settings reset to defaults")

# Release camera and close windows
camera.release()
cv2.destroyAllWindows()
print("Camera released successfully.")
