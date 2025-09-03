import cv2
from ultralytics import YOLO

# Using pretrained YOLO model for object detection. Already trained on COCO dataset.
model = YOLO("yolo11n.pt")

# Open a video file or capture device for real-time detection
video_path = "driving_cam.mp4"
capture = cv2.VideoCapture(video_path)

# Get video properties for output video writer
fps = int(capture.get(cv2.CAP_PROP_FPS))
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
             
# Define the codec and create VideoWriter object to save output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("detection_output.mp4", fourcc, fps, (width, height))

# Read until video is completed
while capture.isOpened():
    ret, frame = capture.read()
    if not ret:
        break
    
    # Perform inference on the frame with thresholding for confidence
    results = model(frame, conf=0.5)

    # Annotate the frame with detection results (bounding boxes, labels, etc.)
    annotated_frame = results[0].plot()

    # Write the annotated frame to the output video file
    out.write(annotated_frame)

    # Display the frame with detections like a preview
    cv2.imshow("YOLOv11 Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
capture.release()
out.release()
cv2.destroyAllWindows()