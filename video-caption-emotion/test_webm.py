import cv2
import numpy as np

output_path = "test.webm"
fps, width, height = 30, 224, 224
fourcc = cv2.VideoWriter_fourcc(*'VP80')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

for _ in range(30):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(frame, "Test", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    out.write(frame)
    
out.release()
print("Success")
