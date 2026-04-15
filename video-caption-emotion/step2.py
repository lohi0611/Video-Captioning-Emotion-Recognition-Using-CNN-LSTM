# step2.py
import os
import cv2
import numpy as np

VIDEO_DIR = 'C:/Users/dell/Desktop/IOMP/YT CLIPS/YouTubeClips'
FRAMES_DIR = 'frames'
MAX_FRAMES = 80

os.makedirs(FRAMES_DIR, exist_ok=True)

def extract_frames(video_path, max_frames=MAX_FRAMES):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total_frames > 0:
        interval = max(total_frames // max_frames, 1)
        for i in range(total_frames):
            ret, frame = cap.read()
            if not ret: break
            if i % interval == 0:
                frame = cv2.resize(frame, (224, 224))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            if len(frames) == max_frames:
                break
    cap.release()
    return np.array(frames)

NUM_VIDEOS_TO_PROCESS = 30
video_files = [f for f in os.listdir(VIDEO_DIR) if f.endswith('.avi')][:NUM_VIDEOS_TO_PROCESS]

print(f"Step 2: Extracting frames for {len(video_files)} videos...")

for idx, video_filename in enumerate(video_files):
    video_path = os.path.join(VIDEO_DIR, video_filename)
    save_path = os.path.join(FRAMES_DIR, f"{video_filename}.npz")
    
    if os.path.exists(save_path):
        continue
        
    frames = extract_frames(video_path, max_frames=MAX_FRAMES)
    np.savez_compressed(save_path, frames=frames)
    
    if (idx + 1) % 5 == 0:
        print(f"Processed {idx + 1}/{len(video_files)} videos")

print("Step 2 COMPLETE")
