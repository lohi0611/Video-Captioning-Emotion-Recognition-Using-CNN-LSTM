# step3.py
import os
import numpy as np

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
# Avoid tensorflow warning spam if possible
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model

FRAMES_DIR = 'frames'
FEATURES_DIR = 'features'
os.makedirs(FEATURES_DIR, exist_ok=True)

print("Step 3: Loading VGG16 Model...")
base_model = VGG16(weights='imagenet', include_top=False, pooling='avg')
model = Model(inputs=base_model.input, outputs=base_model.output)

frame_files = [f for f in os.listdir(FRAMES_DIR) if f.endswith('.npz')]
print(f"Extracting features for {len(frame_files)} videos...")

for idx, file_name in enumerate(frame_files):
    video_name = file_name.replace('.npz', '')
    save_path = os.path.join(FEATURES_DIR, f"{video_name}.npy")
    
    if os.path.exists(save_path):
        continue
        
    data = np.load(os.path.join(FRAMES_DIR, file_name))
    frames = data['frames']
    
    video_features = []
    
    for frame in frames:
        img = np.expand_dims(frame, axis=0)
        img_preprocessed = preprocess_input(img.astype(float))
        features = model.predict(img_preprocessed, verbose=0)
        video_features.append(features[0])
        
    np.save(save_path, np.array(video_features))
    
    if (idx + 1) % 5 == 0:
        print(f"Extracted features for {idx+1}/{len(frame_files)} videos")

print("Step 3 COMPLETE")
