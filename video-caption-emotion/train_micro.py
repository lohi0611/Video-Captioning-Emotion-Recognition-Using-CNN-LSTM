# train_model.py
import os
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.models import Model

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

FEATURES_DIR = 'features'
CLEANED_CAPTIONS_FILE = 'data/cleaned_captions.txt'
TOKENIZER_FILE = 'models/tokenizer.pkl'
MODEL_FILE = 'models/caption_model.h5'

print("Loading Tokenizer...")
with open(TOKENIZER_FILE, 'rb') as f:
    tokenizer = pickle.load(f)

vocab_size = len(tokenizer.word_index) + 1

# Load clean captions
def load_clean_captions(filepath):
    captions = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            tokens = line.strip().split('|')
            if len(tokens) < 2: continue
            video_id, caption = tokens[0], tokens[1]
            if video_id not in captions:
                captions[video_id] = []
            captions[video_id].append(caption)
    return captions

captions = load_clean_captions(CLEANED_CAPTIONS_FILE)

# Filter dataset to only those we extracted features for
valid_captions = {}
for vid, caps in captions.items():
    feature_path = os.path.join(FEATURES_DIR, vid.replace('.avi', '.npy'))
    if os.path.exists(feature_path):
        valid_captions[vid] = caps

print(f"Training on {len(valid_captions)} videos...")

max_length = 0
for caps in captions.values():
    for cap in caps:
        max_length = max(max_length, len(cap.split()))

print(f"Max length: {max_length}")

# Save max_length for Inference later
with open('models/max_length.txt', 'w') as f:
    f.write(str(max_length))

def data_generator(captions, features_dir, tokenizer, max_length, vocab_size, batch_size=4):
    X1, X2, y = list(), list(), list()
    batch_count = 0
    while True:
        for video_id, caps in captions.items():
            feature_path = os.path.join(features_dir, video_id.replace('.avi', '.npy'))
            if not os.path.exists(feature_path): continue
            
            video_feature = np.load(feature_path).mean(axis=0) 
            
            for cap in caps:
                seq = tokenizer.texts_to_sequences([cap])[0]
                for i in range(1, len(seq)):
                    in_seq, out_seq = seq[:i], seq[i]
                    in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                    out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
                    
                    X1.append(video_feature)
                    X2.append(in_seq)
                    y.append(out_seq)
            
            batch_count += 1
            if batch_count == batch_size:
                yield ( [np.array(X1), np.array(X2)], np.array(y) )
                X1, X2, y = list(), list(), list()
                batch_count = 0

# Network Definition (Step 5)
# Image feature branch
inputs1 = Input(shape=(512,))
fe1 = Dropout(0.5)(inputs1)
fe2 = Dense(256, activation='relu')(fe1)

# Sequence branch
inputs2 = Input(shape=(max_length,))
se1 = Embedding(vocab_size, 256, mask_zero=False)(inputs2) # Changed mask_zero for simplicity without backend issues
se2 = Dropout(0.5)(se1)
se3 = LSTM(256)(se2)

# Merge
decoder1 = add([fe2, se3])
decoder2 = Dense(256, activation='relu')(decoder1)
outputs = Dense(vocab_size, activation='softmax')(decoder2)

model = Model(inputs=[inputs1, inputs2], outputs=outputs)
model.compile(loss='categorical_crossentropy', optimizer='adam')

# Step 6: Model Training
epochs = 1  # Using 5 epochs for CPU friendly fast training
steps = len(valid_captions) // 2 
if steps == 0: steps = 1

generator = data_generator(dict(list(valid_captions.items())[:2]), FEATURES_DIR, tokenizer, max_length, vocab_size, batch_size=2)
print("Starting training...")
model.fit(generator, epochs=epochs, steps_per_epoch=steps, verbose=1)

model.save(MODEL_FILE)
print(f"Model saved to {MODEL_FILE}. Training completed.")
