# step1.py
import os
import re
import string
import pickle
from collections import defaultdict
from tensorflow.keras.preprocessing.text import Tokenizer

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

DATA_DIR = 'data'
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs('models', exist_ok=True)

CAPTIONS_FILE = 'C:/Users/dell/Desktop/IOMP/CAPTIONS/annotations.txt'
CLEANED_CAPTIONS_FILE = os.path.join(DATA_DIR, 'cleaned_captions.txt')
TOKENIZER_FILE = 'models/tokenizer.pkl'

def clean_caption(caption):
    caption = caption.lower()
    caption = caption.translate(str.maketrans('', '', string.punctuation))
    caption = re.sub(r'\w*\d\w*', '', caption)
    caption = ' '.join(caption.split())
    return caption

def load_and_clean_captions(filepath):
    video_captions = defaultdict(list)
    with open(filepath, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            if not line: continue
            
            first_space = line.find(' ')
            if first_space != -1:
                video_name = line[:first_space].strip() + '.avi'
                caption = line[first_space+1:].strip()
                cleaned_text = clean_caption(caption)
                if cleaned_text:
                    final_caption = f'startseq {cleaned_text} endseq'
                    video_captions[video_name].append(final_caption)
    return video_captions

print("Step 1: Loading and cleaning captions...")
video_captions = load_and_clean_captions(CAPTIONS_FILE)
print(f"Loaded and cleaned captions for {len(video_captions)} video(s).")

all_captions = [cap for caps in video_captions.values() for cap in caps]

print("Building vocabulary...")
tokenizer = Tokenizer()
tokenizer.fit_on_texts(all_captions)
vocab_size = len(tokenizer.word_index) + 1
print(f"Vocabulary Size: {vocab_size}")

with open(TOKENIZER_FILE, 'wb') as f:
    pickle.dump(tokenizer, f)
print(f"Tokenizer saved to {TOKENIZER_FILE}")

with open(CLEANED_CAPTIONS_FILE, 'w', encoding='utf-8') as f:
    for vid, caps in video_captions.items():
        for cap in caps:
            f.write(f"{vid}|{cap}\n")
print(f"Cleaned captions saved to {CLEANED_CAPTIONS_FILE}")
print("Step 1 COMPLETE")
