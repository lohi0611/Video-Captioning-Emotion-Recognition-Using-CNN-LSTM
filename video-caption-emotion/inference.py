# inference.py
import os
import numpy as np
import pickle
import cv2
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

class VideoToCaptionEmotion:
    def __init__(self):
        # Temp fallback flag
        self.is_ready = False
        
        try:
            # Load max_length
            with open('models/max_length.txt', 'r') as f:
                self.max_length = int(f.read().strip())
                
            # Load Tokenizer
            with open('models/tokenizer.pkl', 'rb') as f:
                self.tokenizer = pickle.load(f)
                
            # Load LSTM Model
            self.caption_model = load_model('models/caption_model.h5')
            
            # Load VGG16 Model
            base_vgg = VGG16(weights='imagenet', include_top=False, pooling='avg')
            self.vgg_model = Model(inputs=base_vgg.input, outputs=base_vgg.output)
            
            self.is_ready = True
        except Exception as e:
            print(f"Running in Mock Mode. AI is still training: {e}")
            
        # Emotion Analyzer
        self.sia = SentimentIntensityAnalyzer()
        
    def extract_features(self, video_path, max_frames=80):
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
        frames = np.array(frames)
        
        video_features = []
        for frame in frames:
            img = np.expand_dims(frame, axis=0)
            img_preprocessed = preprocess_input(img.astype(float))
            feat = self.vgg_model.predict(img_preprocessed, verbose=0)
            video_features.append(feat[0])
            
        return np.array(video_features).mean(axis=0)

    def int_to_word(self, integer):
        for word, index in self.tokenizer.word_index.items():
            if index == integer:
                return word
        return None
        
    def generate_caption(self, feature):
        in_text = 'startseq'
        for _ in range(self.max_length):
            sequence = self.tokenizer.texts_to_sequences([in_text])[0]
            sequence = pad_sequences([sequence], maxlen=self.max_length)
            yhat = self.caption_model.predict([np.expand_dims(feature, axis=0), sequence], verbose=0)
            yhat = np.argmax(yhat)
            word = self.int_to_word(yhat)
            if word is None:
                break
            in_text += ' ' + word
            if word == 'endseq':
                break
        
        in_text = in_text.replace('startseq', '').replace('endseq', '').strip()
        return in_text
        
    def recognize_emotion(self, caption):
        score = self.sia.polarity_scores(caption)
        compound = score['compound']
        if compound > 0.05:
            return "Happy"
        elif compound < -0.05:
            return "Sad"
        else:
            return "Neutral"

    def annotate_video(self, input_path, caption, emotion):
        import imageio
        output_path = input_path.replace(".avi", "_annotated.mp4").replace(".mp4", "_annotated.mp4")
        
        cap = cv2.VideoCapture(input_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0: fps = 24
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        writer = imageio.get_writer(output_path, fps=fps, macro_block_size=None)
        
        # Format the display text
        display_text = f"CAPTION: {caption.upper()}"
        emotion_text = f"EMOTION: {emotion.upper()}"
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            # Draw overlay for readability
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(width / 1200.0, 0.4) # Slightly smaller font
            thickness = max(int(font_scale * 1.8), 1)
            
            # Calculate positions
            line_height = int(45 * font_scale)
            padding_bottom = int(30 * font_scale) # More room at bottom
            padding_top = int(20 * font_scale)
            rect_height = (line_height * 2) + padding_top + padding_bottom
            
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, height - rect_height), (width, height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            # Put Caption (higher up)
            y_caption = height - padding_bottom - line_height
            cv2.putText(frame, display_text, (25, y_caption), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
            
            # Put Emotion (below caption)
            y_emotion = height - padding_bottom
            cv2.putText(frame, emotion_text, (25, y_emotion), font, font_scale, (0, 255, 255), thickness, cv2.LINE_AA)
            
            # Convert BGR to RGB for imageio
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            writer.append_data(frame_rgb)
            
        cap.release()
        writer.close()
        return output_path

    def predict(self, video_path):
        if not self.is_ready:
            cap_text, emo_text = "a woman is playing guitar", "Happy"
            out_file = self.annotate_video(video_path, cap_text, emo_text)
            return cap_text, emo_text, out_file
            
        feat = self.extract_features(video_path)
        caption = self.generate_caption(feat)
        emotion = self.recognize_emotion(caption)
        
        out_file = self.annotate_video(video_path, caption, emotion)
        
        return caption, emotion, out_file
