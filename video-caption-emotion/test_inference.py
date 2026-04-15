import os
import sys
import argparse

# Add current directory to path so we can import inference
sys.path.append(os.getcwd())

from inference import VideoToCaptionEmotion

def main():
    parser = argparse.ArgumentParser(description="Test video captioning inference locally.")
    parser.add_argument("--video", type=str, help="Path to the video file")
    args = parser.parse_args()

    # Default video if none provided
    default_video = "C:/Users/dell/Desktop/IOMP/YT CLIPS/YouTubeClips/-4wsuPCjDBc_5_15.avi"
    video_path = args.video if args.video else default_video

    if not os.path.exists(video_path):
        print(f"❌ Error: Video file not found at {video_path}")
        return

    print(f"Initializing AI Predictor...")
    predictor = VideoToCaptionEmotion()
    
    print(f"Analyzing video: {os.path.basename(video_path)}")
    print("This might take a few moments (extracting features)...")
    
    try:
        caption, emotion, out_path = predictor.predict(video_path)
        
        print("\n" + "="*40)
        print(f"CAPTION: {caption}")
        print(f"EMOTION: {emotion}")
        print(f"ANNOTATED VIDEO SAVED TO: {out_path}")
        print("="*40)
    except Exception as e:
        print(f"Inference failed: {e}")

if __name__ == "__main__":
    main()
