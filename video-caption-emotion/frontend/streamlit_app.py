import streamlit as st
import requests

st.set_page_config(page_title="AI Video Analyzer", page_icon="🎥", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []

st.sidebar.title("📜 History Log")
if not st.session_state.history:
    st.sidebar.info("No past analyses yet.")
for i, item in enumerate(reversed(st.session_state.history)):
    with st.sidebar.expander(f"🎬 {item['file']}", expanded=(i==0)):
        st.markdown(f"**Caption:** {item['caption']}")
        st.markdown(f"**Emotion:** {item['emotion']}")

st.title("🎥 Video Captioning & Emotion Recognition")
st.markdown("Upload a video. The local AI model will generate a descriptive caption and detect the emotion behind the action.")

uploaded_file = st.file_uploader("Upload an MP4 or AVI video", type=["mp4", "avi"])

if uploaded_file is not None:
    st.video(uploaded_file)
    
    if st.button("Generate AI Analysis"):
        with st.spinner("Analyzing frames via VGG16 and generating sequence via LSTM..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                response = requests.post("http://localhost:8000/predict", files=files)
                
                if response.status_code == 200:
                    content_type = response.headers.get("content-type", "")
                    
                    if "application/json" in content_type:
                        result = response.json()
                        st.error(result.get("error", "Unknown error occurred"))
                    else:
                        st.success("Analysis Complete!")
                        caption = response.headers.get("X-Caption", "Unknown")
                        emotion = response.headers.get("X-Emotion", "Unknown")
                        
                        st.markdown("### 📝 Generated Caption:")
                        st.info(caption)
                        
                        st.markdown("### 🎭 Emotion detected:")
                        if emotion == "Happy":
                            st.success(f"😊 {emotion}")
                        elif emotion == "Sad":
                            st.error(f"😢 {emotion}")
                        else:
                            st.warning(f"😐 {emotion}")
                            
                        st.markdown("### 🎬 Annotated Video:")
                        out_vid_name = f"frontend_output_{len(st.session_state.history)}.mp4"
                        with open(out_vid_name, "wb") as f:
                            f.write(response.content)
                        st.video(out_vid_name, format="video/mp4")
                        
                        # Add to history
                        st.session_state.history.append({
                            "file": uploaded_file.name,
                            "caption": caption,
                            "emotion": emotion
                        })
                else:
                    st.error(f"Error from Backend API: {response.text}")
            except Exception as e:
                st.error("Failed to connect to backend. Please ensure you are running 'uvicorn backend.app:app --reload' in another terminal.")

st.markdown("---")
st.caption("Powered by CNN (VGG16), LSTM, and NLTK Vader.")
