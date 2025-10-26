import os
import numpy as np
import soundfile
import librosa
import streamlit as st
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# ========== Feature Extraction Function ==========
def extract_features(file_name):
    try:
        audio, sample_rate = soundfile.read(file_name, dtype='float32')
        mfccs = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sample_rate).T, axis=0)
        mel = np.mean(librosa.feature.melspectrogram(y=audio, sr=sample_rate).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sample_rate).T, axis=0)
        tonne = np.mean(librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sample_rate).T, axis=0)
        result = np.hstack([mfccs, chroma, mel, contrast, tonne])
        return result
    except Exception as e:
        print(f"Error parsing {file_name}: {e}")
        return None

# ========== Data Preparation ==========
@st.cache_data
def prepare_data():
    emotions = {
        '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
        '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
    }
    X, y = [], []
    data_folder = os.getcwd()  # Root directory; adjust if needed
    for actor in os.listdir(data_folder):
        actor_dir = os.path.join(data_folder, actor)
        if os.path.isdir(actor_dir) and actor.startswith("Actor_"):
            for file in os.listdir(actor_dir):
                if file.endswith(".wav"):
                    emotion = emotions.get(file.split("-")[2])
                    feature = extract_features(os.path.join(actor_dir, file))
                    if feature is not None and emotion is not None:
                        X.append(feature)
                        y.append(emotion)
    return np.array(X), np.array(y)

# ========== Model Training and Saving ==========
def train_and_save():
    X, y = prepare_data()
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.25, random_state=42)
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    # Save model and encoder
    with open("emotion_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    return acc

# ========== Streamlit Interface ==========
def main():
    global feature, emotion
    st.title("🎙️ Human Emotion Detection from Voice")
    st.write("Upload a WAV audio file to detect its emotion.")

    # Training block (first run)
    if not (os.path.exists('emotion_model.pkl') and os.path.exists('label_encoder.pkl')):
        st.info("Training the model. This may take a few minutes on the first run...")
        acc = train_and_save()
        st.success(f"Model trained. Test accuracy: {acc:.2%}")

    # Load model and encoder
    model = pickle.load(open("emotion_model.pkl", "rb"))
    encoder = pickle.load(open("label_encoder.pkl", "rb"))

    audio_file = st.file_uploader("Upload a WAV file", type=["wav"])
    if audio_file:
        st.audio(audio_file)
        with open("temp_voice.wav", "wb") as f:
            f.write(audio_file.getbuffer())

        feature = extract_features("temp_voice.wav")
        if feature is not None:
            pred = model.predict([feature])
            emotion = encoder.inverse_transform(pred)[0]
            st.success(f"**Detected Emotion:** {emotion.capitalize()}")
        else:
            st.error("Could not extract features from this audio. Please try another file.")

    # (Optional) - Track and visualize predictions trend
    if "emotions" not in st.session_state:
        st.session_state.emotions = []
    if audio_file and feature is not None:
        st.session_state.emotions.append(emotion.capitalize())
    if st.session_state.emotions:
        st.write("### Emotional Trend for This Session")
        st.line_chart(np.unique(st.session_state.emotions, return_counts=True)[1])

if __name__ == "__main__":
    main()
