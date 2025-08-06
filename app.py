import streamlit as st
import torch
from transformers import pipeline
import scipy.io.wavfile

# Set the page configuration
st.set_page_config(layout="wide", page_title="AI Audio Generator")

# Use a caching decorator to load the model only once
@st.cache_resource
def load_audio_pipeline():
    """Loads the pre-trained text-to-audio pipeline from Hugging Face."""
    # This model can generate music and sound effects.
    model_id = "facebook/musicgen-small"
    audio_pipeline = pipeline("text-to-audio", model=model_id)
    return audio_pipeline

# --- Main App ---
st.title("AI Audio Generator 🎵")
st.write("Enter a text prompt, and the AI will generate a short audio clip.")

# Load the model
try:
    audio_pipeline = load_audio_pipeline()
except Exception as e:
    st.error(f"Error loading the model: {e}")
    st.info("This app can be resource-intensive. It may run slowly on some platforms.")
    st.stop()

# --- User Interface ---
st.header("Enter Your Audio Prompt")

prompt = st.text_input(
    "Describe the sound you want to create:",
    value="Ocean waves crashing on a sandy beach"
)

# A button to trigger the generation
if st.button("Generate Audio"):
    if prompt:
        with st.spinner("Generating audio... This can take a few minutes."):
            try:
                # The pipeline takes the prompt and returns the audio data
                generated_audio = audio_pipeline(prompt)
                
                # Extract the audio array and sampling rate from the result
                audio_array = generated_audio["audio"][0]
                sampling_rate = generated_audio["sampling_rate"]
                
                st.header("Generated Audio")
                # Display the audio player in Streamlit
                st.audio(audio_array, sample_rate=sampling_rate)
                
            except Exception as e:
                st.error(f"An error occurred during audio generation: {e}")
    else:
        st.warning("Please enter a prompt.")
