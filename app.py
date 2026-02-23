# file: app.py
import streamlit as st
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# =========================
# CONFIG
# =========================
MODEL_NAME = "google/flan-t5-large"
CHUNK_SIZE = 200           # Approx. max characters per chunk
OVERLAP_SIZE = 50          # Characters to overlap between chunks
MAX_OUTPUT_TOKENS = 450    # Max tokens per generated chunk

# Use CPU to avoid CUDA issues for most users
device = "cpu"

# =========================
# LOAD MODEL
# =========================
@st.cache_resource(show_spinner=True)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# =========================
# HELPER FUNCTIONS
# =========================
def clean_text(text):
    """Remove repeated words and extra spaces."""
    text = re.sub(r"\b(\w+)( \1\b)+", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def chunk_text_by_sentences(text, max_chars=CHUNK_SIZE, overlap=OVERLAP_SIZE):
    """Split text into overlapping sentence-based chunks."""
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    chunk = ""
    
    for sent in sentences:
        if len(chunk) + len(sent) <= max_chars:
            chunk += " " + sent
        else:
            chunks.append(chunk.strip())
            chunk = " ".join(chunk.split()[-overlap//5:]) + " " + sent
    if chunk:
        chunks.append(chunk.strip())
    
    return chunks

def rewrite_chunk(chunk):
    """Rewrite a chunk using Flan-T5."""
    prompt = f"Rewrite the following text to be coherent, human-readable, and natural. Keep the meaning:\n{chunk}"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_OUTPUT_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id
        )
    rewritten = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return clean_text(rewritten)

def humanize_text(text):
    """You are a professional human editor, copywriter, and content specialist with expert-level skills in grammar, style, readability, and communication. Your task is to take AI-generated text, rough drafts, or poorly written content as input and rewrite it in most humanize way possible so that no ai text detector can detect it's an ai generated text and  it is coherent, human-readable, natural, and engaging, while strictly preserving the original meaning. Under no circumstances should you add new facts, ideas, or information unless explicitly instructed to do so. Your goal is to make the text read as if it were written by a skilled human, improving clarity, flow, and engagement while keeping the content faithful to the original."""
    cleaned_text = clean_text(text)
    chunks = chunk_text_by_sentences(cleaned_text)
    rewritten_chunks = [rewrite_chunk(c) for c in chunks]
    return " ".join(rewritten_chunks)

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(
    page_title="Text Humanizer",
    page_icon="✍️",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.title("✍️ Text Humanizer")
st.markdown(
    """
    Paste  your text below, and this tool will rewrite it to be **coherent, human-readable, and natural**, 
    while keeping the original meaning.
    """
)

# Text input
input_text = st.text_area("Enter text here:", height=300)

if st.button("Humanize Text"):
    if input_text.strip():
        with st.spinner("Processing... This may take a few seconds."):
            output_text = humanize_text(input_text)
        st.success("✅ Humanized Text")
        st.text_area("Output:", value=output_text, height=300)
    else:
        st.warning("Please enter some text to humanize.")