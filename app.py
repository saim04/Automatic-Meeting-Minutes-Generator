import os
import uuid
import subprocess
import aiofiles
import aiohttp
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# ASR
import whisper

# NLP libraries
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Optional libraries
try:
    from rake_nltk import Rake
    RAKE_AVAILABLE = True
except Exception:
    RAKE_AVAILABLE = False

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except Exception:
    VADER_AVAILABLE = False

try:
    from transformers import pipeline
    TRY_ABSTRACTIVE = True
except Exception:
    TRY_ABSTRACTIVE = False

# Download required NLTK data packages
nltk_packages = ["punkt", "wordnet", "omw-1.4", "stopwords"]
for pkg in nltk_packages:
    try:
        nltk.data.find(pkg)
    except Exception:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

load_dotenv()

# Load Whisper model
model = whisper.load_model("base")

app = FastAPI()
origins = ["http://localhost:3000", "http://127.0.0.1:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class VideoURLRequest(BaseModel):
    video_url: str

# File utilities
async def download_video(url: str, filename: str):
    """Download video from URL"""
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            if resp.status != 200:
                raise HTTPException(status_code=400, detail="Failed to download video")
            async with aiofiles.open(filename, mode='wb') as f:
                await f.write(await resp.read())

def video_to_audio(video_file: str, audio_file: str = None) -> str:
    """Extract audio from video using ffmpeg"""
    if audio_file is None:
        audio_file = f"{video_file}.mp3"
    subprocess.call(
        ["ffmpeg", "-y", "-i", video_file, audio_file],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT
    )
    return audio_file

# ASR
def audio_to_transcript(audio_file: str) -> str:
    """Transcribe audio to text using Whisper"""
    result = model.transcribe(audio_file)
    return result.get("text", "")

# Text preprocessing
lemmatizer = WordNetLemmatizer()
STOPWORDS = set(stopwords.words("english"))

def preprocess_sentence(sent: str) -> str:
    """Clean sentence: lowercase, remove stopwords, lemmatize"""
    tokens = word_tokenize(sent.lower())
    tokens = [t for t in tokens if t.isalpha() and t not in STOPWORDS]
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(lemmas)

def preprocess_text(text: str):
    """Return original and cleaned sentences"""
    sentences = sent_tokenize(text)
    cleaned = [preprocess_sentence(s) for s in sentences]
    return sentences, cleaned

# Extractive summarization using TF-IDF
def extractive_summary(text: str, num_sentences: int = 6) -> str:
    """Extract most important sentences using TF-IDF scoring"""
    sentences, cleaned = preprocess_text(text)
    if len(sentences) <= num_sentences:
        return " ".join(sentences)
    
    cleaned_nonempty = [s if s.strip() else "empty" for s in cleaned]
    
    try:
        vect = TfidfVectorizer()
        X = vect.fit_transform(cleaned_nonempty)
        scores = X.sum(axis=1).A1
        ranked_idx = np.argsort(scores)[::-1]
        top_idx = sorted(ranked_idx[:num_sentences])
        summary_sents = [sentences[i] for i in top_idx]
        return " ".join(summary_sents)
    except Exception:
        return " ".join(sentences[:num_sentences])

# Abstractive summarization
_abstractive_pipeline = None

def get_abstractive_pipeline():
    """Initialize abstractive summarization pipeline"""
    global _abstractive_pipeline
    if _abstractive_pipeline is not None:
        return _abstractive_pipeline
    try:
        _abstractive_pipeline = pipeline("summarization", model="facebook/bart-large-cnn")
        return _abstractive_pipeline
    except Exception:
        return None

def abstractive_summary(text: str, max_length: int = 200, min_length: int = 60):
    """Generate abstractive summary using transformer model"""
    pipe = get_abstractive_pipeline()
    if pipe is None:
        raise RuntimeError("Abstractive pipeline not available")
    
    # Split text into chunks to handle input size limits
    chunks = []
    cur = ""
    for s in sent_tokenize(text):
        if len(cur) + len(s) < 1000:
            cur += " " + s
        else:
            chunks.append(cur.strip())
            cur = s
    if cur.strip():
        chunks.append(cur.strip())
    
    # Summarize each chunk
    summaries = []
    for c in chunks:
        out = pipe(c, max_length=max_length, min_length=min_length, do_sample=False)
        summaries.append(out[0]["summary_text"])
    
    combined = " ".join(summaries)
    
    # Optionally compress combined summary
    if len(combined) > 500:
        out = pipe(combined, max_length=max_length, min_length=min_length, do_sample=False)
        return out[0]["summary_text"]
    return combined

# Keyword extraction
def extract_keywords(text: str, top_k: int = 8):
    """Extract top keywords from text"""
    # Try RAKE first
    if RAKE_AVAILABLE:
        try:
            r = Rake()
            r.extract_keywords_from_text(text)
            ranked = r.get_ranked_phrases()
            return ranked[:top_k]
        except Exception:
            pass
    
    # Fallback to TF-IDF
    try:
        vect = TfidfVectorizer(stop_words="english", max_features=2000)
        X = vect.fit_transform([text])
        feature_array = np.array(vect.get_feature_names_out())
        tfidf_sorting = np.argsort(vect.idf_)[::-1]
        top_n = feature_array[tfidf_sorting][:top_k]
        return top_n.tolist()
    except Exception:
        # Last resort: word frequency
        words = [w for w in word_tokenize(text.lower()) if w.isalpha() and w not in STOPWORDS]
        freq = {}
        for w in words:
            freq[w] = freq.get(w, 0) + 1
        top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [t[0] for t in top]

# Sentiment analysis
def get_sentiment(text: str):
    """Analyze sentiment of text"""
    if VADER_AVAILABLE:
        try:
            analyzer = SentimentIntensityAnalyzer()
            return analyzer.polarity_scores(text)
        except Exception:
            pass
    return None

# Generate Minutes of Meeting
def generate_mom_from_transcript(transcript: str, use_abstractive: bool = False):
    """Generate structured MoM: Agenda, Discussion, Conclusion"""
    if not transcript or not transcript.strip():
        return {"agenda": [], "discussion": "", "conclusion": ""}
    
    # Extract keywords for agenda
    keywords = extract_keywords(transcript, top_k=6)
    
    # Generate discussion summary
    try:
        if use_abstractive and TRY_ABSTRACTIVE:
            discussion = abstractive_summary(transcript, max_length=200, min_length=60)
        else:
            discussion = extractive_summary(transcript, num_sentences=6)
    except Exception:
        discussion = extractive_summary(transcript, num_sentences=6)
    
    # Extract conclusion from last sentences
    all_sentences = sent_tokenize(transcript)
    if len(all_sentences) >= 3:
        conclusion = " ".join(all_sentences[-3:])
    else:
        conclusion = " ".join(all_sentences)
    
    # Optionally shorten conclusion
    if TRY_ABSTRACTIVE:
        try:
            conclusion = abstractive_summary(conclusion, max_length=80, min_length=20)
        except Exception:
            pass
    
    sentiment = get_sentiment(conclusion)
    
    return {
        "agenda": keywords,
        "discussion": discussion,
        "conclusion": conclusion,
        "sentiment": sentiment,
    }

def format_mom_html(mom: dict) -> str:
    """Format MoM as HTML"""
    html = "<b>Agenda:</b><br>"
    for k in mom["agenda"]:
        html += f"- {k}<br>"
    
    html += "<br><b>Discussion Points:</b><br>"
    for s in sent_tokenize(mom["discussion"]):
        html += f"- {s}<br>"
    
    html += "<br><b>Conclusion:</b><br>"
    html += mom["conclusion"].replace("\n", "<br>")
    
    if mom.get("sentiment"):
        html += "<br><br><b>Sentiment:</b><br>"
        html += str(mom["sentiment"])
    
    return html

# API routes
@app.post("/process_summary")
async def process_video_url(request: VideoURLRequest):
    """Process video from URL and generate MoM"""
    video_file = f"video_{uuid.uuid4()}.mp4"
    audio_file = None
    
    try:
        await download_video(request.video_url, video_file)
        audio_file = video_to_audio(video_file)
        transcript = audio_to_transcript(audio_file)
        mom = generate_mom_from_transcript(transcript, use_abstractive=False)
        html = format_mom_html(mom)
        
        return {"response": html}
    except Exception as e:
        return {"error": str(e)}
    finally:
        # Clean up files
        for f in [video_file, audio_file]:
            if f and os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    pass

@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    """Process uploaded video file and generate MoM"""
    fileName = f"upload_{uuid.uuid4()}.mp4"
    audio_file = None
    
    try:
        async with aiofiles.open(fileName, mode="wb") as f:
            await f.write(await file.read())
        
        audio_file = video_to_audio(fileName)
        transcript = audio_to_transcript(audio_file)
        mom = generate_mom_from_transcript(transcript, use_abstractive=False)
        html = format_mom_html(mom)
        
        return {"response": html}
    finally:
        # Clean up files
        for f in [fileName, audio_file]:
            if f and os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    pass