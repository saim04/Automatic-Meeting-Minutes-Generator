import os
import re
import uuid
import subprocess
import aiofiles
import aiohttp
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            if resp.status != 200:
                raise HTTPException(status_code=400, detail="Failed to download video")
            async with aiofiles.open(filename, mode='wb') as f:
                await f.write(await resp.read())

def video_to_audio(video_file: str, audio_file: str = None) -> str:
    if audio_file is None:
        audio_file = f"{video_file}.mp3"
    subprocess.call(
        ["ffmpeg", "-y", "-i", video_file, audio_file],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT
    )
    return audio_file

def audio_to_transcript(audio_file: str) -> str:
    result = model.transcribe(audio_file)
    return result.get("text", "")

# Text preprocessing
lemmatizer = WordNetLemmatizer()
STOPWORDS = set(stopwords.words("english"))
FILLER_WORDS = set(["like", "so", "okay", "right", "um", "uh", "you know", "actually", "basically"]) 
TASK_WORDS = set(["will", "shall", "should", "by", "due", "deadline", "assign", "assignments", "responsible", "responsibility"])

def clean_numbers_and_whitespace(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def remove_fillers(text: str) -> str:
    pattern = r"\b(" + "|".join(re.escape(w) for w in FILLER_WORDS) + r")\b"
    return re.sub(pattern, "", text, flags=re.IGNORECASE)

def split_long_sentences(sentences, max_words=30):
    out = []
    for s in sentences:
        words = s.split()
        if len(words) <= max_words:
            out.append(s)
        else:
            for i in range(0, len(words), max_words):
                chunk = " ".join(words[i:i+max_words]).strip()
                if chunk:
                    out.append(chunk)
    return out

def dedupe_sentences(sentences):
    seen = set()
    out = []
    for s in sentences:
        key = re.sub(r"\W+", " ", s.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out

def preprocess_sentence(sent: str) -> str:
    sent = clean_numbers_and_whitespace(sent)
    sent = remove_fillers(sent)
    tokens = word_tokenize(sent.lower())
    tokens = [t for t in tokens if t.isalpha() and t not in STOPWORDS]
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(lemmas)

def preprocess_text(text: str):
    text = clean_numbers_and_whitespace(text)
    text = remove_fillers(text)
    sentences = sent_tokenize(text)
    sentences = split_long_sentences(sentences, max_words=28)
    sentences = dedupe_sentences([s.strip() for s in sentences if s.strip()])
    cleaned = [preprocess_sentence(s) for s in sentences]
    return sentences, cleaned

# Extractive summarization (TF-IDF)
def extractive_summary(text: str, num_sentences: int = 6) -> str:
    sentences, cleaned = preprocess_text(text)
    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    cleaned_nonempty = [s if s.strip() else "empty" for s in cleaned]

    try:
        vect = TfidfVectorizer()
        X = vect.fit_transform(cleaned_nonempty)
        scores = X.sum(axis=1).A1
        for i, s in enumerate(sentences):
            low = s.lower()
            if any(t in low for t in TASK_WORDS):
                scores[i] += 0.5
            if re.search(r"\b[A-Z][a-z]{2,}\b", s):
                scores[i] += 0.3
        ranked_idx = np.argsort(scores)[::-1]
        top_idx = sorted(ranked_idx[:num_sentences])
        summary_sents = [sentences[i] for i in top_idx]
        summary_sents = dedupe_sentences(summary_sents)
        return " ".join(summary_sents)
    except Exception:
        return " ".join(sentences[:num_sentences])

# Keywords extraction
def extract_keywords(text: str, top_k: int = 8):
    text = clean_numbers_and_whitespace(text)
    text = remove_fillers(text)

    if RAKE_AVAILABLE:
        try:
            r = Rake()
            r.extract_keywords_from_text(text)
            ranked = r.get_ranked_phrases()
            cleaned = [re.sub(r"\s+", " ", p).strip() for p in ranked if len(p.split()) > 0]
            cleaned = [c for c in cleaned if not all(w.lower() in FILLER_WORDS for w in c.split())]
            return cleaned[:top_k]
        except Exception:
            pass

    try:
        vect = TfidfVectorizer(stop_words="english", max_features=2000)
        cleaned_text = " ".join([w for w in word_tokenize(text.lower()) if w.isalpha() and w not in STOPWORDS and w not in FILLER_WORDS])
        X = vect.fit_transform([cleaned_text])
        feature_array = np.array(vect.get_feature_names_out())
        tfidf_sorting = np.argsort(vect.idf_)[::-1]
        top_n = feature_array[tfidf_sorting][:top_k]
        return [t for t in top_n if len(t) > 2][:top_k]
    except Exception:
        words = [w for w in word_tokenize(text.lower()) if w.isalpha() and w not in STOPWORDS and w not in FILLER_WORDS]
        freq = {}
        for w in words:
            freq[w] = freq.get(w, 0) + 1
        top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [t[0] for t in top]

# Sentiment
def get_sentiment(text: str):
    if VADER_AVAILABLE:
        try:
            analyzer = SentimentIntensityAnalyzer()
            return analyzer.polarity_scores(text)
        except Exception:
            pass
    return None

def detect_tasks(sentences):
    tasks = []
    for s in sentences:
        low = s.lower()
        if any(t in low for t in TASK_WORDS):
            tasks.append(s)
    return dedupe_sentences(tasks)

# Generate MoM
def generate_mom_from_transcript(transcript: str):
    if not transcript or not transcript.strip():
        return {"agenda": [], "discussion": "", "conclusion": ""}

    transcript = clean_numbers_and_whitespace(transcript)
    transcript = remove_fillers(transcript)

    keywords = extract_keywords(transcript, top_k=6)
    discussion = extractive_summary(transcript, num_sentences=6)

    all_sentences = sent_tokenize(transcript)
    all_sentences = split_long_sentences(all_sentences, max_words=28)
    all_sentences = dedupe_sentences(all_sentences)

    task_sents = detect_tasks(all_sentences)
    conclusion = " ".join(task_sents) if task_sents else " ".join(all_sentences[-3:] if len(all_sentences) >=3 else all_sentences)
    sentiment = get_sentiment(conclusion)

    return {
        "agenda": keywords,
        "discussion": discussion,
        "conclusion": conclusion,
        "sentiment": sentiment,
    }

def format_mom_html(mom: dict) -> str:
    html = "<b>Agenda:</b><br>"
    seen = set()
    for k in mom["agenda"]:
        kk = k.strip()
        if not kk or kk.lower() in seen:
            continue
        seen.add(kk.lower())
        html += f"- {kk}<br>"

    html += "<br><b>Discussion Points:</b><br>"
    disc_sents = [s.strip() for s in sent_tokenize(mom.get("discussion","")) if s.strip()]
    disc_sents = dedupe_sentences(disc_sents)
    for s in disc_sents:
        html += f"- {s}<br>"

    html += "<br><b>Conclusion:</b><br>"
    html += mom.get("conclusion","").replace("\n", "<br>")

    if mom.get("sentiment"):
        html += "<br><br><b>Sentiment:</b><br>"
        html += str(mom["sentiment"])
    return html

# API routes
@app.post("/process_summary")
async def process_video_url(request: VideoURLRequest):
    video_file = f"video_{uuid.uuid4()}.mp4"
    audio_file = None
    try:
        await download_video(request.video_url, video_file)
        audio_file = video_to_audio(video_file)
        transcript = audio_to_transcript(audio_file)
        mom = generate_mom_from_transcript(transcript)
        html = format_mom_html(mom)
        return {"response": html}
    except Exception as e:
        return {"error": str(e)}
    finally:
        for f in [video_file, audio_file]:
            if f and os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    pass

@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    fileName = f"upload_{uuid.uuid4()}.mp4"
    audio_file = None
    try:
        async with aiofiles.open(fileName, mode="wb") as f:
            await f.write(await file.read())
        audio_file = video_to_audio(fileName)
        transcript = audio_to_transcript(audio_file)
        mom = generate_mom_from_transcript(transcript)
        html = format_mom_html(mom)
        return {"response": html}
    finally:
        for f in [fileName, audio_file]:
            if f and os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    pass
