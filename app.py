import os
import re
import uuid
import subprocess
import threading
import aiofiles
import aiohttp
from datetime import datetime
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

# TextRank summarizer
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer

# ROUGE evaluation
from rouge_score import rouge_scorer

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

# Thread lock for file writing
file_lock = threading.Lock()

# ==================== File Utilities ====================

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

# ==================== Text Preprocessing ====================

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

# ==================== Summarization Methods ====================

# TF-IDF based extractive summary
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

# TextRank based extractive summary
def textrank_summary(text: str, num_sentences: int = 6) -> str:
    try:
        text = clean_numbers_and_whitespace(text)
        text = remove_fillers(text)
        
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = TextRankSummarizer()
        summary = summarizer(parser.document, num_sentences)
        
        summary_text = " ".join([str(sentence) for sentence in summary])
        return summary_text if summary_text.strip() else text[:500]
    except Exception as e:
        print(f"TextRank error: {e}")
        # Fallback to first few sentences
        sentences = sent_tokenize(text)
        return " ".join(sentences[:num_sentences])

# ==================== ROUGE Evaluation ====================

def evaluate_rouge(reference_text, summary_text):
    """Calculate ROUGE scores"""
    try:
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(reference_text, summary_text)
        return {k: round(v.fmeasure, 4) for k, v in scores.items()}
    except Exception as e:
        print(f"ROUGE evaluation error: {e}")
        return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}

def save_evaluation_md(transcript_id, rouge_scores, transcript_length):
    """Save evaluation results to markdown file with unique timestamp"""
    try:
        # Create evaluations directory if not exists
        os.makedirs("evaluations", exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        md_file = f"evaluations/eval_{timestamp}_{transcript_id[:8]}.md"
        
        # Calculate winner and differences
        tfidf_scores = rouge_scores.get("TF-IDF", {})
        textrank_scores = rouge_scores.get("TextRank", {})
        
        rouge1_diff = abs(tfidf_scores.get('rouge1', 0) - textrank_scores.get('rouge1', 0))
        rouge2_diff = abs(tfidf_scores.get('rouge2', 0) - textrank_scores.get('rouge2', 0))
        rougeL_diff = abs(tfidf_scores.get('rougeL', 0) - textrank_scores.get('rougeL', 0))
        
        # Determine winner based on ROUGE-L (most important)
        if tfidf_scores.get('rougeL', 0) > textrank_scores.get('rougeL', 0):
            winner = "TF-IDF"
            winner_icon = "🏆"
        elif textrank_scores.get('rougeL', 0) > tfidf_scores.get('rougeL', 0):
            winner = "TextRank"
            winner_icon = "🏆"
        else:
            winner = "Tie"
            winner_icon = "🤝"
        
        # Performance interpretation
        avg_score = (tfidf_scores.get('rougeL', 0) + textrank_scores.get('rougeL', 0)) / 2
        if avg_score >= 0.7:
            performance = "Excellent"
            perf_icon = "✅"
        elif avg_score >= 0.5:
            performance = "Good"
            perf_icon = "👍"
        elif avg_score >= 0.3:
            performance = "Moderate"
            perf_icon = "⚠️"
        else:
            performance = "Poor"
            perf_icon = "❌"
        
        with file_lock:
            with open(md_file, "w", encoding="utf-8") as f:
                f.write(f"# 📊 Evaluation Report\n\n")
                f.write(f"**Transcript ID:** `{transcript_id}`\n\n")
                f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write(f"**Transcript Length:** {transcript_length} characters (~{transcript_length // 5} words)\n\n")
                f.write("---\n\n")
                
                # Summary box
                f.write(f"## 🎯 Summary\n\n")
                f.write(f"- **Winner:** {winner_icon} **{winner}** (based on ROUGE-L)\n")
                f.write(f"- **Overall Performance:** {perf_icon} **{performance}**\n")
                f.write(f"- **Score Difference:** {rougeL_diff:.4f} (ROUGE-L)\n\n")
                f.write("---\n\n")
                
                # Scores table
                f.write("## 📈 ROUGE Scores Comparison\n\n")
                f.write("| Method | ROUGE-1 | ROUGE-2 | ROUGE-L |\n")
                f.write("|--------|---------|---------|----------|\n")
                
                for method, scores in rouge_scores.items():
                    icon = "🏆" if method == winner and winner != "Tie" else "  "
                    f.write(f"| {icon} {method} | {scores['rouge1']:.4f} | {scores['rouge2']:.4f} | {scores['rougeL']:.4f} |\n")
                
                f.write(f"\n**Score Differences:**\n")
                f.write(f"- ROUGE-1 diff: {rouge1_diff:.4f}\n")
                f.write(f"- ROUGE-2 diff: {rouge2_diff:.4f}\n")
                f.write(f"- ROUGE-L diff: {rougeL_diff:.4f}\n\n")
                
                f.write("---\n\n")
                
                # Detailed analysis
                f.write("## 🔍 Detailed Analysis\n\n")
                f.write("### TF-IDF Method\n")
                f.write(f"- **ROUGE-L Score:** {tfidf_scores.get('rougeL', 0):.4f}\n")
                if tfidf_scores.get('rougeL', 0) >= 0.7:
                    f.write("- **Assessment:** Strong content preservation with good sentence selection\n")
                elif tfidf_scores.get('rougeL', 0) >= 0.5:
                    f.write("- **Assessment:** Moderate content coverage, captures key points\n")
                else:
                    f.write("- **Assessment:** May be missing important content\n")
                f.write("- **Strength:** Uses statistical importance (TF-IDF) for sentence ranking\n\n")
                
                f.write("### TextRank Method\n")
                f.write(f"- **ROUGE-L Score:** {textrank_scores.get('rougeL', 0):.4f}\n")
                if textrank_scores.get('rougeL', 0) >= 0.7:
                    f.write("- **Assessment:** Strong content preservation with good sentence selection\n")
                elif textrank_scores.get('rougeL', 0) >= 0.5:
                    f.write("- **Assessment:** Moderate content coverage, captures key points\n")
                else:
                    f.write("- **Assessment:** May be missing important content\n")
                f.write("- **Strength:** Uses graph-based ranking, considers sentence relationships\n\n")
                
                f.write("---\n\n")
                
                # Metrics explanation
                f.write("## 📚 Metrics Explanation\n\n")
                f.write("- **ROUGE-1:** Measures unigram (single word) overlap between summary and original\n")
                f.write("- **ROUGE-2:** Measures bigram (two consecutive words) overlap\n")
                f.write("- **ROUGE-L:** Measures longest common subsequence - **most important metric**\n\n")
                f.write("### Score Interpretation:\n")
                f.write("- **0.7 - 1.0:** Excellent summary quality ✅\n")
                f.write("- **0.5 - 0.7:** Good summary quality 👍\n")
                f.write("- **0.3 - 0.5:** Moderate summary quality ⚠️\n")
                f.write("- **0.0 - 0.3:** Poor summary quality ❌\n\n")
                f.write("---\n\n")
                f.write("*Note: Higher ROUGE scores indicate better overlap with the original transcript, but doesn't guarantee readability or coherence.*\n")
        
        print(f"Evaluation saved: {md_file}")
        return md_file
    except Exception as e:
        print(f"Error saving evaluation: {e}")
        return None

# ==================== Background Evaluation ====================

def background_evaluation(transcript, tfidf_summary, transcript_id):
    """Run evaluation in background thread"""
    try:
        print(f"Starting background evaluation for {transcript_id[:8]}...")
        
        # Generate TextRank summary
        textrank_summary_text = textrank_summary(transcript, num_sentences=6)
        
        # Calculate ROUGE scores for both methods
        rouge_scores = {
            "TF-IDF": evaluate_rouge(transcript, tfidf_summary),
            "TextRank": evaluate_rouge(transcript, textrank_summary_text)
        }
        
        # Save to markdown file
        save_evaluation_md(transcript_id, rouge_scores, len(transcript))
        
        print(f"Background evaluation completed for {transcript_id[:8]}")
        print(f"TF-IDF ROUGE-L: {rouge_scores['TF-IDF']['rougeL']:.4f}")
        print(f"TextRank ROUGE-L: {rouge_scores['TextRank']['rougeL']:.4f}")
        
    except Exception as e:
        print(f"Background evaluation failed for {transcript_id[:8]}: {e}")

# ==================== Keywords & Sentiment ====================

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

# ==================== MoM Generation with Background Evaluation ====================

def generate_mom_from_transcript(transcript: str):
    """Generate MoM and trigger background evaluation"""
    if not transcript or not transcript.strip():
        return {"agenda": [], "discussion": "", "conclusion": ""}

    transcript = clean_numbers_and_whitespace(transcript)
    transcript = remove_fillers(transcript)

    # Generate keywords
    keywords = extract_keywords(transcript, top_k=6)
    
    # Generate TF-IDF summary (shown to user)
    discussion = extractive_summary(transcript, num_sentences=6)

    # Get all sentences for conclusion
    all_sentences = sent_tokenize(transcript)
    all_sentences = split_long_sentences(all_sentences, max_words=28)
    all_sentences = dedupe_sentences(all_sentences)

    # Detect tasks and create conclusion
    task_sents = detect_tasks(all_sentences)
    conclusion = " ".join(task_sents) if task_sents else " ".join(all_sentences[-3:] if len(all_sentences) >= 3 else all_sentences)
    sentiment = get_sentiment(conclusion)

    # Start background evaluation (TextRank + ROUGE comparison)
    transcript_id = str(uuid.uuid4())
    threading.Thread(
        target=background_evaluation,
        args=(transcript, discussion, transcript_id),
        daemon=True
    ).start()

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

# ==================== API Routes ====================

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

@app.get("/")
async def root():
    return {"message": "SummarEase API is running"}