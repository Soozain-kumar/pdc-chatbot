# app.py
# PDC Study Assistant - an advanced RAG chatbot for Parallel & Distributed Computing
#
# How it works (RAG):
#   1. Retrieval  - Hybrid search: FAISS semantic search (meaning) + BM25 keyword
#                   search, merged with Reciprocal Rank Fusion (RRF).
#   2. Generation - the best chunks are sent to an LLM (via Groq), which streams
#                   an answer written ONLY from that lecture content.
#
# Features:
#   - Ask a Question : streaming chat with sources, search mode + Top-K controls
#   - Quiz           : interactive MCQ quiz with score and explanations
#   - Exam Prep      : important questions, MCQs, numericals, key points, viva

import json
import math
import pickle
import re
from collections import Counter

import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from groq import Groq

EMBED_MODEL = "all-MiniLM-L6-v2"
MAX_PREP_CHUNKS = 20    # max chunks sent for quiz / exam prep (free-tier friendly)
HISTORY_TURNS = 4       # previous chat messages sent for follow-up questions
RRF_K = 60              # constant used in Reciprocal Rank Fusion

PREFERRED_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
]

CHAT_PROMPT = """You are a helpful teaching assistant for the course
Parallel and Distributed Computing (PDC).
Answer ONLY using the provided context from the course lectures.
If the answer is not in the context, say: "I could not find this in the lectures."
Always reply in clear, simple English. Use short paragraphs and bullet points.
For numericals, show the steps clearly."""

PREP_PROMPT = """You are an expert exam coach for the university course
Parallel and Distributed Computing (PDC).
Use ONLY the lecture content provided. Do not add topics that are not in it.
Write in clear, simple English.
Format the output in clean Markdown with headings, numbering and bold key terms."""

QUIZ_PROMPT = """You are an exam setter for the university course
Parallel and Distributed Computing (PDC).
Use ONLY the lecture content provided.
Return ONLY valid JSON with no extra text, in exactly this format:
{"questions": [{"question": "...", "options": ["...", "...", "...", "..."], "answer": 0, "explanation": "..."}]}
"answer" is the index (0 to 3) of the correct option.
Every question has exactly 4 options and only one correct option.
Each explanation is one or two sentences."""

PREP_TASKS = {
    "❓ Important Questions": (
        "Write {n} important exam questions from this content. "
        "After each question give a concise model answer (3-6 lines)."
    ),
    "✅ MCQs": (
        "Write {n} multiple-choice questions with 4 options (A, B, C, D). "
        "After each question give the correct answer and a one-line explanation."
    ),
    "🧮 Numerical Practice": (
        "Write {n} numerical problems in university exam style, based on the formulas "
        "and concepts in this content (for example speedup, efficiency, Amdahl's law, "
        "if they appear). Give a full step-by-step solution for each. "
        "If the content has no numerical topics, say so and give conceptual problems instead."
    ),
    "📌 Key Points Summary": (
        "Summarize this content into the {n} most important key points for "
        "last-minute revision. Group them under short headings, 1-2 lines each."
    ),
    "🎤 Viva Questions": (
        "Write {n} short viva (oral exam) questions with brief 1-2 line answers."
    ),
}

EXAMPLE_QUESTIONS = [
    "What is Amdahl's law?",
    "Parallel vs distributed computing?",
    "Explain speedup and efficiency",
    "What is a race condition?",
]

SEARCH_MODES = {
    "🔀 Hybrid (meaning + keywords)": "hybrid",
    "🧠 Semantic (meaning only)": "semantic",
    "🔤 Keyword (BM25 only)": "keyword",
}

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for",
    "and", "or", "it", "this", "that", "with", "as", "by", "be", "at", "from",
    "what", "how", "why", "which", "who", "explain", "define", "describe", "between",
    "difference", "do", "does", "can", "its", "into", "about", "vs",
}

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1150px;}
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(135deg, #312e81 0%, #6d28d9 50%, #be185d 100%);
    padding: 1.8rem 2rem; border-radius: 20px; margin-bottom: 1rem;
    box-shadow: 0 0 40px rgba(139, 92, 246, 0.35);
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.hero .title {color: #ffffff; font-size: 2.1rem; font-weight: 800; margin: 0; letter-spacing: -0.02em;}
.hero .subtitle {color: #ddd6fe; font-size: 1rem; margin-top: 0.35rem;}
.hero .badges {margin-top: 0.9rem;}
.badge {
    display: inline-block; background: rgba(255, 255, 255, 0.14); color: #fff;
    border: 1px solid rgba(255, 255, 255, 0.22); border-radius: 999px;
    padding: 0.22rem 0.8rem; margin: 0.15rem 0.3rem 0.15rem 0; font-size: 0.8rem;
}
.stat-card {
    background: rgba(139, 92, 246, 0.08); border: 1px solid rgba(139, 92, 246, 0.28);
    border-radius: 14px; padding: 0.7rem 1rem; margin-bottom: 0.6rem;
}
.stat-card .label {font-size: 0.7rem; color: #a5b4fc; text-transform: uppercase; letter-spacing: 0.06em;}
.stat-card .value {font-size: 1.05rem; font-weight: 700; color: #f5f3ff; word-break: break-all;}
.source-chip {
    display: inline-block; background: rgba(139, 92, 246, 0.16); color: #ddd6fe;
    border: 1px solid rgba(139, 92, 246, 0.35); border-radius: 999px;
    padding: 0.22rem 0.8rem; margin: 0.15rem; font-size: 0.8rem;
}
.flow {font-size: 0.85rem; color: #c7d2fe; line-height: 1.8;}
.section-title {font-size: 1.35rem; font-weight: 700; color: #f5f3ff; margin: 0.2rem 0 0.1rem 0;}
.section-sub {color: #a5b4fc; font-size: 0.92rem; margin-bottom: 0.8rem;}
.score-card {
    text-align: center; padding: 1.2rem; border-radius: 18px;
    background: linear-gradient(135deg, rgba(109, 40, 217, 0.35), rgba(190, 24, 93, 0.30));
    border: 1px solid rgba(255, 255, 255, 0.15); margin: 0.6rem 0 1rem 0;
}
.score-card .big {font-size: 2.6rem; font-weight: 800; color: #ffffff;}
.score-card .small {color: #e9d5ff; font-size: 1rem;}
.result-good {border-left: 4px solid #22c55e; background: rgba(34, 197, 94, 0.08); padding: 0.7rem 1rem; border-radius: 10px; margin-bottom: 0.6rem;}
.result-bad {border-left: 4px solid #ef4444; background: rgba(239, 68, 68, 0.08); padding: 0.7rem 1rem; border-radius: 10px; margin-bottom: 0.6rem;}
.stTabs [data-baseweb="tab-list"] {gap: 0.5rem;}
.stTabs [data-baseweb="tab"] {
    font-size: 1.02rem; font-weight: 600; padding: 0.5rem 1.1rem;
    border-radius: 12px 12px 0 0; background: rgba(139, 92, 246, 0.06);
}
div.stButton > button, div.stDownloadButton > button, div.stFormSubmitButton > button {
    border-radius: 12px; font-weight: 600; transition: all 0.15s ease-in-out;
}
div.stButton > button:hover, div.stDownloadButton > button:hover, div.stFormSubmitButton > button:hover {
    transform: translateY(-1px); box-shadow: 0 6px 18px rgba(139, 92, 246, 0.35);
}
</style>
"""


# ---------------- Keyword search (BM25) ----------------
def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


class BM25:
    """Classic BM25 keyword ranking, written from scratch."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.lens.mean()) if len(docs) else 1.0
        df = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query_tokens):
        s = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            for w in query_tokens:
                f = tf.get(w, 0)
                if f:
                    s[i] += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return s


# ---------------- Backend ----------------
def pick_model(client):
    """Selects a chat model that is currently available on Groq."""
    available = [m.id for m in client.models.list().data]
    for name in PREFERRED_MODELS:
        if name in available:
            return name
    for name in available:
        low = name.lower()
        if not any(x in low for x in ["whisper", "guard", "tts", "playai"]):
            return name
    return available[0]


def get_api_key():
    """Online (Streamlit Cloud): key from Secrets. On the laptop: key from groq_key.txt."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    with open("groq_key.txt", "r") as f:
        return f.read().strip()


@st.cache_resource
def load_everything():
    """Loads the index, chunks, embedding model, BM25 and Groq client once."""
    index = faiss.read_index("index.faiss")
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    embedder = SentenceTransformer(EMBED_MODEL)
    bm25 = BM25([tokenize(c["text"]) for c in chunks])
    client = Groq(api_key=get_api_key())
    model_name = pick_model(client)
    return index, chunks, embedder, bm25, client, model_name


def retrieve(question, mode, top_k, index, chunks, embedder, bm25):
    """Hybrid retrieval: FAISS (meaning) + BM25 (keywords), merged with RRF."""
    q = np.array(embedder.encode([question], normalize_embeddings=True), dtype="float32")
    sims, ids = index.search(q, index.ntotal)          # every chunk, best first
    similarity = {int(i): float(s) for s, i in zip(sims[0], ids[0]) if i != -1}
    semantic_rank = [int(i) for i in ids[0] if i != -1]

    kw_scores = bm25.scores(tokenize(question))
    keyword_rank = [int(i) for i in np.argsort(-kw_scores) if kw_scores[i] > 0]

    fused = Counter()
    if mode in ("hybrid", "semantic"):
        for r, i in enumerate(semantic_rank[:20]):
            fused[i] += 1 / (RRF_K + r + 1)
    if mode in ("hybrid", "keyword"):
        for r, i in enumerate(keyword_rank[:20]):
            fused[i] += 1 / (RRF_K + r + 1)
    if not fused:                                       # keyword search found nothing
        for r, i in enumerate(semantic_rank[:20]):
            fused[i] += 1 / (RRF_K + r + 1)

    top_sem, top_kw = set(semantic_rank[:top_k * 2]), set(keyword_rank[:top_k * 2])
    results = []
    for i, _ in fused.most_common(top_k):
        item = dict(chunks[i])
        item["similarity"] = similarity.get(i, 0.0)
        tags = []
        if i in top_sem:
            tags.append("meaning")
        if i in top_kw:
            tags.append("keyword")
        item["found_by"] = " + ".join(tags) if tags else "meaning"
        results.append(item)
    return results


def format_context(chunk_list):
    return "\n\n".join(f"[{c['source']} - page {c['page']}]\n{c['text']}" for c in chunk_list)


def stream_llm(client, model_name, messages, max_tokens=1500):
    """Yields the answer piece by piece (live typing effect)."""
    stream = client.chat.completions.create(
        model=model_name, messages=messages, temperature=0.2,
        max_tokens=max_tokens, stream=True,
    )
    for part in stream:
        if part.choices:
            delta = part.choices[0].delta.content
            if delta:
                yield delta


def call_llm(client, model_name, messages, max_tokens=1500, json_mode=False):
    kwargs = dict(model=model_name, messages=messages, temperature=0.3, max_tokens=max_tokens)
    if json_mode:
        try:
            r = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
            return r.choices[0].message.content
        except Exception as e:
            if "rate" in str(e).lower() or "429" in str(e):
                raise
    r = client.chat.completions.create(**kwargs)
    return r.choices[0].message.content


def chat_messages(question, found, history):
    messages = [{"role": "system", "content": CHAT_PROMPT}]
    for m in history[-HISTORY_TURNS:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({
        "role": "user",
        "content": f"Context from lectures:\n{format_context(found)}\n\nStudent question: {question}",
    })
    return messages


def lecture_chunks(chunks, lecture):
    """Chunks of one lecture (or all), evenly sampled to stay within limits."""
    selected = [c for c in chunks if lecture == "All lectures" or c["source"] == lecture]
    if len(selected) > MAX_PREP_CHUNKS:
        idx = np.linspace(0, len(selected) - 1, MAX_PREP_CHUNKS).astype(int)
        selected = [selected[i] for i in idx]
    return selected


def parse_quiz(raw):
    """Turns the model's JSON into a clean list of questions."""
    try:
        data = json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw or "", re.S)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except Exception:
            return []
    items = data.get("questions", []) if isinstance(data, dict) else data
    clean = []
    for q in items if isinstance(items, list) else []:
        try:
            options = [str(o) for o in q["options"]][:4]
            answer = int(q["answer"])
            if len(options) == 4 and 0 <= answer < 4 and str(q["question"]).strip():
                clean.append({
                    "question": str(q["question"]).strip(),
                    "options": options,
                    "answer": answer,
                    "explanation": str(q.get("explanation", "")).strip(),
                })
        except Exception:
            continue
    return clean


# ---------------- UI helpers ----------------
def show_sources(sources):
    with st.expander("📄 Sources (where this answer came from)"):
        chips = "".join(
            f"<span class='source-chip'>{s['source']} · p.{s['page']} · "
            f"{s['similarity']:.2f} · {s['found_by']}</span>"
            for s in sources
        )
        st.markdown(chips, unsafe_allow_html=True)


def stat(label, value):
    st.markdown(
        f"<div class='stat-card'><div class='label'>{label}</div>"
        f"<div class='value'>{value}</div></div>",
        unsafe_allow_html=True,
    )


def section(title, subtitle):
    st.markdown(f"<div class='section-title'>{title}</div><div class='section-sub'>{subtitle}</div>",
                unsafe_allow_html=True)


def friendly_error(e):
    text = str(e)
    if "rate" in text.lower() or "429" in text:
        st.error("⏳ The free API limit was reached for a moment. Please wait about a minute and try again.")
    else:
        st.error(f"⚠️ Something went wrong: {text}")


def chat_as_text(messages):
    lines = ["PDC Study Assistant - Chat History", ""]
    for m in messages:
        who = "You" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}:\n{m['content']}\n")
    return "\n".join(lines)


# ---------------- Page ----------------
st.set_page_config(page_title="PDC Study Assistant", page_icon="🎓", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

with st.spinner("Loading lectures, search index and model..."):
    index, chunks, embedder, bm25, client, model_name = load_everything()
lectures = sorted({c["source"] for c in chunks})

defaults = {"messages": [], "quiz": None, "quiz_id": 0, "quiz_submitted": False, "quiz_title": ""}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.markdown(
    "<div class='hero'>"
    "<div class='title'>🎓 PDC Study Assistant</div>"
    "<div class='subtitle'>An advanced RAG chatbot for Parallel &amp; Distributed Computing: "
    "chat with your lectures, take quizzes and prepare for your exam.</div>"
    "<div class='badges'>"
    f"<span class='badge'>📚 {len(lectures)} lectures</span>"
    f"<span class='badge'>🧩 {len(chunks)} chunks</span>"
    "<span class='badge'>🔀 Hybrid search</span>"
    "<span class='badge'>⚡ Live streaming</span>"
    "</div></div>",
    unsafe_allow_html=True,
)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")

    mode_label = st.radio("🔍 Search mode", list(SEARCH_MODES.keys()), index=0)
    search_mode = SEARCH_MODES[mode_label]
    top_k = st.slider("📑 Chunks per answer (Top-K)", min_value=2, max_value=8, value=4)

    st.markdown("### 📊 Dashboard")
    stat("LLM model", model_name)
    stat("Lecture files", len(lectures))
    stat("Text chunks", len(chunks))
    stat("Questions asked", sum(1 for m in st.session_state.messages if m["role"] == "user"))

    if st.session_state.messages:
        st.download_button(
            "⬇️ Download chat", data=chat_as_text(st.session_state.messages),
            file_name="pdc_chat_history.txt", mime="text/plain", width="stretch",
        )
        if st.button("🗑️ Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()

    with st.expander("📚 Lectures loaded"):
        for lec in lectures:
            st.markdown(f"- {lec}")

    with st.expander("🔍 How it works"):
        st.markdown(
            "<div class='flow'>1️⃣ Your question becomes an embedding<br>"
            "2️⃣ FAISS ranks chunks by meaning<br>"
            "3️⃣ BM25 ranks chunks by keywords<br>"
            "4️⃣ RRF merges both rankings<br>"
            "5️⃣ The LLM streams an answer from the top chunks<br>"
            "6️⃣ Sources are shown with every answer</div>",
            unsafe_allow_html=True,
        )

tab_chat, tab_quiz, tab_prep = st.tabs(["💬 Ask a Question", "🧠 Quiz", "📝 Exam Prep"])

# ---------------- Tab 1: Chat ----------------
with tab_chat:
    if not st.session_state.messages:
        section("👋 Start with a question", "Click an example or type your own question below.")
        cols = st.columns(len(EXAMPLE_QUESTIONS))
        for i, (col, q) in enumerate(zip(cols, EXAMPLE_QUESTIONS)):
            if col.button(q, key=f"example_{i}", width="stretch"):
                st.session_state.pending = q

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            if msg.get("sources"):
                show_sources(msg["sources"])

    typed = st.chat_input("Ask any PDC question...")
    question = typed or st.session_state.pop("pending", None)

    if question:
        history = list(st.session_state.messages)
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🤖"):
            answer, found = None, []
            try:
                with st.spinner("Searching the lectures..."):
                    found = retrieve(question, search_mode, top_k, index, chunks, embedder, bm25)
                answer = st.write_stream(
                    stream_llm(client, model_name, chat_messages(question, found, history))
                )
            except Exception as e:
                friendly_error(e)
        if answer:
            st.session_state.messages.append({"role": "user", "content": question})
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": found})
            st.rerun()

# ---------------- Tab 2: Quiz ----------------
with tab_quiz:
    section("🧠 Interactive Quiz", "Pick a lecture, answer the MCQs and get your score with explanations.")

    c1, c2, c3 = st.columns([2, 1.3, 1])
    quiz_lecture = c1.selectbox("📚 Lecture", ["All lectures"] + lectures, key="quiz_lecture")
    difficulty = c2.selectbox("🎚️ Difficulty", ["Easy", "Medium", "Hard"], index=1)
    quiz_n = c3.number_input("🔢 Questions", min_value=3, max_value=15, value=5)

    if st.button("🚀 Start new quiz", type="primary", width="stretch"):
        with st.spinner("Creating your quiz from the lectures..."):
            try:
                selected = lecture_chunks(chunks, quiz_lecture)
                messages = [
                    {"role": "system", "content": QUIZ_PROMPT},
                    {"role": "user", "content": f"Lecture content:\n{format_context(selected)}\n\n"
                                                f"Create {int(quiz_n)} {difficulty.lower()} MCQs."},
                ]
                questions = parse_quiz(call_llm(client, model_name, messages, max_tokens=3000, json_mode=True))
                if questions:
                    st.session_state.quiz = questions
                    st.session_state.quiz_id += 1
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_title = f"{quiz_lecture} · {difficulty}"
                else:
                    st.warning("The quiz could not be created this time. Please press Start new quiz again.")
            except Exception as e:
                friendly_error(e)

    quiz = st.session_state.quiz
    if quiz:
        qid = st.session_state.quiz_id
        submitted = st.session_state.quiz_submitted
        st.markdown(f"#### 📋 {st.session_state.quiz_title} · {len(quiz)} questions")

        with st.form(f"quiz_form_{qid}"):
            for i, q in enumerate(quiz):
                st.radio(
                    f"**Q{i + 1}. {q['question']}**", q["options"], index=None,
                    key=f"quiz_{qid}_{i}", disabled=submitted,
                )
                st.write("")
            check = st.form_submit_button("✅ Submit answers", type="primary",
                                          width="stretch", disabled=submitted)

        if check:
            picks = [st.session_state.get(f"quiz_{qid}_{i}") for i in range(len(quiz))]
            missing = sum(p is None for p in picks)
            if missing:
                st.warning(f"Please answer all questions first ({missing} left).")
            else:
                st.session_state.quiz_submitted = True
                st.rerun()

        if submitted:
            picks = [st.session_state.get(f"quiz_{qid}_{i}") for i in range(len(quiz))]
            correct = sum(p == q["options"][q["answer"]] for p, q in zip(picks, quiz))
            pct = round(100 * correct / len(quiz))
            remark = ("🏆 Excellent!" if pct >= 80 else "👍 Good job!" if pct >= 60
                      else "📖 Keep practising!" if pct >= 40 else "💪 Review the lecture and try again!")
            st.markdown(
                f"<div class='score-card'><div class='big'>{correct} / {len(quiz)}</div>"
                f"<div class='small'>{pct}% · {remark}</div></div>",
                unsafe_allow_html=True,
            )
            st.progress(pct / 100)

            for i, (p, q) in enumerate(zip(picks, quiz)):
                right = q["options"][q["answer"]]
                ok = p == right
                box = "result-good" if ok else "result-bad"
                mark = "✅ Correct" if ok else f"❌ Your answer: {p}"
                st.markdown(
                    f"<div class='{box}'><b>Q{i + 1}. {q['question']}</b><br>{mark}<br>"
                    f"<b>Correct answer:</b> {right}<br><i>{q['explanation']}</i></div>",
                    unsafe_allow_html=True,
                )

            b1, b2 = st.columns(2)
            if b1.button("🔄 Retry same quiz", width="stretch"):
                st.session_state.quiz_id += 1
                st.session_state.quiz_submitted = False
                st.rerun()
            if b2.button("🧹 Clear quiz", width="stretch"):
                st.session_state.quiz = None
                st.session_state.quiz_submitted = False
                st.rerun()
    else:
        st.info("👆 Choose a lecture and press **Start new quiz** to begin.")

# ---------------- Tab 3: Exam Prep ----------------
with tab_prep:
    section("📝 Exam Preparation", "Pick a lecture and what you need. The assistant prepares exam material from it.")

    c1, c2, c3 = st.columns([2, 2, 1])
    lecture = c1.selectbox("📚 Lecture", ["All lectures"] + lectures, key="prep_lecture")
    task = c2.selectbox("🎯 What do you need?", list(PREP_TASKS.keys()))
    n = c3.number_input("🔢 How many", min_value=3, max_value=20, value=8)

    if st.button("✨ Generate", type="primary", width="stretch"):
        selected = lecture_chunks(chunks, lecture)
        messages = [
            {"role": "system", "content": PREP_PROMPT},
            {"role": "user", "content": f"Lecture content:\n{format_context(selected)}\n\n"
                                        f"Task: {PREP_TASKS[task].format(n=int(n))}"},
        ]
        try:
            with st.container(border=True):
                st.markdown(f"#### {task} · {lecture}")
                text = st.write_stream(stream_llm(client, model_name, messages, max_tokens=2500))
            st.session_state.prep_result = {"title": f"{task} · {lecture}", "text": text}
            st.rerun()
        except Exception as e:
            friendly_error(e)

    if "prep_result" in st.session_state:
        result = st.session_state.prep_result
        with st.container(border=True):
            st.markdown(f"#### {result['title']}")
            st.markdown(result["text"])
        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Download as file", data=result["text"],
            file_name="pdc_exam_prep.md", mime="text/markdown", width="stretch",
        )
        if d2.button("🧹 Clear result", width="stretch"):
            del st.session_state.prep_result
            st.rerun()
    else:
        st.info("👆 Choose a lecture and a type, then press **Generate**.")
