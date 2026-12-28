import streamlit as st
import pandas as pd
import sqlite3
import hashlib
import secrets
import json
import re
import random
import os
from datasets import load_dataset
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="AI Quiz & MCQ Generator", page_icon="📝", layout="wide")

DB_PATH = "quiz_system.db"

def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    with get_conn() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            role TEXT
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS quizzes(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            topic TEXT,
            difficulty TEXT,
            questions TEXT,
            instructor TEXT,
            available INTEGER DEFAULT 1
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS attempts(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            quiz_id INTEGER,
            score INTEGER,
            total INTEGER,
            percentage REAL,
            date TEXT DEFAULT CURRENT_TIMESTAMP
        )""")

init_db()

@st.cache_data(show_spinner="Loading AllenAI SciQ dataset...")
def load_sciq():
    dataset = load_dataset("allenai/sciq", split="train")
    df = pd.DataFrame(dataset)
    df = df.dropna(subset=[
        "question", "correct_answer", "distractor1", "distractor2", "distractor3"
    ])
    df = df.drop_duplicates(subset=["question"])
    df["support"] = df["support"].fillna("")
    return df.reset_index(drop=True)

def hash_password(password, salt=None):
    if salt is None:
        salt = secrets.token_hex(16)
    hashed = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 100000
    ).hex()
    return salt + ":" + hashed

def verify_password(password, stored):
    try:
        salt, old_hash = stored.split(":")
        return hash_password(password, salt).split(":")[1] == old_hash
    except Exception:
        return False

def signup(username, password, role):
    username = username.strip()
    if not username or not password:
        return False, "Please enter username and password."
    if len(password) < 6:
        return False, "Password must contain at least 6 characters."
    try:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO users(username,password,role) VALUES(?,?,?)",
                (username, hash_password(password), role)
            )
        return True, "Account created successfully. Please log in."
    except sqlite3.IntegrityError:
        return False, "This username already exists."

def login(username, password):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT password, role FROM users WHERE username=?",
            (username.strip(),)
        ).fetchone()
    if row and verify_password(password, row[0]):
        return True, row[1]
    return False, None

def extract_text(uploaded_file):
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".txt"):
            return uploaded_file.getvalue().decode("utf-8", errors="ignore")
        if name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        if name.endswith(".docx"):
            doc = Document(uploaded_file)
            return "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        st.error(f"Could not read the uploaded file: {e}")
    return ""

def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()

def get_distractors(answer, sci_df, count=3):
    candidates = []
    if sci_df is not None and not sci_df.empty:
        for _, row in sci_df.iterrows():
            for col in ["correct_answer", "distractor1", "distractor2", "distractor3"]:
                value = str(row[col]).strip()
                if value.lower() != answer.lower() and value not in candidates:
                    if len(value.split()) <= 8 and len(value) < 80:
                        candidates.append(value)
            if len(candidates) >= 40:
                break
    random.shuffle(candidates)
    if len(candidates) < count:
        fallback = ["Concept A", "Concept B", "Concept C", "Concept D", "Concept E"]
        candidates.extend(x for x in fallback if x.lower() != answer.lower())
    return candidates[:count]

def generate_from_notes(text, topic, number, difficulty, sci_df):
    text = clean_text(text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if len(s.split()) >= 5 and len(s) < 300]
    if len(sentences) < 2:
        return [], "Please provide more meaningful lecture content."

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(sentences)
        scores = matrix.sum(axis=1).A1
        ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    except Exception:
        ranked = list(range(len(sentences)))

    questions, seen = [], set()
    for index in ranked:
        sentence = sentences[index]
        words = re.findall(r"\b[A-Za-z][A-Za-z-]{3,}\b", sentence)
        if len(words) < 5:
            continue
        candidates = words if difficulty == "Easy" else sorted(words, key=len, reverse=True)
        answer = next((w for w in candidates if w.lower() not in {
            "this", "that", "these", "those", "which", "where", "there",
            "their", "about", "because", "their", "therefore"
        }), None)
        if not answer:
            continue
        question = re.sub(
            r"\b" + re.escape(answer) + r"\b",
            "________",
            sentence,
            count=1,
            flags=re.IGNORECASE
        )
        if question.lower() in seen:
            continue
        seen.add(question.lower())
        options = [answer] + get_distractors(answer, sci_df)
        options = list(dict.fromkeys(options))
        while len(options) < 4:
            options.append(f"Option {len(options) + 1}")
        options = options[:4]
        random.shuffle(options)
        questions.append({
            "question": question,
            "options": options,
            "answer": answer,
            "explanation": sentence,
            "topic": topic or "General",
            "source": "Uploaded lecture notes"
        })
        if len(questions) >= number:
            break
    return questions, f"Generated {len(questions)} questions from lecture notes."

def generate_from_sciq(number, topic, sci_df):
    if sci_df is None or sci_df.empty:
        return [], "SciQ dataset is not available."
    sample = sci_df.sample(n=min(number, len(sci_df)))
    questions = []
    for _, row in sample.iterrows():
        options = [
            str(row["correct_answer"]),
            str(row["distractor1"]),
            str(row["distractor2"]),
            str(row["distractor3"])
        ]
        if len(set(options)) < 4:
            continue
        random.shuffle(options)
        questions.append({
            "question": str(row["question"]),
            "options": options,
            "answer": str(row["correct_answer"]),
            "explanation": str(row["support"]),
            "topic": topic or "Science",
            "source": "AllenAI SciQ dataset"
        })
    return questions, f"Generated {len(questions)} questions from SciQ dataset."

def save_quiz(title, topic, difficulty, questions, instructor):
    with get_conn() as conn:
        cur = conn.execute("""
            INSERT INTO quizzes(title,topic,difficulty,questions,instructor,available)
            VALUES(?,?,?,?,?,1)
        """, (title, topic, difficulty, json.dumps(questions), instructor))
        return cur.lastrowid

def get_available_quizzes():
    with get_conn() as conn:
        return conn.execute("""
            SELECT id, title, topic, difficulty
            FROM quizzes WHERE available=1 ORDER BY id DESC
        """).fetchall()

def get_quiz(quiz_id):
    with get_conn() as conn:
        return conn.execute(
            "SELECT id,title,topic,difficulty,questions FROM quizzes WHERE id=? AND available=1",
            (quiz_id,)
        ).fetchone()

def save_attempt(username, quiz_id, score, total):
    percentage = round(score / total * 100, 2) if total else 0
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO attempts(username,quiz_id,score,total,percentage)
            VALUES(?,?,?,?,?)
        """, (username, quiz_id, score, total, percentage))
    return percentage

def show_login():
    st.title("📝 AI Quiz & MCQ Generator")
    st.write("Create quizzes from lecture notes or the AllenAI SciQ dataset, then let students attempt them.")
    login_tab, signup_tab = st.tabs(["Login", "Sign Up"])
    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Login", use_container_width=True)
        if submitted:
            ok, role = login(username, password)
            if ok:
                st.session_state.username = username.strip()
                st.session_state.role = role
                st.success(f"Welcome! Logged in as {role}.")
                st.rerun()
            else:
                st.error("Invalid username or password.")
    with signup_tab:
        with st.form("signup_form"):
            new_username = st.text_input("Choose username")
            new_password = st.text_input("Choose password", type="password")
            role = st.selectbox("Account type", ["Instructor", "Student"])
            submitted = st.form_submit_button("Create Account", use_container_width=True)
        if submitted:
            ok, message = signup(new_username, new_password, role)
            (st.success if ok else st.error)(message)

def instructor_dashboard(sci_df):
    st.header("👩‍🏫 Instructor Dashboard")
    st.caption("Create a quiz using the SciQ dataset or your own lecture material.")
    with st.form("create_quiz_form"):
        title = st.text_input("Quiz Title", placeholder="Introduction to Artificial Intelligence")
        topic = st.text_input("Topic", placeholder="Artificial Intelligence")
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
        number = st.number_input("Number of Questions", min_value=1, max_value=20, value=5)
        source = st.radio("Question Source", ["SciQ Dataset", "Lecture Notes"], horizontal=True)
        notes = ""
        uploaded = None
        if source == "Lecture Notes":
            uploaded = st.file_uploader("Upload lecture material", type=["pdf", "docx", "txt"])
            notes = st.text_area("Or paste lecture notes here", height=160)
        submitted = st.form_submit_button("Generate Quiz Preview", use_container_width=True)

    if submitted:
        if not title.strip() or not topic.strip():
            st.error("Please enter both quiz title and topic.")
            return
        if source == "SciQ Dataset":
            questions, message = generate_from_sciq(int(number), topic, sci_df)
        else:
            content = (notes or "") + "\n" + extract_text(uploaded)
            questions, message = generate_from_notes(content, topic, int(number), difficulty, sci_df)
        st.session_state.preview_questions = questions
        st.session_state.preview_info = {
            "title": title, "topic": topic, "difficulty": difficulty,
            "source": source, "instructor": st.session_state.username
        }
        st.info(message)

    questions = st.session_state.get("preview_questions", [])
    info = st.session_state.get("preview_info")
    if questions and info and info["instructor"] == st.session_state.username:
        st.subheader("Quiz Preview")
        for i, q in enumerate(questions, 1):
            with st.expander(f"Question {i}: {q['question']}", expanded=(i == 1)):
                for j, option in enumerate(q["options"]):
                    st.write(f"{chr(65+j)}. {option}")
                st.write(f"**Correct answer:** {q['answer']}")
                st.write(f"**Explanation:** {q['explanation']}")
        if st.button("Publish Quiz", type="primary", use_container_width=True):
            quiz_id = save_quiz(
                info["title"], info["topic"], info["difficulty"],
                questions, st.session_state.username
            )
            st.success(f"Quiz published successfully! Quiz ID: {quiz_id}")
            st.session_state.preview_questions = []
            st.session_state.preview_info = None

    st.divider()
    st.subheader("Your Published Quizzes")
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT id,title,topic,difficulty FROM quizzes
            WHERE instructor=? ORDER BY id DESC
        """, (st.session_state.username,)).fetchall()
    if rows:
        st.dataframe(pd.DataFrame(rows, columns=["Quiz ID", "Title", "Topic", "Difficulty"]),
                     use_container_width=True, hide_index=True)
    else:
        st.info("You have not published any quizzes yet.")

def student_dashboard():
    st.header("🎓 Student Dashboard")
    rows = get_available_quizzes()
    if not rows:
        st.info("No published quizzes are available yet.")
    else:
        labels = {f"ID {r[0]} | {r[1]} | {r[2]} | {r[3]}": r[0] for r in rows}
        chosen = st.selectbox("Select a quiz", list(labels.keys()))
        quiz_id = labels[chosen]
        row = get_quiz(quiz_id)
        if row:
            questions = json.loads(row[4])
            st.subheader(row[1])
            st.caption(f"Topic: {row[2]} | Difficulty: {row[3]} | Questions: {len(questions)}")
            with st.form(f"attempt_{quiz_id}"):
                answers = []
                for i, q in enumerate(questions, 1):
                    st.markdown(f"**Q{i}. {q['question']}**")
                    choices = [f"{chr(65+j)}. {option}" for j, option in enumerate(q["options"])]
                    selected = st.radio("Choose one answer:", choices, key=f"q_{quiz_id}_{i}")
                    answers.append(selected)
                submitted = st.form_submit_button("Submit Quiz", type="primary", use_container_width=True)
            if submitted:
                score = 0
                results = []
                for q, selected in zip(questions, answers):
                    selected_value = selected.split(". ", 1)[1] if ". " in selected else selected
                    correct = q["answer"]
                    is_correct = selected_value == correct
                    score += int(is_correct)
                    results.append((q, selected_value, is_correct))
                percentage = save_attempt(st.session_state.username, quiz_id, score, len(questions))
                st.session_state.last_result = {
                    "score": score, "total": len(questions),
                    "percentage": percentage, "details": results
                }
        result = st.session_state.get("last_result")
        if result:
            st.divider()
            st.subheader("Your Quiz Result")
            c1, c2, c3 = st.columns(3)
            c1.metric("Score", f"{result['score']}/{result['total']}")
            c2.metric("Percentage", f"{result['percentage']}%")
            c3.metric("Incorrect", result["total"] - result["score"])
            for i, (q, selected, correct_flag) in enumerate(result["details"], 1):
                with st.expander(f"Q{i}: {'Correct' if correct_flag else 'Incorrect'}"):
                    st.write(f"Your answer: {selected}")
                    st.write(f"Correct answer: {q['answer']}")
                    st.write(f"Explanation: {q['explanation']}")

    st.divider()
    st.subheader("Your Attempt History")
    with get_conn() as conn:
        history = conn.execute("""
            SELECT quiz_id, score, total, percentage, date
            FROM attempts WHERE username=? ORDER BY id DESC
        """, (st.session_state.username,)).fetchall()
    if history:
        st.dataframe(pd.DataFrame(history, columns=[
            "Quiz ID", "Score", "Total", "Percentage", "Date"
        ]), use_container_width=True, hide_index=True)
    else:
        st.info("No quiz attempts yet.")

if "username" not in st.session_state:
    st.session_state.username = None
if "role" not in st.session_state:
    st.session_state.role = None
if "preview_questions" not in st.session_state:
    st.session_state.preview_questions = []
if "preview_info" not in st.session_state:
    st.session_state.preview_info = None

with st.sidebar:
    st.title("AI Quiz Generator")
    st.write("**Dataset:** AllenAI SciQ")
    st.write("**Question sources:** SciQ Dataset and Lecture Notes")
    if st.session_state.username:
        st.success(f"Logged in: {st.session_state.username}")
        st.write(f"Role: {st.session_state.role}")
        if st.button("Logout", use_container_width=True):
            for key in ["username", "role", "preview_questions", "preview_info", "last_result"]:
                st.session_state.pop(key, None)
            st.rerun()

if not st.session_state.username:
    show_login()
else:
    try:
        sci_df = load_sciq()
        st.sidebar.success(f"SciQ loaded: {len(sci_df):,} questions")
    except Exception as e:
        sci_df = pd.DataFrame()
        st.sidebar.error("SciQ dataset could not be loaded.")
        st.error(f"Dataset loading error: {e}")

    if st.session_state.role == "Instructor":
        instructor_dashboard(sci_df)
    elif st.session_state.role == "Student":
        student_dashboard()
