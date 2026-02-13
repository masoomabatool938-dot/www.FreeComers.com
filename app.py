import streamlit as st
from transformers import pipeline
import json, os, re
import pandas as pd
from dotenv import load_dotenv
from auth import register_user, login_user

# ===== LOAD ENV =====
load_dotenv()

# ===== GEMINI (NEW SDK) =====
from google import genai
from google.genai import types

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# =====================
# CONFIG
# =====================
CHAT_FILE = "chats.json"
MOOD_FILE = "moods.json"

st.set_page_config(
    page_title="Mind Talk",
    page_icon="🧠",
    layout="wide"
)

# =====================
# SESSION INIT
# =====================
for k, v in {
    "logged_in": False,
    "username": None,
    "current_chat": None,
    "page": "Chat"
}.items():
    st.session_state.setdefault(k, v)

# =====================
# HELPERS
# =====================
def load_json(p):
    return json.load(open(p)) if os.path.exists(p) else {}

def save_json(p, d):
    json.dump(d, open(p, "w"), indent=4)

# =====================
# GEMINI TIP FUNCTION
# =====================
def get_gemini_tip(emotion):
    try:
        prompt = (
            f"You are a supportive mental health assistant. "
            f"The user is feeling {emotion}. "
            f"Give ONE short, kind, practical tip (max 5 sentences)."
        )

        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=100
            )
        )

        return response.text.strip()

    except Exception as e:
        print("❌ Gemini error:", e)
        return "Take a slow breath and be kind to yourself."

# =====================
# LOGIN / REGISTER
# =====================
st.markdown("<h1 style='text-align:center'>🧠 Mind Talk</h1>", unsafe_allow_html=True)
st.caption("Emotional Support Chatbot with AI + Analytics")

if not st.session_state.logged_in:
    col1, col2, col3 = st.columns([2,3,2])
    with col2:
        choice = st.radio("Choose option", ["Login", "Register"])
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")

        if st.button(choice):
            if choice == "Login" and login_user(u, p):
                st.session_state.logged_in = True
                st.session_state.username = u
                st.rerun()
            elif choice == "Register" and register_user(u, p):
                st.success("Registered! Please login.")
            else:
                st.error("Invalid credentials")
    st.stop()

# =====================
# LOAD MODELS
# =====================
@st.cache_resource
def load_models():
    return (
        pipeline("text-classification", model="./model", tokenizer="./model"),
        pipeline("text-classification", model="SamLowe/roberta-base-go_emotions"),
        pipeline("text-classification", model="cardiffnlp/twitter-roberta-base-emotion-latest")
    )

m_local, m_go, m_tw = load_models()

# =====================
# RULES & ENSEMBLE
# =====================
def is_greeting(t):
    return t.lower().strip() in ["hi","hello","hey","good morning","good evening"]

def grief(t):
    return bool(re.search(r'\b(died|death|loss|passed away|funeral|lost my)\b', t.lower()))

def detect_emotion(t):
    res = [m_local(t)[0], m_go(t)[0], m_tw(t)[0]]
    mapping = {"happy":"joy","amusement":"joy"}
    votes={}
    for r in res:
        e = mapping.get(r["label"].lower(), r["label"].lower())
        votes.setdefault(e,[]).append(r["score"])
    emo = max(votes, key=lambda x: sum(votes[x])/len(votes[x]))
    conf = sum(votes[emo])/len(votes[emo])
    return emo, conf

# =====================
# SIDEBAR
# =====================
with st.sidebar:
    st.markdown(f"### 👤 {st.session_state.username}")
    if st.button("💬 Chat"): st.session_state.page="Chat"; st.rerun()
    if st.button("📊 Dashboard"): st.session_state.page="Dashboard"; st.rerun()
    if st.button("🚪 Logout"):
        st.session_state.logged_in=False
        st.rerun()

# =====================
# DASHBOARD
# =====================
if st.session_state.page == "Dashboard":
    st.header("📊 Mood Dashboard")
    moods = load_json(MOOD_FILE).get(st.session_state.username, {})
    if not moods:
        st.info("No data yet. Start chatting 🙂")
        st.stop()

    c1,c2,c3 = st.columns(3)
    c1.metric("🙂 Joy", moods.get("joy",0))
    c2.metric("😢 Sadness", moods.get("sadness",0))
    c3.metric("😨 Fear", moods.get("fear",0))

    c4,c5,c6 = st.columns(3)
    c4.metric("😡 Anger", moods.get("anger",0))
    c5.metric("❤️ Love", moods.get("love",0))
    c6.metric("😲 Surprise", moods.get("surprise",0))

    df = pd.DataFrame(moods.items(), columns=["Emotion","Count"])
    st.subheader("📈 Mood Distribution")
    st.bar_chart(df.set_index("Emotion"))
    st.stop()

# =====================
# CHAT PAGE
# =====================
chats = load_json(CHAT_FILE)
user_chats = chats.get(st.session_state.username, {})

with st.sidebar:
    st.markdown("---")
    if st.button("➕ New Chat"):
        cid=f"Chat {len(user_chats)+1}"
        user_chats[cid]=[{"role":"assistant","content":"Hello 😊 How are you feeling today?"}]
        chats[st.session_state.username]=user_chats
        save_json(CHAT_FILE,chats)
        st.session_state.current_chat=cid
        st.rerun()

    st.markdown("#### 💬 Conversations")
    for cid in user_chats:
        if st.button(cid, key=cid):
            st.session_state.current_chat=cid
            st.rerun()

if not st.session_state.current_chat:
    st.info("👈 Start a new chat")
    st.stop()

msgs = user_chats[st.session_state.current_chat]

# =====================
# CHAT UI
# =====================
_, chat_col, _ = st.columns([1,5,1])
with chat_col:
    for m in msgs:
        st.chat_message(m["role"]).write(m["content"])

    if prompt := st.chat_input("Type your message..."):
        msgs.append({"role":"user","content":prompt})
        st.chat_message("user").write(prompt)

        if is_greeting(prompt):
            reply="Hello 😊 How are you feeling today?"
            emo=None
        else:
            emo,conf=detect_emotion(prompt)
            if grief(prompt):
                reply="I'm really sorry for your loss. I'm here for you 💙"
            elif conf<0.6:
                reply="I'm listening. Please tell me more."
            else:
                tip = get_gemini_tip(emo)
                reply = f"It seems you're feeling **{emo}**.\n\n💡 **Tip:** {tip}"

        msgs.append({"role":"assistant","content":reply})
        st.chat_message("assistant").write(reply)

        chats[st.session_state.username][st.session_state.current_chat]=msgs
        save_json(CHAT_FILE,chats)

        if emo:
            moods=load_json(MOOD_FILE)
            moods.setdefault(st.session_state.username,
                {"joy":0,"sadness":0,"fear":0,"anger":0,"love":0,"surprise":0})
            if emo in moods[st.session_state.username]:
                moods[st.session_state.username][emo]+=1
            save_json(MOOD_FILE,moods)
