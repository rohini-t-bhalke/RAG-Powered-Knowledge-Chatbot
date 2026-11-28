import streamlit as st
import hashlib
from groq import Groq
from utils import get_groq_api_key
from collections import Counter
from pathlib import Path
from pdf_loader import load_documents
from text_splitter import split_documents
from sensitive_data_detector import detect_sensitive_data, mask_sensitive_data
from vector_store import (
    add_documents, build_vector_store, clear_vector_store,
    get_retriever, load_vector_store, save_vector_store,
)
from rag_chatbot import RAGChatbot
from general_chatbot import GeneralChatbot
from utils import (
    ChatbotError, ConfigError, PDFProcessingError, VectorStoreError,
    format_sources, get_logger,
)

logger = get_logger("app")
SUPPORTED_TYPES = ["pdf", "docx", "pptx", "txt", "csv", "xlsx", "xlsm"]

st.set_page_config(
    page_title="RAG-Powered Company Knowledge Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root { --purple:#8b45ff; --blue:#13bfff; --ink:#05091a; }
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp {
  background:
    radial-gradient(ellipse at 78% 0%, rgba(91,35,190,.22), transparent 35%),
    radial-gradient(ellipse at 8% 100%, rgba(0,100,255,.16), transparent 34%),
    linear-gradient(135deg,#050817 0%,#080d20 54%,#030715 100%);
  color:#f4f3ff;
}
.block-container { max-width: 1800px; padding: 1.15rem 1.35rem 1.5rem; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none; }
h1,h2,h3,h4,p,label,span,div { color:inherit; }
p { color:#dce2ff; }
[data-testid="stFileUploader"] {
  background:linear-gradient(115deg,rgba(34,28,78,.92),rgba(12,32,70,.92));
  border:1px solid rgba(128,98,255,.56); border-radius:18px; padding:12px;
}
[data-testid="stFileUploaderDropzone"] { background:rgba(8,14,36,.42); border:1px dashed #7762dc; }
.stButton>button, .stDownloadButton>button {
  color:#fff; border:1px solid rgba(157,117,255,.65); border-radius:13px;
  background:linear-gradient(110deg,#743bff,#4355ff 62%,#08aef5);
  font-weight:700; min-height:2.7rem; transition:all .18s ease;
}
.stButton>button:hover { border-color:#62d9ff; box-shadow:0 0 20px rgba(81,99,255,.38); color:#fff; }
div[data-testid="stChatInput"] {
  border:1px solid #8257ff; border-radius:18px;
  box-shadow:0 0 18px rgba(100,71,255,.2); background:rgba(18,23,52,.95);
}
div[data-testid="stChatInput"] textarea { color:#fff; }
[data-testid="stChatMessage"] {
  background:linear-gradient(135deg,rgba(34,35,82,.94),rgba(20,29,62,.96));
  border:1px solid rgba(112,89,220,.38); border-radius:18px; padding:14px;
}
div[data-testid="stExpander"] {
  border:1px solid rgba(115,93,220,.48); border-radius:15px; background:rgba(19,24,53,.72);
}
[data-testid="stRadio"] > div { gap:12px; }
[data-testid="stRadio"] label {
  background:linear-gradient(135deg,rgba(28,29,62,.94),rgba(15,25,53,.96));
  border:1px solid rgba(116,99,185,.45); border-radius:16px; padding:12px 20px;
}
[data-testid="stRadio"] label p { font-weight:700; }
.hero-title { font-size:clamp(1.55rem,2.5vw,2.35rem); line-height:1.2; font-weight:850; margin:0; }
.gradient-text {
  background:linear-gradient(90deg,#c48aff,#a34dff,#30caff);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.subtle { color:#c5ccef; font-size:.98rem; }
.panel {
  border:1px solid rgba(126,98,220,.48); border-radius:20px;
  background:linear-gradient(130deg,rgba(24,25,57,.88),rgba(8,16,39,.92));
  box-shadow:0 12px 42px rgba(24,12,80,.18); padding:20px 22px; margin-bottom:16px;
}
.upload-heading { font-size:1.3rem; font-weight:800; margin-bottom:3px; }
.sidebar-title {
  font-size:1.75rem; line-height:1.25; text-align:center; font-weight:850;
  background:linear-gradient(90deg,#e58cff,#8f7bff,#4acbff);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.feature {
  background:rgba(16,31,65,.62); border:1px solid rgba(70,91,175,.16);
  border-radius:15px; padding:10px 12px; margin:8px 0; color:#e5eaff;
}
.online {
  display:inline-block; float:right; border:1px solid rgba(72,112,220,.4);
  background:rgba(21,39,83,.72); padding:9px 18px; border-radius:24px; font-weight:700;
}
.online-dot { color:#00e89a; }
div[data-testid="stAudioInput"] { border:1px solid rgba(110,85,220,.4); border-radius:16px; padding:10px; }
hr { border-color:rgba(119,105,208,.35); }
@media(max-width:900px) {
 .block-container { padding: .6rem .7rem; }
 .sidebar-title { font-size:1.35rem; }
}
</style>
""", unsafe_allow_html=True)

# Reference-matched neon dashboard refinements.
st.markdown("""
<style>
:root { --bg0:#020817; --bg1:#090f28; --violet:#813cff; --cyan:#13caff; }
.stApp {
 background:radial-gradient(ellipse at 77% 4%,rgba(92,39,208,.19),transparent 30%),
 radial-gradient(ellipse at 4% 74%,rgba(0,84,255,.13),transparent 27%),
 linear-gradient(112deg,#020817 0%,#070c20 48%,#020716 100%);
}
.block-container {max-width:1900px;padding:1.05rem 1.25rem 1.4rem;}
[data-testid="stHorizontalBlock"] {gap:1rem;}
div[data-testid="column"]:first-child {background:linear-gradient(180deg,rgba(1,11,31,.92),rgba(2,8,25,.88));border-right:1px solid rgba(36,104,255,.22);border-radius:0 0 18px 0;}
.sidebar-title {font-size:clamp(1.45rem,2vw,2rem);line-height:1.13;margin-top:8px;}
.feature {background:linear-gradient(100deg,rgba(16,36,82,.76),rgba(8,22,52,.6));border:1px solid rgba(49,98,224,.18);border-radius:19px;padding:11px 13px;box-shadow:inset 0 0 18px rgba(32,89,255,.05);font-size:.95rem;}
.feature small {color:#cbd5ff;font-size:.88rem;}
.hero-title {font-size:clamp(1.55rem,2.4vw,2.45rem);letter-spacing:-.045em;text-shadow:0 0 24px rgba(137,65,255,.13);}
.subtle {font-size:1.02rem;color:#d1d7f7;}
.online {padding:10px 18px;border-radius:22px;box-shadow:0 0 20px rgba(32,91,255,.12);}
.panel {background:linear-gradient(110deg,rgba(32,28,70,.88),rgba(9,28,67,.86));border:1px solid rgba(132,103,244,.5);border-radius:23px;padding:19px 23px;box-shadow:inset 0 1px 0 rgba(255,255,255,.035),0 10px 35px rgba(0,0,0,.12);}
[data-testid="stFileUploader"] {background:linear-gradient(110deg,rgba(24,25,61,.92),rgba(8,31,68,.9));border:1px solid rgba(104,92,220,.58);border-radius:18px;padding:10px 14px;}
[data-testid="stFileUploaderDropzone"] {background:rgba(5,12,32,.48);border:1px dashed rgba(130,104,255,.68);border-radius:13px;min-height:68px;}
[data-testid="stFileUploaderDropzone"] button {background:linear-gradient(110deg,#743dff,#4a43ed);color:white;border:0;border-radius:12px;font-weight:750;}
[data-testid="stRadio"] {margin:12px 0 16px;}
[data-testid="stRadio"] > div {display:flex;gap:14px;width:100%;}
[data-testid="stRadio"] label {flex:1;min-height:66px;display:flex;align-items:center;justify-content:center;background:linear-gradient(110deg,rgba(24,27,59,.96),rgba(14,22,49,.96));border:1px solid rgba(119,106,177,.42);border-radius:21px;padding:10px 16px;}
[data-testid="stRadio"] label:has(input:checked) {background:linear-gradient(110deg,#7738f5 0%,#4938e9 68%,#087ce8 100%);border:1px solid #b58bff;box-shadow:0 0 24px rgba(107,61,255,.34),0 0 8px rgba(0,198,255,.28);}
[data-testid="stRadio"] label p {font-weight:800;font-size:1.05rem;}
div[data-testid="stChatMessage"] {background:linear-gradient(120deg,rgba(39,39,91,.9),rgba(28,32,73,.92));border:1px solid rgba(122,101,219,.26);border-radius:20px;padding:14px 18px;}
div[data-testid="stChatInput"] {background:linear-gradient(110deg,rgba(22,28,62,.98),rgba(13,20,48,.98));border:2px solid #8051ff;border-radius:20px;box-shadow:0 0 17px rgba(103,67,255,.2),inset 0 0 15px rgba(24,157,255,.07);}
div[data-testid="stChatInput"] textarea {color:#f5f4ff!important;font-size:1.05rem;}
div[data-testid="stChatInput"] textarea::placeholder {color:#aab0d0;}
div[data-testid="stChatInput"] button {background:linear-gradient(135deg,#8c39ff,#4735e9);border-radius:50%;}
[data-testid="stAudioInput"] {background:rgba(23,27,65,.76);border:1px solid rgba(123,93,255,.45);border-radius:18px;padding:12px;}
div[data-testid="stExpander"] {background:linear-gradient(110deg,rgba(26,30,66,.86),rgba(14,21,48,.88));border:1px solid rgba(106,100,199,.45);border-radius:19px;}
div[data-testid="stExpander"] summary {font-weight:750;}
.stButton>button,.stDownloadButton>button {border-radius:13px;}
[data-testid="stAlert"] {border-radius:14px;}
hr {border-image:linear-gradient(90deg,#8d47ff,#15bfff) 1;}
@media(max-width:900px) {.block-container{padding:.55rem .6rem;}.hero-title{white-space:normal;}[data-testid="stRadio"]>div{flex-direction:column;}}
</style>
""", unsafe_allow_html=True)


def init_state():
    defaults = {
        "vector_store": None, "chatbot": None, "general_chatbot": None,
        "messages": [], "processed_files": [], "last_detection_summary": {},
        "last_detection_total": 0, "last_voice_hash": None, "chat_mode": "Company Documents",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()
if st.session_state.vector_store is None:
    restored = load_vector_store()
    if restored is not None:
        st.session_state.vector_store = restored

# Build the two assistants independently so General AI works before documents are uploaded.
if st.session_state.general_chatbot is None:
    try:
        st.session_state.general_chatbot = GeneralChatbot()
    except ConfigError as exc:
        st.error(f"Configuration error: {exc} Set GROQ_API_KEY in your local .env file. Never share that key publicly.")
        st.stop()

# Left brand rail and main workspace.
left, main = st.columns([0.225, 0.775], gap="large")
with left:
    robot_path = Path(__file__).parent / "assets" / "rag_robot_reference.png"
    if robot_path.exists():
        st.image(str(robot_path), use_container_width=True)
    st.markdown('<div class="sidebar-title">RAG-Powered<br>Company Knowledge<br>Chatbot</div>', unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#c4cbed;font-size:1.05rem'>Your Intelligent Assistant<br>for Company Information</p>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="feature">📄 &nbsp; Upload PDFs<br><small>&nbsp;&nbsp;&nbsp;&nbsp; & Get Instant Answers</small></div>', unsafe_allow_html=True)
    st.markdown('<div class="feature">🧠 &nbsp; Powered by RAG<br><small>&nbsp;&nbsp;&nbsp;&nbsp; (Retrieval-Augmented Generation)</small></div>', unsafe_allow_html=True)
    st.markdown('<div class="feature">🎙️ &nbsp; Ask via Text or Voice</div>', unsafe_allow_html=True)
    st.markdown('<div class="feature">⚡ &nbsp; Accurate · Reliable · Smart</div>', unsafe_allow_html=True)
    st.markdown("<br><p style='text-align:center;color:#d5c8ff;font-size:1.25rem;font-style:italic'>Ask · Explore · Discover</p>", unsafe_allow_html=True)
    if st.session_state.processed_files:
        with st.expander("Indexed files"):
            for name in sorted(set(st.session_state.processed_files)):
                st.write("• " + name)

with main:
    head_a, head_b = st.columns([.84,.16], vertical_alignment="center")
    with head_a:
        st.markdown('<h1 class="hero-title">🏛️ RAG-Powered Company <span class="gradient-text">Knowledge Chatbot</span></h1>', unsafe_allow_html=True)
        st.markdown('<p class="subtle">Get accurate answers from your company documents using the power of RAG + AI</p>', unsafe_allow_html=True)
    with head_b:
        st.markdown('<div class="online"><span class="online-dot">●</span> &nbsp;Online</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel"><div class="upload-heading">☁️ &nbsp; Upload Company Documents</div><p class="subtle">Upload one or more files to query your company knowledge base.</p></div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Choose PDF / DOCX / PPTX / TXT / CSV / Excel files",
        type=SUPPORTED_TYPES, accept_multiple_files=True,
        help="Supported: PDF, DOCX, PPTX, TXT, CSV and Excel (.xlsx/.xlsm). Scanned PDFs may need OCR.",
        label_visibility="collapsed",
    )
    upload_a, upload_b, upload_c = st.columns([.28,.24,.48], vertical_alignment="center")
    with upload_a:
        process_clicked = st.button("📎  Process & Index Files", type="primary", use_container_width=True)
    with upload_b:
        clear_clicked = st.button("Clear Database", use_container_width=True)
    with upload_c:
        mask_before_index = st.checkbox("Mask detected sensitive information", value=True)

    if clear_clicked:
        clear_vector_store()
        st.session_state.vector_store = None
        st.session_state.chatbot = None
        st.session_state.messages = []
        st.session_state.processed_files = []
        st.session_state.last_detection_summary = {}
        st.session_state.last_detection_total = 0
        st.success("Vector database cleared. Upload documents to build a new knowledge base.")

    if process_clicked:
        if not uploaded_files:
            st.warning("Please choose at least one document first.")
        else:
            with st.spinner("Reading files, scanning sensitive patterns, chunking and indexing..."):
                try:
                    docs = load_documents(uploaded_files, [f.name for f in uploaded_files])
                    summary = Counter()
                    detected_documents = 0
                    for doc in docs:
                        found = detect_sensitive_data(doc.page_content)
                        if found:
                            detected_documents += 1
                            summary.update(found)
                        if mask_before_index:
                            doc.page_content, _ = mask_sensitive_data(doc.page_content)
                    chunks = split_documents(docs)
                    if not chunks:
                        st.warning("No text chunks were created. Check the uploaded documents.")
                    else:
                        store = build_vector_store(chunks) if st.session_state.vector_store is None else add_documents(st.session_state.vector_store, chunks)
                        save_vector_store(store)
                        st.session_state.vector_store = store
                        st.session_state.chatbot = None
                        st.session_state.processed_files.extend([f.name for f in uploaded_files])
                        st.session_state.last_detection_summary = dict(summary)
                        st.session_state.last_detection_total = detected_documents
                        st.success(f"Processed {len(uploaded_files)} selected file(s) into {len(chunks)} searchable chunks.")
                        if summary:
                            st.warning(f"Sensitive patterns were found in {detected_documents} document section(s).")
                        else:
                            st.info("No supported sensitive-data patterns were detected. This does not guarantee that a file contains no sensitive information.")
                except PDFProcessingError as exc:
                    st.error(f"Document processing error: {exc}")
                except VectorStoreError as exc:
                    st.error(f"Vector store error: {exc}")
                except Exception as exc:
                    logger.exception("Unexpected error while processing documents")
                    st.error(f"Unexpected error: {exc}")

    if st.session_state.last_detection_summary:
        with st.expander("🔐 Sensitive information scan results"):
            st.caption(f"Detected in {st.session_state.last_detection_total} document section(s). Counts are pattern matches and may include false positives.")
            for label, count in st.session_state.last_detection_summary.items():
                st.write(f"- **{label}:** {count}")
            st.caption("If masking was enabled, detected patterns were masked before indexing.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.session_state.chat_mode = st.radio(
        "Choose chat mode",
        ["✨  Company Documents", "⚡  General AI"],
        horizontal=True, label_visibility="collapsed",
        key="mode_selector",
    )
    document_mode = st.session_state.chat_mode.startswith("✨")

    if document_mode and st.session_state.vector_store is None:
        st.info("Upload and process company documents above to enable document-grounded answers. You can switch to General AI anytime.")
    if document_mode and st.session_state.vector_store is not None and st.session_state.chatbot is None:
        try:
            retriever = get_retriever(st.session_state.vector_store, k=12)
            st.session_state.chatbot = RAGChatbot(retriever=retriever, k=12)
        except ConfigError as exc:
            st.error(f"Could not initialize document chat: {exc}")
            st.stop()

    with st.expander("⚙️ Chat settings"):
        top_k = st.slider("Chunks retrieved per question (k)", 2, 10, 4)
        show_sources = st.checkbox("Show source document & page/slide", value=True)
        response_language = st.selectbox(
            "Response language",
            ["English", "Hindi", "Kannada", "Marathi", "Telugu", "Tamil", "Bengali",
             "Gujarati", "Malayalam", "Punjabi", "Urdu", "Spanish", "French",
             "German", "Arabic", "Portuguese", "Japanese"],
        )

    if not st.session_state.messages:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown("**Hello! 👋**\\n\\nI’m your RAG-powered assistant. Ask me anything about your company documents or anything else!")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else None):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 Sources"):
                    st.text(msg["sources"])

    st.markdown("##### 🎙️ Or ask using your voice")
    voice_audio = st.audio_input("Record your question", sample_rate=16000, label_visibility="collapsed")
    if voice_audio is not None:
        audio_hash = hashlib.sha256(voice_audio.getvalue()).hexdigest()
        if st.session_state.get("last_voice_hash") != audio_hash:
            try:
                with st.spinner("Transcribing your voice..."):
                    groq_client = Groq(api_key=get_groq_api_key())
                    transcript = groq_client.audio.transcriptions.create(
                        file=("voice_question.wav", voice_audio.getvalue()),
                        model="whisper-large-v3-turbo", response_format="text",
                    )
                    voice_question = str(transcript).strip()
                    st.session_state.last_voice_hash = audio_hash
                    if voice_question:
                        st.session_state["voice_transcript_to_send"] = voice_question
                    else:
                        st.warning("No speech was detected. Please try recording again.")
            except Exception as exc:
                st.error(f"Voice transcription failed. Check your Groq API key and internet connection. Details: {exc}")

    if st.session_state.get("voice_transcript_to_send"):
        st.text_area("Recognized voice text", key="recognized_voice_text", value=st.session_state.voice_transcript_to_send)
        if st.button("Send voice question", type="primary"):
            st.session_state["pending_prompt"] = st.session_state.recognized_voice_text
            st.session_state["voice_transcript_to_send"] = None
            st.rerun()

    question = st.chat_input("Type your question here...")
    if not question and st.session_state.get("pending_prompt"):
        question = st.session_state.pop("pending_prompt")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Searching company knowledge..." if document_mode else "Thinking..."):
                try:
                    sources = ""
                    if document_mode and st.session_state.vector_store is not None:
                        # Rebuild retriever if the user changes k in settings.
                        retriever = get_retriever(st.session_state.vector_store, k=top_k)
                        st.session_state.chatbot = RAGChatbot(retriever=retriever, k=top_k)
                        result = st.session_state.chatbot.ask(question, response_language=response_language)
                        answer = result["answer"]
                        sources = format_sources(result["source_documents"]) if show_sources else ""
                        if not result["source_documents"]:
                            answer = st.session_state.general_chatbot.ask(question, response_language=response_language)
                            sources = ""
                    else:
                        answer = st.session_state.general_chatbot.ask(question, response_language=response_language)
                    st.markdown(answer)
                    if sources:
                        with st.expander("📚 Sources"):
                            st.text(sources)
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                except ChatbotError as exc:
                    error_msg = f"⚠️ {exc}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
                except Exception as exc:
                    logger.exception("Unexpected error while answering question")
                    error_msg = f"⚠️ Unexpected error: {exc}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

    with st.expander("📚 Sources", expanded=False):
        st.caption("View the source documents used for the latest document-grounded answer. Source details appear below each answer when available.")
        latest_sources = next((m.get("sources") for m in reversed(st.session_state.messages) if m.get("sources")), "")
        if latest_sources:
            st.text(latest_sources)
        else:
            st.caption("No document sources for the latest answer.")
    