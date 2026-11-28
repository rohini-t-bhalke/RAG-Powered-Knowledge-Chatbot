# RAG-Powered Company Knowledge Chatbot

This is an upgrade of the existing Streamlit + LangChain + FAISS + Groq project. The project title remains unchanged.

## Features included

- Multi-format upload: PDF, DOCX, PPTX, TXT, CSV and Excel (`.xlsx` / `.xlsm`).
- Pattern-based sensitive-information scanning for email addresses, phone-like numbers, employee IDs, PAN/Aadhaar-like number patterns, and selected API-key formats.
- Optional masking of detected patterns before chunking and indexing (enabled by default in the interface).
- Existing RAG chat workflow and source display retained.
- Voice recording on the single Execution Page using Streamlit audio input and Groq Whisper (`whisper-large-v3-turbo`) transcription.
- Multilingual response selector: English, Hindi, Kannada, Marathi, Telugu, Tamil, Bengali, Gujarati, Malayalam, Punjabi, Urdu, Spanish, French, German, Arabic, Portuguese and Japanese.
- Voice transcription detects the spoken language automatically; users can review and edit the transcript before sending it.
- General AI and document-grounded RAG responses follow the selected response language.
- Source metadata includes PDF page numbers, PowerPoint slide numbers and Excel sheet names where available.

**Important:** detection is best-effort and may miss sensitive information or flag ordinary numbers. It is not a complete data-loss-prevention system. Review documents before use. Scanned PDFs need OCR, which is not included in this stage. Only upload documents you are authorized to process.

## Setup on Windows / VS Code

1. Extract this ZIP to a normal project folder. Do not copy your old `venv` or `.env` into the ZIP.
2. Open the extracted folder in VS Code.
3. Open **Terminal → New Terminal** and select **Command Prompt** if PowerShell activation gives you an execution-policy error.
4. Create and activate a new environment:

   ```bat
   python -m venv venv
   venv\Scripts\activate.bat
   ```

5. Install packages:

   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. Create your local `.env` file by copying `.env.example` to `.env`, then put your own Groq API key in it. Keep `.env` private.
7. Start the app:

   ```bat
   python -m streamlit run app.py
   ```

8. In the browser, upload documents, leave **Mask detected sensitive information before indexing** checked if you want masking, then click **Process documents**. Choose a response language in the sidebar. Ask questions in the chat box or record a voice question in the Voice input section. Review the recognized transcript and select **Send voice question**.

## Voice and language notes

- Microphone permission must be allowed in the browser. Use a secure localhost session or HTTPS for microphone access.
- Voice transcription requires a working Groq API key and internet connection. The app sends the recorded audio to Groq Whisper for transcription.
- The language selector controls the language of generated answers. Voice transcription attempts to recognize the spoken language automatically; accuracy depends on audio quality and language support.
- The app provides voice-to-text input only; it does not speak responses aloud (text-to-speech is not included).

## Notes

- The old `faiss_index` is not included in this source ZIP; create a fresh index by processing your documents.
- A fresh virtual environment is recommended because virtual environments are tied to a machine/Python installation and should not be transferred in project ZIPs.
- Stage 1 does not yet implement hybrid search, reranking, verified answers, intent routing, document comparison, login/role permissions, or analytics. Those should be added and tested in later stages.


## Neon dashboard appearance
The interface uses a dark navy background with purple/blue neon accents and a robot illustration in the sidebar, based on the visual reference supplied for this project. The original project title and chatbot functionality are preserved.
