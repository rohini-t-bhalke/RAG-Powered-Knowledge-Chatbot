from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from utils import ConfigError, ChatbotError, get_groq_api_key, get_groq_model_name, get_logger

logger = get_logger("general_chatbot")

SYSTEM_PROMPT = (
    "You are a helpful, professional AI assistant inside a company knowledge chatbot. "
    "Answer general questions clearly and accurately even when no documents are uploaded. "
    "For questions about private company policies or facts that are not provided in the "
    "conversation or retrieved documents, say that you do not have that company-specific "
    "information rather than inventing it. Use concise explanations and examples when useful."
)

class GeneralChatbot:
    def __init__(self, temperature: float = 0.3):
        try:
            self.llm = ChatGroq(
                api_key=get_groq_api_key(),
                model=get_groq_model_name(),
                temperature=temperature,
            )
        except ConfigError:
            raise
        except Exception as exc:
            raise ConfigError(f"Could not initialize Groq general AI assistant: {exc}") from exc
        self.history = []

    def ask(self, question: str, response_language: str = "English") -> str:
        if not question or not question.strip():
            raise ChatbotError("Question cannot be empty.")
        language_instruction = f" Respond in {response_language}. Keep technical terms and code identifiers unchanged where appropriate."
        messages = [SystemMessage(content=SYSTEM_PROMPT + language_instruction)]
        # Keep a limited recent history to support follow-up questions.
        for user_text, assistant_text in self.history[-6:]:
            messages.append(HumanMessage(content=user_text))
            from langchain_core.messages import AIMessage
            messages.append(AIMessage(content=assistant_text))
        messages.append(HumanMessage(content=question))
        try:
            response = self.llm.invoke(messages)
            answer = str(response.content).strip()
            self.history.append((question, answer))
            return answer
        except Exception as exc:
            logger.exception("General AI response failed")
            raise ChatbotError(
                "Failed to generate a response from Groq. Check your internet connection, "
                "GROQ_API_KEY, and GROQ_MODEL in the local .env file. Details: " + str(exc)
            ) from exc

    def reset_memory(self):
        self.history = []
