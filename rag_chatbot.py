import re
from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from utils import (
    ChatbotError,
    ConfigError,
    get_groq_api_key,
    get_groq_model_name,
    get_logger,
)

logger = get_logger("rag_chatbot")

DEPARTMENTS = [
    "Customer Support",
    "Human Resources",
    "Engineering",
    "Operations",
    "Marketing",
    "Finance",
    "Sales",
    "IT",
]

EMPLOYEE_ID_PATTERN = re.compile(r"\bEMP-\d{2}-\d{4}\b", re.IGNORECASE)

CONDENSE_QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the conversation history and a follow-up question, rephrase "
            "the follow-up question to be a standalone question that captures "
            "all necessary context. If it is already standalone, return it "
            "unchanged. Only output the rephrased question.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions using ONLY the supplied document context. "
            "Do not invent facts. If the context does not contain the answer, "
            "say so clearly. For counts or exhaustive lists, do not infer a "
            "total from a partial sample. Cite page numbers when available. "
            "Respond in {response_language}.\n\nContext:\n{context}",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)


def _format_docs(docs: List[Document], max_chars: int = 14000) -> str:
    """Format retrieved chunks while keeping the prompt below token limits."""
    parts = []
    total_chars = 0

    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_text = f", page {page + 1}" if page is not None else ""
        part = f"[Chunk {index} | {source}{page_text}]\n{doc.page_content}"

        remaining = max_chars - total_chars
        if remaining <= 0:
            break
        if len(part) > remaining:
            part = part[:remaining]
        parts.append(part)
        total_chars += len(part)

    return "\n\n".join(parts)


def _merge_chunk_text(chunks: List[str]) -> str:
    """Join ordered chunks and remove duplicated overlap between adjacent chunks."""
    merged = ""

    for chunk in chunks:
        chunk = (chunk or "").strip()
        if not chunk:
            continue

        if not merged:
            merged = chunk
            continue

        if chunk in merged:
            continue

        max_overlap = min(len(merged), len(chunk), 4000)
        overlap = 0
        for size in range(max_overlap, 0, -1):
            if merged[-size:] == chunk[:size]:
                overlap = size
                break

        if overlap:
            merged += chunk[overlap:]
        else:
            merged += "\n" + chunk

    return merged


class RAGChatbot:
    def __init__(self, retriever, k: int = 4, temperature: float = 0.2):
        api_key = get_groq_api_key()
        model_name = get_groq_model_name()

        try:
            self.llm = ChatGroq(
                api_key=api_key,
                model=model_name,
                temperature=temperature,
            )
        except Exception as exc:
            raise ConfigError(
                f"Failed to initialize the Groq LLM ({model_name}): {exc}"
            ) from exc

        self.retriever = retriever
        self.k = k
        self.chat_history: List[Tuple[str, str]] = []
        self._condense_chain = CONDENSE_QUESTION_PROMPT | self.llm | StrOutputParser()
        self._answer_chain = ANSWER_PROMPT | self.llm | StrOutputParser()

    def _history_as_messages(self):
        """Use only a few recent turns to prevent oversized prompts."""
        messages = []
        for human, ai in self.chat_history[-4:]:
            messages.append(("human", human))
            messages.append(("ai", ai))
        return messages

    def _get_all_indexed_docs(self) -> List[Document]:
        """Get every document chunk stored in the vector database."""
        vectorstore = getattr(self.retriever, "vectorstore", None)
        if vectorstore is None:
            vectorstore = getattr(self.retriever, "_vectorstore", None)

        docstore = getattr(vectorstore, "docstore", None)
        stored = getattr(docstore, "_dict", {}) if docstore is not None else {}

        if isinstance(stored, dict):
            return list(stored.values())
        return []

    def _build_full_indexed_text(self, docs: List[Document]) -> str:
        """
        Rebuild indexed text in page/chunk order.
        Uses page and start_index metadata when available.
        """
        grouped = {}

        for original_index, doc in enumerate(docs):
            metadata = getattr(doc, "metadata", {}) or {}
            source = str(metadata.get("source", ""))
            page = metadata.get("page")
            start_index = metadata.get("start_index")

            try:
                page_sort = int(page) if page is not None else -1
            except (TypeError, ValueError):
                page_sort = -1

            try:
                start_sort = (
                    int(start_index)
                    if start_index is not None
                    else original_index
                )
            except (TypeError, ValueError):
                start_sort = original_index

            key = (source, page_sort)
            grouped.setdefault(key, []).append(
                (start_sort, original_index, getattr(doc, "page_content", ""))
            )

        page_texts = []
        for key in sorted(grouped.keys(), key=lambda item: (item[0], item[1])):
            chunks = sorted(grouped[key], key=lambda item: (item[0], item[1]))
            page_texts.append(_merge_chunk_text([item[2] for item in chunks]))

        return "\n".join(page_texts)

    def _count_employee_departments(self, corpus_text: str) -> Dict[str, set]:
        """
        Count unique employee IDs. For each ID, inspect the text up to the
        next employee ID and find the department field in that record.
        Supports table rows where the whole employee record is on one line.
        """
        employee_ids_by_department = {
            department: set() for department in DEPARTMENTS
        }

        employee_matches = list(EMPLOYEE_ID_PATTERN.finditer(corpus_text))

        for index, match in enumerate(employee_matches):
            employee_id = match.group(0).upper()
            record_start = match.start()
            record_end = (
                employee_matches[index + 1].start()
                if index + 1 < len(employee_matches)
                else len(corpus_text)
            )
            record_text = corpus_text[record_start:record_end]

            # Match the department as a complete phrase within this employee's
            # record, rather than counting department mentions elsewhere.
            for department in DEPARTMENTS:
                if re.search(
                    rf"(?<!\w){re.escape(department)}(?!\w)",
                    record_text,
                    re.IGNORECASE,
                ):
                    employee_ids_by_department[department].add(employee_id)
                    break

        return employee_ids_by_department

    def _department_count_answer(self, question: str):
        """Answer department count and comparison questions without the LLM."""
        question_lower = question.casefold()

        count_query = re.search(
            r"\b(how many|count|total|number|compare|comparison|difference)\b",
            question_lower,
        )
        if not count_query:
            return None

        mentioned_departments = [
            name
            for name in DEPARTMENTS
            if re.search(rf"\b{re.escape(name)}\b", question, re.IGNORECASE)
        ]

        if not mentioned_departments:
            return None

        all_docs = self._get_all_indexed_docs()
        if not all_docs:
            answer = (
                "I recognized the department-count question, but the indexed "
                "document store is empty. Please re-upload and index the employee PDF."
            )
            return answer, []

        corpus_text = self._build_full_indexed_text(all_docs)
        counts = self._count_employee_departments(corpus_text)

        total_indexed_employee_ids = sum(
            len(employee_ids) for employee_ids in counts.values()
        )
        if total_indexed_employee_ids == 0:
            answer = (
                "I could not reliably count employee records in the indexed text. "
                "Please re-index the original employee PDF and try again."
            )
            return answer, []

        result_lines = [
            f"{department}: {len(counts.get(department, set()))} employees"
            for department in mentioned_departments
        ]

        if len(mentioned_departments) == 1:
            department = mentioned_departments[0]
            answer = (
                f"There are {len(counts.get(department, set()))} employees "
                f"in the {department} department."
            )
        else:
            answer = "Employee department comparison:\n" + "\n".join(result_lines)
            values = [
                len(counts.get(department, set()))
                for department in mentioned_departments
            ]

            if len(set(values)) == 1:
                answer += "\nBoth departments have the same number of employees."
            else:
                highest = max(values)
                lowest = min(values)
                highest_departments = [
                    department
                    for department in mentioned_departments
                    if len(counts.get(department, set())) == highest
                ]
                lowest_departments = [
                    department
                    for department in mentioned_departments
                    if len(counts.get(department, set())) == lowest
                ]
                answer += (
                    f"\n{', '.join(highest_departments)} has {highest - lowest} "
                    f"more employee(s) than {', '.join(lowest_departments)}."
                )

        relevant_docs = []
        wanted = [name for name in mentioned_departments]
        for doc in all_docs:
            content = getattr(doc, "page_content", "")
            if EMPLOYEE_ID_PATTERN.search(content) and any(
                re.search(
                    rf"\b{re.escape(name)}\b",
                    content,
                    re.IGNORECASE,
                )
                for name in wanted
            ):
                relevant_docs.append(doc)
                if len(relevant_docs) >= 8:
                    break

        return answer, relevant_docs

    def _standalone_question(self, question: str) -> str:
        if not self.chat_history:
            return question
        try:
            return self._condense_chain.invoke(
                {
                    "chat_history": self._history_as_messages(),
                    "question": question,
                }
            ).strip()
        except Exception as exc:
            logger.warning(
                "Question condensation failed; using raw question: %s", exc
            )
            return question

    def _retrieve_documents(self, question: str):
        """Combine semantic retrieval with a bounded lexical pass."""
        semantic_docs = self.retriever.invoke(question)
        all_docs = self._get_all_indexed_docs()
        if not all_docs:
            return semantic_docs[: self.k]

        stop_words = {
            "how", "many", "much", "does", "do", "did", "is", "are", "was",
            "were", "the", "a", "an", "of", "in", "on", "for", "from", "to",
            "and", "or", "what", "which", "who", "when", "where", "show",
            "tell", "give", "list", "all", "total", "count", "number", "please",
            "me", "there", "any", "employee", "employees", "record", "records",
            "document", "pdf", "department", "compare", "comparison",
        }
        terms = [
            term.lower()
            for term in re.findall(r"[A-Za-z0-9_+-]+", question)
            if len(term) > 2 and term.lower() not in stop_words
        ]

        scored_docs = []
        if terms:
            for doc in all_docs:
                content = doc.page_content.lower()
                score = sum(content.count(term) for term in terms)
                if score:
                    scored_docs.append((score, doc))

        scored_docs.sort(key=lambda item: item[0], reverse=True)
        lexical_docs = [doc for _, doc in scored_docs[:8]]

        combined = []
        seen = set()
        for doc in list(semantic_docs[: self.k]) + lexical_docs:
            key = (
                doc.metadata.get("source"),
                doc.metadata.get("page"),
                doc.page_content,
            )
            if key not in seen:
                seen.add(key)
                combined.append(doc)
            if len(combined) >= 8:
                break

        return combined

    def ask(self, question: str, response_language: str = "English") -> Dict:
        if not question or not question.strip():
            raise ChatbotError("Question cannot be empty.")

        # Handle department counts/comparisons before retrieval or any Groq call.
        direct_count = self._department_count_answer(question)
        if direct_count is not None:
            answer, source_docs = direct_count
            self.chat_history.append((question, answer))
            return {
                "answer": answer,
                "source_documents": source_docs,
                "standalone_question": question,
            }

        try:
            standalone_question = self._standalone_question(question)
            docs = self._retrieve_documents(standalone_question)
        except Exception as exc:
            raise ChatbotError(
                f"Failed to retrieve relevant document chunks: {exc}"
            ) from exc

        context = (
            _format_docs(docs)
            if docs
            else "No relevant context was found."
        )

        try:
            answer = self._answer_chain.invoke(
                {
                    "context": context,
                    "chat_history": self._history_as_messages(),
                    "question": question,
                    "response_language": response_language,
                }
            )
        except Exception as exc:
            raise ChatbotError(
                f"Failed to generate a response from the Groq API. Details: {exc}"
            ) from exc

        self.chat_history.append((question, answer))
        return {
            "answer": answer,
            "source_documents": docs,
            "standalone_question": standalone_question,
        }

    def reset_memory(self) -> None:
        self.chat_history = []
        logger.info("Conversation memory cleared.")


         