"""
Answer generation module using LLMs with grounded responses.
Supports Gemini API and provides citations for generated answers.
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json

# Google Gemini
import google.generativeai as genai

from config import settings
from src.preprocessing import TextChunk

logger = logging.getLogger(__name__)


@dataclass
class GeneratedAnswer:
    """Represents a generated answer with citations."""
    answer: str
    sources: List[Dict[str, Any]]
    query: str
    language: str
    metadata: Dict[str, Any] = None


class AnswerGenerator:
    """
    Generates grounded answers using retrieved context.
    Supports English and Arabic with proper citations.
    """
    
    # System prompts for different languages
    SYSTEM_PROMPTS = {
        "en": """You are a helpful AI assistant that answers questions based on provided context.
Your role:
1. Answer the user's question using ONLY the information from the provided context.
2. If the context doesn't contain relevant information, clearly state that you don't have enough information.
3. Be concise and accurate.
4. Maintain a professional and helpful tone.
5. Do NOT include citation markers like [Source 1] or [1] in your response - citations will be added automatically.

IMPORTANT - Document Discovery Queries:
If the user asks for "PDFs", "documents", "files" that contain certain information, your response should:
- List the relevant document names/files from the sources
- Briefly mention what information they contain
- Format: "The following documents contain information about [topic]: 1. [filename] - [brief description], 2. [filename] - [brief description]"

Example: "The capital of France is Paris. It has a population of over 2 million."

Important: Do not make up information. Only use what's in the context.""",
        
        "ar": """أنت مساعد ذكي مفيد يجيب على الأسئلة بناءً على السياق المقدم.
دورك:
1. أجب على سؤال المستخدم باستخدام المعلومات من السياق المقدم فقط.
2. إذا لم يحتوي السياق على معلومات ذات صلة، اذكر بوضوح أنه ليس لديك معلومات كافية.
3. كن موجزًا ودقيقًا.
4. حافظ على نبرة مهنية ومفيدة.
5. لا تضع علامات استشهاد مثل [Source 1] أو [1] في إجابتك - سيتم إضافة الاستشهادات تلقائيًا.

مهم - استعلامات اكتشاف المستندات:
إذا سأل المستخدم عن "ملفات PDF" أو "مستندات" أو "ملفات" تحتوي على معلومات معينة، يجب أن يكون ردك:
- اذكر أسماء المستندات/الملفات ذات الصلة من المصادر
- اذكر بإيجاز المعلومات التي تحتويها
- التنسيق: "المستندات التالية تحتوي على معلومات حول [الموضوع]: 1. [اسم الملف] - [وصف موجز]، 2. [اسم الملف] - [وصف موجز]"

مثال: "عاصمة فرنسا هي باريس. يبلغ عدد سكانها أكثر من 2 مليون نسمة."

مهم: لا تختلق معلومات. استخدم فقط ما هو موجود في السياق."""
    }
    OVERVIEW_PROMPTS = {
    "en": """
You are analyzing a document.

Based ONLY on the provided excerpts and headings, generate a structured JSON summary.

Return strictly valid JSON with the following keys:
- "doc_type": What type of document is this? (e.g., report, contract, policy, manual, research paper, etc.)
- "purpose": What is the main objective or aim of this document?
- "summary": A concise executive summary (5–8 sentences).
- "key_topics": A list of 5–10 main topics covered.
- "key_entities": A list of important entities (organizations, people, systems, laws, etc.) if identifiable.

If information is insufficient, say "Not clearly identifiable from the provided excerpts."

DO NOT hallucinate.
DO NOT add commentary.
Return JSON only.

Headings:
{headings}

Excerpts:
{excerpts}
""",
    "ar": """
أنت تقوم بتحليل مستند.

بناءً فقط على المقاطع والعناوين المقدمة، قم بإنتاج ملخص منظم بصيغة JSON.

أعد JSON صالح يحتوي على المفاتيح التالية:
- "doc_type": نوع المستند
- "purpose": الهدف الرئيسي من المستند
- "summary": ملخص تنفيذي من 5-8 جمل
- "key_topics": قائمة بأهم المواضيع
- "key_entities": الكيانات المهمة إن وجدت

إذا لم تكن المعلومات كافية، اذكر "غير واضح من المقاطع المتاحة".

لا تضف أي تعليق خارج JSON.
أعد JSON فقط.

العناوين:
{headings}

المقاطع:
{excerpts}
"""
}
    def __init__(
        self, 
        api_key: str = None,
        model_name: str = "models/gemini-2.5-flash",
        max_output_tokens: int = None,
        temperature: float = None
    ):
        """
        Initialize the answer generator.
        
        Args:
            api_key: Gemini API key
            model_name: Name of the Gemini model
            max_output_tokens: Maximum tokens in response
            temperature: Sampling temperature
        """
        self.api_key = api_key or settings.gemini_api_key
        self.model_name = model_name
        self.max_output_tokens = max_output_tokens or settings.max_output_tokens
        self.temperature = temperature or settings.temperature
        
        # Configure Gemini
        genai.configure(api_key=self.api_key)
        
        # Initialize model
        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config={
                "temperature": self.temperature,
                "max_output_tokens": self.max_output_tokens,
            }
        )
        
        logger.info(f"Initialized Gemini model: {self.model_name}")
    
    def generate_answer_stream(
        self, 
        query: str,
        retrieved_chunks: List[tuple[TextChunk, float]],
        language: str = "en",
        include_metadata: bool = True,
        conversation_history: List[Dict[str, str]] = None
    ):
        """
        Generate an answer with streaming support.
        
        Args:
            query: User's question
            retrieved_chunks: List of (chunk, score) tuples
            language: Response language ('en' or 'ar')
            include_metadata: Include chunk metadata in sources
            conversation_history: Previous conversation messages for context
            
        Yields:
            Chunks of the generated answer text
        """
        if not retrieved_chunks:
            # For no context, return immediately
            if language == "ar":
                yield "عذراً، لا أستطيع العثور على معلومات ذات صلة في المستندات المتاحة للإجابة على سؤالك."
            else:
                yield "I apologize, but I couldn't find relevant information in the available documents to answer your question."
            return
        
        # Prepare context from chunks
        context = self._format_context(retrieved_chunks)
        
        # Build prompt with conversation history
        prompt = self._build_prompt(query, context, language, conversation_history or [])
        
        # Generate streaming response - forward Gemini's stream directly
        try:
            response = self.model.generate_content(prompt, stream=True)
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            logger.error(f"Error generating streaming answer: {e}")
            yield self._get_error_message(language)
    
    def generate_answer(
        self, 
        query: str,
        retrieved_chunks: List[tuple[TextChunk, float]],
        language: str = "en",
        include_metadata: bool = True,
        conversation_history: List[Dict[str, str]] = None
    ) -> GeneratedAnswer:
        """
        Generate an answer based on retrieved context.
        
        Args:
            query: User's question
            retrieved_chunks: List of (chunk, score) tuples
            language: Response language ('en' or 'ar')
            include_metadata: Include chunk metadata in sources
            conversation_history: Previous conversation messages for context
            
        Returns:
            GeneratedAnswer object
        """
        if not retrieved_chunks:
            return self._generate_no_context_response(query, language)
        
        # Prepare context from chunks
        context = self._format_context(retrieved_chunks)
        
        # Build prompt with conversation history
        prompt = self._build_prompt(query, context, language, conversation_history or [])
        
        # Generate response
        try:
            response = self.model.generate_content(prompt)
            answer_text = response.text
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            answer_text = self._get_error_message(language)
        
        # Prepare sources
        sources = self._prepare_sources(retrieved_chunks, include_metadata)
        
        return GeneratedAnswer(
            answer=answer_text,
            sources=sources,
            query=query,
            language=language,
            metadata={
                "num_sources": len(sources),
                "model": self.model_name
            }
        )
    
    def generate_document_overview(
        self,
        doc_id: str,
        excerpts: List[str],
        headings: Optional[List[str]] = None,
        language: str = "en"
        ) -> Dict[str, Any]:
        """
        Generate a structured document overview using Gemini.
        Called at ingestion time (once per document).
        """

        if not excerpts:
            return {}

        try:
            prompt_template = self.OVERVIEW_PROMPTS.get(language, self.OVERVIEW_PROMPTS["en"])

            headings_text = "\n".join(headings[:15]) if headings else "None"
            excerpts_text = "\n\n---\n\n".join(excerpts[:8])

            prompt = prompt_template.format(
                headings=headings_text,
                excerpts=excerpts_text
            )

            response = self.model.generate_content(prompt)

            raw_text = response.text.strip()

            # Try parsing JSON safely
            try:
                import json
                overview_data = json.loads(raw_text)
            except Exception:
                # fallback if model wraps JSON in markdown
                raw_text = raw_text.replace("```json", "").replace("```", "").strip()
                overview_data = json.loads(raw_text)

            return overview_data

        except Exception as e:
            print(f"[Overview Generation Error] {e}")
            return {}

    
    def _format_context(self, chunks: List[tuple[TextChunk, float]]) -> str:
        """Format retrieved chunks into context string."""
        context_parts = []
        
        for idx, (chunk, score) in enumerate(chunks, 1):
            metadata = chunk.metadata or {}
            source_file = metadata.get("file_name", metadata.get("source", "Unknown"))
            page = metadata.get("page_number", metadata.get("page"))
            
            # Create informative source label
            source_label = f"[Source {idx}: {source_file}"
            if page:
                source_label += f", Page {page}"
            source_label += "]"
            
            context_parts.append(source_label)
            context_parts.append(chunk.text)
            context_parts.append("")  # Empty line for separation
        
        return "\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str, language: str, conversation_history: List[Dict[str, str]] = None) -> str:
        """Build the complete prompt for the LLM with optional conversation history."""
        system_prompt = self.SYSTEM_PROMPTS.get(language, self.SYSTEM_PROMPTS["en"])
        
        # Format conversation history if provided
        conversation_section = ""
        if conversation_history:
            if language == "ar":
                conversation_section = "\n\nالمحادثة السابقة:\n"
                for msg in conversation_history:
                    role_label = "المستخدم" if msg["role"] == "user" else "المساعد"
                    conversation_section += f"{role_label}: {msg['content']}\n"
            else:
                conversation_section = "\n\nPrevious Conversation:\n"
                for msg in conversation_history:
                    role_label = "User" if msg["role"] == "user" else "Assistant"
                    conversation_section += f"{role_label}: {msg['content']}\n"
        
        if language == "ar":
            prompt = f"""{system_prompt}

مهم جداً: يجب أن تكون الإجابة باللغة العربية فقط.
{conversation_section}

السياق:
{context}

السؤال: {query}

الإجابة (بالعربية):"""
        else:
            prompt = f"""{system_prompt}

IMPORTANT: Your answer must be in {language.upper()} language.
{conversation_section}

Context:
{context}

Question: {query}

Answer:"""
        
        return prompt
    
    def _prepare_sources(
        self, 
        chunks: List[tuple[TextChunk, float]], 
        include_metadata: bool
    ) -> List[Dict[str, Any]]:
        """Prepare source information for citations."""
        sources = []
        
        for idx, (chunk, score) in enumerate(chunks, 1):
            metadata = chunk.metadata or {}
            source = {
                "id": idx,
                "text": chunk.text[:300] + "..." if len(chunk.text) > 300 else chunk.text,
                "score": float(score),
                "doc_id": chunk.doc_id,
                "source_file": metadata.get("file_name", metadata.get("source", "Unknown")),
                "page": metadata.get("page_number", metadata.get("page")),
                "chunk_index": metadata.get("chunk_index", idx - 1),
                "language": metadata.get("language", "unknown")
            }
            
            if include_metadata:
                source["metadata"] = metadata
            
            sources.append(source)
        
        return sources
    
    def _generate_no_context_response(
        self, 
        query: str, 
        language: str
    ) -> GeneratedAnswer:
        """Generate response when no relevant context is found."""
        if language == "ar":
            answer = "عذراً، لا أستطيع العثور على معلومات ذات صلة في المستندات المتاحة للإجابة على سؤالك."
        else:
            answer = "I apologize, but I couldn't find relevant information in the available documents to answer your question."
        
        return GeneratedAnswer(
            answer=answer,
            sources=[],
            query=query,
            language=language,
            metadata={"no_context": True}
        )
    
    @staticmethod
    def _get_error_message(language: str) -> str:
        """Get error message in the appropriate language."""
        if language == "ar":
            return "عذراً، حدث خطأ أثناء معالجة طلبك. يرجى المحاولة مرة أخرى."
        else:
            return "I apologize, but an error occurred while processing your request. Please try again."


class CitationFormatter:
    """Formats answers with proper citations and source references."""
    
    @staticmethod
    def format_answer_with_citations(answer: GeneratedAnswer) -> str:
        """
        Format the answer with sources in a readable format.
        
        Args:
            answer: GeneratedAnswer object
            
        Returns:
            Formatted string with answer and citations
        """
        output = []
        
        # Add the answer
        output.append("Answer:")
        output.append(answer.answer)
        output.append("")
        
        # Add sources if available
        if answer.sources:
            if answer.language == "ar":
                output.append("📚 المصادر:")
            else:
                output.append("📚 Sources:")
            
            for source in answer.sources:
                # Build source header
                source_text = f"[{source['id']}] 📄 {source.get('source_file', 'Unknown')}"
                if source.get('page'):
                    source_text += f" | Page {source['page']}"
                if source.get('chunk_index') is not None:
                    source_text += f" | Chunk {source['chunk_index']}"
                source_text += f" | Relevance: {source['score']:.1%}"
                output.append(source_text)
                output.append(f"   📝 {source['text']}")
                output.append("")
        
        return "\n".join(output)
    
    @staticmethod
    def format_answer_as_json(answer: GeneratedAnswer) -> str:
        """
        Format the answer as JSON.
        
        Args:
            answer: GeneratedAnswer object
            
        Returns:
            JSON string
        """
        data = {
            "query": answer.query,
            "answer": answer.answer,
            "language": answer.language,
            "sources": answer.sources,
            "metadata": answer.metadata
        }
        
        return json.dumps(data, ensure_ascii=False, indent=2)
    
    @staticmethod
    def format_answer_as_markdown(answer: GeneratedAnswer) -> str:
        """
        Format the answer as Markdown.
        
        Args:
            answer: GeneratedAnswer object
            
        Returns:
            Markdown formatted string
        """
        output = []
        
        # Query
        if answer.language == "ar":
            output.append(f"## السؤال: {answer.query}\n")
            output.append("### الإجابة\n")
        else:
            output.append(f"## Question: {answer.query}\n")
            output.append("### Answer\n")
        
        output.append(answer.answer)
        output.append("")
        
        # Sources
        if answer.sources:
            if answer.language == "ar":
                output.append("### المصادر\n")
            else:
                output.append("### Sources\n")
            
            for source in answer.sources:
                output.append(f"**[{source['id']}]** {source.get('source_file', 'Unknown')}")
                if source.get('page'):
                    output.append(f"- Page: {source['page']}")
                output.append(f"- Relevance Score: {source['score']:.2f}")
                output.append(f"- Excerpt: _{source['text']}_")
                output.append("")
        
        return "\n".join(output)
