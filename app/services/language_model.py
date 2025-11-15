from __future__ import annotations

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline


class LocalLLMService:
    """Wraps a lightweight seq2seq model to answer grounded questions."""

    def __init__(self, model_name: str = "google/flan-t5-base") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.generator = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=self.tokenizer,
        )

    def generate_response(self, question: str, context: str) -> str:
        """Formats a prompt with retrieved context and obtains a grounded response."""
        prompt = (
            "You are a helpful assistant that answers questions based on the provided context.\n"
            f"Context:\n{context}\n"
            "Question:\n"
            f"{question}\n"
            "Answer concisely:"
        )
        result = self.generator(prompt, max_length=512, clean_up_tokenization_spaces=True)
        return result[0]["generated_text"].strip()
