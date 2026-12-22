from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Callable

class BaseAIProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the provider (e.g. 'yandex', 'local')"""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Specific model identifier (e.g. 'yandexgpt/latest', 'llama3')"""
        pass

    @abstractmethod
    async def transcribe_audio(
        self, 
        audio_path: str, 
        file_id: str, 
        status_updater: Callable[[str, str], None],
        trace: Any,
        initial_prompt: Optional[str] = None
    ) -> Optional[str]:
        """
        Transcribe audio file to text.
        Provider is responsible for any chunking or cloud uploads needed.
        """
        pass

    @abstractmethod
    async def refine_transcript(
        self, 
        transcription: str, 
        context: Optional[str] = None,
        trace: Any = None
    ) -> str:
        """
        Refine/Fix the raw STT transcription using an LLM and context.
        """
        pass

    @abstractmethod
    async def create_protocol(
        self, 
        transcription: str, 
        status_updater: Optional[Callable[[str, str], None]] = None, 
        file_id: Optional[str] = None, 
        trace: Any = None,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate protocol from text.
        Returns dict with: text (str), latency_ms (int), input_tokens (int), output_tokens (int), messages (list)
        """
        pass

    @abstractmethod
    async def verify_protocol(self, transcription: str, protocol: str, trace: Any = None, context: Optional[str] = None) -> Dict[str, Any]:
        """
        Verify protocol against transcription.
        Returns dict with: verification_report (str), input_tokens (int), output_tokens (int)
        """
        pass

    async def extract_structured(
        self,
        transcription: str,
        protocol: str,
        context: Optional[str] = None,
        trace: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Optional structured extraction of decisions and action items.

        Providers that can return a JSON payload (``{"decisions": [...],
        "action_items": [...]}``) should override this. The default returns
        ``None``, in which case the pipeline falls back to the deterministic
        markdown parser, so the decision registry works without any LLM.
        """
        return None

    async def cleanup(self):
        """
        Optional method to free resources (VRAM/RAM) after a task or queue completion.
        """
        pass

