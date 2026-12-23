import os
import time
import requests
import json
import boto3
import shutil
import subprocess
import asyncio
from typing import Optional, List, Dict, Any, Callable
from loguru import logger

from .base import BaseAIProvider
from exceptions import ProviderQuotaError, ProviderNetworkError
from langfuse_client import get_prompt

class YandexProvider(BaseAIProvider):
    def __init__(self, api_key: str, folder_id: str, 
                 s3_access_key: Optional[str] = None, 
                 s3_secret_key: Optional[str] = None,
                 s3_bucket: Optional[str] = None,
                 gpt_model: str = "yandexgpt/latest"):
        self.api_key = api_key
        self.folder_id = folder_id
        self.s3_access_key = s3_access_key
        self.s3_secret_key = s3_secret_key
        self.s3_bucket = s3_bucket
        self.gpt_model = gpt_model
        self.stt_url = "https://stt.api.cloud.yandex.net/speech/v1/stt:recognize"
        self.gpt_url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
        self.operation_url = "https://operation.api.cloud.yandex.net/operations/"

    @property
    def name(self) -> str:
        return "yandex"

    @property
    def model_name(self) -> str:
        # returns e.g. 'yandexgpt/latest'
        return self.gpt_model

    async def _get_audio_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds using ffprobe."""
        try:
            cmd = [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", audio_path
            ]
            result = await asyncio.to_thread(
                subprocess.run, cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True
            )
            return float(result.stdout.strip())
        except Exception as e:
            logger.warning(f"Could not get audio duration: {e}")
            return 0.0

    async def transcribe_audio(
        self, 
        audio_path: str, 
        file_id: str, 
        status_updater: Callable[[str, str], None],
        trace: Any,
        initial_prompt: Optional[str] = None
    ) -> Optional[str]:
        # Get duration for STT pricing (Langfuse)
        duration_sec = await self._get_audio_duration(audio_path)
        if trace and hasattr(trace, "log_stt"):
            trace.log_stt(duration_sec)

        # S3 upload disabled, falling back to chunking
        status_updater("transcribing", f"Processing {int(duration_sec)}s audio via Yandex SpeechKit...")
        chunk_prefix = os.path.join(os.path.dirname(audio_path), f"chunks_{file_id}")
        if not os.path.exists(chunk_prefix):
            os.makedirs(chunk_prefix)
            
        try:
            await asyncio.to_thread(
                subprocess.run,
                [
                    "ffmpeg", "-y", "-i", audio_path, 
                    "-f", "segment", "-segment_time", "25",
                    "-c", "copy",
                    os.path.join(chunk_prefix, "chunk_%03d.ogg")
                ], 
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            
            chunk_files = sorted([f for f in os.listdir(chunk_prefix) if f.endswith(".ogg")])
            transcription_parts = []
            
            for i, chunk_file in enumerate(chunk_files):
                status_updater("transcribing", f"Transcribing segment {i+1} of {len(chunk_files)}...")
                # Calculate approximate timestamp based on 25s chunks
                seconds = i * 25
                timestamp = f"[{seconds // 60:02d}:{seconds % 60:02d}]"
                
                chunk_path = os.path.join(chunk_prefix, chunk_file)
                with open(chunk_path, "rb") as f:
                    chunk_bytes = f.read()
                
                part = await self._transcribe_short(chunk_bytes)
                if part:
                    transcription_parts.append(f"{timestamp} {part}")
            
            return "\n".join(transcription_parts)
        except Exception as e:
            logger.error(f"Chunking/Transcription error: {e}")
            if trace: trace.end_span("transcription_chunked", {"error": str(e)}, level="ERROR")
            return None
        finally:
            if os.path.exists(chunk_prefix):
                await asyncio.to_thread(shutil.rmtree, chunk_prefix)

    async def _upload_to_s3(self, file_path: str, object_name: str) -> Optional[str]:
        if not all([self.s3_access_key, self.s3_secret_key, self.s3_bucket]):
            return None
        session = boto3.session.Session()
        s3 = session.client(
            service_name='s3',
            endpoint_url='https://storage.yandexcloud.net',
            aws_access_key_id=self.s3_access_key,
            aws_secret_access_key=self.s3_secret_key
        )
        try:
            await asyncio.to_thread(s3.upload_file, file_path, self.s3_bucket, object_name)
            # Use native S3 URI format for SpeechKit instead of presigned URLs
            return f"s3://{self.s3_bucket}/{object_name}"
        except Exception as e:
            logger.error(f"S3 Upload Error: {e}")
            return None

    async def _transcribe_short(self, file_content: bytes, lang: str = "ru-RU") -> Optional[str]:
        headers = {"Authorization": f"Api-Key {self.api_key}"}
        params = {"folderId": self.folder_id, "lang": lang}
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await asyncio.to_thread(
                    requests.post, self.stt_url, headers=headers, params=params, data=file_content, timeout=30
                )
                if response.status_code == 200:
                    return response.json().get("result")
                elif response.status_code in [429, 500, 502, 503, 504]:
                    logger.warning(f"STT retryable error {response.status_code} (attempt {attempt+1}/{max_retries})")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                elif response.status_code in [402, 403]:
                    logger.error(f"STT Quota/Auth Error: {response.status_code} - {response.text}")
                    raise ProviderQuotaError(f"Yandex STT Quota Exceeded: {response.text}", provider_name="yandex")
                
                logger.error(f"STT Fatal Error: {response.status_code} - {response.text}")
                return None
            except requests.exceptions.RequestException as e:
                logger.warning(f"STT Network issue (attempt {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise ProviderNetworkError(f"Yandex STT Network failed after {max_retries} attempts: {e}")
        return None

    async def _transcribe_long(self, file_url: str, lang: str = "ru-RU") -> Optional[str]:
        headers = {"Authorization": f"Api-Key {self.api_key}"}
        # file_url is now expected to be in s3://bucket/key format
        body = {
            "config": {
                "specification": {
                    "languageCode": lang, 
                    "model": "general", 
                    "profanityFilter": False, 
                    "partialResults": False,
                    "audioEncoding": "OGG_OPUS",
                    "diarizationConfig": {"enable": True}
                }
            },
            "audio": {"uri": file_url}
        }
        try:
            # transcribe.api is the correct, resolvable endpoint for long STT v2
            response = await asyncio.to_thread(
                requests.post, "https://transcribe.api.cloud.yandex.net/speech/stt/v2/longRunningRecognize", 
                headers=headers, json=body, timeout=30
            )
            if response.status_code != 200:
                logger.error(f"Long STT Start Error: {response.status_code} - {response.text}")
                return None
            operation_id = response.json().get("id")
        except requests.exceptions.RequestException as e:
            logger.error(f"Long STT Network Error: {e}")
            return None
            
        max_retries = 360 # ~1 hour timeout total
        attempts = 0
        while attempts < max_retries:
            await asyncio.sleep(10)
            attempts += 1
            try:
                status_response = await asyncio.to_thread(
                    requests.get, f"{self.operation_url}{operation_id}", headers=headers, timeout=10
                )
                if status_response.status_code != 200:
                    logger.error(f"Operation status check error: {status_response.text}")
                    return None
                status_data = status_response.json()
                if status_data.get("done"):
                    chunks = status_data.get("response", {}).get("chunks", [])
                    
                    full_text = []
                    for chunk in chunks:
                        text = chunk.get("alternatives", [{}])[0].get("text", "").strip()
                        if text:
                            # Extract startTime (format is usually "12.340s")
                            start_str = chunk.get("startTime", "0s").replace("s", "")
                            try:
                                start_sec = int(float(start_str))
                                timestamp = f"[{start_sec // 60:02d}:{start_sec % 60:02d}]"
                            except:
                                timestamp = "[00:00]"
                            full_text.append(f"{timestamp} {text}")
                            
                    return "\n".join(full_text).strip()
            except requests.exceptions.RequestException as e:
                logger.warning(f"Status check connection issue (attempt {attempts}): {e}")
                
        logger.error("Long STT timed out after 1 hour.")
        return None

    async def refine_transcript(self, transcription: str, context: Optional[str] = None, trace: Any = None) -> str:
        if not context:
            return transcription
            
        logger.info(f"Refining transcript via Yandex GPT (length: {len(transcription)})")
        
        # Yandex GPT has a context limit, so we chunk long transcripts
        CHUNK_SIZE = 8000 
        chunks = self._chunk_text(transcription, max_chars=CHUNK_SIZE)
        refined_parts = []
        
        fallback_system = "Ты — эксперт по исправлению ошибок в тексте."
        system_text_raw = get_prompt("meeting_refine_transcript", fallback=fallback_system)
        system_text = system_text_raw.replace("{{context}}", context or "Контекст не предоставлен")
        
        headers = {"Authorization": f"Api-Key {self.api_key}", "Content-Type": "application/json"}

        for i, chunk in enumerate(chunks):
            logger.info(f"Refining chunk {i+1}/{len(chunks)} via Yandex...")
            user_text = f"ОБРАБОТАЙ ЭТУ ЧАСТЬ ТЕКСТА:\n\n{chunk}"
            messages = [
                {"role": "system", "text": system_text},
                {"role": "user", "text": user_text}
            ]
            
            prompt = {
                "modelUri": f"gpt://{self.folder_id}/{self.gpt_model}",
                "completionOptions": {"stream": False, "temperature": 0.1, "maxTokens": "2000"},
                "messages": messages
            }
            
            t_start = time.time()
            try:
                response = await asyncio.to_thread(requests.post, self.gpt_url, headers=headers, json=prompt, timeout=120)
                if response.status_code == 200:
                    data = response.json()
                    refined_text = data["result"]["alternatives"][0]["message"]["text"]
                    refined_parts.append(refined_text)
                    
                    if trace:
                        usage = data["result"].get("usage", {})
                        trace.log_generation(
                            messages, refined_text, self.gpt_model, 
                            int((time.time() - t_start) * 1000), 
                            int(usage.get("inputTextTokens", 0)), 
                            int(usage.get("completionTokens", 0)), 
                            f"Yandex Refine Chunk {i+1}/{len(chunks)}"
                        )
                else:
                    logger.error(f"Yandex Refine Error: {response.text}")
                    refined_parts.append(chunk)
            except Exception as e:
                logger.error(f"Yandex Refine Exception: {e}")
                refined_parts.append(chunk)
        
        return "\n".join(refined_parts).strip()

    def _chunk_text(self, text: str, max_chars: int = 15000) -> List[str]:
        if len(text) <= max_chars:
            return [text]
        chunks = []
        lines = text.splitlines(keepends=True)
        current_chunk = []
        current_length = 0
        for line in lines:
            if len(line) > max_chars:
                if current_chunk:
                    chunks.append("".join(current_chunk))
                    current_chunk = []
                    current_length = 0
                for j in range(0, len(line), max_chars):
                    chunks.append(line[j : j + max_chars])
                continue
            if current_length + len(line) > max_chars and current_chunk:
                chunks.append("".join(current_chunk))
                current_chunk = []
                current_length = 0
            current_chunk.append(line)
            current_length += len(line)
        if current_chunk:
            chunks.append("".join(current_chunk))
        return chunks

    async def _summarize_chunk(self, chunk: str, index: int, total: int, trace: Any = None, context: Optional[str] = None) -> str:
        headers = {"Authorization": f"Api-Key {self.api_key}", "Content-Type": "application/json"}
        fallback_system = f"Ты — профессиональный секретарь. Выдели главное из части {index} (из {total})."
        system_text = get_prompt("meeting_summarize_chunk", fallback=fallback_system)
        
        if "{{" in system_text:
            system_text = system_text.replace("{{index}}", str(index)).replace("{{total}}", str(total))

        user_prompt = get_prompt("meeting_summarize_chunk_user", fallback="ВЫДЕЛИ ГЛАВНОЕ:\n\n{{chunk}}")
        user_text = user_prompt.replace("{{chunk}}", chunk)
        
        if context:
            user_text = f"КОНТЕКСТ СОВЕЩАНИЯ (участники, тема):\n{context}\n\n{user_text}"

        messages = [{"role": "system", "text": system_text}, {"role": "user", "text": user_text}]
        prompt = {
            "modelUri": f"gpt://{self.folder_id}/{self.gpt_model}",
            "completionOptions": {"stream": False, "temperature": 0.1, "maxTokens": "2000"},
            "messages": messages
        }
        
        try:
            response = await asyncio.to_thread(requests.post, self.gpt_url, headers=headers, json=prompt, timeout=120)
            if response.status_code == 200:
                data = response.json()
                summary = data["result"]["alternatives"][0]["message"]["text"]
                if trace:
                    usage = data["result"].get("usage", {})
                    trace.log_generation(messages, summary, self.gpt_model, 0, int(usage.get("inputTextTokens", 0)), int(usage.get("completionTokens", 0)), f"Yandex Summarize Chunk {index}/{total}")
                return summary
        except Exception as e:
            logger.error(f"Yandex Summarize Error: {e}")
        return "Ошибка обработки части."

    async def _summarize_for_audit(self, transcription: str, context: Optional[str] = None, trace: Any = None) -> str:
        logger.info(f"Summarizing long transcript for audit (length: {len(transcription)})")
        chunks = self._chunk_text(transcription, max_chars=12000)
        summaries = []
        for i, chunk in enumerate(chunks):
            summary = await self._summarize_chunk(chunk, i+1, len(chunks), trace, context)
            summaries.append(summary)
        return "\n\n=== ЧАСТЬ ТЕЗИСОВ ===\n".join(summaries)

    async def create_protocol(self, transcription: str, status_updater: Optional[Callable[[str, str], None]] = None, file_id: Optional[str] = None, trace: Any = None, context: Optional[str] = None) -> Dict[str, Any]:
        CHUNK_THRESHOLD = 20000
        if len(transcription) > CHUNK_THRESHOLD:
            logger.info(f"LONG TRANSCRIPT DETECTED (Yandex). Using chunked processing...")
            chunks = self._chunk_text(transcription, max_chars=CHUNK_THRESHOLD)
            partial_summaries = []
            for i, chunk in enumerate(chunks):
                if status_updater:
                    status_updater("summarizing", f"Анализ части {i+1} из {len(chunks)}...")
                summary_part = await self._summarize_chunk(chunk, i+1, len(chunks), trace=trace, context=context)
                partial_summaries.append(summary_part)
            
            combined_context = "\n\n=== ЧАСТЬ ПРОТОКОЛА ===\n".join(partial_summaries)
            if status_updater:
                status_updater("summarizing", "Формирование финального протокола...")
            return await self._create_protocol_single(combined_context, is_consolidated=True, trace=trace, context=context)
        else:
            return await self._create_protocol_single(transcription, trace=trace, context=context)

    async def _create_protocol_single(self, text: str, is_consolidated: bool = False, trace: Any = None, context: Optional[str] = None) -> Dict[str, Any]:
        headers = {"Authorization": f"Api-Key {self.api_key}", "Content-Type": "application/json"}
        prompt_prefix = "составь подробный протокол" if not is_consolidated else "составь ФИНАЛЬНЫЙ СВОДНЫЙ протокол"
        source_type = "расшифровки" if not is_consolidated else "тезисов"
        
        fallback_system = "Ты — профессиональный секретарь. Составь протокол совещания на русском языке. ЗАПРЕЩЕНО выдумывать сроки (дедлайны) — если они не озвучены, пиши 'Не указан'."
        system_text = get_prompt("meeting_create_protocol", fallback=fallback_system)
        
        user_prompt = get_prompt("meeting_create_protocol_user", fallback="Составь протокол на основе текста:\n\n{{text}}")
        user_text = user_prompt.replace("{{text}}", text)\
                               .replace("{{source_type}}", source_type)\
                               .replace("{{action_type}}", prompt_prefix)

        if context:
            user_text = f"КОНТЕКСТ СОВЕЩАНИЯ (участники, тема):\n{context}\n\n{user_text}"

        messages = [
            {"role": "system", "text": system_text},
            {"role": "user", "text": user_text}
        ]
        prompt = {
            "modelUri": f"gpt://{self.folder_id}/{self.gpt_model}",
            "completionOptions": {"stream": False, "temperature": 0.2, "maxTokens": "2000"},
            "messages": messages
        }
        result = {"text": None, "latency_ms": 0, "input_tokens": None, "output_tokens": None, "messages": messages}
        t_start = time.time()
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await asyncio.to_thread(requests.post, self.gpt_url, headers=headers, json=prompt, timeout=120)
                result["latency_ms"] = int((time.time() - t_start) * 1000)

                if response.status_code == 200:
                    data = response.json()
                    result["text"] = data["result"]["alternatives"][0]["message"]["text"]
                    usage = data["result"].get("usage", {})
                    result["input_tokens"] = int(usage.get("inputTextTokens", 0))
                    result["output_tokens"] = int(usage.get("completionTokens", 0))
                    
                    logger.info(f"Yandex tokens: in={result['input_tokens']}, out={result['output_tokens']}")
                    if trace:
                        trace.log_generation(
                            messages, 
                            result["text"], 
                            self.gpt_model, 
                            result["latency_ms"], 
                            result["input_tokens"], 
                            result["output_tokens"], 
                            "Yandex GPT Protocol Generation"
                        )
                    return result
                elif response.status_code in [429, 500, 502, 503, 504]:
                    logger.warning(f"GPT retryable error {response.status_code} (attempt {attempt+1}/{max_retries})")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                elif response.status_code in [402, 403]:
                    logger.error(f"GPT Quota/Auth Error: {response.status_code} - {response.text}")
                    raise ProviderQuotaError(f"Yandex GPT Quota Exceeded: {response.text}", provider_name="yandex")
                
                logger.error(f"GPT Fatal Error: {response.status_code} - {response.text}")
                break
            except Exception as e:
                if isinstance(e, ProviderQuotaError):
                    raise
                logger.warning(f"GPT Attempt {attempt+1} failed: {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                logger.error(f"GPT Error: {e}")
                break
            
        return result

    async def extract_structured(
        self,
        transcription: str,
        protocol: str,
        context: Optional[str] = None,
        trace: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """LLM extraction of decisions/action items as JSON (registry pipeline)."""
        from core.decisions import extract_json_block

        transcription = transcription or ""
        protocol = protocol or ""
        if not protocol and not transcription:
            return None

        headers = {"Authorization": f"Api-Key {self.api_key}", "Content-Type": "application/json"}
        fallback_system = (
            "Ты — аналитик корпоративных совещаний. Верни СТРОГО JSON вида "
            '{"decisions":[{"text":"...","evidence_quote":"..."}],'
            '"action_items":[{"task":"...","assignee":"...","deadline":"...","evidence_quote":"..."}]}. '
            "Только факты из стенограммы, без домыслов. Если срок не озвучен — 'Не указан'."
        )
        system_text = get_prompt("meeting_extract_structured", fallback=fallback_system)

        user_prompt = get_prompt(
            "meeting_extract_structured_user",
            fallback="ПРОТОКОЛ:\n{{protocol}}\n\nСТЕНОГРАММА:\n{{transcription}}\n\nВерни только JSON.",
        )

        proto_chunks = self._chunk_text(protocol, max_chars=12000) if protocol else [""]
        trans_chunks = self._chunk_text(transcription, max_chars=12000) if transcription else [""]
        total_chunks = max(len(proto_chunks), len(trans_chunks))

        merged_decisions: List[Any] = []
        merged_items: List[Any] = []
        any_parsed = False

        for idx in range(total_chunks):
            p_chunk = proto_chunks[idx] if idx < len(proto_chunks) else ""
            t_chunk = trans_chunks[idx] if idx < len(trans_chunks) else ""
            user_text = (
                user_prompt.replace("{{protocol}}", p_chunk)
                .replace("{{transcription}}", t_chunk)
            )

            messages = [
                {"role": "system", "text": system_text},
                {"role": "user", "text": user_text},
            ]
            prompt = {
                "modelUri": f"gpt://{self.folder_id}/{self.gpt_model}",
                "completionOptions": {"stream": False, "temperature": 0.0, "maxTokens": "2000"},
                "messages": messages,
            }

            t_start = time.time()
            for attempt in range(2):
                try:
                    response = await asyncio.to_thread(requests.post, self.gpt_url, headers=headers, json=prompt, timeout=120)
                    if response.status_code == 200:
                        data = response.json()
                        text = data["result"]["alternatives"][0]["message"]["text"]
                        if trace:
                            usage = data["result"].get("usage", {})
                            trace.log_generation(
                                messages, text, self.gpt_model,
                                int((time.time() - t_start) * 1000),
                                int(usage.get("inputTextTokens", 0)),
                                int(usage.get("completionTokens", 0)),
                                f"Structured Decision Extraction ({idx + 1}/{total_chunks})",
                            )
                        parsed = extract_json_block(text)
                        if isinstance(parsed, dict):
                            any_parsed = True
                            merged_decisions.extend(parsed.get("decisions") or [])
                            merged_items.extend(parsed.get("action_items") or parsed.get("tasks") or [])
                        break
                    if response.status_code in [429, 500, 502, 503, 504] and attempt == 0:
                        await asyncio.sleep(2)
                        continue
                    logger.error(f"Yandex extraction error: {response.status_code} - {response.text[:300]}")
                    break
                except Exception as exc:
                    logger.warning(f"Yandex extraction attempt {attempt + 1} failed: {exc}")
                    if attempt == 0:
                        await asyncio.sleep(2)
                        continue
                    break

        if not any_parsed:
            return None
        return {"decisions": merged_decisions, "action_items": merged_items}

    async def verify_protocol(self, transcription: str, protocol: str, trace: Any = None, context: Optional[str] = None) -> Dict[str, Any]:
        transcription = transcription or ""
        protocol = protocol or ""
        headers = {"Authorization": f"Api-Key {self.api_key}", "Content-Type": "application/json"}
        fallback_system = "Ты — корпоративный аудитор. Сравни расшифровку и протокол. Выдай отчет на русском. Особое внимание удели галлюцинациям в сроках исполнения."
        system_text = get_prompt("meeting_verify_protocol", fallback=fallback_system)

        if len(transcription) > 20000:
            transcription = await self._summarize_for_audit(transcription, context, trace)

        user_prompt = get_prompt("meeting_verify_protocol_user", fallback="РАСШИФРОВКА:\n{{transcription}}\n\nПРОТОКОЛ:\n{{protocol}}")
        user_text = user_prompt.replace("{{transcription}}", transcription).replace("{{protocol}}", protocol)
        
        if context:
            user_text = user_text.replace("{{context}}", context)
        else:
            # Fallback if the prompt expects {{context}} but none is provided
            user_text = user_text.replace("{{context}}", "Не предоставлен")

        messages = [
            {"role": "system", "text": system_text},
            {"role": "user", "text": user_text}
        ]
        prompt = {
            "modelUri": f"gpt://{self.folder_id}/{self.gpt_model}",
            "completionOptions": {"stream": False, "temperature": 0.1, "maxTokens": "1000"},
            "messages": messages
        }
        
        result = {
            "verification_report": "Проверка не выполнена", 
            "input_tokens": 0, 
            "output_tokens": 0,
            "latency_ms": 0,
            "scores": {}
        }
        t_start = time.time()
        max_retries = 3
        
        for attempt in range(max_retries):
            try:
                response = await asyncio.to_thread(requests.post, self.gpt_url, headers=headers, json=prompt, timeout=120)
                result["latency_ms"] = int((time.time() - t_start) * 1000)
                
                if response.status_code == 200:
                    data = response.json()
                    text = data["result"]["alternatives"][0]["message"]["text"]
                    
                    # Попытка извлечь JSON с оценками
                    import re
                    try:
                        json_match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
                        if json_match:
                            score_data = json.loads(json_match.group(1))
                            result["scores"] = score_data.get("scores", {})
                            logger.info(f"✅ Auditor scores extracted: {result['scores']}")
                    except Exception as je:
                        logger.warning(f"Could not parse auditor scores: {je}")

                    # Очистка текста от JSON и технических заголовков для пользователя
                    clean_report = re.sub(r"```json\s*\{.*?\}\s*```", "", text, flags=re.DOTALL)
                    clean_report = re.sub(r"###?\s*JSON.*?\n", "", clean_report, flags=re.IGNORECASE)
                    result["verification_report"] = clean_report.strip()

                    usage = data["result"].get("usage", {})
                    result["input_tokens"] = usage.get("inputTextTokens")
                    result["output_tokens"] = usage.get("completionTokens")
                    if trace:
                        trace.log_generation(messages, text, self.gpt_model, result["latency_ms"], result["input_tokens"], result["output_tokens"], "Yandex GPT Verification")
                        if result.get("scores"):
                            for k, v in result["scores"].items():
                                trace.score(k, v)
                    return result
                
                elif response.status_code in [429, 500, 502, 503, 504]:
                    logger.warning(f"Auditor retryable error {response.status_code} (attempt {attempt+1}/{max_retries})")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                
                logger.error(f"Auditor Fatal Error: {response.status_code} - {response.text}")
                break
                
            except Exception as e:
                logger.error(f"Verification Attempt {attempt+1} Error: {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                break
                
        return result

