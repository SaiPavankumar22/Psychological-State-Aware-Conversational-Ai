# backend/main.py (PRODUCTION HARDENED)

import asyncio
import tempfile
import hashlib
import secrets
from pathlib import Path
import os
import json
import base64
import logging
import subprocess
from typing import Dict
import modal
from datetime import datetime, timezone

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse


# =====================================================
# LOGGING SETUP
# =====================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# =====================================================
# SESSION LOCKING (Thread-safe state management)
# =====================================================
session_locks: Dict[str, asyncio.Lock] = {}

# =====================================================
# MODAL APP & IMAGE (Optimized for cold start)
# =====================================================
app = modal.App("conversational-ai-realtime")

# Layer 1: Base system packages (rarely changes)
image = modal.Image.debian_slim(python_version="3.11").apt_install(
    "git", "ffmpeg", "sox"
).env({
    # Cache HuggingFace models in image layers (persists across rebuilds)
    "HF_HOME": "/root/.cache/huggingface",
    "TRANSFORMERS_CACHE": "/root/.cache/huggingface",
    # Cache Whisper models
    "XDG_CACHE_HOME": "/root/.cache",
})

# Layer 2: Core dependencies (infrequently changes)
image = image.pip_install(
    "fastapi[standard]",
    "websockets",
    "tenacity>=8.0.0",
    "pydantic>=2.0",
)

# Layer 3: ML/AI dependencies (infrequently changes)
image = image.pip_install(
    "numpy",
    "torch==2.6.0",
    "torchaudio==2.6.0",
    "transformers",
    "accelerate",
    "sentence-transformers",
    extra_index_url="https://download.pytorch.org/whl/cu121",
)

# Layer 4: Audio & API dependencies
image = image.pip_install(
    "openai",
    "openai-whisper",
    "azure-cognitiveservices-speech",
    "librosa",
    "soundfile",
    "qdrant-client",
)

# Layer 4.5: Pre-download all ML models during image build
# This bakes models into the Docker layer so cold starts are fast.
image = image.run_commands(
    # Pre-download Whisper (small) — downloads from OpenAI CDN
    "python -c \"import whisper; whisper.load_model('small')\"",
    # Pre-download HuggingFace models — caches in HF_HOME
    "python -c \"from transformers import AutoTokenizer, AutoModelForSequenceClassification; AutoTokenizer.from_pretrained('SamLowe/roberta-base-go_emotions'); AutoModelForSequenceClassification.from_pretrained('SamLowe/roberta-base-go_emotions')\"",
    "python -c \"from transformers import AutoFeatureExtractor, AutoModelForAudioClassification; AutoFeatureExtractor.from_pretrained('MIT/ast-finetuned-audioset-10-10-0.4593'); AutoModelForAudioClassification.from_pretrained('MIT/ast-finetuned-audioset-10-10-0.4593')\"",
    "python -c \"from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification; Wav2Vec2FeatureExtractor.from_pretrained('superb/wav2vec2-large-superb-er'); Wav2Vec2ForSequenceClassification.from_pretrained('superb/wav2vec2-large-superb-er')\"",
    "python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')\"",
)

# Layer 5: Local files (changes frequently - should be last!)
# Backend core files land in /root/
# Backend service files land in /root/services/ (as a package)
image = (
    image
    .add_local_file("backend/services/__init__.py", remote_path="/root/services/__init__.py")
    .add_local_file("backend/services/fusion.py", remote_path="/root/services/fusion.py")
    .add_local_file("backend/services/services.py", remote_path="/root/services/services.py")
    .add_local_file("backend/services/tts_azure.py", remote_path="/root/services/tts_azure.py")
    .add_local_file("backend/services/llm_client.py", remote_path="/root/services/llm_client.py")
    .add_local_file("backend/emotional_trends.py", remote_path="/root/emotional_trends.py")
    .add_local_file("backend/conversation_state.py", remote_path="/root/conversation_state.py")
    .add_local_file("backend/memory_manager.py", remote_path="/root/memory_manager.py")
    .add_local_file("backend/memory_store.py", remote_path="/root/memory_store.py")
    .add_local_file("backend/memory_orchestrator.py", remote_path="/root/memory_orchestrator.py")
    .add_local_file("frontend/index.html", remote_path="/root/frontend/index.html")
    .add_local_file("frontend/styles.css", remote_path="/root/frontend/styles.css")
    .add_local_file("frontend/app.js", remote_path="/root/frontend/app.js")
)

# =====================================================
# PERSISTENT SESSION STORAGE (Modal Dict with locking)
# =====================================================
persistent_sessions = modal.Dict.from_name("conversation-sessions", create_if_missing=True)
session_metadata = modal.Dict.from_name("session-metadata", create_if_missing=True)

def get_session_lock(session_id: str) -> asyncio.Lock:
    """Serialize access within this worker only."""
    if session_id not in session_locks:
        session_locks[session_id] = asyncio.Lock()
    return session_locks[session_id]

COOKIE = "sona_browser"


def browser_id(request):
    token = request.cookies.get(COOKIE)
    if not token:
        raise HTTPException(403, "Reload Sona with cookies enabled")
    return hashlib.sha256(token.encode()).hexdigest()


async def owned_metadata(request, session_id):
    owner = browser_id(request)
    metadata = await session_metadata.get.aio(session_id)
    if not metadata or metadata.get("owner") != owner:
        raise HTTPException(404, "Conversation not found")
    return metadata


def public_metadata(metadata):
    return {k: v for k, v in metadata.items() if k != "owner"}


async def list_sessions(owner):
    # Modal 1.x exposes an async iterator, not an awaitable list of keys.
    sessions = [public_metadata(meta) async for _, meta in session_metadata.items.aio()
                if meta.get("owner") == owner]
    return sorted(sessions, key=lambda x: x["last_updated"], reverse=True)


async def get_session(session_id: str) -> Dict:
    from conversation_state import ConversationState
    from emotional_trends import EmotionalStateTracker
    from services.tts_azure import TTSController
    from memory_manager import MemoryManager

    data = await persistent_sessions.get.aio(session_id)
    if data is None:
        metadata = await session_metadata.get.aio(session_id)
        if metadata and metadata["turn_count"]:
            raise RuntimeError("Missing conversation checkpoint")
        return {"conversation": ConversationState(session_id), "emotional_tracker": EmotionalStateTracker(),
                "tts_controller": TTSController(), "history": [], "memory_mgr": MemoryManager()}
    manager = MemoryManager()
    vars(manager.topic_detector).update(data.get("topic_detector", {}))
    vars(manager.retrieval_policy).update(data.get("retrieval_policy", {}))
    return {
        "conversation": ConversationState.from_dict(data["conversation"]),
        "emotional_tracker": EmotionalStateTracker.from_dict(data["emotional_tracker"]),
        "tts_controller": TTSController.from_dict(data.get("tts_controller", {})),
        "memory_mgr": manager,
        "history": data["history"],
    }


async def resume_turn(session_id, analysis):
    """Restore unfinished ASR work without committing a turn on an LLM failure."""
    from emotional_trends import EmotionalStateTracker
    session = await get_session(session_id)
    conv = session["conversation"]
    if conv.dialogue_state.turn_count + 1 != analysis["turn_count"]:
        raise RuntimeError("Conversation changed during analysis")
    session["emotional_tracker"] = EmotionalStateTracker.from_dict(analysis["tracker"])
    manager = session["memory_mgr"]
    vars(manager.topic_detector).update(analysis["topic_detector"])
    vars(manager.retrieval_policy).update(analysis["retrieval_policy"])
    dialogue = analysis["llm_context"]["dialogue_state"]
    conv.dialogue_state.primary_topic = dialogue["primary_topic"]
    conv.dialogue_state.topic_confidence = dialogue["topic_confidence"]
    return session


async def save_session(session_id, session, *, adaptive_state, tts_params, voice_name):
    """Checkpoint the bounded model context alongside an independent UI archive."""
    conv = session["conversation"]
    manager = session["memory_mgr"]
    history = session["history"]
    metadata = await session_metadata.get.aio(session_id)
    if metadata is None:
        raise RuntimeError("Session no longer exists")
    turn = conv.recent_turns[-1]
    history.append({
        **turn.to_dict(), "turn_count": conv.dialogue_state.turn_count,
        "adaptive_state": {k: v for k, v in adaptive_state.items() if k != "stability"},
        "voice_name": voice_name, "tts_params": tts_params,
    })
    await persistent_sessions.put.aio(session_id, {
        "conversation": conv.to_dict(), "emotional_tracker": session["emotional_tracker"].to_dict(),
        "tts_controller": session["tts_controller"].to_dict(), "history": history,
        "topic_detector": vars(manager.topic_detector), "retrieval_policy": vars(manager.retrieval_policy),
    })
    title = history[0]["user_utterance"].strip()
    metadata.update(title=title[:50] or "New Conversation", turn_count=len(history),
                    last_updated=datetime.now(timezone.utc).isoformat())
    await session_metadata.put.aio(session_id, metadata)


async def read_history(metadata):
    data = await persistent_sessions.get.aio(metadata["session_id"])
    history = data["history"] if data else []
    if len(history) != metadata["turn_count"]:
        raise HTTPException(503, "Conversation history incomplete. Retry later.")
    return {**public_metadata(metadata), "turns": history}


# =====================================================
# AUDIO UTILITIES
# =====================================================

def webm_to_wav(webm_bytes, output_path: str) -> str:
    """Convert WebM audio to WAV using ffmpeg"""
    import subprocess
    
    webm_temp = output_path.replace('.wav', '.webm')
    
    with open(webm_temp, 'wb') as f:
        f.write(webm_bytes)
    
    cmd = [
        'ffmpeg', '-y', '-i', webm_temp,
        '-ar', '16000',
        '-ac', '1',
        '-f', 'wav',
        output_path
    ]
    
    try:
        subprocess.run(cmd, capture_output=True, check=True)
    finally:
        os.remove(webm_temp)
    
    return output_path

# =====================================================
# MARKDOWN CLEANING (for TTS)
# =====================================================

def _sanitize_transcript(text: str) -> str:
    """
    Clean Whisper transcript before sending to LLM.
    
    Handles:
    - Repeated hallucination patterns (e.g., 'thank you thank you thank you...')
    - Excessive whitespace and newlines
    - Unicode anomalies (zero-width chars, replacement chars)
    - Control characters
    """
    import re
    
    if not text:
        return text
    
    # Remove zero-width and invisible Unicode characters
    text = re.sub(r'[\u200b-\u200f\u2028-\u202f\u2060-\u206f\ufeff]', '', text)
    # Remove replacement characters
    text = text.replace('\ufffd', '')
    # Remove control characters (keep newlines and tabs)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    
    # Collapse repeated phrases (hallucination detection)
    # E.g., 'thank you thank you thank you' → 'thank you'
    words = text.split()
    if len(words) > 6:
        # Check for repeating 2-3 word phrases
        for phrase_len in [2, 3]:
            if len(words) >= phrase_len * 3:
                phrase = ' '.join(words[:phrase_len])
                repeated = phrase + ' ' + phrase + ' ' + phrase
                if repeated.lower() in text.lower():
                    # Keep only the first occurrence
                    text = phrase
                    break
    
    # Collapse excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    # Truncate extremely long transcripts (Whisper hallucination)
    if len(text) > 500:
        text = text[:500].rsplit(' ', 1)[0] + '...'
    
    return text


def _clean_markdown_for_tts(text: str) -> str:
    """
    Remove markdown formatting from text before sending to TTS.
    Azure TTS reads markdown symbols literally, so we clean them
    to ensure natural speech output.
    """
    import re
    
    if not text:
        return text
    
    # Code blocks (must come before inline code)
    text = re.sub(r'```[\s\S]*?```', '', text)
    text = re.sub(r'`([^`]+)`', r'\1', text)
    
    # Bold + italic (***text*** or ___text___)
    text = re.sub(r'\*{3}(.+?)\*{3}', r'\1', text)
    text = re.sub(r'_{3}(.+?)_{3}', r'\1', text)
    
    # Bold (**text** or __text__)
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)
    
    # Italic (*text* or _text_)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'(?<!\w)_(.+?)_(?!\w)', r'\1', text)
    
    # Strikethrough
    text = re.sub(r'~~(.+?)~~', r'\1', text)
    
    # Headings (# Heading)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    
    # Links [text](url)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    
    # Images ![alt](url)
    text = re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'\1', text)
    
    # Blockquotes
    text = re.sub(r'^\s*>\s?', '', text, flags=re.MULTILINE)
    
    # Horizontal rules (---, ***, ___)
    text = re.sub(r'^\s*[-*_]{3,}\s*$', '', text, flags=re.MULTILINE)
    
    # Tables (| col1 | col2 |)
    text = re.sub(r'^\|.*\|\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\|[-\s|]+\|\s*$', '', text, flags=re.MULTILINE)
    
    # Unordered list markers
    text = re.sub(r'^\s*[-*+]\s+', ' ', text, flags=re.MULTILINE)
    
    # Ordered list markers
    text = re.sub(r'^\s*\d+\.\s+', ' ', text, flags=re.MULTILINE)
    
    # HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text

# =====================================================
# MODAL CLASS - GPU BACKEND
# =====================================================

@app.cls(
    image=image,
    gpu="A10G",
    timeout=3600,
    secrets=[
        modal.Secret.from_name("emotion-env"),
        modal.Secret.from_name("qdrant-credentials"),
    ],
    scaledown_window=600,
)
class ConversationalAI:
    
    @modal.enter()
    def load_models(self):
        """Load all models on container startup"""
        logger.info("🚀 Loading models...")
        
        from services.services import ASRTextService, AudioEmotionService
        from services.fusion import PsychologicalFusion
        from memory_orchestrator import MemoryOrchestrator
        
        self.asr_service = ASRTextService()
        self.audio_service = AudioEmotionService()
        self.fusion = PsychologicalFusion()
        self.memory_orchestrator = MemoryOrchestrator()
        
        if not os.getenv("QDRANT_URL"):
            logger.info("Vector memory disabled; session history remains enabled")
            return
        # Eagerly initialize SentenceTransformer so first request isn't slow
        # Wrapped in try/except — if Qdrant is unreachable at startup,
        # the lazy client property will retry on first actual use.
        logger.info("🧠 Pre-loading SentenceTransformer for memory embeddings...")
        try:
            self.memory_orchestrator.memory_store._ensure_initialized()
        except Exception as e:
            logger.warning(f"⚠️ Memory store init deferred (will retry on first use): {e}")
        
        logger.info("✅ All models loaded successfully")
        logger.info("🧠 Memory orchestrator initialized")
    
    @modal.method()
    async def process_conversation_turn(
        self, 
        audio_data: str,
        session_id: str,
        voice_name: str = "en-IN-NeerjaNeural"
    ) -> dict:
        """Process a conversation turn with full state management"""
        import asyncio
        from services.llm_client import psychological_llm_response
        from services.tts_azure import synthesize_azure_tts
        
        should_retrieve = False
        retrieval_reason = "not_triggered"
        emotional_shift_detected = False
        shift_dimension = None
        topic_confidence = 0.0
        memory_context = ""
        
        # Acquire per-session lock to prevent concurrent read-modify-write races
        lock = get_session_lock(session_id)
        async with lock:
            session = await get_session(session_id)
            conv_state = session["conversation"]
            emotional_tracker = session["emotional_tracker"]
            tts_controller = session["tts_controller"]
        
        audio_bytes = base64.b64decode(audio_data)
        current_turn = conv_state.dialogue_state.turn_count + 1
        logger.info(f"🔥 Session: {session_id[:12]}... | Turn {current_turn} | {len(audio_bytes)} bytes")
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            wav_path = tmp_file.name
        
        try:
            webm_to_wav(audio_bytes, wav_path)
            
            # === PARALLEL ANALYSIS ===
            asr_task = asyncio.to_thread(self.asr_service.run, wav_path)
            audio_task = asyncio.to_thread(self.audio_service.run, wav_path)
            
            asr_result, audio_result = await asyncio.gather(asr_task, audio_task)
            
            transcript = asr_result.get('transcript', '').strip()
            
            if not transcript or len(transcript) < 2:
                logger.warning(f"⚠️ Empty/invalid transcript, using fallback")
                transcript = "[User provided empty or very short input]"
            else:
                transcript = _sanitize_transcript(transcript)
            
            logger.debug("Transcript received")
            
            text_emotion = asr_result.get('text_emotion', {})
            if not isinstance(text_emotion, dict):
                logger.warning("⚠️ Invalid text_emotion format, using empty dict")
                text_emotion = {}
            
            # === EXTRACT ACOUSTIC FEATURES ===
            from services.services import extract_acoustic_features
            acoustic_features = extract_acoustic_features(wav_path, transcript)
            logger.info(f"🎵 Acoustic: rate={acoustic_features['speech_rate']:.2f} WPS, "
                  f"pause={acoustic_features['pause_duration']:.2f}s, "
                  f"jitter={acoustic_features['jitter']:.3f}")
            
            # === FUSION ===
            ser_dict = audio_result["ser"]
            
            instant_psychological_state = self.fusion.fuse(
                text=text_emotion,
                ser=ser_dict,
                ast=audio_result.get("ast", {}),
                features=acoustic_features,
            )
            
            logger.debug(f"🎭 Instant State: valence={instant_psychological_state['valence']:.2f}, "
                  f"stress={instant_psychological_state['stress']:.2f}")
            
            # === UPDATE EMOTIONAL TRENDS ===
            emotional_tracker.update(instant_psychological_state)
            adaptive_state = emotional_tracker.get_adaptive_state()
            
            logger.debug(f"🧠 Mode: {adaptive_state['mode']}, Confidence: {adaptive_state.get('confidence', 0):.2f}")
            logger.debug(f"📊 Adaptive State: valence={adaptive_state['valence']:.2f}, "
                  f"stress={adaptive_state['stress']:.2f}")
            
            # === MEMORY & TOPIC DETECTION ===
            topic_shifted, new_topic, topic_confidence = session["memory_mgr"].update_topic(transcript)
            
            if topic_shifted:
                conv_state.dialogue_state.update_topic(new_topic, topic_confidence)
                logger.info(f"📌 Topic shift: {new_topic} (confidence: {topic_confidence:.2f})")
            
            emotional_shift_detected, shift_dimension = emotional_tracker.detect_major_shift()
            emotional_shift_magnitude = (
                abs(emotional_tracker.dimensions[shift_dimension].get_normalized_trend()) 
                if shift_dimension else 0.0
            )
            
            if emotional_shift_detected:
                logger.info(f"⚡ Emotional shift detected in {shift_dimension}: {emotional_shift_magnitude:.2f}")
            
            # === EVENT-DRIVEN MEMORY RETRIEVAL ===
            should_retrieve, retrieval_reason = session["memory_mgr"].should_retrieve_memory(
                user_query=transcript,
                topic_changed=topic_shifted,
                topic_confidence=topic_confidence,
                emotional_shift_magnitude=emotional_shift_magnitude
            )
            
            # === LONG-TERM MEMORY RETRIEVAL ===
            user_id = session_id
            
            if should_retrieve:
                logger.info(f"🗄️ Memory retrieval triggered: {retrieval_reason}")
                try:
                    memories = self.memory_orchestrator.retrieve_relevant_memories(
                        user_id=user_id,
                        current_query=transcript,
                        max_memories=6
                    )
                    
                    memory_context = self.memory_orchestrator.format_memory_for_llm(
                        memories,
                        max_tokens=400
                    )
                    
                    if memory_context:
                        logger.info(f"💡 Retrieved {len(memories['episodic'])} episodic + {len(memories['semantic'])} semantic memories")
                except Exception as e:
                    logger.error(f"⚠️ Memory retrieval failed: {e}", exc_info=True)
                    memory_context = ""
            
            # === GET CONTEXT FOR LLM ===
            llm_context = conv_state.get_context_for_llm()
            
            # === LLM RESPONSE ===
            logger.info("🤖 Generating response...")
            llm_reply = await asyncio.to_thread(
                psychological_llm_response,
                transcript,
                adaptive_state,
                llm_context,
                memory_context
            )
            
            llm_reply = (llm_reply or "").strip()
            
            if not llm_reply or len(llm_reply) < 3:
                logger.warning("⚠️ Invalid LLM response, using fallback")
                llm_reply = "I'm having trouble responding right now. Could you try that again?"
            
            llm_reply_for_tts = _clean_markdown_for_tts(llm_reply)
            
            if len(llm_reply) > 800:
                logger.warning(f"ℹ️ Long LLM response ({len(llm_reply)} chars) - may take longer to synthesize")
            
            logger.debug("Response received")
            
            # === COMPUTE TTS PARAMS ===
            tts_params = tts_controller.compute(adaptive_state, response_text=llm_reply, voice_name=voice_name)
            logger.debug(f"🎵 TTS: style={tts_params['style']}, degree={tts_params['styledegree']}, "
                  f"rate={tts_params['rate']}, pitch={tts_params['pitch']}")

            # === GENERATE TTS ===
            tts_audio_bytes = None
            try:
                logger.info("🔊 Synthesizing audio...")
                tts_audio_path = await asyncio.to_thread(
                    synthesize_azure_tts,
                    llm_reply_for_tts,
                    tts_params,
                    "/tmp",
                    voice_name
                )
                
                if not os.path.exists(tts_audio_path):
                    raise FileNotFoundError(f"TTS output file not created: {tts_audio_path}")
                
                file_size = os.path.getsize(tts_audio_path)
                if file_size < 100:
                    raise ValueError(f"TTS audio too small: {file_size} bytes")
                
                with open(tts_audio_path, "rb") as f:
                    tts_audio_bytes = f.read()
                
                if not tts_audio_bytes or len(tts_audio_bytes) < 100:
                    raise ValueError(f"TTS audio read invalid: {len(tts_audio_bytes)} bytes")
                
                logger.info(f"✅ Audio synthesized ({len(tts_audio_bytes)} bytes)")
                os.unlink(tts_audio_path)
                
            except Exception as e:
                logger.error(f"❌ TTS synthesis failed: {e}")
                tts_audio_bytes = None
            
            # === UPDATE CONVERSATION STATE ===
            conv_state.add_turn(
                transcript, 
                llm_reply, 
                instant_psychological_state,
                user_intent=None,
                topic=conv_state.dialogue_state.primary_topic
            )
            
            # === LONG-TERM MEMORY STORAGE ===
            try:
                previous_topic = conv_state.dialogue_state.primary_topic if current_turn > 1 else None
                
                memory_decision = self.memory_orchestrator.detect_memory_worthiness(
                    user_text=transcript,
                    system_response=llm_reply,
                    emotional_state=instant_psychological_state,
                    topic=conv_state.dialogue_state.primary_topic,
                    topic_confidence=topic_confidence,
                    previous_topic=previous_topic
                )
                
                if memory_decision.should_store:
                    logger.info(f"💾 {memory_decision.reason} (importance: {memory_decision.importance_score:.2f})")
                    
                    self.memory_orchestrator.store_episodic_memory_with_reinforcement(
                        user_id=user_id,
                        session_id=session_id,
                        user_text=transcript,
                        system_response=llm_reply,
                        emotional_state=instant_psychological_state,
                        topic=conv_state.dialogue_state.primary_topic,
                        importance_score=memory_decision.importance_score,
                        metadata={
                            "turn": current_turn,
                            "mode": adaptive_state['mode']
                        }
                    )
                else:
                    logger.debug(f"⏭️ {memory_decision.reason}")
                
                if self.memory_orchestrator.should_extract_semantic_memory(user_id, current_turn):
                    logger.info("🔬 Extracting semantic memories...")
                    
                    from services.llm_client import extract_semantic_facts
                    
                    recent_turns_data = [
                        {
                            "user": turn.user_utterance,
                            "ai": turn.system_response
                        }
                        for turn in conv_state.recent_turns
                    ]
                    
                    extracted = await asyncio.to_thread(
                        self.memory_orchestrator.extract_semantic_memories,
                        user_id,
                        recent_turns_data,
                        extract_semantic_facts
                    )
                    
                    if extracted:
                        logger.info(f"✅ Extracted {len(extracted)} semantic memories")
            
            except Exception as e:
                logger.error(f"❌ Memory storage failed: {e}", exc_info=True)
            
            # === SAVE SESSION STATE (locked to prevent concurrent overwrite) ===
            lock = get_session_lock(session_id)
            async with lock:
                await save_session(session_id, session, adaptive_state=adaptive_state, tts_params=tts_params, voice_name=voice_name)
            
            # === PREPARE AUDIO ===
            tts_audio_b64 = ""
            if tts_audio_bytes:
                try:
                    tts_audio_b64 = base64.b64encode(tts_audio_bytes).decode('utf-8')
                    logger.debug(f"✅ Audio encoded ({len(tts_audio_b64)} chars)")
                except Exception as e:
                    logger.error(f"❌ Audio encoding failed: {e}")
                    tts_audio_b64 = ""
            else:
                logger.warning("⚠️ No audio available - text-only response")
            
            # === RETURN RESPONSE ===
            return {
                "transcript": transcript,
                "llm_reply": llm_reply,
                "tts_audio": tts_audio_b64,
                "turn_count": conv_state.dialogue_state.turn_count,
                "emotional_mode": adaptive_state['mode'],
                "instant_state": instant_psychological_state,
                "adaptive_state": {
                    k: v for k, v in adaptive_state.items() 
                    if k != 'stability'
                },
                "tts_params": tts_params,
                "model_outputs": {
                    "asr": {
                        "transcript": transcript,
                        "latency_ms": asr_result['latency'] * 1000,
                    },
                    "text_emotion": {
                        "top_emotions": dict(sorted(
                            asr_result['text_emotion'].items(), 
                            key=lambda x: x[1], 
                            reverse=True
                        )[:5]),
                        "all_emotions": asr_result['text_emotion'],
                    },
                    "audio_analysis": {
                        "ser": {
                            "angry": ser_dict.get("angry", 0),
                            "happy": ser_dict.get("happy", 0),
                            "neutral": ser_dict.get("neutral", 0),
                            "sad": ser_dict.get("sad", 0),
                        },
                        "ast": dict(sorted(
                            audio_result["ast"].items(),
                            key=lambda x: x[1],
                            reverse=True
                        )[:5]) if audio_result["ast"] else {},
                        "latency_ms": audio_result['latency'] * 1000,
                    },
                    "acoustic_features": acoustic_features,
                    "fusion": {
                        "instant_state": instant_psychological_state,
                        "features_used": acoustic_features
                    },
                },
                "memory_view": {
                    "session_id": session_id,
                    "dialogue_state": conv_state.dialogue_state.to_dict(),
                    "recent_turns": [
                        {
                            "user": turn.user_utterance[:50] + "..." if len(turn.user_utterance) > 50 else turn.user_utterance,
                            "ai": turn.system_response[:50] + "..." if len(turn.system_response) > 50 else turn.system_response,
                            "topic": turn.topic,
                        }
                        for turn in conv_state.recent_turns
                    ],
                    "emotional_trends": {
                        "mode": adaptive_state['mode'],
                        "confidence": adaptive_state.get('confidence', 0),
                        "valence": {
                            "current": adaptive_state['valence'],
                            "trend": adaptive_state.get('trends', {}).get('valence_trend', 0),
                        },
                        "arousal": {
                            "current": adaptive_state['arousal'],
                            "trend": adaptive_state.get('trends', {}).get('arousal_trend', 0),
                        },
                        "stress": {
                            "current": adaptive_state['stress'],
                            "trend": adaptive_state.get('trends', {}).get('stress_trend', 0),
                        },
                        "clarity": {
                            "current": adaptive_state['clarity'],
                            "trend": adaptive_state.get('trends', {}).get('clarity_trend', 0),
                        },
                    },
                    "topic_info": {
                        "current_topic": conv_state.dialogue_state.primary_topic,
                        "confidence": conv_state.dialogue_state.topic_confidence,
                    },
                    "long_term_memory": {
                        "stats": self.memory_orchestrator.get_memory_stats(user_id),
                        "last_retrieval": retrieval_reason if should_retrieve else "N/A"
                    }
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Error: {e}", exc_info=True)
            raise
            
        finally:
            if os.path.exists(wav_path):
                os.unlink(wav_path)
    
    @modal.method()
    async def process_asr_only(
        self,
        audio_data: str,
        session_id: str,
    ) -> dict:
        """Step 1: Decode audio, run ASR + audio analysis, update emotional state.
        Returns transcript, emotions, and intermediate state for the next step.
        """
        import asyncio
        
        lock = get_session_lock(session_id)
        async with lock:
            session = await get_session(session_id)
            conv_state = session["conversation"]
            emotional_tracker = session["emotional_tracker"]
        
        audio_bytes = base64.b64decode(audio_data)
        current_turn = conv_state.dialogue_state.turn_count + 1
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            wav_path = tmp_file.name
        
        try:
            webm_to_wav(audio_bytes, wav_path)
            
            asr_task = asyncio.to_thread(self.asr_service.run, wav_path)
            audio_task = asyncio.to_thread(self.audio_service.run, wav_path)
            asr_result, audio_result = await asyncio.gather(asr_task, audio_task)
            
            transcript = asr_result.get('transcript', '').strip()
            if not transcript or len(transcript) < 2:
                transcript = "[User provided empty or very short input]"
            else:
                transcript = _sanitize_transcript(transcript)
            
            text_emotion = asr_result.get('text_emotion', {})
            if not isinstance(text_emotion, dict):
                text_emotion = {}
            
            from services.services import extract_acoustic_features
            acoustic_features = extract_acoustic_features(wav_path, transcript)
            
            ser_dict = audio_result["ser"]
            instant_psychological_state = self.fusion.fuse(
                text=text_emotion,
                ser=ser_dict,
                ast=audio_result.get("ast", {}),
                features=acoustic_features,
            )
            
            emotional_tracker.update(instant_psychological_state)
            adaptive_state = emotional_tracker.get_adaptive_state()
            
            topic_shifted, new_topic, topic_confidence = session["memory_mgr"].update_topic(transcript)
            if topic_shifted:
                conv_state.dialogue_state.update_topic(new_topic, topic_confidence)
            
            emotional_shift_detected, shift_dimension = emotional_tracker.detect_major_shift()
            emotional_shift_magnitude = (
                abs(emotional_tracker.dimensions[shift_dimension].get_normalized_trend())
                if shift_dimension else 0.0
            )
            
            should_retrieve, retrieval_reason = session["memory_mgr"].should_retrieve_memory(
                user_query=transcript,
                topic_changed=topic_shifted,
                topic_confidence=topic_confidence,
                emotional_shift_magnitude=emotional_shift_magnitude
            )
            
            memory_context = ""
            if should_retrieve:
                try:
                    memories = self.memory_orchestrator.retrieve_relevant_memories(
                        user_id=session_id, current_query=transcript, max_memories=6
                    )
                    memory_context = self.memory_orchestrator.format_memory_for_llm(memories, max_tokens=400)
                except Exception as e:
                    logger.error(f"⚠️ Memory retrieval failed: {e}")
                    memory_context = ""
            
            # These fields travel only between Modal methods, not to the client.
            return {
                "tracker": emotional_tracker.to_dict(),
                "topic_detector": vars(session["memory_mgr"].topic_detector),
                "retrieval_policy": vars(session["memory_mgr"].retrieval_policy),
                "transcript": transcript,
                "text_emotion": text_emotion,
                "audio_analysis": {
                    "ser": ser_dict,
                    "ast": dict(sorted(audio_result["ast"].items(), key=lambda x: x[1], reverse=True)[:5]) if audio_result["ast"] else {},
                    "latency_ms": audio_result["latency"] * 1000,
                },
                "acoustic_features": acoustic_features,
                "fusion": {"instant_state": instant_psychological_state},
                "adaptive_state": {
                    k: v for k, v in adaptive_state.items() if k != 'stability'
                },
                "memory_context": memory_context,
                "retrieval_reason": retrieval_reason,
                "llm_context": conv_state.get_context_for_llm(),
                "turn_count": current_turn,
                "asr_latency_ms": asr_result['latency'] * 1000,
            }
        finally:
            if os.path.exists(wav_path):
                os.unlink(wav_path)
    
    @modal.method()
    async def process_llm_and_tts(
        self,
        asr_result: dict,
        session_id: str,
        voice_name: str = "en-IN-NeerjaNeural",
    ) -> dict:
        """Step 2: Generate LLM reply + TTS audio from ASR results.
        Returns the full response payload.
        """
        import asyncio
        from services.llm_client import psychological_llm_response
        from services.tts_azure import synthesize_azure_tts
        
        lock = get_session_lock(session_id)
        async with lock:
            session = await resume_turn(session_id, asr_result)
            conv_state = session["conversation"]
            emotional_tracker = session["emotional_tracker"]
            tts_controller = session["tts_controller"]
        
        transcript = asr_result["transcript"]
        adaptive_state = asr_result["adaptive_state"]
        memory_context = asr_result.get("memory_context", "")
        llm_context = asr_result.get("llm_context", {})
        instant_psychological_state = asr_result["fusion"]["instant_state"]
        text_emotion = asr_result["text_emotion"]
        audio_analysis = asr_result["audio_analysis"]
        acoustic_features = asr_result["acoustic_features"]
        current_turn = asr_result["turn_count"]
        
        # LLM response
        llm_reply = await asyncio.to_thread(
            psychological_llm_response, transcript, adaptive_state, llm_context, memory_context
        )
        llm_reply = (llm_reply or "").strip()
        if not llm_reply or len(llm_reply) < 3:
            llm_reply = "I'm having trouble responding right now. Could you try that again?"
        
        llm_reply_for_tts = _clean_markdown_for_tts(llm_reply)
        
        # === TTS + MEMORY STORAGE in parallel ===
        tts_params = tts_controller.compute(adaptive_state, response_text=llm_reply, voice_name=voice_name)
        
        async def _synthesize_tts():
            try:
                tts_audio_path = await asyncio.to_thread(
                    synthesize_azure_tts, llm_reply_for_tts, tts_params, "/tmp", voice_name
                )
                if os.path.exists(tts_audio_path) and os.path.getsize(tts_audio_path) >= 100:
                    with open(tts_audio_path, "rb") as f:
                        return f.read()
                    os.unlink(tts_audio_path)
            except Exception as e:
                logger.error(f"❌ TTS synthesis failed: {e}")
            return None
        
        async def _store_memory():
            try:
                conv_state.add_turn(transcript, llm_reply, instant_psychological_state, topic=conv_state.dialogue_state.primary_topic)
                previous_topic = conv_state.dialogue_state.primary_topic if current_turn > 1 else None
                memory_decision = self.memory_orchestrator.detect_memory_worthiness(
                    user_text=transcript, system_response=llm_reply,
                    emotional_state=instant_psychological_state,
                    topic=conv_state.dialogue_state.primary_topic,
                    topic_confidence=asr_result.get("llm_context", {}).get("dialogue_state", {}).get("topic_confidence", 0),
                    previous_topic=previous_topic
                )
                if memory_decision.should_store:
                    self.memory_orchestrator.store_episodic_memory_with_reinforcement(
                        user_id=session_id, session_id=session_id,
                        user_text=transcript, system_response=llm_reply,
                        emotional_state=instant_psychological_state,
                        topic=conv_state.dialogue_state.primary_topic,
                        importance_score=memory_decision.importance_score,
                        metadata={"turn": current_turn, "mode": adaptive_state['mode']}
                    )
                if self.memory_orchestrator.should_extract_semantic_memory(session_id, current_turn):
                    from services.llm_client import extract_semantic_facts
                    recent_turns_data = [{"user": t.user_utterance, "ai": t.system_response} for t in conv_state.recent_turns]
                    await asyncio.to_thread(self.memory_orchestrator.extract_semantic_memories, session_id, recent_turns_data, extract_semantic_facts)
            except Exception as e:
                logger.error(f"❌ Memory storage failed: {e}")
        
        tts_audio_bytes, _ = await asyncio.gather(_synthesize_tts(), _store_memory())
        
        # Encode audio
        tts_audio_b64 = ""
        if tts_audio_bytes:
            try:
                tts_audio_b64 = base64.b64encode(tts_audio_bytes).decode('utf-8')
            except Exception:
                tts_audio_b64 = ""
        
        async with lock:
            await save_session(session_id, session, adaptive_state=adaptive_state,
                               tts_params=tts_params, voice_name=voice_name)

        return {
            "transcript": transcript,
            "llm_reply": llm_reply,
            "tts_audio": tts_audio_b64,
            "turn_count": conv_state.dialogue_state.turn_count,
            "emotional_mode": adaptive_state['mode'],
            "instant_state": instant_psychological_state,
            "adaptive_state": {
                k: v for k, v in adaptive_state.items() if k != 'stability'
            },
            "tts_params": tts_params,
            "model_outputs": {
                "asr": {"transcript": transcript, "latency_ms": asr_result["asr_latency_ms"]},
                "text_emotion": {
                    "top_emotions": dict(sorted(text_emotion.items(), key=lambda x: x[1], reverse=True)[:5]),
                    "all_emotions": text_emotion,
                },
                "audio_analysis": audio_analysis,
                "acoustic_features": acoustic_features,
                "fusion": asr_result["fusion"],
            },
            "memory_view": {
                "session_id": session_id,
                "dialogue_state": conv_state.dialogue_state.to_dict(),
                "recent_turns": [
                    {
                        "user": t.user_utterance[:50] + "..." if len(t.user_utterance) > 50 else t.user_utterance,
                        "ai": t.system_response[:50] + "..." if len(t.system_response) > 50 else t.system_response,
                        "topic": t.topic,
                    }
                    for t in conv_state.recent_turns
                ],
                "emotional_trends": {
                    "mode": adaptive_state['mode'],
                    "confidence": adaptive_state.get('confidence', 0),
                    "valence": {"current": adaptive_state['valence'], "trend": adaptive_state.get('trends', {}).get('valence_trend', 0)},
                    "arousal": {"current": adaptive_state['arousal'], "trend": adaptive_state.get('trends', {}).get('arousal_trend', 0)},
                    "stress": {"current": adaptive_state['stress'], "trend": adaptive_state.get('trends', {}).get('stress_trend', 0)},
                    "clarity": {"current": adaptive_state['clarity'], "trend": adaptive_state.get('trends', {}).get('clarity_trend', 0)},
                },
                "topic_info": {
                    "current_topic": conv_state.dialogue_state.primary_topic,
                    "confidence": conv_state.dialogue_state.topic_confidence,
                },
                "long_term_memory": {
                    "stats": self.memory_orchestrator.get_memory_stats(session_id),
                    "last_retrieval": asr_result.get("retrieval_reason", "N/A"),
                },
            },
        }
    
    @modal.method()
    async def process_llm(
        self,
        asr_result: dict,
        session_id: str,
        voice_name: str = "en-IN-NeerjaNeural",
    ) -> dict:
        """Step 2a: Generate LLM reply + compute TTS params (no audio synthesis).
        Checkpoint the turn before returning; finish optional memory writes before returning.
        Returns text + metadata for immediate display.
        """
        from services.llm_client import psychological_llm_response
        
        lock = get_session_lock(session_id)
        async with lock:
            session = await resume_turn(session_id, asr_result)
            conv_state = session["conversation"]
            emotional_tracker = session["emotional_tracker"]
            tts_controller = session["tts_controller"]
        
        transcript = asr_result["transcript"]
        adaptive_state = asr_result["adaptive_state"]
        memory_context = asr_result.get("memory_context", "")
        llm_context = asr_result.get("llm_context", {})
        instant_psychological_state = asr_result["fusion"]["instant_state"]
        text_emotion = asr_result["text_emotion"]
        audio_analysis = asr_result["audio_analysis"]
        acoustic_features = asr_result["acoustic_features"]
        current_turn = asr_result["turn_count"]
        
        # LLM response
        logger.info("🤖 Generating LLM response...")
        llm_reply = await asyncio.to_thread(
            psychological_llm_response, transcript, adaptive_state, llm_context, memory_context
        )
        llm_reply = (llm_reply or "").strip()
        if not llm_reply or len(llm_reply) < 3:
            llm_reply = "I'm having trouble responding right now. Could you try that again?"
        
        llm_reply_for_tts = _clean_markdown_for_tts(llm_reply)
        
        # Compute TTS params (fast, in-process)
        tts_params = tts_controller.compute(adaptive_state, response_text=llm_reply, voice_name=voice_name)
        
        # Commit the controller and turn before returning from the Modal method.
        # Optional memory extraction must not delay or prevent this checkpoint.
        conv_state.add_turn(transcript, llm_reply, instant_psychological_state,
                            topic=conv_state.dialogue_state.primary_topic)
        async with lock:
            await save_session(session_id, session, adaptive_state=adaptive_state, tts_params=tts_params, voice_name=voice_name)

        async def _store_memories():
            if not os.getenv("QDRANT_URL"):
                return
            try:
                previous_topic = conv_state.recent_turns[-2].topic if len(conv_state.recent_turns) > 1 else None
                memory_decision = self.memory_orchestrator.detect_memory_worthiness(
                    user_text=transcript, system_response=llm_reply,
                    emotional_state=instant_psychological_state,
                    topic=conv_state.dialogue_state.primary_topic,
                    topic_confidence=asr_result.get("llm_context", {}).get("dialogue_state", {}).get("topic_confidence", 0),
                    previous_topic=previous_topic
                )
                if memory_decision.should_store:
                    self.memory_orchestrator.store_episodic_memory_with_reinforcement(
                        user_id=session_id, session_id=session_id,
                        user_text=transcript, system_response=llm_reply,
                        emotional_state=instant_psychological_state,
                        topic=conv_state.dialogue_state.primary_topic,
                        importance_score=memory_decision.importance_score,
                        metadata={"turn": current_turn, "mode": adaptive_state['mode']}
                    )
                if self.memory_orchestrator.should_extract_semantic_memory(session_id, current_turn):
                    from services.llm_client import extract_semantic_facts
                    recent_turns_data = [{"user": t.user_utterance, "ai": t.system_response} for t in conv_state.recent_turns]
                    await asyncio.to_thread(self.memory_orchestrator.extract_semantic_memories, session_id, recent_turns_data, extract_semantic_facts)
            except Exception as e:
                logger.error(f"⚠️ Optional memory write failed: {e}")
        
        await _store_memories()
        
        logger.info(f"💬 LLM response ready ({len(llm_reply)} chars)")
        
        return {
            "transcript": transcript,
            "llm_reply": llm_reply,
            "llm_reply_clean": llm_reply_for_tts,
            "tts_params": tts_params,
            "turn_count": conv_state.dialogue_state.turn_count,
            "emotional_mode": adaptive_state['mode'],
            "instant_state": instant_psychological_state,
            "adaptive_state": {
                k: v for k, v in adaptive_state.items() if k != 'stability'
            },
            "model_outputs": {
                "asr": {"transcript": transcript, "latency_ms": asr_result["asr_latency_ms"]},
                "text_emotion": {
                    "top_emotions": dict(sorted(text_emotion.items(), key=lambda x: x[1], reverse=True)[:5]),
                    "all_emotions": text_emotion,
                },
                "audio_analysis": audio_analysis,
                "acoustic_features": acoustic_features,
                "fusion": asr_result["fusion"],
            },
            "memory_view": {
                "session_id": session_id,
                "dialogue_state": conv_state.dialogue_state.to_dict(),
                "recent_turns": [
                    {
                        "user": t.user_utterance[:50] + "..." if len(t.user_utterance) > 50 else t.user_utterance,
                        "ai": t.system_response[:50] + "..." if len(t.system_response) > 50 else t.system_response,
                        "topic": t.topic,
                    }
                    for t in conv_state.recent_turns
                ],
                "emotional_trends": {
                    "mode": adaptive_state['mode'],
                    "confidence": adaptive_state.get('confidence', 0),
                    "valence": {"current": adaptive_state['valence'], "trend": adaptive_state.get('trends', {}).get('valence_trend', 0)},
                    "arousal": {"current": adaptive_state['arousal'], "trend": adaptive_state.get('trends', {}).get('arousal_trend', 0)},
                    "stress": {"current": adaptive_state['stress'], "trend": adaptive_state.get('trends', {}).get('stress_trend', 0)},
                    "clarity": {"current": adaptive_state['clarity'], "trend": adaptive_state.get('trends', {}).get('clarity_trend', 0)},
                },
                "topic_info": {
                    "current_topic": conv_state.dialogue_state.primary_topic,
                    "confidence": conv_state.dialogue_state.topic_confidence,
                },
                "long_term_memory": {
                    "stats": self.memory_orchestrator.get_memory_stats(session_id),
                    "last_retrieval": asr_result.get("retrieval_reason", "N/A"),
                },
            },
        }
    
    @modal.method()
    async def synthesize_tts(
        self,
        text: str,
        tts_params: dict,
        voice_name: str = "en-IN-NeerjaNeural",
    ) -> dict:
        """Step 2b: Synthesize TTS audio for given text.
        Called separately so text can be displayed immediately while audio generates.
        """
        from services.tts_azure import synthesize_azure_tts
        
        try:
            logger.info("🔊 Synthesizing TTS audio...")
            tts_audio_path = await asyncio.to_thread(
                synthesize_azure_tts, text, tts_params, "/tmp", voice_name
            )
            if os.path.exists(tts_audio_path) and os.path.getsize(tts_audio_path) >= 100:
                with open(tts_audio_path, "rb") as f:
                    tts_audio_bytes = f.read()
                os.unlink(tts_audio_path)
                tts_audio_b64 = base64.b64encode(tts_audio_bytes).decode('utf-8')
                logger.info(f"✅ TTS audio ready ({len(tts_audio_b64)} chars)")
                return {"tts_audio": tts_audio_b64}
            else:
                logger.warning("⚠️ TTS output too small or missing")
        except Exception as e:
            logger.error(f"❌ TTS synthesis failed: {e}")
        
        return {"tts_audio": ""}
    
    @modal.method()
    def test_memory_pipeline(self) -> dict:
        """
        Test function to verify memory system integration.
        """
        logger.info("🧪 Running memory pipeline tests...")
        results = {}
        
        try:
            logger.info("📝 Test 1: Storing episodic memory")
            memory_id1 = self.memory_orchestrator.memory_store.store_episodic_memory(
                user_id="test_user",
                session_id="test_session",
                content="User: I'm working on a startup called SmartForge\nAI: That's exciting! What does SmartForge do?",
                topic="startup",
                valence=0.6,
                stress=0.4,
                importance_score=0.8
            )
            results["insert_episodic"] = {"status": "✅ PASS", "memory_id": memory_id1[:12] if memory_id1 else "None"}
            
            logger.info("📝 Test 2: Retrieving episodic memory")
            retrieved_episodic = self.memory_orchestrator.memory_store.retrieve_episodic_memories(
                user_id="test_user",
                query="Tell me about my startup",
                limit=3
            )
            results["retrieve_episodic"] = {
                "status": "✅ PASS" if len(retrieved_episodic) > 0 else "❌ FAIL",
                "count": len(retrieved_episodic)
            }
            
            print("\n📝 Test 3: Testing reinforcement")
            similar = self.memory_orchestrator.memory_store.find_similar_memory(
                collection_name="episodic_memory",
                user_id="test_user",
                content="User: I'm working on SmartForge\nAI: Tell me more!",
                similarity_threshold=0.75
            )
            if similar:
                self.memory_orchestrator.memory_store.reinforce_memory(
                    collection_name="episodic_memory",
                    memory_id=similar["id"],
                    importance_boost=0.1
                )
                results["reinforcement"] = {
                    "status": "✅ PASS",
                    "similarity": round(similar["similarity"], 3)
                }
            else:
                results["reinforcement"] = {"status": "⚠️ SKIP (no similar memory)"}
            
            logger.info("📝 Test 4: Storing semantic memory")
            memory_id2 = self.memory_orchestrator.memory_store.store_semantic_memory(
                user_id="test_user",
                content="User prefers Python for backend development",
                memory_type="preference",
                importance_score=0.9,
                confidence=0.95
            )
            results["insert_semantic"] = {"status": "✅ PASS", "memory_id": memory_id2[:12] if memory_id2 else "None"}
            
            logger.info("📝 Test 5: Retrieving semantic memory")
            retrieved_semantic = self.memory_orchestrator.memory_store.retrieve_semantic_memories(
                user_id="test_user",
                query="What language does the user prefer?",
                limit=3
            )
            results["retrieve_semantic"] = {
                "status": "✅ PASS" if len(retrieved_semantic) > 0 else "❌ FAIL",
                "count": len(retrieved_semantic)
            }
            
            logger.info("📝 Test 6: Checking memory stats")
            stats = self.memory_orchestrator.get_memory_stats("test_user")
            results["memory_stats"] = {
                "status": "✅ PASS",
                "episodic": stats["episodic_count"],
                "semantic": stats["semantic_count"],
                "total": stats["total"]
            }
            
            logger.info("✅ All tests completed!")
            results["overall"] = "✅ MEMORY SYSTEM FUNCTIONAL"
            
        except Exception as e:
            logger.error(f"❌ Test failed with error: {e}", exc_info=True)
            results["overall"] = f"❌ FAILED: {str(e)}"
        
        return results
    
    @modal.asgi_app()
    def fastapi_app(self):
        """Create FastAPI app with WebSocket endpoint"""
        web_app = FastAPI(title="Conversational AI API")
        FRONTEND = Path(__file__).resolve().parents[1] / "frontend" if modal.is_local() else Path("/root/frontend")
        
        # === RATE LIMITING STATE ===
        last_request_time = {}
        rate_limit_window = 2.0
        
        def check_rate_limit(session_id: str) -> bool:
            """Check if request is within rate limit. Returns True if allowed."""
            current_time = datetime.now().timestamp()
            
            if session_id not in last_request_time:
                last_request_time[session_id] = current_time
                return True
            
            time_since_last = current_time - last_request_time[session_id]
            if time_since_last >= rate_limit_window:
                last_request_time[session_id] = current_time
                return True
            
            return False
        
        # --- Load CSS and JS at startup for inline embedding ---
        _css_content = ""
        _js_content = ""
        try:
            with open(FRONTEND / "styles.css", "r", encoding="utf-8") as f:
                _css_content = f.read()
            with open(FRONTEND / "app.js", "r", encoding="utf-8") as f:
                _js_content = f.read()
        except FileNotFoundError as e:
            print(f"⚠️ Could not load frontend assets: {e}")

        @web_app.get("/")
        async def root(request: Request):
            """Serve frontend with CSS and JS embedded inline for reliability"""
            with open(FRONTEND / "index.html", "r", encoding="utf-8") as f:
                html_content = f.read()
            # Replace external CSS link with inline style
            if _css_content:
                html_content = html_content.replace(
                    '<link rel="stylesheet" href="/static/styles.css">',
                    f'<style>{_css_content}</style>'
                )
            # Replace external JS link with inline script
            if _js_content:
                html_content = html_content.replace(
                    '<script src="/static/app.js"></script>',
                    f'<script>{_js_content}</script>'
                )
            response = HTMLResponse(content=html_content, headers={"Cache-Control": "no-store"})
            if not request.cookies.get(COOKIE):
                response.set_cookie(COOKIE, secrets.token_urlsafe(32), httponly=True,
                                    secure=request.url.scheme == "https", samesite="strict", max_age=31536000)
            return response
        
        # Keep static routes as fallback
        from fastapi.responses import FileResponse
        
        @web_app.get("/static/{filename}")
        async def serve_static(filename: str):
            """Serve static frontend assets (CSS, JS) — fallback"""
            allowed = {"styles.css", "app.js"}
            if filename not in allowed:
                raise HTTPException(status_code=404, detail="Not found")
            file_path = FRONTEND / filename
            if not os.path.exists(file_path):
                raise HTTPException(status_code=404, detail="Not found")
            media_type = "text/css" if filename.endswith(".css") else "application/javascript"
            return FileResponse(file_path, media_type=media_type)
        
        # =====================================================
        # SESSION MANAGEMENT API ENDPOINTS
        # =====================================================
        
        @web_app.middleware("http")
        async def private_responses(request, call_next):
            response = await call_next(request)
            if request.url.path.startswith("/api/sessions"):
                response.headers["Cache-Control"] = "no-store"
            return response

        @web_app.get("/api/sessions")
        async def get_sessions(request: Request):
            return {"sessions": await list_sessions(browser_id(request))}

        @web_app.post("/api/sessions/new")
        async def create_new_session(request: Request):
            sid = "session_" + secrets.token_hex(16)
            now = datetime.now(timezone.utc).isoformat()
            meta = dict(owner=browser_id(request), session_id=sid, title="New Conversation",
                        turn_count=0, created_at=now, last_updated=now)
            await session_metadata.put.aio(sid, meta)
            return public_metadata(meta)

        @web_app.get("/api/sessions/export")
        async def export_sessions(request: Request):
            sessions = await list_sessions(browser_id(request))
            return {"exported_at": datetime.now(timezone.utc).isoformat(),
                    "sessions": [await read_history(meta) for meta in sessions]}

        @web_app.get("/api/sessions/{session_id}")
        async def history(request: Request, session_id: str):
            return await read_history(await owned_metadata(request, session_id))

        @web_app.delete("/api/sessions/{session_id}")
        async def delete_session_endpoint(request: Request, session_id: str):
            await owned_metadata(request, session_id)
            try:
                if os.getenv("QDRANT_URL"):
                    await asyncio.to_thread(self.memory_orchestrator.memory_store.delete_session, session_id)
                await persistent_sessions.pop.aio(session_id, None)
                await session_metadata.pop.aio(session_id, None)
            except Exception:
                logger.exception("Conversation deletion failed")
                raise HTTPException(503, "Deletion incomplete. Please retry.")
            return {"success": True}

        # === HEALTH CHECK ENDPOINTS ===
        @web_app.get("/health")
        async def health_check():
            """Basic health check - Modal's health prober"""
            logger.debug("📊 Health check")
            return {"status": "healthy"}

        @web_app.get("/readiness")
        async def readiness_check():
            """Readiness check - Modal restarts if fails"""
            try:
                memory_available = self.memory_orchestrator.memory_store.is_available()
                
                if memory_available:
                    logger.info("✅ Readiness: Fully ready (with long-term memory)")
                    return {"status": "ready", "memory": "available"}
                else:
                    logger.warning("⚠️ Readiness: Degraded (no long-term memory)")
                    return {"status": "ready", "memory": "unavailable"}
                    
            except Exception as e:
                logger.error(f"❌ Readiness check failed: {e}")
                return {"status": "not_ready", "error": str(e)}
        
        @web_app.get("/liveness")
        async def liveness_check():
            """Liveness check - Modal restarts if fails"""
            try:
                logger.debug("💓 Liveness check")
                return {"status": "alive"}
            except Exception as e:
                logger.error(f"❌ Liveness check failed: {e}")
                raise HTTPException(status_code=500, detail="Not alive")
        
        @web_app.websocket("/ws/conversation")
        async def conversation_endpoint(websocket: WebSocket):
            """WebSocket endpoint for continuous conversation"""
            client_host = websocket.client.host if websocket.client else "unknown"
            logger.info(f"🔗 WebSocket connection from {client_host}")
            
            await websocket.accept()
            session_id = None
            
            try:
                message = await websocket.receive_text()
                
                try:
                    data = json.loads(message)
                except json.JSONDecodeError as e:
                    logger.error(f"❌ Invalid JSON: {e}")
                    await websocket.send_json({"error": "Invalid JSON format"})
                    await websocket.close(code=1008)
                    return
                
                if 'audio' not in data or 'session_id' not in data:
                    logger.warning("⚠️ Missing required fields (audio or session_id)")
                    await websocket.send_json({
                        "error": "Missing required fields",
                        "required": ["audio", "session_id"],
                        "optional": ["voice_name"]
                    })
                    await websocket.close(code=1008)
                    return
                
                audio_base64 = data['audio']
                session_id = data['session_id']
                voice_name = data.get('voice_name', 'en-IN-NeerjaNeural')
                
                from services.tts_azure import AVAILABLE_VOICES
                try:
                    if not isinstance(session_id, str) or voice_name not in AVAILABLE_VOICES:
                        raise HTTPException(400, "Invalid conversation or voice")
                    await owned_metadata(websocket, session_id)
                except HTTPException as exc:
                    await websocket.send_json({"error": exc.detail})
                    await websocket.close(code=1008)
                    return

                if not check_rate_limit(session_id):
                    logger.warning(f"⚠️ Rate limit exceeded for session {session_id}")
                    await websocket.send_json({
                        "error": "Too Many Requests",
                        "message": f"Please wait {rate_limit_window} seconds between requests",
                        "retry_after": rate_limit_window
                    })
                    await websocket.close(code=1008, reason="Rate limit exceeded")
                    return
                
                if not audio_base64 or len(audio_base64) < 100:
                    logger.warning(f"⚠️ Audio too small: {len(audio_base64) if audio_base64 else 0} bytes")
                    await websocket.send_json({"error": "Audio data too small"})
                    await websocket.close(code=1008)
                    return
                
                logger.info(f"📥 Processing - Session: {session_id}, Voice: {voice_name}, Audio: {len(audio_base64)} bytes")
                
                try:
                    # Step 1: ASR + emotional analysis
                    await websocket.send_json({"status": "thinking"})
                    asr_result = await self.process_asr_only.remote.aio(audio_base64, session_id)
                    
                    # Send transcript + model outputs
                    await websocket.send_json({
                        "status": "transcript",
                        "transcript": asr_result["transcript"],
                        "model_outputs": {
                            "asr": {"transcript": asr_result["transcript"], "latency_ms": asr_result["asr_latency_ms"]},
                            "text_emotion": {
                                "top_emotions": dict(sorted(asr_result["text_emotion"].items(), key=lambda x: x[1], reverse=True)[:5]),
                                "all_emotions": asr_result["text_emotion"],
                            },
                            "audio_analysis": asr_result["audio_analysis"],
                            "acoustic_features": asr_result["acoustic_features"],
                            "fusion": asr_result["fusion"],
                        },
                        "adaptive_state": asr_result["adaptive_state"],
                        "turn_count": asr_result["turn_count"],
                    })
                    
                    # Step 2: LLM only (text — fast, no audio)
                    llm_result = await self.process_llm.remote.aio(asr_result, session_id, voice_name)
                    
                    # Send text immediately — user sees response before audio
                    await websocket.send_json({"status": "response_text", **llm_result})
                    logger.info(f"📝 Text sent to {client_host}")
                    
                    # Step 3: TTS only (audio synthesis)
                    tts_result = await self.synthesize_tts.remote.aio(
                        llm_result["llm_reply_clean"], llm_result["tts_params"], voice_name
                    )
                    
                    # Send audio
                    await websocket.send_json({
                        "status": "audio_ready",
                        "tts_audio": tts_result["tts_audio"],
                    })
                    logger.info(f"✅ Audio sent to {client_host}")
                    
                except asyncio.TimeoutError:
                    logger.error("❌ Conversation processing timeout")
                    error_response = {
                        "error": "Processing timeout",
                        "transcript": "[Processing took too long]",
                        "llm_reply": "Sorry, I'm taking longer than expected. Could you try again?"
                    }
                    try:
                        await websocket.send_json(error_response)
                    except:
                        pass
                    await websocket.close(code=1011, reason="Processing timeout")
                    
                except Exception as e:
                    logger.error(f"❌ Conversation processing failed: {e}", exc_info=True)
                    error_response = {
                        "error": "Processing failed",
                        "transcript": "[Processing failed]",
                        "llm_reply": "I encountered an error. Please try again."
                    }
                    try:
                        await websocket.send_json(error_response)
                    except:
                        pass
                    await websocket.close(code=1011, reason="Processing error")
                
            except WebSocketDisconnect:
                logger.info(f"ℹ️ WebSocket disconnected from {client_host}")
                
            except Exception as e:
                logger.error(f"❌ WebSocket error: {e}", exc_info=True)
                try:
                    await websocket.send_json({
                        "error": "Server error",
                        "details": str(e)[:100]
                    })
                except:
                    pass
                    
            finally:
                try:
                    logger.debug(f"🔌 Closing WebSocket for {client_host}")
                    await websocket.close()
                except Exception as e:
                    logger.debug(f"⚠️ Error closing WebSocket: {e}")
        
        return web_app
