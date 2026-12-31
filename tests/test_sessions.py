"""Offline session lifecycle checks. No cloud accounts, GPU or user recordings."""
import asyncio
import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from backend import main
from backend.memory_store import QdrantMemoryStore

# Modal places the backend modules at its import root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from services.tts_azure import TTSController, DEFAULT_VOICE


class LocalDict:
    """Match the Modal async method shapes, including the items iterator."""
    def __init__(self):
        self.data = {}
        for name in ('get', 'put', 'items', 'pop'):
            assert hasattr(getattr(main.modal.Dict, name), 'aio')
            setattr(self, name, SimpleNamespace(aio=getattr(self, '_' + name)))

    async def _get(self, key):
        return copy.deepcopy(self.data.get(key))

    async def _put(self, key, value):
        self.data[key] = copy.deepcopy(value)

    async def _pop(self, key, default):
        return self.data.pop(key, default)

    async def _items(self):
        for item in self.data.items():
            yield copy.deepcopy(item)


async def add_turn(sid, n):
    state = await main.get_session(sid)
    signals = dict(valence=.5, arousal=.4, stress=.2, clarity=.8)
    state['emotional_tracker'].update(signals)
    adaptive = state['emotional_tracker'].get_adaptive_state()
    params = state['tts_controller'].compute(adaptive, 'Nice work!', DEFAULT_VOICE)
    state['conversation'].add_turn(f'Presentation practice {n}', f'Nice work! {n}', signals)
    await main.save_session(sid, state, adaptive_state=adaptive, tts_params=params, voice_name=DEFAULT_VOICE)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.store = QdrantMemoryStore()
        self.store._client = QdrantClient(':memory:')
        self.addCleanup(self.store._client.close)
        self.store._initialized = True
        for collection in (self.store.EPISODIC_COLLECTION, self.store.SEMANTIC_COLLECTION):
            self.store.client.create_collection(collection, vectors_config=VectorParams(size=384, distance=Distance.COSINE))
        self.store.embed_text = lambda _: [1.0] + [0.0] * 383
        self.enterContext(patch.dict(os.environ, QDRANT_URL='memory'))
        self.enterContext(patch.multiple(main, persistent_sessions=LocalDict(), session_metadata=LocalDict()))
        self.worker = SimpleNamespace(memory_orchestrator=SimpleNamespace(memory_store=self.store))
        factory = main.ConversationalAI._get_user_cls().fastapi_app._get_raw_f()
        self.app = factory(self.worker)
        self.client = TestClient(self.app)
        self.client.get('/')
        self.sid = self.client.post('/api/sessions/new').json()['session_id']
        self.url = '/api/sessions/' + self.sid

    def test_websocket_checkpoints_complete_turn(self):
        from services.fusion import PsychologicalFusion
        from services import llm_client
        from memory_orchestrator import MemoryOrchestrator
        self.worker.memory_orchestrator = MemoryOrchestrator()
        self.worker.memory_orchestrator.memory_store = self.store
        self.worker.fusion = PsychologicalFusion()
        self.worker.asr_service = SimpleNamespace(run=lambda _: {
            'transcript': 'I finished my presentation!', 'latency': .15, 'text_emotion': {'joy': 1.0}})
        self.worker.audio_service = SimpleNamespace(run=lambda _: {'ser': {'happy': 1.0}, 'ast': {}, 'latency': .1})
        fake_audio = SimpleNamespace(extract_acoustic_features=lambda *_: {
            'speech_rate': 3.0, 'pause_duration': .2, 'jitter': .05, 'word_count': 4, 'audio_duration': 1.3})
        self.enterContext(patch.dict(sys.modules, {'services.services': fake_audio}))
        self.enterContext(patch.object(main, 'webm_to_wav', lambda *_: None))
        self.enterContext(patch.object(llm_client, 'psychological_llm_response', return_value='Well done!'))
        cls = main.ConversationalAI._get_user_cls()
        for name in ('process_asr_only', 'process_llm'):
            func = getattr(cls, name)._get_raw_f().__get__(self.worker)
            setattr(self.worker, name, SimpleNamespace(remote=SimpleNamespace(aio=func)))

        async def synthesize(text, params, voice):
            self.assertEqual(voice, 'en-US-AriaNeural')
            return {'tts_audio': ''}
        self.worker.synthesize_tts = SimpleNamespace(remote=SimpleNamespace(aio=synthesize))
        with self.client.websocket_connect('/ws/conversation') as ws:
            ws.send_json({'session_id': self.sid, 'audio': 'AAAA' * 50, 'voice_name': 'en-US-AriaNeural'})
            events = [ws.receive_json() for _ in range(4)]
        self.assertEqual([e['status'] for e in events], ['thinking', 'transcript', 'response_text', 'audio_ready'])
        self.assertNotIn('tracker', events[1])
        turn = self.client.get(self.url).json()['turns'][0]
        self.assertEqual(turn['tts_params'], events[2]['tts_params'])
        self.assertEqual(turn['voice_name'], 'en-US-AriaNeural')
        self.assertEqual(turn['system_response'], 'Well done!')
        self.assertEqual(turn['adaptive_state']['turn_count'], 1)

    def test_history_and_export_outlive_model_buffer(self):
        for n in range(1, 11):
            asyncio.run(add_turn(self.sid, n))
        self.assertEqual(len(main.persistent_sessions.data[self.sid]['conversation']['recent_turns']), 8)
        listing = self.client.get('/api/sessions').json()['sessions']
        self.assertEqual(listing[0]['title'], 'Presentation practice 1')
        self.assertNotIn('owner', listing[0])
        detail = self.client.get(self.url).json()
        self.assertEqual(len(detail['turns']), 10)
        self.assertEqual(detail['turns'][-1]['system_response'], 'Nice work! 10')
        self.assertIn('trends', detail['turns'][0]['adaptive_state'])
        self.assertEqual(detail['turns'][0]['tts_params']['style'], 'cheerful')
        self.assertEqual(self.client.get('/api/sessions/export').json()['sessions'], [detail])
        main.persistent_sessions.data.clear()
        self.assertEqual(self.client.get('/api/sessions/export').status_code, 503)

    def test_separate_browser_histories(self):
        other = TestClient(self.app)
        other.get('/')
        self.assertEqual(other.get('/api/sessions').json()['sessions'], [])
        self.assertEqual(other.get('/api/sessions/export').json()['sessions'], [])
        self.assertEqual(other.get(self.url).status_code, 404)
        self.assertEqual(other.delete(self.url).status_code, 404)
        self.assertEqual(self.client.get(self.url).status_code, 200)

    def test_confirmed_deletion_only_removes_target(self):
        asyncio.run(add_turn(self.sid, 1))
        for sid in (self.sid, 'other'):
            self.store.store_semantic_memory(sid, 'Likes green', 'fact', .8)
            self.store.store_episodic_memory(sid, sid, 'A conversation', 'work', .5, .2, .8)
            self.assertEqual(self.store.get_memory_stats(sid)['total'], 2)
        with patch.object(self.store, 'delete_session', side_effect=RuntimeError('offline')):
            with self.assertLogs(main.logger, 'ERROR'):
                self.assertEqual(self.client.delete(self.url).status_code, 503)
        self.assertEqual(self.client.get(self.url).json()['turn_count'], 1)
        self.assertTrue(self.client.delete(self.url).json()['success'])
        self.assertEqual(self.store.get_memory_stats(self.sid)['total'], 0)
        self.assertEqual(self.store.get_memory_stats('other')['total'], 2)
        self.assertEqual(self.client.get('/api/sessions').json()['sessions'], [])
        self.assertNotIn(self.sid, main.persistent_sessions.data)
