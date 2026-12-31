"""Offline checks: python -m unittest discover -s tests"""
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from backend.emotional_trends import EmotionalStateTracker
from backend.services.fusion import PsychologicalFusion
from backend.services.tts_azure import DEFAULT_VOICE, TTSController, _build_ssml


class VoiceTests(unittest.TestCase):
    def test_first_turn_from_fusion(self):
        for text, speech, mode, style in [
            ('sadness', 'sad', 'support', 'empathetic'),
            ('neutral', 'neutral', 'neutral', 'default'),
            ('joy', 'happy', 'celebration', 'cheerful'),
        ]:
            with self.subTest(text=text):
                state = PsychologicalFusion().fuse({text: 1}, {speech: 1}, {},
                                                   {'speech_rate': 2.5, 'jitter': .25})
                params = TTSController().compute(state, 'Tell me more.', DEFAULT_VOICE)
                self.assertEqual((params['mode'], params['style']), (mode, style))

    def test_voice_capabilities(self):
        state = dict(valence=-.8, arousal=.8, stress=.9, clarity=.8)
        for voice, expressive in [(DEFAULT_VOICE, True), ('en-IN-KavyaNeural', False),
                                  ('en-US-AriaNeural', True)]:
            params = TTSController().compute(state, 'Are you okay?', voice)
            self.assertEqual(params['mode'], 'deescalation')
            self.assertLess(int(params['rate'][:-1]), 0)
            root = ElementTree.fromstring(_build_ssml('You & I.', params, voice))
            self.assertEqual(root.get('{http://www.w3.org/XML/1998/namespace}lang'), voice[:5])
            self.assertIsNotNone(root.find('.//{*}prosody'))
            self.assertEqual(root.find('.//{*}express-as') is not None, expressive)

    def test_gate_dwell_survives_reload(self):
        with patch('time.time', return_value=100):
            ctrl = TTSController()
            self.assertTrue(ctrl.stress_gate.update(.9))
        with patch('time.time', return_value=101):
            self.assertTrue(TTSController.from_dict(ctrl.to_dict()).stress_gate.update(.1))
        with patch('time.time', return_value=103):
            self.assertFalse(TTSController.from_dict(ctrl.to_dict()).stress_gate.update(.1))

    def test_reload_every_turn(self):
        tracker = EmotionalStateTracker()
        for i in range(8):
            tracker = EmotionalStateTracker.from_dict(tracker.to_dict())
            tracker.update(dict(valence=.1, arousal=.2, stress=.1+i*.03, clarity=.8))
            state = tracker.get_adaptive_state()
        self.assertEqual(state['mode'], 'trend')
        self.assertGreater(state['trends']['stress_trend'], 0)

    def test_rising_stress_changes_delivery_at_same_level(self):
        state = dict(valence=-.1, stress=.45, arousal=.4, clarity=.8,
                     mode='trend', confidence=.8, turn_count=8)
        steady = TTSController().compute(state)
        rising = TTSController().compute(dict(state, trends={'stress_trend': .16}))
        self.assertEqual(rising['mode'], 'deescalation')
        self.assertLess(int(rising['rate'][:-1]), int(steady['rate'][:-1]))
