"""The adapter must preserve cached history, isolate trials, and reject broken output."""
import json
import tempfile
import unittest
from pathlib import Path

import httpx
from transformers import AutoTokenizer
from minisgl.tokenizer.server import _patch_chat_template_for_preserved_think
from claw_eval.models.message import Message
from claw_eval.models.content import TextBlock, ToolResultBlock
from provider import AgentKVProvider

MODEL = '/home/tl2020/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'


class PersistentHistoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        _patch_chat_template_for_preserved_think(cls.tokenizer)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.requests = []
        self.raw = '<think>Keep exact spaces.</think>\n<tool_call>\n{"name":"lookup", "arguments": { "id": 1 }}\n</tool_call>'
        def handler(request):
            payload = json.loads(request.content)
            self.requests.append(payload)
            if payload.get('close_session'):
                return httpx.Response(200, json={'closed': True})
            return httpx.Response(200, json={'choices': [{'message': {'raw_content': self.raw}}]})
        self.provider = AgentKVProvider('http://localhost/v1', self.tokenizer, MODEL, 2048, 32768,
                                        Path(self.tmp.name) / 'calls.jsonl')
        self.provider.client.close()
        self.provider.client = httpx.Client(base_url='http://localhost/v1/', transport=httpx.MockTransport(handler))
        self.addCleanup(self.provider.close)

    def test_raw_history_survives_tool_roundtrip_with_same_session(self):
        messages = [Message(role='user', content='Look up one.')]
        response, usage = self.provider.chat(messages)
        messages += [response, Message(role='user', content=[ToolResultBlock(
            tool_use_id=response.content[0].id, content=[TextBlock(text='Found')])])]
        original = self.raw
        self.raw = '<think>Done.</think>Answer.'
        self.provider.chat(messages)
        self.assertEqual(self.requests[1]['messages'][1], {'role': 'assistant', 'content': original})
        self.assertEqual(self.requests[0]['session_id'], self.requests[1]['session_id'])
        self.assertFalse(self.requests[0]['stream'])
        self.assertGreater(usage.output_tokens, 0)
        self.assertTrue(self.provider.records[1]['prefix_verified'])

    def test_history_rewrite_is_rejected_instead_of_recomputing_compressed_cache(self):
        user = Message(role='user', content='Original')
        response, _ = self.provider.chat([user])
        with self.assertRaisesRegex(ValueError, 'prefix'):
            self.provider.chat([Message(role='user', content='Changed'), response,
                                Message(role='user', content='Next')])
        self.assertEqual(len(self.requests), 1)

    def test_unfinished_thinking_and_tool_calls_are_not_final_answers(self):
        for raw in ['<think>Still thinking', '<tool_call>{"name":"lookup"']:
            self.raw = raw
            self.provider.previous_text = ''
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                self.provider.chat([Message(role='user', content='Do it')])

    def test_each_trial_gets_an_independent_session_and_explicit_cleanup(self):
        other = AgentKVProvider('http://localhost/v1', self.tokenizer, MODEL, 2048, 32768,
                                Path(self.tmp.name) / 'other.jsonl')
        self.assertNotEqual(other.session_id, self.provider.session_id)
        other.client.close()
        self.provider.close()
        self.assertTrue(self.requests[-1]['close_session'])


if __name__ == '__main__':
    unittest.main()
