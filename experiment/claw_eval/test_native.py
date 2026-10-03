"""Native protocols, unbounded output, and logical-window attention invariants."""
import json
from pathlib import Path
import httpx
import pytest
import torch
from transformers import AutoTokenizer
from claw_eval.models.message import Message
from claw_eval.models.content import ToolResultBlock, TextBlock
from claw_eval.models.tool import ToolSpec
from provider import AgentKVProvider
from minisgl.attention.fa import logical_sliding_attention
from minisgl.tokenizer.tokenize import _char_phase_ids
from minisgl.scheduler.scheduler import _phase_from_tail

MODELS = {
    'muse': '/home/tl2020/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68',
    'north': '/home/tl2020/.cache/huggingface/hub/models--CohereLabs--North-Mini-Code-1.0/snapshots/d11e61a842617a22dc328552fa5bb86231ee4f37',
}

@pytest.mark.parametrize('name', MODELS)
def test_native_tool_roundtrip_preserves_generated_bytes_and_uses_remaining_context(name, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(MODELS[name], local_files_only=True)
    requests = []
    raw = (' to=self<|message|>plan<|eom|><|start|>assistant to=lookup<|message|>'
           '<atem:function_calls><atem:invoke name="lookup"><atem:parameter name="id">001</atem:parameter>'
           '</atem:invoke></atem:function_calls><|eot|>' if name == 'muse' else
           'plan<|END_THINKING|><|START_ACTION|>[{"tool_name":"lookup", "parameters":{"id":"001"}}]<|END_ACTION|>')
    def handler(request):
        data = json.loads(request.content)
        requests.append(data)
        return httpx.Response(200, json={'choices': [{'message': {'raw_content': raw}}]})
    provider = AgentKVProvider('http://localhost/v1', tokenizer, MODELS[name], None, 131072, tmp_path/'calls.jsonl')
    provider.client.close()
    provider.client = httpx.Client(base_url='http://localhost/v1/', transport=httpx.MockTransport(handler))
    tools = [ToolSpec(name='lookup', description='Lookup', input_schema={'type':'object', 'properties':{'id':{'type':'string'}}})]
    messages = [Message(role='system', content='Use tools.'), Message(role='user', content='Find 001.')]
    response, _ = provider.chat(messages, tools)
    assert response.content[0].input == {'id': '001'}
    assert requests[0]['max_tokens'] > 2048
    assert requests[0]['max_tokens'] == 131072 - provider.records[0]['input_tokens']
    messages += [response, Message(role='user', content=[ToolResultBlock(tool_use_id=response.content[0].id,
                                                                          content=[TextBlock(text='Found 001')])])]
    old_raw = raw
    raw = ' to=user<|message|>Found.<|eot|>' if name == 'muse' else 'done<|END_THINKING|><|START_TEXT|>Found.<|END_TEXT|>'
    response, _ = provider.chat(messages, tools)
    assert requests[1]['prompt'].startswith(requests[0]['prompt'] + old_raw)
    assert 'Found 001' in requests[1]['prompt']
    assert response.text == 'Found.'
    provider.close()


def test_sliding_window_uses_original_positions_per_head_after_eviction():
    torch.manual_seed(3)
    q, k, v = torch.randn(2, 4, 8), torch.randn(5, 2, 8), torch.randn(5, 2, 8)
    positions = torch.tensor([[0, 4, 7, 8, 9], [1, 3, 6, 8, 9]])
    qp = torch.tensor([8, 9])
    actual = logical_sliding_attention(q, k, v, positions, qp, 3, 8**-.5)
    expected = torch.empty_like(q)
    for t in range(2):
        for h in range(4):
            allowed = (positions[h//2] <= qp[t]) & (positions[h//2] > qp[t] - 3)
            weights = (q[t,h] @ k[allowed,h//2].T * 8**-.5).softmax(-1)
            expected[t,h] = weights @ v[allowed,h//2]
    torch.testing.assert_close(actual, expected)
    physical = logical_sliding_attention(q, k, v, torch.arange(5).expand(2,-1), torch.tensor([3,4]), 3, 8**-.5)
    assert not torch.allclose(actual, physical), 'Physical windowing would silently attend evicted gaps'

@pytest.mark.parametrize('marker,stage', [('<|START_THINKING|>',1),('<|START_ACTION|>',2),
    ('<|START_TOOL_RESULT|>',3),('<|start|>assistant to=self',1),('<|start|>assistant to=lookup',2),
    ('<|start|>tool',3)])
def test_query_stages_match_for_prefill_and_incremental_decode(marker, stage):
    assert _char_phase_ids(marker + 'payload')[-1] == stage
    assert _phase_from_tail(marker + 'payload',0) == stage
