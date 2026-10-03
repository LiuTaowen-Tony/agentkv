"""Native North/Muse parsers reused from the verified Claw adapter."""
import json
import re
from uuid import uuid4
from claw_eval.models.content import TextBlock, ToolUseBlock
from claw_eval.models.message import Message

def parse_response(raw):
    thinking = re.search(r'<\|START_THINKING\|>(.*?)<\|END_THINKING\|>', raw, re.S)
    action = re.search(r'<\|START_ACTION\|>(.*?)<\|END_ACTION\|>', raw, re.S)
    if '<|START_ACTION|>' in raw and action is None:
        raise ValueError('incomplete native tool action (possibly output limit)')
    blocks = []
    if not action and not any(t in raw for t in ('<|START_RESPONSE|>', '<|START_TEXT|>')) and '<|START_THINKING|>' in raw:
        # Preserve reasoning as reasoning, including when generation hits its
        # limit. It must never become a fabricated final answer for the grader.
        reasoning = raw.split('<|START_THINKING|>', 1)[1].split('<|END_THINKING|>', 1)[0]
        return Message(role='assistant', content=[], reasoning_content=reasoning)
    if action:
        calls = json.loads(action.group(1))
        if not isinstance(calls, list) or not calls:
            raise ValueError('native action must be a nonempty JSON list')
        for call in calls:
            if not isinstance(call.get('parameters'), dict):
                raise ValueError('tool parameters must be an object')
            blocks.append(ToolUseBlock(id=f'call_{uuid4().hex[:12]}', name=call['tool_name'],
                                       input=call['parameters']))
    else:
        response = re.search(r'<\|START_(?:RESPONSE|TEXT)\|>(.*?)(?:<\|END_(?:RESPONSE|TEXT)\|>|$)', raw, re.S)
        text = response.group(1) if response else raw
        text = re.sub(r'<\|START_THINKING\|>.*?<\|END_THINKING\|>', '', text, flags=re.S)
        text = text.replace('<|END_OF_TURN_TOKEN|>', '').strip()
        if not text:
            raise ValueError('model returned no answer or tool action')
        blocks.append(TextBlock(text=text))
    return Message(role='assistant', content=blocks, reasoning_content=thinking.group(1) if thinking else None)


def parse_muse_response(raw, tools):
    # The template leaves '<|start|>assistant' open. A single generated turn can
    # contain a self channel and several tool channels separated by <|eom|>.
    text = '<|start|>assistant' + raw
    channels = re.findall(r'<\|start\|>assistant\s+to=([^<\s]+)<\|message\|>(.*?)(?=<\|start\|>|$)', text, re.S)
    if not channels:
        raise ValueError('missing Muse recipient header')
    schemas = {t.name: t.input_schema for t in tools}
    blocks, reasoning = [], []
    for recipient, payload in channels:
        payload = re.split(r'<\|(?:eom|eot|end_of_text)\|>', payload, maxsplit=1)[0]
        if recipient == 'self':
            reasoning.append(payload)
        elif recipient == 'user':
            if payload.strip():
                blocks.append(TextBlock(text=payload.strip()))
        else:
            if '</atem:function_calls>' not in payload:
                raise ValueError('incomplete Muse tool action (possibly output limit)')
            invocations = re.findall(r'<atem:invoke name="([^"]+)">(.*?)</atem:invoke>', payload, re.S)
            if not invocations:
                raise ValueError('Muse tool channel has no invocation')
            for name, body in invocations:
                if name != recipient:
                    raise ValueError('Muse invocation does not match its recipient')
                params = {}
                properties = schemas.get(name, {}).get('properties', {})
                for key, value in re.findall(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', body, re.S):
                    if key in params:
                        raise ValueError('duplicate Muse tool parameter')
                    # ATEM strings are raw text, including whitespace and values
                    # such as '001'; only typed nonstrings are JSON-decoded.
                    kind = properties.get(key, {}).get('type', 'string')
                    params[key] = value if kind == 'string' else json.loads(value)
                blocks.append(ToolUseBlock(id=f'call_{uuid4().hex[:12]}', name=name, input=params))
    if not blocks and not reasoning:
        raise ValueError('Muse returned no content')
    return Message(role='assistant', content=blocks, reasoning_content='\n'.join(reasoning) or None)
