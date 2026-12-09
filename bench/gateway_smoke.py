"""Checks the Qwen4 gateway end to end the way OpenCode uses it: discovery, then a streamed chat with a tool.
usage: python bench/gateway_smoke.py [checkpoint id, default qwen4-jonslatest]"""
import json, sys, time, urllib.request

BASE = 'http://127.0.0.1:11435'
cid = sys.argv[1] if len(sys.argv) > 1 else 'qwen4-jonslatest'
tags = json.load(urllib.request.urlopen(BASE + '/api/tags', timeout=5))
print('listed:', [m['name'] for m in tags['models']])
req = {
    'model': cid, 'stream': True, 'max_tokens': 200, 'temperature': 0,
    'messages': [{'role': 'user', 'content': 'What is the weather in Paris? Use the tool.'}],
    'tools': [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'weather for a city',
               'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}],
}
t0 = time.time()
r = urllib.request.urlopen(urllib.request.Request(BASE + '/v1/chat/completions', data=json.dumps(req).encode(),
                                                  headers={'Content-Type': 'application/json'}), timeout=900)
first, text, calls = None, '', ''
for line in r:
    line = line.decode().strip()
    if not line.startswith('data:') or line == 'data: [DONE]':
        continue
    first = first or time.time() - t0
    d = json.loads(line[5:])['choices'][0]['delta']
    text += d.get('content') or ''
    for tc in d.get('tool_calls') or []:
        calls += (tc.get('function') or {}).get('name') or ''
        calls += (tc.get('function') or {}).get('arguments') or ''
if first is None:   # the stream closed with no chunk: the gateway's guard stopped the engine mid-chat (see /admin/status)
    status = json.load(urllib.request.urlopen(BASE + '/admin/status', timeout=5)).get('last_inference') or {}
    print(f'{cid}: no reply after {time.time() - t0:.1f} s: {status.get("status")}: {status.get("error")}')
    sys.exit(1)
print(f'{cid}: first chunk after {first:.1f} s (includes the model load), total {time.time() - t0:.1f} s')
print('tool call:', calls or None, '| text:', text[:200])
sys.exit(0 if calls else 1)
