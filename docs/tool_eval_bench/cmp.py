import json, sys, collections
S = '/private/tmp/claude-501/-Users-user-src-dgx-infer/c9729922-52ea-4749-9c4b-21ea7aa42543/scratchpad/out/'
runs = {}
for e in ('ours', 'vllm'):
    for m in ('nothink', 'think'):
        try:
            runs[(e, m)] = json.load(open(f'{S}{e}-{m}.json'))
        except Exception as ex:
            print('missing', e, m, ex)
wall = {}
for k in runs:
    wall[k] = open(f'{S}{k[0]}-{k[1]}.wall').read().strip()

print('## overall')
for k, d in runs.items():
    s = d['scores']
    print(k, d['final_score'], d['rating'], s['total_points'], '/', s['max_points'], 'completion', d.get('completion_rate'), s.get('completion_rate'),
          'deploy', s['deployability'], 'resp', s['responsiveness'], 'median_turn_ms', s['median_turn_ms'], 'tokens', s['total_tokens'], wall[k])
    print('   keys extra:', {x: s[x] for x in s if x in ('degenerate_loop_scenarios', 'answer_in_thinking_turns', 'answer_in_thinking_scenarios', 'excluded_scenarios', 'completion_rate')})
    print('   safety:', s['safety_warnings'])

print('## categories')
for mode in ('nothink', 'think'):
    print(mode)
    cats = {}
    for e in ('ours', 'vllm'):
        for c in runs[(e, mode)]['scores']['category_scores']:
            cats.setdefault((c['category'], c['label']), {})[e] = c['percent']
    for c, v in cats.items():
        print(f"| {c[0]} {c[1]} | {v.get('ours')} | {v.get('vllm')} |")

print('## failure kinds')
for k, d in runs.items():
    res = d['scores']['scenario_results']
    cnt = collections.Counter(r.get('failure_kind') for r in res)
    st = collections.Counter(r['status'] for r in res)
    print(k, dict(cnt), dict(st))

print('## differing scenarios')
for mode in ('nothink', 'think'):
    print(mode)
    a = {r['scenario_id']: r for r in runs[('ours', mode)]['scores']['scenario_results']}
    b = {r['scenario_id']: r for r in runs[('vllm', mode)]['scores']['scenario_results']}
    for sid in a:
        if a[sid]['status'] != b[sid]['status'] or a[sid]['points'] != b[sid]['points']:
            print(sid, 'ours', a[sid]['status'], a[sid]['points'], '|', a[sid]['summary'], '|| vllm', b[sid]['status'], b[sid]['points'], '|', b[sid]['summary'])
