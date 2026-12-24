"""How many more tokens does Urdu cost than English for the same text? Belebele passages, many tokenizers."""
import json, os, sys
import numpy as np
from transformers import AutoTokenizer

TOKENIZERS = [
    ('Qwen2.5', 'Qwen/Qwen2.5-0.5B'),
    ('Qwen3', 'Qwen/Qwen3-0.6B-Base'),
    ('Qwen3.5', 'Qwen/Qwen3.5-0.8B-Base'),
    ('Phi-4-mini', 'microsoft/Phi-4-mini-instruct'),
    ('gpt-oss (o200k)', 'openai/gpt-oss-20b'),
    ('DeepSeek-V3', 'deepseek-ai/DeepSeek-V3'),
    ('BLOOM', 'bigscience/bloom'),
    ('Llama 3 (mirror)', 'unsloth/Llama-3.2-1B'),
    ('Gemma 3 (mirror)', 'unsloth/gemma-3-1b-it'),
    ('Mistral Nemo (mirror)', 'unsloth/Mistral-Nemo-Base-2407'),
]
LANGS = ['eng_Latn', 'urd_Arab', 'urd_Latn']
from kv_urdu import load_belebele
rows = {l: load_belebele(l) for l in LANGS}
# unique passages (Belebele has 488 passages, about two questions each)
seen, idx = set(), []
for i, r in enumerate(rows['eng_Latn']):
    if r['link'] not in seen:
        seen.add(r['link']); idx.append(i)
out = {'n_passages': len(idx), 'tokenizers': {}}
for name, path in TOKENIZERS:
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception as e:
        print(f'{name}: could not load ({type(e).__name__}: {str(e)[:120]})', flush=True)
        out['tokenizers'][name] = {'error': f'{type(e).__name__}'}
        continue
    res = {'source': path, 'vocab_size': len(tok)}
    counts = {}
    for l in LANGS:
        counts[l] = np.array([len(tok(rows[l][i]['flores_passage'], add_special_tokens=False)['input_ids']) for i in idx])
        res[f'mean_tokens_{l}'] = float(counts[l].mean())
    for l in ['urd_Arab', 'urd_Latn']:
        res[f'ratio_{l}_to_eng'] = float(counts[l].sum() / counts['eng_Latn'].sum())        # total tokens, the main figure
        res[f'mean_passage_ratio_{l}_to_eng'] = float(np.mean(counts[l] / counts['eng_Latn']))
    out['tokenizers'][name] = res
    print(f"{name:22s} vocab {len(tok):7d}  eng {res['mean_tokens_eng_Latn']:6.1f}  urd {res['mean_tokens_urd_Arab']:6.1f} ({res['ratio_urd_Arab_to_eng']:.2f}x)  roman {res['mean_tokens_urd_Latn']:6.1f} ({res['ratio_urd_Latn_to_eng']:.2f}x)", flush=True)
dest = sys.argv[1] if len(sys.argv) > 1 else 'results/kv/tokenizer_tax.json'
os.makedirs(os.path.dirname(dest), exist_ok=True)
json.dump(out, open(dest, 'w'), indent=1)
print('saved', dest)
