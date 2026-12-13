import hashlib
import json
import subprocess
import time
import platform
import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'experiments/model_config.json'

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def sysctl_value(name):
    try:
        return subprocess.check_output(['sysctl','-n',name],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        return None

def metadata():
    return {'git_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
            'tracked_diff_sha256': hashlib.sha256(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT)).hexdigest(),
            'torch': torch.__version__, 'seed':42, 'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'hardware':{'chip':sysctl_value('machdep.cpu.brand_string'),'cpu_cores':sysctl_value('hw.ncpu'),'memory_bytes':sysctl_value('hw.memsize'),'os':platform.platform(),'architecture':platform.machine()},'python':sys.version,'torch_num_threads':torch.get_num_threads(),'torch_num_interop_threads':torch.get_num_interop_threads()}

def sync(device):
    if str(device).startswith('mps'):
        torch.mps.synchronize()

def load_model(weight, device='cpu', config=DEFAULT_CONFIG, dtype='float32'):
    torch.manual_seed(42)
    cfg = MiniMindConfig(**json.loads(Path(config).read_text()))
    model = MiniMindForCausalLM(cfg)
    state = torch.load(weight, map_location='cpu', weights_only=True)
    if 'model' in state and isinstance(state['model'],dict):
        state = state['model']
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError('Nonfinite weights')
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=getattr(torch,dtype)).eval()

def tokenizer():
    return AutoTokenizer.from_pretrained(ROOT / 'model', local_files_only=True)

@torch.inference_mode()
def greedy(model, ids, steps, cache=True, stop_eos=None):
    """TTFT includes first argmax and append. Decode counts steps-1 forward calls."""
    if steps < 1 or ids.shape[1] + steps > model.config.max_position_embeddings:
        raise ValueError('Invalid length')
    device = ids.device
    sync(device); begin = time.perf_counter()
    past = None; first = None; generated = []
    for i in range(steps):
        x = ids[:, -1:] if cache and past is not None else ids
        out = model(x, past_key_values=past, use_cache=cache, logits_to_keep=1)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat((ids, token),dim=1)
        past = out.past_key_values if cache else None
        if i == 0:
            sync(device); first = time.perf_counter()
        generated.append(token)
        if stop_eos is not None and token.item() == stop_eos:
            break
    sync(device); end = time.perf_counter()
    tokens = torch.cat(generated,dim=1)
    return tokens, {'total_s':end-begin,'ttft_s':first-begin,'decode_s':end-first,
                    'tokens':tokens.shape[1]}, past
