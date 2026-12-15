"""Local visual encoder, fixed retrieval bank, and saved captioners."""
import json
import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor
from masked import MaskedCaptioner, MaskedConfig, WordpieceVocabulary


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device=None):
    """Select the local accelerator, or fail clearly for an unavailable request."""
    selected = device_name() if device in (None, "auto") else str(device)
    if selected.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install the CUDA PyTorch build or use --device cpu.")
    if selected == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable on this computer. Use --device auto, cuda, or cpu.")
    return selected


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device) == "mps":
        torch.mps.synchronize()


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['kind'] != 'masked':
        raise ValueError('Expected a masked diffusion model.')
    model = MaskedCaptioner(MaskedConfig(**state['model_config']))
    model.load_state_dict(state['model'])
    model.to(device).eval()
    return model, WordpieceVocabulary(state['vocabulary']), state['provenance']


def load_bank(assets):
    rows = json.loads((assets / 'captions.json').read_text(encoding='utf8'))
    embeddings = np.load(assets / 'embeddings.npy', mmap_mode='r')
    if embeddings.shape != (len(rows), 512) or len(rows) != 50029:
        raise ValueError('Caption bank size mismatch.')
    return {'captions': [c for _, c in rows], 'owners': np.array([i for i, _ in rows]),
            'embeddings': embeddings}


class ClipEncoder:
    def __init__(self, path, device):
        self.device = device
        self.model = CLIPVisionModelWithProjection.from_pretrained(path, local_files_only=True).to(device).eval()
        self.processor = CLIPImageProcessor.from_pretrained(path, local_files_only=True)

    @torch.inference_mode()
    def images(self, images):
        batch = self.processor(images=images, return_tensors="pt").to(self.device)
        out = self.model.vision_model(pixel_values=batch["pixel_values"])
        # 1 CLS + 49 spatial tokens; post-layer normalization applies to each token.
        patches = self.model.vision_model.post_layernorm(out.last_hidden_state)
        pooled = F.normalize(self.model.visual_projection(out.pooler_output), dim=-1)
        return patches.float().cpu().numpy(), pooled.float().cpu().numpy()


def retrieve(queries, bank_embeddings, query_ids, owners, k=5, device="cpu", query_batch=64, bank_chunk=8192, stable_ties=False):
    """Exact cosine top-k, bounded memory, excluding ALL captions of the query image."""
    owners = np.asarray(owners)
    query_ids = np.asarray(query_ids)
    if k < 1 or any(np.count_nonzero(owners != q) < k for q in query_ids):
        raise ValueError("Not enough non-self captions for retrieval k")
    result = []
    for start in range(0, len(queries), query_batch):
        q = F.normalize(torch.tensor(np.array(queries[start:start+query_batch]), device=device, dtype=torch.float32), dim=-1)
        ids = torch.tensor(query_ids[start:start+query_batch], device=device)
        scores = torch.full((len(q), k), -torch.inf, device=device)
        indices = torch.full((len(q), k), -1, device=device, dtype=torch.long)
        for b in range(0, len(owners), bank_chunk):
            emb = F.normalize(torch.tensor(np.array(bank_embeddings[b:b+bank_chunk]), device=device, dtype=torch.float32), dim=-1)
            sim = q @ emb.T
            own = torch.tensor(owners[b:b+bank_chunk], device=device)
            sim.masked_fill_(ids[:, None] == own[None, :], -torch.inf)
            n = min(k, len(emb))
            if stable_ties:
                positions = sim.argsort(dim=1, descending=True, stable=True)[:, :n]
                values = sim.gather(1, positions)
            else:
                values, positions = sim.topk(n, dim=1)
            candidates = torch.cat([indices, positions + b], dim=1)
            merged = torch.cat([scores, values], dim=1)
            if stable_ties:
                order = candidates.argsort(dim=1, stable=True)
                candidates, merged = candidates.gather(1, order), merged.gather(1, order)
                chosen = merged.argsort(dim=1, descending=True, stable=True)[:, :k]
                scores = merged.gather(1, chosen)
            else:
                scores, chosen = merged.topk(k, dim=1)
            indices = candidates.gather(1, chosen)
        if not torch.isfinite(scores).all():
            raise ValueError("No valid retrieval candidates")
        result.append(indices.cpu().numpy())
    selected = np.concatenate(result)
    if np.any(owners[selected] == query_ids[:, None]):
        raise AssertionError("Retrieval self-exclusion failed")
    return selected
