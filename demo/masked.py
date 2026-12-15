"""Inference for the matched 10k masked diffusion checkpoints."""
from dataclasses import dataclass
import torch
from torch import nn


class Vocabulary:
    PAD, BOS, EOS, UNK = 0, 1, 2, 3
    def __init__(self, tokens):
        self.tokens = tokens
        self.index = {w: i for i, w in enumerate(tokens)}
        if tokens[:4] != ["<pad>", "<bos>", "<eos>", "<unk>"]:
            raise ValueError("Invalid vocabulary special tokens")


class WordpieceVocabulary(Vocabulary):
    """BERT WordPiece with the project's fixed PAD/BOS/EOS/UNK interface."""
    def __init__(self, tokens):
        super().__init__(tokens)
        from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders
        self.tokenizer = Tokenizer(models.WordPiece(self.index, unk_token='<unk>'))
        self.tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
        self.tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        self.tokenizer.decoder = decoders.WordPiece(prefix='##', cleanup=True)
        self.mask_id = self.index['[MASK]']

    def decode(self, ids):
        result = []
        for i in ids:
            if int(i) in (self.EOS, self.PAD):
                break
            if int(i) not in (self.BOS, self.UNK, self.mask_id):
                result.append(int(i))
        return self.tokenizer.decode(result, skip_special_tokens=False)


@dataclass
class MaskedConfig:
    vocab_size: int = 30522
    max_length: int = 24
    visual_dim: int = 768
    semantic_dim: int = 512
    hidden_dim: int = 256
    layers: int = 4
    heads: int = 4
    intermediate_dim: int = 1024
    variant: str = 'joint'
    diffusion_steps: int = 1000
    mask_id: int = 103
    pretrained_revision: str | None = '387825ce42dbb39b87911cdf8e383ee3b25184f8'
    condition_dropout: float = 0.1
    dropout: float = 0.1
    semantic_dropout: float = 0.0
    stable_reveal_order: bool = False
    semantic_seed: int | None = None


class MaskedCaptioner(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from transformers import BertConfig, BertForMaskedLM
        if cfg.variant not in {'joint','visual_only'}:
            raise ValueError('Unknown conditioning variant')
        if cfg.max_length < 3 or cfg.vocab_size <= cfg.mask_id:
            raise ValueError('Invalid length or mask token')
        self.cfg = cfg
        if not 0 <= cfg.semantic_dropout <= 1:
            raise ValueError('semantic_dropout must be between zero and one')
        # A three-dimensional attention mask below explicitly permits future
        # visible tokens; is_decoder enables cross-attention, NOT causal decoding.
        bc = BertConfig(vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_dim,
                        num_hidden_layers=cfg.layers, num_attention_heads=cfg.heads,
                        intermediate_size=cfg.intermediate_dim, is_decoder=True,
                        add_cross_attention=True, use_cache=False,
                        hidden_dropout_prob=cfg.dropout, attention_probs_dropout_prob=cfg.dropout)
        bc._attn_implementation = 'eager'
        self.bert = BertForMaskedLM(bc)
        self.visual = nn.Sequential(nn.LayerNorm(cfg.visual_dim), nn.Linear(cfg.visual_dim,cfg.hidden_dim))
        self.semantic = nn.Sequential(nn.LayerNorm(cfg.semantic_dim), nn.Linear(cfg.semantic_dim,cfg.hidden_dim))
        self.types = nn.Parameter(torch.randn(2,1,cfg.hidden_dim)*0.02)
        self.null = nn.Parameter(torch.zeros(1,1,cfg.hidden_dim))
        self.time = nn.Sequential(nn.Linear(1,cfg.hidden_dim), nn.SiLU(), nn.Linear(cfg.hidden_dim,cfg.hidden_dim))
        nn.init.zeros_(self.time[-1].weight)
        nn.init.zeros_(self.time[-1].bias)
        self.length = nn.Sequential(nn.Linear(cfg.hidden_dim,cfg.hidden_dim), nn.GELU(), nn.Linear(cfg.hidden_dim,cfg.max_length+1))
        self.register_buffer('allowed', torch.ones(cfg.vocab_size,dtype=torch.bool))
        self.allowed[:4] = False
        self.allowed[cfg.mask_id] = False

    def condition(self, visual, semantic):
        v = self.visual(visual) + self.types[0]
        if self.cfg.variant == 'visual_only':
            return v
        s = self.semantic(semantic) + self.types[1]
        return torch.cat([v, s], dim=1)

    def denoise(self, ids, timestep, memory):
        embeddings = self.bert.bert.embeddings.word_embeddings(ids)
        embeddings = embeddings + self.time(timestep.float()[:,None]/self.cfg.diffusion_steps)[:,None]
        mask = (ids != 0)[:,None,:].expand(-1,ids.shape[1],-1)
        return self.bert(inputs_embeds=embeddings, attention_mask=mask,
                         encoder_hidden_states=memory,
                         encoder_attention_mask=torch.ones(memory.shape[:2], device=ids.device)).logits

    @torch.inference_mode()
    def generate(self,visual,semantic,steps=12,guidance=1.0,seed=42,min_words=2):
        """Deterministic confidence-ordered absorbing reverse approximation.

        The seed is interface-compatible; greedy decoding uses no RNG or gold
        caption lengths. Each step reveals tokens and never uses references.
        """
        self.eval()
        if not 1 <= steps <= self.cfg.diffusion_steps or guidance < 0:
            raise ValueError('Invalid decoding settings')
        memory = self.condition(visual,semantic)
        lengths = self.length(memory.mean(1)).argmax(-1).clamp(min_words+1,self.cfg.max_length)
        positions = torch.arange(self.cfg.max_length,device=visual.device)[None]
        content = positions < lengths[:,None]-1
        ids = torch.zeros(len(visual),self.cfg.max_length,dtype=torch.long,device=visual.device)
        ids[content] = self.cfg.mask_id
        ids[positions == lengths[:,None]-1] = 2
        null_memory = self.null.expand_as(memory)
        for step in range(min(steps,self.cfg.max_length-1)):
            remaining = ids == self.cfg.mask_id
            if not remaining.any():
                break
            t = (remaining.sum(1)/(lengths-1)*self.cfg.diffusion_steps).long()
            logits = self.denoise(ids,t,memory)
            if guidance != 1:
                uncond = self.denoise(ids,t,null_memory)
                logits = uncond + guidance*(logits-uncond)
            logits[:,:,~self.allowed] = -torch.inf
            probabilities = logits.softmax(-1)
            confidence, predicted = probabilities.max(-1)
            confidence = confidence.masked_fill(~remaining,-torch.inf)
            total_steps = min(steps,self.cfg.max_length-1)
            count = torch.ceil((lengths-1)*(step+1)/total_steps).long() - ((lengths-1)-remaining.sum(1))
            rank = confidence.argsort(dim=1,descending=True,stable=self.cfg.stable_reveal_order).argsort(dim=1)
            reveal = remaining & (rank<count[:,None])
            ids[reveal] = predicted[reveal]
        return ids
