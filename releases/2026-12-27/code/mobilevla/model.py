"""NaVILA backbone with optional geometry tokens, on unmodified Transformers and PyTorch SDPA.

The checkpoint layout is the public NaVILA one (``llm``, ``vision_tower``, ``mm_projector``).
The pretrained RGB projector is kept. Depth and point tokens use new linear projectors.
"""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

IMAGE_TOKEN = "<image>"
SYSTEM = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful language and vision "
          "assistant. You are able to understand the visual content that the user provides, and assist the user "
          "with a variety of tasks using natural language.<|eot_id|>")
USER = "<|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
END = "<|end_of_text|>"


def chat_prompt(question):
    return SYSTEM + USER + question + ASSISTANT


class DownsampleProjector(nn.Module):
    """NaVILA ``mlp_downsample``: 27 x 27 SigLIP patches to 14 x 14 tokens. Key names match the checkpoint."""
    def __init__(self, vision, hidden):
        super().__init__()
        self.layers = nn.Sequential(nn.Identity(), nn.LayerNorm(vision * 4), nn.Linear(vision * 4, hidden),
                                    nn.GELU(), nn.Linear(hidden, hidden))

    def forward(self, x):
        n, count, c = x.shape
        side = int(count ** 0.5)
        x = x.view(n, side, side, c)
        if side % 2:
            x = F.pad(x, (0, 0, 0, 1, 0, 1))
            side += 1
        x = x.view(n, side, side // 2, c * 2).permute(0, 2, 1, 3).contiguous()
        x = x.view(n, side // 2, side // 2, c * 4).flatten(1, 2)
        return self.layers(x)


class MobileVLA(nn.Module):
    def __init__(self, llm, vision, projector, tokenizer, geometry=None):
        super().__init__()
        self.llm, self.vision, self.projector, self.tokenizer = llm, vision, projector, tokenizer
        self.geometry = geometry
        self.memory = 0  # number of recent actions in the prompt
        self.cot = False  # reason before the action
        self.eos = [tokenizer.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eot_id|>")]

    @classmethod
    def load(cls, path, device="cuda", dtype=torch.bfloat16, geometry=None):
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, LlamaForCausalLM, SiglipVisionModel
        path = Path(path)
        tokenizer = AutoTokenizer.from_pretrained(path / "llm")
        llm = LlamaForCausalLM.from_pretrained(path / "llm", torch_dtype=dtype, attn_implementation="sdpa")
        llm.generation_config.max_length = None
        vision = SiglipVisionModel.from_pretrained(path / "vision_tower", torch_dtype=dtype, attn_implementation="sdpa")
        # Features come from the penultimate layer, so the last layer and pooling head are unused.
        projector = DownsampleProjector(vision.config.hidden_size, llm.config.hidden_size).to(dtype)
        projector.load_state_dict(load_file(path / "mm_projector" / "model.safetensors"), strict=True)
        if (path / "geometry.json").is_file() or geometry is not None:
            from .geometry import GeometryTokens
            options = geometry or json.loads((path / "geometry.json").read_text())
            geometry = GeometryTokens(llm.config.hidden_size, **options)
            if (path / "geometry.safetensors").is_file():
                geometry.load_projectors(load_file(path / "geometry.safetensors"))
        model = cls(llm, vision, projector, tokenizer, geometry).to(device).eval()
        if (path / "policy.json").is_file():
            policy = json.loads((path / "policy.json").read_text())
            model.memory, model.cot = policy["memory"], policy.get("cot", False)
        return model

    @property
    def device(self):
        return self.llm.get_input_embeddings().weight.device

    def tokenize(self, prompt):
        """Same IDs as NaVILA: each chunk is tokenized with BOS, and later BOS tokens are dropped."""
        chunks = [self.tokenizer(c).input_ids for c in prompt.split(IMAGE_TOKEN)]
        return [c if i == 0 else c[1:] for i, c in enumerate(chunks)]

    def encode_rgb(self, images):
        """uint8 N x 384 x 384 x 3 -> N x 196 x hidden. The vision tower is always frozen."""
        pixels = images.to(self.device).permute(0, 3, 1, 2).to(torch.float32) / 127.5 - 1
        with torch.no_grad():
            states = self.vision(pixel_values=pixels.to(self.vision.dtype), output_hidden_states=True).hidden_states
        return self.projector(states[-2])

    def embed(self, samples):
        """samples: dicts with ``prompt``, ``images`` and optional ``geometry`` and ``answer``.

        Images fill the ``<image>`` slots in order. Geometry fills the slots after the RGB ones.
        """
        # Closed-loop evaluation passes cached RGB tokens in ``rgb`` instead of ``images``.
        rgb = [s["rgb"] for s in samples] if "rgb" in samples[0] else self.encode_rgb(
            torch.cat([s["images"] for s in samples])).split([len(s["images"]) for s in samples])
        table = self.llm.get_input_embeddings()
        rows, labels = [], []
        extra = self.geometry([s["geometry"] for s in samples], self.device) if self.geometry is not None else None
        for i, (s, tokens) in enumerate(zip(samples, rgb)):
            slots = list(tokens) + (extra[i] if extra else [])
            chunks = self.tokenize(s["prompt"])
            if len(chunks) != len(slots) + 1:
                raise ValueError(f"{len(chunks) - 1} image slots for {len(slots)} observations")
            parts, target = [], []
            for i, chunk in enumerate(chunks):
                parts.append(table(torch.tensor(chunk, device=self.device, dtype=torch.long)))
                target += [-100] * len(chunk)
                if i < len(slots):
                    parts.append(slots[i].to(parts[0].dtype))
                    target += [-100] * len(slots[i])
            if "answer_ids" in s:
                ids = torch.as_tensor(s["answer_ids"], device=self.device, dtype=torch.long)
                parts.append(table(ids))
                target += ids.tolist()
            rows.append(torch.cat(parts))
            labels.append(torch.tensor(target, device=self.device))
        return rows, labels

    @staticmethod
    def pad(rows, labels=None, left=False):
        width = max(map(len, rows))
        side = lambda n: (width - n, 0) if left else (0, width - n)
        embeds = torch.stack([F.pad(r, (0, 0, *side(len(r)))) for r in rows])
        mask = torch.stack([F.pad(torch.ones(len(r), device=r.device, dtype=torch.long), side(len(r))) for r in rows])
        if labels is None:
            return embeds, mask
        return embeds, mask, torch.stack([F.pad(x, side(len(x)), value=-100) for x in labels])

    def answer_ids(self, text):
        """Reasoning and action are tokenized apart, so that the action has the same tokens after any reasoning."""
        head, mark, tail = text.partition("</think>")
        parts = [head + mark, tail] if mark else [text]
        return sum((self.tokenizer(p, add_special_tokens=False).input_ids for p in parts), []) + [self.eos[0]]

    def token_weights(self, text, reasoning=0.3):
        """Reasoning is much longer than the action, so its tokens count less."""
        head, mark, _ = text.partition("</think>")
        n = len(self.tokenizer(head + mark, add_special_tokens=False).input_ids) if mark else 0
        return [reasoning] * n + [1.0] * (len(self.answer_ids(text)) - n)

    def forward(self, samples):
        """Weighted mean token cross-entropy over the answers."""
        logps = torch.cat(self.logps(samples))
        weights = logps.new_tensor(sum((s.get("weights") or [1.0] * len(s["answer_ids"]) for s in samples), []))
        return -(logps * weights).sum() / weights.sum()

    def logps(self, samples):
        """Per-token answer log-probabilities, one tensor per sample.

        Rows are padded on the right, so causal attention needs no padding mask. Logits are computed
        only where an answer token is predicted.
        """
        embeds, _, labels = self.pad(*self.embed(samples))
        llm = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        keep = labels[:, 1:] != -100
        hidden = llm.model(inputs_embeds=embeds, use_cache=False).last_hidden_state[:, :-1]
        logits = llm.lm_head(hidden[keep]).float()
        ids = labels[:, 1:][keep]
        flat = logits.gather(-1, ids[:, None])[:, 0] - logits.logsumexp(-1)
        return list(flat.split(keep.sum(1).tolist()))

    @torch.no_grad()
    def generate(self, samples, max_new_tokens, temperature=0.0, repeats=1, choices=None):
        """Greedy or sampled answers. Returns ``repeats`` (text, ids) pairs per sample, in order.

        ``choices`` optionally lists the permitted answers of each sample.
        """
        rows, _ = self.embed(samples)
        rows = [r for r in rows for _ in range(repeats)]
        embeds, mask = self.pad(rows, left=True)
        options = dict(do_sample=True, temperature=temperature, top_k=0, top_p=1.0) if temperature else dict(
            do_sample=False, temperature=None, top_p=None, top_k=None)
        if choices is not None:
            table = [[self.answer_ids(text) for text in c] for c in choices for _ in range(repeats)]

            def permitted(row, ids):
                ids = ids.tolist()
                return sorted({c[len(ids)] for c in table[row] if len(c) > len(ids) and c[:len(ids)] == ids}) or self.eos[:1]
            options["prefix_allowed_tokens_fn"] = permitted
        if self.cot and choices is None:
            out = self.decode(embeds, mask, max_new_tokens, temperature)
        else:
            out = self.llm.generate(inputs_embeds=embeds, attention_mask=mask, max_new_tokens=max_new_tokens,
                                    eos_token_id=self.eos, pad_token_id=self.tokenizer.pad_token_id, **options)
        result = []
        for ids in out.tolist():
            stop = next((i for i, t in enumerate(ids) if t in self.eos), len(ids) - 1)
            ids = ids[:stop + 1]
            result.append((self.tokenizer.decode(ids, skip_special_tokens=True).strip(), ids))
        return result

    def decode(self, embeds, mask, max_new_tokens, temperature=0.0, ahead=12):
        """Same distribution as ``generate``, with fewer passes.

        The reasoning is mostly a fixed sentence. The previous answer is therefore a draft for this one: a pass reads
        the draft for the next tokens, and all tokens up to the first difference in any row are kept.
        """
        from transformers import DynamicCache
        draft, pad, table = getattr(self, "draft", []), self.tokenizer.pad_token_id, self.llm.get_input_embeddings()
        n, width = mask.shape
        cache, start = DynamicCache(), mask.sum(1, keepdim=True)
        place = (mask.cumsum(1) - 1).clamp_min(0)
        logits = self.llm(inputs_embeds=embeds, attention_mask=mask, position_ids=place, past_key_values=cache,
                          use_cache=True, logits_to_keep=1).logits
        eos = torch.tensor(self.eos, device=mask.device)
        out, open_rows, guess = mask.new_zeros(n, 0), torch.ones(n, dtype=torch.bool, device=mask.device), []
        while True:
            # logits[:, k] predicts the token after k accepted guesses.
            picks = (logits.float() / temperature).softmax(-1).flatten(0, 1).multinomial(1).view(n, -1) if temperature else logits.argmax(-1)
            for k in range(picks.shape[1]):
                token = torch.where(open_rows, picks[:, k], pad)
                out = torch.cat([out, token[:, None]], 1)
                open_rows = open_rows & ~torch.isin(token, eos)
                if k == len(guess) or bool((open_rows & (token != guess[k])).any()):
                    break
            done = out.shape[1]
            if done >= max_new_tokens or not bool(open_rows.any()):
                self.draft = out[int(open_rows.int().argmax())].tolist()
                return out[:, :max_new_tokens]
            # The cache holds the prompt and all answer tokens but the newest one.
            cache.crop(width + done - 1)
            guess = draft[done:min(done + ahead, max_new_tokens - 1)]
            ids = torch.cat([out[:, -1:], out.new_tensor(guess).long().expand(n, -1)], 1)
            position = start + torch.arange(done - 1, done + len(guess), device=mask.device)
            full = torch.cat([mask, mask.new_ones(n, done + len(guess))], 1)
            logits = self.llm(inputs_embeds=table(ids), attention_mask=full, position_ids=position, past_key_values=cache,
                              use_cache=True).logits

    def save(self, path):
        """Write the layout that ``load`` reads. LoRA weights must be merged before."""
        from safetensors.torch import save_file
        path = Path(path)
        dtype = self.vision.dtype
        self.llm.save_pretrained(path / "llm")
        self.tokenizer.save_pretrained(path / "llm")
        self.vision.save_pretrained(path / "vision_tower")
        cpu = lambda state: {k: v.detach().to("cpu", dtype).contiguous() for k, v in state.items()}
        (path / "mm_projector").mkdir(parents=True, exist_ok=True)
        save_file(cpu(self.projector.state_dict()), path / "mm_projector" / "model.safetensors")
        (path / "policy.json").write_text(json.dumps(dict(memory=self.memory, cot=self.cot)) + "\n")
        if self.geometry is not None:
            save_file(cpu(self.geometry.projector_state()), path / "geometry.safetensors")
            (path / "geometry.json").write_text(json.dumps(self.geometry.options, indent=2))
        # Local paths do not belong in a released checkpoint.
        for f in (path / "llm" / "config.json", path / "vision_tower" / "config.json"):
            config = json.loads(f.read_text())
            config.pop("_name_or_path", None)
            f.write_text(json.dumps(config, indent=2) + "\n")
