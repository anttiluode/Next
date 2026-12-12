"""Meaning: vectors for things and for riddles, from a frozen Qwen3-1.7B (or stand-ins).

Every readout gives two things in one space: a vector w for each of the 18 things, and a
query vector q for each riddle, such that q . w says how well the thing fits the riddle.

  word   q = Qwen's final normed state where it is about to name the answer,
         w = the unembedding row of the thing's first token. q . w is the logit.
  J<L>   the J-lens at block L. w = the average gradient of the thing's logit with respect to
         the block-L state at the answer slot, fit on 12 neutral riddles about other things,
         never the test riddles. q = the block-L state of the riddle, minus the average state.
  text   no vectors: Qwen's exact log-probability of " <thing>" (all its tokens) as the answer.
         The language-only ceiling the field cannot beat.

w vectors are centred over the 18 things, so a score says "better or worse than average".

python meaning.py     computes everything once and writes runs/meaning_qwen.npz (GPU, a few minutes)
"""

import json
from pathlib import Path
import numpy as np
from riddle import VOCAB, riddle_list

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
LAYERS = (7, 14, 21)
FIELD_LAYER = 14  # declared before any result: the J layer the headline field run uses
CACHE = Path(__file__).parent / "runs" / "meaning_qwen.npz"

FEWSHOT = (
    "Riddle: Find something that flies and has feathers.\nAnswer: the bird\n\n"
    "Riddle: Find what you sit on at a table.\nAnswer: the chair\n\n"
)
# Riddles about things outside VOCAB, used only to fit the J-lens.
LENS_RIDDLES = [
    "Find what you sleep in at night.", "Go to the thing you drive on a road.",
    "Find the furry pet that purrs.", "Go to the tall plant with a trunk and leaves.",
    "Find what you write with on paper.", "Go to what you open to walk into a house.",
    "Find what you wear inside your shoe.", "Go to the sweet food with candles on a birthday.",
    "Find the thing that rings when someone calls.", "Go to what shines in the night sky.",
    "Find what keeps you dry in the rain.", "Go to the musical instrument with black and white keys.",
]


def prompt(riddle):
    return FEWSHOT + f"Riddle: {riddle}\nAnswer: the"


def unit_random(dim, key):
    import zlib
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    v = rng.standard_normal(dim)
    return v / np.linalg.norm(v)


def centred(vectors):
    words = list(vectors)
    W = np.stack([vectors[w] for w in words])
    W = W - W.mean(0)
    return {w: W[i] for i, w in enumerate(words)}


class Readout:
    """One way of reading meaning: word vectors and one query per riddle."""

    def __init__(self, name, words, queries):
        self.name, self.words, self.queries = name, words, queries

    def scores(self, riddle):
        q = self.queries[riddle]
        return {w: float(q @ v) for w, v in self.words.items()}


def random_readout(dim=64):
    words = centred({w: unit_random(dim, "w/" + w) for w in VOCAB})
    queries = {r: unit_random(dim, "q/" + r) for _, r in riddle_list()}
    return Readout("random", words, queries)


def oracle_readout(dim=64):
    """Knows the answer: the riddle's query is exactly the target's word vector."""
    words = centred({w: unit_random(dim, "w/" + w) for w in VOCAB})
    queries = {r: words[t] for t, r in riddle_list()}
    return Readout("oracle", words, queries)


class Qwen:
    """Frozen Qwen3. Pads on the left and passes position ids, so batches score like singles."""

    def __init__(self, model=None, tok=None):
        import torch
        self.t = torch
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev == "cuda" else torch.float32
            print(MODEL, REV, dev, dtype, flush=True)
            tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
            model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=dtype, attn_implementation="sdpa").to(dev)
        self.model = model.eval().requires_grad_(False)
        self.tok = tok
        self.dev = next(model.parameters()).device
        self.pad = tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def batch(self, seqs):
        torch = self.t
        n = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), n), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, n - len(s):] = torch.tensor(s)
            mask[i, n - len(s):] = 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        return ids.to(self.dev), mask.to(self.dev), pos.to(self.dev)

    def states(self, texts):
        """Last-token residual after every block (list over blocks) and the final normed state."""
        torch = self.t
        ids, mask, pos = self.batch([self.ids(t) for t in texts])
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, output_hidden_states=True)
        hs = out.hidden_states  # embeddings, block 0 .. block n-2, final normed
        blocks = [h[:, -1].float().cpu().numpy() for h in hs[1:-1]]
        return blocks, hs[-1][:, -1].float().cpu().numpy()

    def unembed(self, token):
        return self.model.lm_head.weight[token].float().cpu().numpy()

    def jlens(self, texts, words, layers):
        """J-vectors: mean over texts of d logit(first token of word) / d (block-L state), last slot."""
        torch = self.t
        emb = self.model.get_input_embeddings()
        out = {L: {w: 0.0 for w in words} for L in layers}
        for text in texts:
            ids, mask, pos = self.batch([self.ids(text)])
            x = emb(ids).detach().requires_grad_(True)
            res = self.model(inputs_embeds=x, attention_mask=mask, position_ids=pos, output_hidden_states=True)
            logits = res.logits[0, -1].float()
            hs = [res.hidden_states[L + 1] for L in layers]
            for k, w in enumerate(words):
                tokid = self.ids(" " + w)[0]
                grads = torch.autograd.grad(logits[tokid], hs, retain_graph=k < len(words) - 1)
                for L, g in zip(layers, grads):
                    out[L][w] = out[L][w] + g[0, -1].float().cpu().numpy() / len(texts)
        return out

    def answer_logprobs(self, riddle, words):
        """Exact log P(' word' | riddle prompt), all tokens of the word."""
        torch = self.t
        base = self.ids(prompt(riddle))
        seqs = [base + self.ids(" " + w) for w in words]
        ids, mask, pos = self.batch(seqs)
        with torch.no_grad():
            logp = torch.log_softmax(self.model(input_ids=ids, attention_mask=mask, position_ids=pos).logits.float(), -1)
        n = ids.shape[1]
        out = {}
        for i, (s, w) in enumerate(zip(seqs, words)):
            tail = len(s) - len(base)
            total = 0.0
            for j in range(tail):
                at = n - tail + j
                total += float(logp[i, at - 1, ids[i, at]])
            out[w] = total
        return out


def compute(qwen, layers=LAYERS):
    """Everything the riddle exam needs, as plain arrays."""
    pairs = riddle_list()
    riddles = [r for _, r in pairs]
    blocks, final = qwen.states([prompt(r) for r in riddles])
    lens_blocks, _ = qwen.states([prompt(r) for r in LENS_RIDDLES])
    tokens = {w: qwen.ids(" " + w) for w in VOCAB}
    data = dict(riddles=np.array(riddles), vocab=np.array(VOCAB),
                single_token=np.array([len(tokens[w]) == 1 for w in VOCAB]))
    data["word_w"] = np.stack([qwen.unembed(tokens[w][0]) for w in VOCAB])
    data["word_q"] = final
    J = qwen.jlens([prompt(r) for r in LENS_RIDDLES], VOCAB, layers)
    for L in layers:
        data[f"J{L}_w"] = np.stack([J[L][w] for w in VOCAB])
        data[f"J{L}_q"] = blocks[L] - lens_blocks[L].mean(0)  # centred on the lens riddles, not the test ones
    data["text"] = np.array([[qwen.answer_logprobs(r, VOCAB)[w] for w in VOCAB] for r in riddles])
    data["layers"] = np.array(layers)
    return data


def readouts(data):
    """Readout objects from computed arrays (Qwen) plus the two stand-ins."""
    vocab = [str(w) for w in data["vocab"]]
    riddles = [str(r) for r in data["riddles"]]
    out = {"oracle": oracle_readout(), "random": random_readout()}
    names = ["word"] + [f"J{int(L)}" for L in data["layers"]]
    for name in names:
        W = data[f"{name}_w"]
        words = centred({w: W[i] for i, w in enumerate(vocab)})
        queries = {r: data[f"{name}_q"][i] for i, r in enumerate(riddles)}
        out[name] = Readout(name, words, queries)
    return out


def load(path=CACHE):
    return dict(np.load(path, allow_pickle=False)) if Path(path).exists() else None


def main():
    data = compute(Qwen())
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, **data)
    multi = [w for w, s in zip(VOCAB, data["single_token"]) if not s]
    print("wrote", CACHE, "| things split into several tokens:", multi or "none")


if __name__ == "__main__":
    main()
