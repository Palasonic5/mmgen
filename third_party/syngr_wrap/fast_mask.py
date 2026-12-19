"""Round 26: SynGR's SynergisticT5._get_dominant_mask for the whole batch at once. The original loops over examples and history items with one GPU
call per score (~40-52 calls per example), which leaves the GPU ~20% busy. Same definition, same encoder pass (so the same dropout draws):
  * items = groups of 8 tokens (4 text + 4 image) after the prompt, up to the first group whose first token is <pad>;
  * an example is text-dominant iff the mean over its items of the mean text importance > the same for image;
  * the int(4 * items * mask_ratio) most important tokens of the dominant modality are set to <pad>.
SynGR's files stay unchanged; syngr_train.py installs this over the method (SYNGR_FAST_MASK=0 = the original). Test: fast_mask_test.py."""
import torch


def dominant_mask(self, input_ids, attention_mask):
    enc = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True, return_dict=True)
    imp = enc.attentions[-1].mean(dim=1).mean(dim=1)
    return mask_from_importance(input_ids, imp, self.prompt_len, self.config.pad_token_id, self.mask_ratio)


def mask_from_importance(input_ids, imp, start, pad, ratio, stride=8, tl=4):
    B, L = input_ids.shape
    out = input_ids.clone()
    K = max(0, (L - start) // stride)
    if K == 0:
        return out
    s = imp[:, start:start + K * stride].reshape(B, K, stride)
    valid = (input_ids[:, start:start + K * stride:stride] != pad).long().cumprod(1).bool()      # stops at the first pad item
    n = valid.sum(1)
    avg = []
    for part in (s[..., :tl], s[..., tl:]):
        m, acc = part.mean(-1), torch.zeros(B, device=imp.device, dtype=imp.dtype)
        for j in range(K):                                            # same summation order as the original's python sum()
            acc = torch.where(valid[:, j], acc + m[:, j], acc)
        avg.append(acc / n.clamp(min=1))
    text = avg[0] > avg[1]
    off = torch.arange(tl, device=imp.device)
    base = start + stride * torch.arange(K, device=imp.device)
    pos = (base[:, None] + off).reshape(1, -1) + torch.where(text, 0, tl)[:, None]               # (B, K * tl) token positions
    sc = imp.gather(1, pos).masked_fill(~valid.repeat_interleave(tl, 1), float("-inf"))
    k = torch.tensor([int(i * tl * ratio) for i in range(K + 1)], device=imp.device)[n]          # python int() of the same product
    rank = sc.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    hit = rank < k[:, None]
    flag = torch.zeros_like(input_ids, dtype=torch.bool).scatter(1, pos, hit)
    return out.masked_fill(flag, pad)
