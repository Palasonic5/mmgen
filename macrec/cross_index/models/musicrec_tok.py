"""Round 27 (docs/MFD_REPORT.md §27): MusicRec-style tokenizer, CONTENT ONLY, our reimplementation from the paper (Zhao et al., AAAI 2026, Eqs. 2-9;
no public code). No collaborative alignment. Same interface as models/mdrqvae.py, so MD-RQ-VAE's training loop and reassignment are reused as they are.

  z_t, z_i = MLP encoders (32-d); z = Linear([z_t ; z_i]) in R^64
  shared   : residual quantization of z, 2 levels x 256 codes in R^64
  specific : the residual left after the shared levels is split into a text half and an image half (32-d each), each with its own 2-level RQ
  decode   : text = MLP(text half of the summed shared codes + text codes), image likewise
  loss     : MSE_t + MSE_i + quantization losses (mu = 0.25)
Choices where the paper (as specified to us) is open are listed in §27: residual without gradient and one straight-through pass, as in the RQ class
used by every tokenizer here; quantization losses averaged over levels and over the three quantizers, as MD-RQ-VAE."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLPLayers
from .mdrqvae import MDRQVAE
from .rq import ResidualVectorQuantizer


class MusicRecTok(nn.Module):
    def __init__(self, text_dim, image_dim, n_shared=2, n_modal=2, codebook_size=256, e_dim=32, layers=(2048, 1024, 512, 256, 128, 64),
                 fusion=None, info_nce_weight=0.0, quant_loss_weight=1.0, kmeans_init=True, kmeans_iters=100, dropout_prob=0.0):
        super().__init__()
        assert info_nce_weight == 0, "content only: no contrastive term"
        self.n_shared, self.n_modal, self.e_dim, self.quant_loss_weight = n_shared, n_modal, e_dim, quant_loss_weight
        layers = list(layers)
        enc = lambda d: MLPLayers([d] + layers + [e_dim], dropout=dropout_prob)
        dec = lambda d: MLPLayers([e_dim] + layers[::-1] + [d], dropout=dropout_prob)
        self.text_encoder, self.image_encoder = enc(text_dim), enc(image_dim)
        self.text_decoder, self.image_decoder = dec(text_dim), dec(image_dim)
        self.proj = nn.Linear(2 * e_dim, 2 * e_dim)
        rq = lambda n, d: ResidualVectorQuantizer([codebook_size] * n, d, sk_epsilons=[0.0] * n, kmeans_init=kmeans_init, kmeans_iters=kmeans_iters)
        self.shared_rq, self.text_rq, self.image_rq = rq(n_shared, 2 * e_dim), rq(n_modal, e_dim), rq(n_modal, e_dim)

    def encode(self, x_t, x_i):
        z_t, z_i = self.text_encoder(x_t), self.image_encoder(x_i)
        z = self.proj(torch.cat([z_t, z_i], dim=-1))
        q, l_s, c_s, _ = self.shared_rq(z, use_sk=False)
        v_t, v_i = (z - q).split(self.e_dim, dim=-1)              # residual after the shared levels: text half, image half
        q_t, l_t, c_t, _ = self.text_rq(v_t, use_sk=False)
        q_i, l_i, c_i, _ = self.image_rq(v_i, use_sk=False)
        return dict(z_t=z_t, z_i=z_i, z_f=z, v_t=v_t, v_i=v_i, q_f=q, q_t=q_t, q_i=q_i, codes=torch.cat([c_s, c_t, c_i], dim=-1),
                    quant_loss=(l_s + l_t + l_i) / 3)

    def forward(self, x_t, x_i):
        e = self.encode(x_t, x_i)
        s_t, s_i = e["q_f"].split(self.e_dim, dim=-1)
        e["xh_t"], e["xh_i"] = self.text_decoder(s_t + e["q_t"]), self.image_decoder(s_i + e["q_i"])
        return e

    def compute_loss(self, e, x_t, x_i):
        rec_t, rec_i = F.mse_loss(e["xh_t"], x_t), F.mse_loss(e["xh_i"], x_i)
        return rec_t + rec_i + self.quant_loss_weight * e["quant_loss"], dict(rec_t=rec_t.item(), rec_i=rec_i.item(), quant=e["quant_loss"].item(), nce=0.0)

    reset_dead_codes = MDRQVAE.reset_dead_codes                    # same maintenance as MD-RQ-VAE (z_f / v_t / v_i are the quantizer inputs)
