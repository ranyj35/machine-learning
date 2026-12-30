# -*- coding: UTF-8 -*-
"""
Reproduction of XSimGCL in ReChorus 2.0.

Reference:
    Junliang Yu, Xin Xia, Tong Chen, Lizhen Cui, Nguyen Quoc Viet Hung, Hongzhi Yin.
    "XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation".
    IEEE Transactions on Knowledge and Data Engineering (TKDE), 36(2): 913-926, 2024.
    (arXiv:2209.02544, official code: https://github.com/Coder-Yu/SELFRec)

Key ideas reproduced here (following the official SELFRec implementation):
    1. LightGCN backbone: L layers of normalized bipartite-graph propagation,
       layer-mean readout, inner product as the ranking score.
    2. Noise-based representation augmentation: at each propagation layer, add
       sign(e) * normalize(Uniform(0,1)) * eps to the aggregated embedding.
       No graph (edge/node dropout) augmentation is used.
    3. Single shared forward pass: the SAME perturbed representations serve both
       the recommendation (BPR) task and the contrastive task.
    4. Cross-layer contrast: contrast the final (layer-mean) view with the
       l*-th layer view using InfoNCE on the users/items of the current batch.
    5. Joint objective: L = L_BPR + lambda * (L_cl^user + L_cl^item).

Adaptations imposed by the ReChorus framework (documented in the report):
    - ReChorus's BaseRunner shuffles the candidate item columns of every training
      batch to prevent position leakage. To keep the batch-wise contrastive views
      identical to the paper (unique users + unique positive items), we exploit
      ReChorus's inner Dataset class and pass the positive item id in a separate
      'pos_item' field, which the runner does not shuffle.
    - ReChorus uses a softmax-weighted multi-negative BPR loss (GeneralModel.loss,
      with num_neg=1 it reduces to the standard BPR loss) and Adam weight decay
      for L2 regularization instead of an explicit L2 term. All models in our
      comparison share this identical training protocol.
    - The graph is built with LightGCNBase.build_adjmat from the ReChorus codebase,
      guaranteeing precisely the same user-item bipartite graph as the LightGCN
      baseline.

CMD example:
    python main.py --model_name XSimGCL --dataset Grocery_and_Gourmet_Food \
        --path ../data/ --emb_size 64 --n_layers 2 --layer_cl 1 \
        --cl_rate 0.2 --eps 0.2 --tau 0.15 --lr 1e-3 --l2 1e-6 \
        --batch_size 2048 --epoch 100
"""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel
from models.general.LightGCN import LightGCNBase


class XSimGCL(GeneralModel):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'layer_cl', 'cl_rate', 'eps', 'tau', 'batch_size']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Size of embedding vectors.')
        parser.add_argument('--n_layers', type=int, default=2,
                            help='Number of LightGCN propagation layers L.')
        parser.add_argument('--layer_cl', type=int, default=1,
                            help='Layer l* used for cross-layer contrast (1-based).')
        parser.add_argument('--cl_rate', type=float, default=0.2,
                            help='Weight lambda of the contrastive loss.')
        parser.add_argument('--eps', type=float, default=0.2,
                            help='Magnitude of the uniform noise.')
        parser.add_argument('--tau', type=float, default=0.15,
                            help='Temperature of InfoNCE.')
        parser.add_argument('--deg_alpha', type=float, default=0.0,
                            help='Degree-aware contrastive weighting exponent; '
                                 '0 = exactly the original XSimGCL (no weighting).')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.layer_cl = args.layer_cl
        self.cl_rate = args.cl_rate
        self.eps = args.eps
        self.tau = args.tau
        self.deg_alpha = args.deg_alpha
        assert 1 <= self.layer_cl <= self.n_layers
        self.norm_adj = LightGCNBase.build_adjmat(
            corpus.n_users, corpus.n_items, corpus.train_clicked_set)
        # node degrees are needed only by the degree-aware extension (XSimGCLPlus)
        user_deg = np.zeros(corpus.n_users, dtype=np.float32)
        item_deg = np.zeros(corpus.n_items, dtype=np.float32)
        for u, clicked in corpus.train_clicked_set.items():
            user_deg[u] = len(clicked)
            for i in clicked:
                item_deg[i] += 1
        self.register_buffer('user_deg', torch.from_numpy(user_deg))
        self.register_buffer('item_deg', torch.from_numpy(item_deg))
        self.encoder = XSimGCLEncoder(
            self.user_num, self.item_num, self.emb_size,
            self.norm_adj, self.n_layers, self.layer_cl, self.eps)

    @staticmethod
    def info_nce(view1, view2, temperature, weights=None):
        """InfoNCE with cosine similarity and in-batch negatives (SELFRec style).

        weights (optional): per-anchor weights for degree-aware contrast (our extension).
        """
        view1, view2 = F.normalize(view1, dim=-1), F.normalize(view2, dim=-1)
        logits = torch.matmul(view1, view2.transpose(0, 1)) / temperature
        loss = -torch.diag(F.log_softmax(logits, dim=1))
        if weights is None:
            return loss.mean()
        return (loss * weights / weights.mean()).mean()

    def forward(self, feed_dict):
        self.check_list = []
        user, items = feed_dict['user_id'], feed_dict['item_id']

        # Training: one single perturbed forward pass shared by BPR and InfoNCE.
        # Evaluation: clean (unperturbed) forward pass.
        perturbed = self.training
        rec_u, rec_i, cl_u, cl_i = self.encoder(perturbed)

        u_embed = rec_u[user]                       # [batch_size, emb_size]
        i_embed = rec_i[items]                      # [batch_size, n_candidates, emb_size]
        prediction = (u_embed[:, None, :] * i_embed).sum(dim=-1)
        out_dict = {'prediction': prediction.view(feed_dict['batch_size'], -1)}

        if perturbed:
            u_idx = torch.unique(user)
            # 'pos_item' is not shuffled by BaseRunner (see the Dataset class below)
            i_idx = torch.unique(feed_dict['pos_item'])
            u_w = (self.user_deg[u_idx] + 1).pow(-self.deg_alpha) if self.deg_alpha else None
            i_w = (self.item_deg[i_idx] + 1).pow(-self.deg_alpha) if self.deg_alpha else None
            cl_loss = self.info_nce(rec_u[u_idx], cl_u[u_idx], self.tau, u_w) \
                    + self.info_nce(rec_i[i_idx], cl_i[i_idx], self.tau, i_w)
            out_dict['cl_loss'] = self.cl_rate * cl_loss
        return out_dict

    def loss(self, out_dict):
        """L = L_rec (BPR) + lambda * L_cl (cross-layer InfoNCE)."""
        rec_loss = super().loss(out_dict)
        if 'cl_loss' in out_dict:
            return rec_loss + out_dict['cl_loss']
        return rec_loss

    class Dataset(GeneralModel.Dataset):
        """Pass the ground-truth item id separately (BaseRunner shuffles item_id)."""
        def _get_feed_dict(self, index):
            feed_dict = super()._get_feed_dict(index)
            feed_dict['pos_item'] = self.data['item_id'][index]
            return feed_dict


class XSimGCLEncoder(nn.Module):
    def __init__(self, user_count, item_count, emb_size, norm_adj,
                 n_layers=2, layer_cl=1, eps=0.2):
        super(XSimGCLEncoder, self).__init__()
        self.user_count = user_count
        self.item_count = item_count
        self.emb_size = emb_size
        self.n_layers = n_layers
        self.layer_cl = layer_cl
        self.eps = eps

        initializer = nn.init.xavier_uniform_
        self.embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(user_count, emb_size))),
            'item_emb': nn.Parameter(initializer(torch.empty(item_count, emb_size))),
        })
        # register as a non-persistent buffer: moves with .to(device), not saved in checkpoints
        self.register_buffer('sparse_norm_adj',
                             self._convert_sp_mat_to_sp_tensor(norm_adj), persistent=False)

    @staticmethod
    def _convert_sp_mat_to_sp_tensor(X):
        coo = X.tocoo()
        indices = torch.LongTensor(np.vstack([coo.row, coo.col]))
        values = torch.from_numpy(coo.data).float()
        return torch.sparse_coo_tensor(indices, values, torch.Size(coo.shape)).coalesce()

    def forward(self, perturbed=False):
        ego = torch.cat([self.embedding_dict['user_emb'],
                         self.embedding_dict['item_emb']], dim=0)
        layer_embs, cl_emb = [], ego
        for k in range(self.n_layers):
            ego = torch.sparse.mm(self.sparse_norm_adj, ego)
            if perturbed:
                # noise-based augmentation: Delta ~ U(0,1), ||Delta||_2 = eps
                noise = torch.rand_like(ego)
                ego = ego + torch.sign(ego) * F.normalize(noise, dim=-1) * self.eps
            layer_embs.append(ego)
            if k == self.layer_cl - 1:
                cl_emb = ego
        final = torch.stack(layer_embs, dim=1).mean(dim=1)
        rec_u, rec_i = torch.split(final, [self.user_count, self.item_count])
        cl_u, cl_i = torch.split(cl_emb, [self.user_count, self.item_count])
        return rec_u, rec_i, cl_u, cl_i
