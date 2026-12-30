# -*- coding: UTF-8 -*-
"""
Our improvement over the reproduced XSimGCL: degree-aware contrastive weighting.

Motivation: the XSimGCL paper shows that the InfoNCE loss makes representations
more uniform and thus alleviates popularity bias. However, in a mini-batch every
anchor contributes equally to the contrastive loss, while popular users/items
appear in far more mini-batches and therefore receive far more contrastive
updates. We re-weight each anchor's InfoNCE term by (deg + 1)^(-alpha), so that
long-tail nodes get relatively stronger self-supervised signal:

    L_cl = mean_a[ w(a) * InfoNCE(a) / mean_a(w(a)) ],  w(a) = (deg(a)+1)^(-alpha)

When alpha = 0 this degenerates exactly to the original XSimGCL (see
XSimGCL.py). The default alpha of this variant is 0.5.

CMD example:
    python main.py --model_name XSimGCLPlus --dataset Grocery_and_Gourmet_Food \
        --path ../data/ --n_layers 2 --layer_cl 1 --cl_rate 0.02 --eps 0.1 \
        --tau 0.15 --deg_alpha 0.5 --lr 1e-3 --l2 1e-6 --batch_size 2048
"""

from models.general.XSimGCL import XSimGCL


class XSimGCLPlus(XSimGCL):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'layer_cl', 'cl_rate', 'eps',
                      'tau', 'deg_alpha', 'batch_size']

    @staticmethod
    def parse_model_args(parser):
        parser = XSimGCL.parse_model_args(parser)
        for action in parser._actions:  # override the default of an existing argument
            if action.dest == 'deg_alpha':
                action.default = 0.5
        return parser
