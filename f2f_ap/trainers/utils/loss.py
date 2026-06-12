from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
import torch.nn as nn

def hungarian_vectorized(point_pred, point_gt):
    """
    Args:
        flow_pred: (b, n, 4) 
        flow_gt:   (b, n, 4)
    Returns:
        loss: a single scalar
    """
    b, _, _ = point_pred.shape

    with torch.no_grad():
        # can not use cdist with float16 or Bfloat16
        cost_matrix = torch.cdist(point_pred.float(), point_gt.float(), p=1)
    
    indices = []
    for i in range(b):
        _, col_ind = linear_sum_assignment(cost_matrix[i].cpu().numpy())
        indices.append(torch.as_tensor(col_ind, dtype=torch.long))

    matched_gt_indices = torch.stack(indices).to(point_pred.device)

    return matched_gt_indices


class HeatmapFlowLoss(nn.Module):
    def __init__(self, alpha=2, beta=4, lbd_hm=0.01, lbd_off=1.0, lbd_flow=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.lbd_hm = lbd_hm
        self.lbd_off = lbd_off
        self.lbd_flow = lbd_flow

    def forward(self, pred_hm, pred_offset, pred_flow, gt_hm, gt_offset, gt_flow):
        """
        gt_hm: gaussian map
        gt_offset: real offset 
        gt_flow: real flow
        gt_coords_low_res: (B, N, 2) in 56*56 scale
        """
        pos_mask = (gt_hm >= 0.99)
        neg_mask = (gt_hm < 0.99)
        
        pos_loss = -torch.log(pred_hm + 1e-8) * torch.pow(1 - pred_hm, self.alpha) * pos_mask
        neg_loss = -torch.log(1 - pred_hm + 1e-8) * torch.pow(pred_hm, self.alpha) * torch.pow(1 - gt_hm, self.beta) * neg_mask
        hm_loss = pos_loss.sum() / (pos_mask.sum() + 1e-4) + neg_loss.sum() / (neg_mask.sum() + 1e-4)
        off_loss = F.l1_loss(pred_offset, gt_offset.float()) 
        flow_loss = F.l1_loss(pred_flow, gt_flow.float())

        return self.lbd_hm * hm_loss, self.lbd_off * off_loss, self.lbd_flow * flow_loss
