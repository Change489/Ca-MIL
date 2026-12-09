"""Ca-MIL model implementation
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CaMIL(nn.Module):
    """    Single-head attention based Multiple Instance Learning (MIL) model
    Input: FC matrices [batch, sliding_window, ROI, ROI]
    Output: Classification probability Y_prob, binary prediction Y_hat
    """
    def __init__(self, num_windows, ROI_num=116, timepoints=30, device=None):
        super(CaMIL, self).__init__()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.ROI_num = ROI_num
        self.num_windows = num_windows
        self.timepoints = timepoints
        self.L = ROI_num * ROI_num
        self.D = 256  # Hidden size of the MIL attention network.
        self.K = 1  # Number of MIL attention outputs
        self.H = 256  # Cross-attention and classifier hidden size.
        self.Kmeans = 2
        self.entropy_eps = 1e-12

        # Instance-level brain network generation: a shared temporal encoder
        # learns ROI embeddings in each window
        # in the convolution kernels. Channel sizes are 16, 32, and 1.
        self.conv1 = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(1, 1, 5), stride=1, padding=(0,0,2), bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=(1,1,3), stride=1, padding=(0,0,1), bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(32, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm3d(1),
            nn.ReLU()
        )


        self.weight_FC_local = nn.Parameter(torch.rand(self.timepoints))
        self.weight_FC_global = nn.Parameter(torch.rand(self.timepoints))

        # Single-head attention conv between ROIs.
        self.query_conv = nn.Conv3d(1, 1, kernel_size=1)
        self.key_conv = nn.Conv3d(1, 1, kernel_size=1)
        self.value_conv = nn.Conv3d(1, 1, kernel_size=1)
        self.W_z = nn.Conv3d(1,1,kernel_size=1)


        # 6670 is the number of off-diagonal edges for 116 ROIs.
        self.Wq_cross = nn.Linear(6670, self.H)
        self.Wk_cross = nn.Linear(6670, self.H)
        self.Wv_cross = nn.Linear(6670, self.H)

        self.softmax = nn.Softmax(dim=-1)

        # MIL attention layer. Score each temporal instance
        self.MIL_attention = nn.Sequential(
            #nn.Linear(ROI_num*ROI_num, self.D),
            nn.Linear(6670, self.D),
            nn.Tanh(),
            nn.Linear(self.D, self.K)
        )

        # Normalize bag vectors
        self.bn = nn.BatchNorm1d(6670)
        self.bn2 = nn.BatchNorm1d(6670)

        # Bag-level classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(6670 + self.H, self.H),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(self.H, 1),
            nn.Sigmoid()
        )

    def upper_triangular(self, x):
        #[B, W, R, R] -> [B, W, F].
        mask = torch.triu(torch.ones(self.ROI_num, self.ROI_num), diagonal=1).bool()
        vectors = [matrix[mask].flatten() for matrix in x]
        return torch.stack(vectors)

    def forward(self, FC, cluster_centers):
        """Return P and binary predictions.

        Forward pass
        FC: [batch, windows, ROI, ROI]
        cluster_centers: KMeans cluster centers
        """
        batch_size,num_windows, width, _ = FC.size()
        #bag_level = FC.view(batch_size, num_windows, width*width)
        # Vectorize each window: [B, W, R, R] -> [B, W, F].
        bag_level=self.upper_triangular(FC.view(batch_size*num_windows, width,width)).view(batch_size, num_windows, -1)

        MIL_attention_list = []

        for i in range(batch_size):
            # Attention [1, W] sums to one within this subject bag.
            FC_flat = bag_level[i]
            attention = self.MIL_attention(FC_flat)
            attention = self.softmax(attention.transpose(1,0))
            bag_repr = torch.mm(attention, FC_flat)
            MIL_attention_list.append(bag_repr)

        #bag_z = torch.cat(MIL_attention_list, dim=0).squeeze(1).view(batch_size, width, width)
        bag_z_up = torch.cat(MIL_attention_list, dim = 0).squeeze(1)
        #bag_z_up = self.upper_triangular(bag_z)

        # Cross-attention
        # Use the bag representation as a query and cluster centers as keys
        bag_z_up = self.bn(bag_z_up)
        cluster_centers = self.bn2(cluster_centers)
        Wq = self.Wq_cross(bag_z_up).permute(1,0)
        Wk = self.Wk_cross(cluster_centers)
        QK = torch.einsum('dB,Kd->BK', Wq, Wk) / math.sqrt(self.H)
        att_cross = self.softmax(QK)
        Wv = self.Wq_cross(cluster_centers)
        final_cross = torch.einsum('BK,Kd->Bd', att_cross, Wv)

        # Context [B, H] + MIL vector [B, F] -> binary classifier.
        X_sum = torch.cat((final_cross, bag_z_up), dim=1).view(batch_size, -1)
        Y_prob = self.classifier(X_sum).squeeze(1)
        Y_hat = (Y_prob >= 0.5).float()
        return Y_prob, Y_hat

    def soft_topk_entropy_loss(self, ent, tau):
        weight = F.softmax(-ent / tau, dim = -1)  
        return (weight * ent).sum(dim = -1).mean()
    def extract_features(self, x):

        # Add a channel axis for Conv3d.
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        # ROI interactions are computed independently in each window.
        proj_q = self.query_conv(x)
        proj_k = self.key_conv(x).permute(0,1,2,4,3)
        d_k = proj_q.shape[-1]
        energy = torch.einsum('...ik,...kj->...ij', proj_q, proj_k)
        p= self.softmax(energy)
        attention = self.softmax( energy / math.sqrt(d_k))
        ent = -(p * torch.log(p + self.entropy_eps)).sum(dim = -1)
        loss_sparse = self.soft_topk_entropy_loss(ent, tau = 0.3)
        loss_diversity = -ent.std(dim = -1).mean()

        loss =  loss_sparse+ loss_diversity

        proj_v = self.value_conv(x)
        out = torch.einsum('...ik,...kj->...ij', attention, proj_v)
        W_y = self.W_z(out)
        z = W_y + x
        x_global_FC = torch.einsum('...ik,...kj->...ij', z, z.transpose(-2,-1))
        return x_global_FC, loss
    def calculate_classification_error(self, FC, Y,cluster_centers):
        """Return the fraction of wrong bag predictions and predicted labels."""

        Y = Y.float()
        _, Y_hat = self.forward(FC,cluster_centers)
        error = 1. - Y_hat.eq(Y).cpu().float().mean().data.item()

        return error, Y_hat

    def calculate_objective(self, FC, Y, cluster_centers ):

        Y = Y.float()
        Y_prob, _ = self.forward(FC, cluster_centers)
        Y_prob = torch.clamp(Y_prob, min = 1e-5, max = 1. - 1e-5)
        neg_log_likelihood = -1. * (
                        Y * torch.log(Y_prob) + (1. - Y) * torch.log(1. - Y_prob))  # negative log bernoulli

        return Y_prob,neg_log_likelihood.mean()
