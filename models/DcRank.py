import torch
import torch.nn as nn
import torch.nn.functional as F


class StockEncoder(nn.Module):
    def __init__(self, num_sites, input_time, input_dim, hidden_dim, stock_embed_dim):
        super().__init__()
        self.site_embedding = nn.Embedding(num_sites, stock_embed_dim)
        self.flow_proj = nn.Linear(input_time * input_dim, hidden_dim)
        self.site_proj = nn.Linear(stock_embed_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.mix = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        batch_size, _, num_sites, _ = x.shape
        site_idx = torch.arange(num_sites, device=x.device).unsqueeze(0).expand(batch_size, num_sites)
        site_feat = self.site_proj(self.site_embedding(site_idx))
        flow_feat = self.flow_proj(x.permute(0, 2, 1, 3).reshape(batch_size, num_sites, -1))
        alpha = torch.sigmoid(self.gate(torch.cat([flow_feat, site_feat], dim=-1)))
        fused = alpha * flow_feat + (1 - alpha) * site_feat
        return self.mix(fused)


class CausalGraphLayer(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.msg_proj = nn.Linear(hidden_dim * 3, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, adj_static):
        norm_h = F.normalize(h, p=2, dim=-1)
        sim = torch.matmul(norm_h, norm_h.transpose(1, 2))
        adj_dynamic = torch.softmax(sim, dim=-1)
        adj = 0.6 * adj_dynamic + 0.4 * adj_static.unsqueeze(0)
        agg = torch.bmm(adj, h)
        out = self.msg_proj(torch.cat([h, agg, h * agg], dim=-1))
        out = self.out_norm(h + self.dropout(F.gelu(out)))
        return out, adj_dynamic


class DcRank(nn.Module):
    def __init__(self, config, data_feature):
        super().__init__()
        self.input_dim = data_feature['input_dim']
        self.output_dim = data_feature.get('output_dim')
        self.input_time = config['input_time']
        self.output_time = config['output_time']
        self.node_num = data_feature['num_nodes']
        self.scaler = data_feature['scaler']
        self.market_name = data_feature.get('market_name', '')
        self.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

        self.gcn_dim = config['gcn_dim']
        self.encoder_dim = config['encoder_dim']
        self.stock_embed_dim = config['stock_embed_dim']
        adj_static = torch.tensor(data_feature['adj'], dtype=torch.float32)
        adj_static = adj_static + torch.eye(self.node_num, dtype=torch.float32)
        adj_static = adj_static / (adj_static.sum(dim=-1, keepdim=True) + 1e-6)
        self.register_buffer('adj_static', adj_static)

        self.stock_encoder = StockEncoder(
            num_sites=self.node_num,
            input_time=self.input_time,
            input_dim=self.input_dim,
            hidden_dim=self.encoder_dim,
            stock_embed_dim=self.stock_embed_dim
        )
        self.confounder_query = nn.Parameter(torch.randn(1, 1, self.encoder_dim))
        self.graph1 = CausalGraphLayer(self.encoder_dim)
        self.graph2 = CausalGraphLayer(self.encoder_dim)
        self.market_proj = nn.Sequential(
            nn.Linear(self.encoder_dim, self.encoder_dim),
            nn.GELU(),
            nn.LayerNorm(self.encoder_dim)
        )
        fusion_dim = self.encoder_dim * 2
        self.propensity_head = nn.Sequential(
            nn.Linear(fusion_dim, self.encoder_dim),
            nn.GELU(),
            nn.Linear(self.encoder_dim, 1)
        )
        self.y0_head = nn.Sequential(
            nn.Linear(fusion_dim, self.gcn_dim),
            nn.GELU(),
            nn.Linear(self.gcn_dim, self.output_dim * self.output_time)
        )
        self.y1_head = nn.Sequential(
            nn.Linear(fusion_dim, self.gcn_dim),
            nn.GELU(),
            nn.Linear(self.gcn_dim, self.output_dim * self.output_time)
        )
        self.feature_norm = nn.LayerNorm(self.encoder_dim)

        self._init_parameters()

    def forward(self, data):
        x = data['x']
        h = self.stock_encoder(x)
        query = self.confounder_query.expand(h.shape[0], -1, -1)
        attn = torch.softmax(torch.matmul(h, query.transpose(1, 2)).squeeze(-1), dim=1).unsqueeze(-1)
        confounder = (attn * h).sum(dim=1, keepdim=True)
        confounder = self.market_proj(confounder)
        proj = ((h * confounder).sum(dim=-1, keepdim=True) /
                (confounder.pow(2).sum(dim=-1, keepdim=True) + 1e-6)) * confounder
        deconf = self.feature_norm(h - proj)
        g1, _ = self.graph1(deconf, self.adj_static)
        g2, adj_dy = self.graph2(g1, self.adj_static)
        feature = self.feature_norm(deconf + g2)
        conf_expand = confounder.expand(-1, self.node_num, -1)
        fused = torch.cat([feature, conf_expand], dim=-1)
        propensity = torch.sigmoid(self.propensity_head(fused))
        propensity = 0.05 + 0.90 * propensity
        ret0 = 0.28 * torch.tanh(self.y0_head(fused))
        ret1 = 0.28 * torch.tanh(self.y1_head(fused))
        confidence = (2.0 * torch.abs(propensity - 0.5)).clamp(0.0, 1.0)
        ret = propensity * ret1 + (1 - propensity) * ret0
        ret = ret * (0.68 + 0.32 * confidence)
        last_price = x[:, -1, :, -1].unsqueeze(-1)
        output = last_price * (1 + ret)
        output = output.reshape(output.shape[0], output.shape[1], self.output_time, self.output_dim)
        output = output.permute(0, 2, 1, 3)
        aux = {
            'adj_dy': adj_dy,
            'propensity': propensity,
            'ret0': ret0,
            'ret1': ret1,
            'deconf': deconf,
            'confounder': confounder
        }
        return output, aux

    def predict(self, data):
        with torch.no_grad():
            return self.forward(data)[0]

    def _init_parameters(self):
        print('Initializing parameters...')
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)
