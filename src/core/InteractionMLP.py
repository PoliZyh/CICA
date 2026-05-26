import torch.nn as nn

class InteractionMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z_m, z_a):
        z_m_exp = z_m.unsqueeze(1)
        z_a_exp = z_a.unsqueeze(0)
        interaction = z_m_exp * z_a_exp
        out = self.net(interaction)
        return out.squeeze(-1)