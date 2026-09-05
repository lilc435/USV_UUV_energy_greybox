import torch
import torch.nn as nn

"""
灰箱模型建立：结合白箱物理模型和黑箱神经网络模型
"""

# ======================== 1. 物理参数配置 ========================
# 保持与数据生成时一致的参数
USV_PARAMS = {
    'S': 0.45, 'C': 0.50, 'eta_o': 0.10, 'eta_s': 0.95, 'eta_m': 0.80, 'P_hotel': 15.0
}
UUV_PARAMS = {
    'S': 1.0, 'C': 1.50, 'eta_o': 0.12, 'eta_s': 0.96, 'eta_m': 0.85, 'P_hotel': 30.0
}
RHO = 1025.0  # 海水密度

# ======================== 2. 白箱模型 (物理计算，不参与训练) ========================

class WhiteBoxModel(nn.Module):
    def __init__(self, params):
        super(WhiteBoxModel, self).__init__()
        # 提取总效率
        self.eta_total = params['eta_o'] * params['eta_s'] * params['eta_m']
        # 将物理参数注册为常数 (无需梯度更新)
        self.S = params['S']
        self.C = params['C']
        self.P_hotel = params['P_hotel']
        self.rho = RHO

    def forward(self, U_avg, L):
        """
        输入: 
            U_avg: 航速 Tensor, shape (batch_size, 1)
            L: 航程 Tensor, shape (batch_size, 1)
        输出:
            E_steady: 白箱稳态能耗 Tensor, shape (batch_size, 1)
        """
        # 1. 阻力 R = 0.5 * rho * C * S * U_avg^2
        R = 0.5 * self.rho * self.C * self.S * (U_avg ** 2)
        
        # 2. 推进电功率 P_prop = (R * U_avg) / eta_total
        P_prop = (R * U_avg) / self.eta_total
        
        # 3. 总电功率 P_elec
        P_elec = P_prop + self.P_hotel
        
        # 4. 航行时间 t = L / U_avg
        t = L / U_avg
        
        # 5. 计算能耗 E = P * t
        E_steady = P_elec * t
        return E_steady

# ======================== 3. 黑箱模型 (神经网络，拟合残差) ========================

class BlackBoxModel(nn.Module):
    def __init__(self, input_dim=5):
        super(BlackBoxModel, self).__init__()
        # 经典的 MLP (多层感知机) 网络结构
        # 输入特征: [U_avg, L, Wave_Height, Flow_Speed, Flow_Angle]
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)  # 输出: Delta_E (能耗残差)
        )

    def forward(self, x):
        return self.net(x)

# ======================== 4. 灰箱总模型 (白箱 + 黑箱并联) ========================

class GreyBoxModel(nn.Module):
    def __init__(self, params):
        super(GreyBoxModel, self).__init__()
        # 实例化白箱和黑箱
        self.white_box = WhiteBoxModel(params)
        self.black_box = BlackBoxModel(input_dim=5)

    def forward(self, features):
        """
        features 包含 5 列: [U_avg, L, H_s, V_c, theta]
        """
        # 1. 拆解特征给白箱
        U_avg = features[:, 0].unsqueeze(1)  # 取第 0 列 (航速)
        L = features[:, 1].unsqueeze(1)      # 取第 1 列 (航程)
        
        # 2. 白箱计算基线能耗 (无需梯度计算)
        with torch.no_grad():
            E_steady = self.white_box(U_avg, L)
            
        # 3. 黑箱计算补偿能耗 (风浪流残差)
        Delta_E_pred = self.black_box(features)
        
        # 4. 并联相加输出总预报能耗
        E_total_pred = E_steady + Delta_E_pred
        
        return E_total_pred, E_steady, Delta_E_pred