import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import optuna
import time
import os

# 从基础模型文件中导入白箱和配置参数
from greybox_model import WhiteBoxModel, USV_PARAMS, UUV_PARAMS

"""
自动化灰箱模型超参数调优模块：使用 Optuna 进行贝叶斯优化
"""

# 动态构建黑箱网络
class TunableBlackBoxModel(nn.Module):
    def __init__(self, input_dim, n_layers, hidden_dims):
        super(TunableBlackBoxModel, self).__init__()
        layers = []
        in_dim = input_dim
        for i in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_dims[i]))
            layers.append(nn.ReLU())
            in_dim = hidden_dims[i]
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)

class AutoGreyBoxModel(nn.Module):
    def __init__(self, phys_params, n_layers, hidden_dims):
        super(AutoGreyBoxModel, self).__init__()
        self.white_box = WhiteBoxModel(phys_params)
        self.black_box = TunableBlackBoxModel(input_dim=5, n_layers=n_layers, hidden_dims=hidden_dims)

    def forward(self, features):
        U_avg = features[:, 0].unsqueeze(1)
        L = features[:, 1].unsqueeze(1)
        with torch.no_grad():
            E_steady = self.white_box(U_avg, L)
        Delta_E_pred = self.black_box(features)
        return E_steady + Delta_E_pred, E_steady, Delta_E_pred

class OptimizedEnergyDataset(Dataset):
    def __init__(self, excel_path, sheet_name):
        df = pd.read_excel(excel_path, sheet_name=sheet_name)
        self.features = torch.tensor(df[['Avg_Speed', 'Range', 'Wave_Height', 'Flow_Speed', 'Flow_Angle']].values, dtype=torch.float32)
        self.targets = torch.tensor(df['Delta_E'].values, dtype=torch.float32).unsqueeze(1)
    def __len__(self): return len(self.features)
    def __getitem__(self, idx): return self.features[idx], self.targets[idx]

def objective(trial, vehicle_type, data_file):
    lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
    n_layers = trial.suggest_int("n_layers", 2, 4)
    
    hidden_dims = []
    for i in range(n_layers):
        hidden_dims.append(trial.suggest_categorical(f"hidden_dim_L{i}", [32, 64, 128, 256]))

    train_set = OptimizedEnergyDataset(data_file, f"{vehicle_type}_Train")
    val_set = OptimizedEnergyDataset(data_file, f"{vehicle_type}_Val")
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    phys_params = USV_PARAMS if vehicle_type == 'USV' else UUV_PARAMS
    model = AutoGreyBoxModel(phys_params, n_layers, hidden_dims)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.black_box.parameters(), lr=lr)

    # 将调参阶段的 Epoch 设置稍微大一点，比如 15，因为有剪枝机制会自动停掉差的参数
    for epoch in range(15):
        # --- 1. 训练 ---
        model.train()
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad()
            _, _, delta_e_pred = model(features)
            loss = criterion(delta_e_pred, targets)
            loss.backward()
            optimizer.step()
            
        # --- 2. 验证（移到 for 循环内部，因为每次 epoch 都要看表现）---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for features, targets in val_loader:
                features, targets = features.to(device), targets.to(device)
                _, _, delta_e_pred = model(features)
                val_loss += criterion(delta_e_pred, targets).item() * features.size(0)
        val_loss /= len(val_loader.dataset)

        # ================== 【新增核心：Optuna 剪枝汇报】 ==================
        trial.report(val_loss, epoch)
        # 检查是否满足剪枝条件（如果前几个 epoch 表现太差，直接终止当前 trial）
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
        # =====================================================================
            
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for features, targets in val_loader:
            features, targets = features.to(device), targets.to(device)
            _, _, delta_e_pred = model(features)
            val_loss += criterion(delta_e_pred, targets).item() * features.size(0)
    val_loss /= len(val_loader.dataset)

    del model, optimizer
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return val_loss

if __name__ == "__main__":
    data_file = "energy_dataset_optimized.xlsx"
    param_excel = "best_hyperparameters.xlsx"
    
    # 针对跨域航行器依次进行参数搜寻
    for vehicle in ['USV', 'UUV']:
        print(f"\n=== 开始对 {vehicle} 进行贝叶斯超参数优化 ===")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        study_name = f"{vehicle}_greybox_tuning"
        # 带有剪枝器的代码：
        study = optuna.create_study(
            study_name=study_name, 
            direction="minimize",
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=3, n_startup_trials=5)
            # n_warmup_steps=3 表示：前 3 个 epoch 给予宽容，不剪枝
            # n_startup_trials=5 表示：前 5 组实验不管多差都不剪枝，先积累基准数据
        )
        study.optimize(lambda trial: objective(trial, vehicle, data_file), n_trials=30)
        
        print(f" -> {vehicle} 最佳验证集损失: {study.best_value:.4f}")
        
        # 将最优参数转为 DataFrame
        best_params = study.best_params
        df_new = pd.DataFrame([best_params])
        
        # 自动写入/追加到 Excel 文件的不同 Sheet 中
        if os.path.exists(param_excel):
            with pd.ExcelWriter(param_excel, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
                df_new.to_excel(writer, sheet_name=vehicle, index=False)
        else:
            with pd.ExcelWriter(param_excel, engine='openpyxl') as writer:
                df_new.to_excel(writer, sheet_name=vehicle, index=False)
                
        print(f" -> {vehicle} 最优参数已自动固化至 Excel 文件的 [{vehicle}] 工作表中。")