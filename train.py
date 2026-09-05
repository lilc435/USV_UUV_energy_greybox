import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import os
import math
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error, max_error, explained_variance_score

from greybox_model import WhiteBoxModel, USV_PARAMS, UUV_PARAMS
from tune_hyperparameters import AutoGreyBoxModel, OptimizedEnergyDataset

"""
训练模块：使用最优超参数训练灰箱模型，并在验证集上进行评价
"""

def train_with_excel_params(vehicle_type, data_file, param_excel, final_epochs=100):
    if not os.path.exists(param_excel):
        raise FileNotFoundError(f"未找到超参数配置文件 {param_excel}，请先运行调参脚本！")
        
    print(f"\n{'='*20} 正在读取 Excel 配置加载 {vehicle_type} 最优参数 {'='*20}")
    # 2.1 自动从 Excel 读取该航行器的最优超参数
    df_params = pd.read_excel(param_excel, sheet_name=vehicle_type)
    best_series = df_params.iloc[0]
    
    # 2.2 解析基础参数
    lr = float(best_series['lr'])
    batch_size = int(best_series['batch_size'])
    n_layers = int(best_series['n_layers'])
    
    # 2.3 动态解析各层的神经元数量
    hidden_dims = []
    for i in range(n_layers):
        hidden_dims.append(int(best_series[f"hidden_dim_L{i}"]))
        
    print(f" -> 自动解析成功: 学习率={lr:.5f}, 批次大小={batch_size}, 隐藏层架构={hidden_dims}")

    # 2.4 加载优化后的训练和验证集
    train_set = OptimizedEnergyDataset(data_file, f"{vehicle_type}_Train")
    val_set = OptimizedEnergyDataset(data_file, f"{vehicle_type}_Val")
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # 2.5 实例化灰箱模型
    phys_params = USV_PARAMS if vehicle_type == 'USV' else UUV_PARAMS
    model = AutoGreyBoxModel(phys_params, n_layers, hidden_dims)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.black_box.parameters(), lr=lr)
    
    # 调度器与早停
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    early_stop_patience = 20
    min_delta = 1e-4          # 相对改善阈值：验证损失需比历史最优再降 0.01% 才算改善
    patience_counter = 0

    best_val_loss = float('inf')
    save_path = f"best_{vehicle_type}_greybox_optimized.pth"
    
    # 2.6 高精度训练循环
    for epoch in range(final_epochs):
        # --- 训练阶段 ---
        model.train()
        train_loss = 0.0
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad()
            _, _, delta_e_pred = model(features)
            loss = criterion(delta_e_pred, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * features.size(0)
            
        train_mse = train_loss / len(train_loader.dataset)
        
        # --- 验证阶段 ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for features, targets in val_loader:
                features, targets = features.to(device), targets.to(device)
                _, _, delta_e_pred = model(features)
                val_loss += criterion(delta_e_pred, targets).item() * features.size(0)
                
        val_mse = val_loss / len(val_loader.dataset)
        val_rmse = math.sqrt(val_mse)
        
        # 1. 调度器更新
        scheduler.step(val_mse)

        # 2. 保存最佳模型与早停计数（改善需超过 min_delta，避免平台期抖动反复重置计数）
        if val_mse < best_val_loss * (1.0 - min_delta):
            best_val_loss = val_mse
            torch.save(model.state_dict(), save_path)
            patience_counter = 0
        else:
            patience_counter += 1

        # 打印进度（含早停计数）
        print(f"  Epoch [{epoch+1:03d}/{final_epochs:03d}] | 训练 Loss: {train_mse:.4f} | 验证 Loss: {val_mse:.4f} | RMSE: {val_rmse:.2f} kJ | 早停: {patience_counter}/{early_stop_patience}")

        # 3. 触发早停判断
        if patience_counter >= early_stop_patience:
            print(f"  [早停触发] 验证集连续 {early_stop_patience} 轮未改善，提前结束训练。")
            break
        
    print(f"\n{vehicle_type} 模型训练完毕！最优权重已存至: {save_path}")
    
    # ================== 【新增：最终模型评价与保存】 ==================
    print(f"--- 正在加载 {vehicle_type} 最佳模型进行评价 ---")
    model.load_state_dict(torch.load(save_path))
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for features, targets in val_loader:
            features = features.to(device)
            targets = targets.to(device)
            _, _, delta_e_pred = model(features)
            
            # 将张量转回 numpy 数组以便 sklearn 计算
            all_preds.extend(delta_e_pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    # 计算指标
    final_rmse = math.sqrt(mean_squared_error(all_targets, all_preds))
    final_mae = mean_absolute_error(all_targets, all_preds)
    final_r2 = r2_score(all_targets, all_preds)
    final_mape = mean_absolute_percentage_error(all_targets, all_preds) * 100 # 乘以100转为百分比
    final_max_error = max_error(all_targets, all_preds)
    final_evs = explained_variance_score(all_targets, all_preds)
    
    print(f" {vehicle_type} 最终评价指标 ")
    print(f"  - R2   (决定系数): {final_r2:.4f}")
    print(f"  - RMSE (均方根误差): {final_rmse:.4f} kJ")
    print(f"  - MAE  (平均绝对误差): {final_mae:.4f} kJ")
    print(f"  - MAPE (平均百分比误差): {final_mape:.2f}%")
    print(f"  - Max Error (最大误差): {final_max_error:.4f} kJ")
    print(f"  - EVS  (解释方差分): {final_evs:.4f}")
    
    # 自动保存评价结果到 Excel
    results_df = pd.DataFrame({
        '航行器类型': [vehicle_type],
        '最佳学习率': [lr],
        '最佳批次大小': [batch_size],
        '早停结束轮数': [epoch + 1],
        'R2 Score': [final_r2],
        'RMSE (kJ)': [final_rmse],
        'MAE (kJ)': [final_mae],
        'MAPE (%)': [final_mape],
        'Max Error (kJ)': [final_max_error],
        'EVS': [final_evs]
    })
    
    eval_excel = "evaluation_results.xlsx"
    if os.path.exists(eval_excel):
        existing_df = pd.read_excel(eval_excel)
        # 如果表里已经有这个航行器的数据，先删掉旧的，再追加新的，保持表格干净
        existing_df = existing_df[existing_df['航行器类型'] != vehicle_type]
        updated_df = pd.concat([existing_df, results_df], ignore_index=True)
        updated_df.to_excel(eval_excel, index=False)
    else:
        results_df.to_excel(eval_excel, index=False)
        
    print(f" -> 指标已自动追加保存至: {eval_excel}\n")
    # =================================================================

if __name__ == "__main__":
    data_file = "energy_dataset_optimized.xlsx"
    param_excel = "best_hyperparameters.xlsx"
    
    # 顺序执行，自动输出两张评价表
    train_with_excel_params('USV', data_file, param_excel, final_epochs=100)
    train_with_excel_params('UUV', data_file, param_excel, final_epochs=100)