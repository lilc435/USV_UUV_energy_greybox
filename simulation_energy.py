import numpy as np
import pandas as pd
from tqdm import tqdm
import xarray as xr
import os

"""
随机数生成航行器能耗数据用于模型训练
"""

# ======================== 固定物理常量 ========================
RHO = 1025.0  # 海水密度 kg/m^3
FROUDE_SCALE = np.sqrt(70.0)  # Cybership II 缩尺比 1:70 的 Froude 速度缩尺系数

# ======================== 航行器物理参数（基于论文） ========================
# USV 参数 (Cybership II)
USV_PARAMS = {
    'mass': 25.8,           # kg
    'D': 0.04,              # 螺旋桨直径 m（论文取 0.04m）
    'S': 0.45,              # 湿面积 m^2
    'C': 0.4,               # 总阻力系数
    'w': 0.05,              # 伴流分数
    'eta_o': 0.10,          # 敞水效率
    'eta_s': 0.95,          # 轴系机械效率
    'eta_m': 0.80,          # 电机效率
    'P_hotel': 15.0,        # 辅助功耗 W
    'U_min': 0.15,          # 最小航速
    'U_max': 0.40,          # 最大航速
    # K_T 多项式系数 (Wageningen B4-55)
    'K_T_a0': 0.45,
    'K_T_a1': -0.35,
    'K_T_a2': -0.25,
    # K_Q 多项式系数
    'K_Q_b0': 0.050,
    'K_Q_b1': -0.030,
    'K_Q_b2': -0.020,
}

# UUV 参数 (NTNU-UUV)
UUV_PARAMS = {
    'mass': 185.0,          # kg
    'D': 0.15,              # 螺旋桨直径 m
    'S': 1.0,               # 湿面积 m^2
    'C': 1.0,               # 总阻力系数
    'w': 0.15,              # 伴流分数
    'eta_o': 0.12,          # 敞水效率
    'eta_s': 0.96,          # 轴系机械效率
    'eta_m': 0.85,          # 电机效率
    'P_hotel': 30.0,        # 辅助功耗 W
    'U_min': 0.8,           # 最小航速（REMUS 100 真实值）
    'U_max': 1.5,           # 最大航速（REMUS 100 真实值）
    # K_T 多项式系数 (Wageningen B4-55)
    'K_T_a0': 0.45,
    'K_T_a1': -0.35,
    'K_T_a2': -0.25,
    # K_Q 多项式系数
    'K_Q_b0': 0.050,
    'K_Q_b1': -0.030,
    'K_Q_b2': -0.020,
}

# ======================== 真实海洋数据读取 ========================

def load_real_current_data(nc_path, target_depth=0.0):
    """从 uo-vo 文件读取真实海流数据，按目标深度取层（USV=表层0m，UUV=15m）。"""
    print(f"正在读取海流数据: {nc_path} (目标深度 {target_depth} m)")
    ds = xr.open_dataset(nc_path)

    u, v = ds['uo'], ds['vo']
    if 'depth' in u.dims:
        depth_vals = ds['depth'].values
        idx = int(np.argmin(np.abs(depth_vals - target_depth)))
        actual_depth = float(depth_vals[idx])
        u_data = u.isel(depth=idx).values.flatten()
        v_data = v.isel(depth=idx).values.flatten()
        if abs(actual_depth - target_depth) > 5.0:
            print(f"  [警告] 目标深度 {target_depth}m，但文件最近层为 {actual_depth}m"
                  f"（可能仅含表层），已回退使用 {actual_depth}m。")
    else:
        u_data = u.values.flatten()
        v_data = v.values.flatten()

    # 去除陆地 NaN 值
    valid_mask = ~np.isnan(u_data) & ~np.isnan(v_data)
    u_valid = u_data[valid_mask]
    v_valid = v_data[valid_mask]

    # 计算总流速池
    vc_pool = np.sqrt(u_valid**2 + v_valid**2)
    print(f" -> 成功构建真实海流特征池，包含 {len(vc_pool)} 个有效样本。")
    return vc_pool

def load_real_wave_data(nc_path):
    """从 wave 文件直接读取真实有效波高 (VHM0 或 swh)"""
    print(f"正在读取海浪数据: {nc_path}")
    ds = xr.open_dataset(nc_path)
    
    # 寻找波高变量
    wave_var = 'VHM0' if 'VHM0' in ds.variables else 'swh'
    if wave_var not in ds.variables:
        raise ValueError("在文件中未找到 VHM0 或 swh 变量，请检查是否下载了正确的浪高产品！")
        
    hs_data = ds[wave_var].values.flatten()
    # 去除陆地 NaN 值
    hs_pool = hs_data[~np.isnan(hs_data)]
    print(f" -> 成功构建真实波高特征池，包含 {len(hs_pool)} 个有效样本。")
    return hs_pool

# ======================== 核心计算函数 ========================

def compute_steady_energy(params, U_avg, L):
    """
    基于阻力公式的稳态能耗（白箱基线）
    假设：理想静水，匀速直线航行
    返回：E_steady (J)
    """
    S = params['S']
    C = params['C']
    eta_total = params['eta_o'] * params['eta_s'] * params['eta_m']
    P_hotel = params['P_hotel']
    
    # 阻力
    R = 0.5 * RHO * C * S * U_avg**2
    # 有效推进功率
    P_eff = R * U_avg
    # 总电功率（含辅助）
    P_elec = P_eff / eta_total + P_hotel
    # 航行时间
    t = L / U_avg
    return P_elec * t

def compute_segment_energy(params, U_avg, L, H_s, V_c, theta_deg):
    """
    准稳态单航段能耗（生成“真实”标签）
    航段内航速、航向、海况恒定，用螺旋桨逆向公式一次性求解功率（论文 5.3.1 方法）。
    考虑：海流在航向上的投影、平均波浪增阻。
    返回：E_dynamic (J)
    """
    D = params['D']
    S = params['S']
    C = params['C']
    w = params['w']
    eta_s = params['eta_s']
    eta_m = params['eta_m']
    P_hotel = params['P_hotel']
    a0, a1, a2 = params['K_T_a0'], params['K_T_a1'], params['K_T_a2']
    b0, b1, b2 = params['K_Q_b0'], params['K_Q_b1'], params['K_Q_b2']

    # 1. 相对水速（海流在航向上的投影，随相对流向角变化）
    theta_rad = np.radians(theta_deg)
    V_c_proj = V_c * np.cos(theta_rad)
    U_water = max(U_avg - V_c_proj, 0.05)

    # 2. 螺旋桨进速
    Va = max((1 - w) * U_water, 0.01)

    # 3. 阻力 + 平均波浪增阻（匀速：期望推力 = 阻力）
    R_steady = 0.5 * RHO * C * S * U_water ** 2
    R_wave = 0.15 * H_s * R_steady
    tau_t = min(max(R_steady + R_wave, 0.01), 80.0)

    # 4. 逆向求解转速：A n^2 + B n + C = 0（推力 T = tau_t）
    A_coeff = a0 * RHO * D ** 4
    B_coeff = a1 * RHO * D ** 3 * Va
    C_coeff = a2 * RHO * D ** 2 * Va ** 2 - tau_t
    disc = B_coeff ** 2 - 4 * A_coeff * C_coeff
    if disc < 0:
        n = -B_coeff / (2 * A_coeff)
    else:
        n = max((-B_coeff + np.sqrt(disc)) / (2 * A_coeff), 1.0)
    n = min(max(n, 1.0), 300.0)  # 转速上限放宽：D=0.04 需高转速，原 30 过低

    # 5. 扭矩与功率
    J = min(max(Va / (n * D), 0.0), 1.0)
    K_Q = b0 + b1 * J + b2 * J ** 2
    Q = min(max(K_Q * RHO * n ** 2 * D ** 5, 0.0001), 10.0)
    P_prop = (2 * np.pi * n * Q) / (eta_s * eta_m)
    P_elec = min(max(P_prop + P_hotel, 0.0), 2000.0)

    t = L / U_avg
    return P_elec * t

# ======================== 批量数据生成 ========================

def generate_dataset_with_real_env(vehicle_type, n_samples, hs_pool, vc_pool, seed=42):
    """采用域随机化(特征独立联合抽样)生成训练集"""
    np.random.seed(seed)
    params = USV_PARAMS if vehicle_type == 'USV' else UUV_PARAMS
    
    data_list = []
    for _ in tqdm(range(n_samples), desc=f"Generating {vehicle_type}"):
        # 基础任务特征（航段级：L 为航段长度，theta 为该段相对流向角）
        U_avg = np.random.uniform(params['U_min'], params['U_max'])
        L = np.random.uniform(1, 300)
        theta = np.random.uniform(0, 180)
        
        # 独立随机抽取真实的波高与流速
        H_s = np.random.choice(hs_pool)
        V_c = np.random.choice(vc_pool)
        
        # 结果计算
        E_steady = compute_steady_energy(params, U_avg, L)
        E_dynamic = compute_segment_energy(params, U_avg, L, H_s, V_c, theta)
            
        data_list.append({
            'Avg_Speed': U_avg, 
            'Range': L, 
            'Wave_Height': H_s, 
            'Flow_Speed': V_c, 
            'Flow_Angle': theta,
            'E_steady': E_steady, 
            'E_dynamic': E_dynamic,
            'Delta_E': E_dynamic - E_steady
        })
    df = pd.DataFrame(data_list)
    return df.round(2)

# ======================== 主程序 ========================

if __name__ == "__main__":
    print("=== 1. 初始化真实海洋环境特征池 ===")
    
    # 洋流数据
    current_nc_file = "cmems_mod_glo_phy_my_0.083deg_P1D-m_1788522382981.nc" 
    wave_nc_file = "cmems_mod_glo_wav_anfc_0.083deg_PT3H-i_1788522623395.nc" 
    
    # 提取打平后的特征池：USV 用表层海流（缩尺 ÷√70），UUV 用 15m 深处海流（真实尺度）
    vc_pool_usv = load_real_current_data(current_nc_file, target_depth=0.0) / FROUDE_SCALE
    vc_pool_uuv = load_real_current_data(current_nc_file, target_depth=15.0)
    hs_pool = load_real_wave_data(wave_nc_file)

    print("\n=== 2. 开始生成基于历史特征抽样的能耗数据集 ===")
    # 每种航行器生成的数据量，建议 20000~50000 均可
    n_each = 50000

    df_usv = generate_dataset_with_real_env('USV', n_each, hs_pool, vc_pool_usv, seed=42)
    df_uuv = generate_dataset_with_real_env('UUV', n_each, hs_pool, vc_pool_uuv, seed=123)
    
    # 导出为 Excel
    output_file = "energy_training_data_real_env.xlsx"
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df_usv.to_excel(writer, sheet_name='USV', index=False)
        df_uuv.to_excel(writer, sheet_name='UUV', index=False)
    
    print(f"\n数据生成完成！文件已保存为: {output_file}")
    
    # 打印 USV 数据的物理特征检查
    print("\n=== 数据集质量检查 (USV前5条) ===")
    print(df_usv[['Wave_Height', 'Flow_Speed', 'E_steady', 'E_dynamic', 'Delta_E']].head())