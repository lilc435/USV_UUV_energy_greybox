import numpy as np
import pandas as pd
from tqdm import tqdm
import xarray as xr
import os

# ======================== 固定物理常量 ========================
RHO = 1025.0  # 海水密度 kg/m^3

# ======================== 航行器物理参数（基于论文） ========================
# USV 参数 (Cybership II)
USV_PARAMS = {
    'mass': 25.8,           # kg
    'D': 0.20,              # 螺旋桨直径 m
    'S': 0.45,              # 湿面积 m^2
    'C': 0.50,              # 总阻力系数
    'w': 0.05,              # 伴流分数
    'eta_o': 0.10,          # 敞水效率
    'eta_s': 0.95,          # 轴系机械效率
    'eta_m': 0.80,          # 电机效率
    'P_hotel': 15.0,        # 辅助功耗 W
    'U_min': 0.15,          # 最小航速
    'U_max': 0.40,          # 最大航速
    # K_T 多项式系数 (Wageningen B4-55)
    'K_T_a0': 0.35,
    'K_T_a1': -0.25,
    'K_T_a2': -0.05,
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
    'C': 1.50,              # 总阻力系数
    'w': 0.15,              # 伴流分数
    'eta_o': 0.12,          # 敞水效率
    'eta_s': 0.96,          # 轴系机械效率
    'eta_m': 0.85,          # 电机效率
    'P_hotel': 30.0,        # 辅助功耗 W
    'U_min': 0.10,          # 最小航速
    'U_max': 0.35,          # 最大航速
    # K_T 多项式系数 (近似REMUS 100)
    'K_T_a0': 0.35,
    'K_T_a1': -0.25,
    'K_T_a2': -0.05,
    # K_Q 多项式系数
    'K_Q_b0': 0.050,
    'K_Q_b1': -0.030,
    'K_Q_b2': -0.020,
}

# ======================== 真实海洋数据读取 ========================

def load_real_current_data(nc_path):
    """从 uo-vo 文件读取真实海流数据"""
    print(f"正在读取海流数据: {nc_path}")
    ds = xr.open_dataset(nc_path)
    
    # 提取表层海流数据
    try:
        u_data = ds['uo'].isel(depth=0).values.flatten()
        v_data = ds['vo'].isel(depth=0).values.flatten()
    except KeyError:
        u_data = ds['uo'].values.flatten()
        v_data = ds['vo'].values.flatten()
        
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

def compute_dynamic_energy(params, U_avg, L, H_s, V_c, theta_deg, dt=0.2):
    """
    基于动力学仿真的动态能耗（生成“真实”标签）
    考虑：波浪引起的速度波动、推力波动、流的影响
    使用论文螺旋桨逆向公式精确计算瞬时电功率
    返回：E_dynamic (J), 以及统计量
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
    
    # 生成时间序列
    T_total = L / U_avg
    steps = max(int(T_total / dt), 20)
    t = np.linspace(0, T_total, steps)
    
    # 1. 模拟速度波动 (受波浪影响)
    wave_speed_amp = 0.03 * H_s + 0.01
    omega_wave = 2 * np.pi * np.random.uniform(0.3, 0.8)
    phase = np.random.uniform(0, 2*np.pi)
    U_t = U_avg + wave_speed_amp * np.sin(omega_wave * t + phase) + 0.01 * np.random.randn(steps)
    U_t = np.clip(U_t, 0.05, 0.8)
    
    # 2. 计算相对水速 (考虑海流投影)
    theta_rad = np.radians(theta_deg)
    V_c_proj = V_c * np.cos(theta_rad) 
    U_water = U_t - V_c_proj
    U_water = np.clip(U_water, 0.05, None)
    
    # 3. 螺旋桨进速 V_A
    Va = (1 - w) * U_water
    Va = np.clip(Va, 0.01, None)
    
    # 4. 阻力与波浪增阻模型
    R_steady = 0.5 * RHO * C * S * U_water**2
    wave_encounter_omega = omega_wave + 0.2
    tau_wave_drift = (0.15 * H_s) * R_steady 
    tau_wave_osc = (0.1 * H_s * R_steady) * np.sin(wave_encounter_omega * t)
    tau_noise = 0.05 * H_s * np.abs(np.random.randn(steps))
    
    tau_t = R_steady + tau_wave_drift + tau_wave_osc + tau_noise
    tau_t = np.clip(tau_t, 0.01, 80.0) 
    
    # 5. 逆向求解转速 (处理超出物理极限的情况)
    A_coeff = a0 * RHO * D**4
    B_coeff = a1 * RHO * D**3 * Va
    C_coeff = a2 * RHO * D**2 * Va**2
    
    n_arr = np.zeros_like(Va)
    for i in range(len(Va)):
        A_i, B_i, C_i = A_coeff, B_coeff[i], C_coeff[i] - tau_t[i]
        disc = B_i**2 - 4 * A_i * C_i
        if disc < 0:
            n_arr[i] = -B_i / (2 * A_i) # 取理论极值转速
        else:
            n_pos = (-B_i + np.sqrt(disc)) / (2 * A_i)
            n_arr[i] = max(n_pos, 1.0)
    n_arr = np.clip(n_arr, 1.0, 30.0)
    
    # 6. 计算功率与能耗积分
    J_arr = np.clip(Va / (n_arr * D), 0.0, 1.0)
    K_Q_arr = b0 + b1 * J_arr + b2 * J_arr**2
    Q_arr = np.clip(K_Q_arr * RHO * n_arr**2 * D**5, 0.0001, 10.0)
    
    P_prop = (2 * np.pi * n_arr * Q_arr) / (eta_s * eta_m)
    P_elec_t = np.clip(P_prop + P_hotel, 0.0, 2000.0)
    
    E_dynamic = np.trapz(P_elec_t, t)
    return E_dynamic

# ======================== 批量数据生成 ========================

def generate_dataset_with_real_env(vehicle_type, n_samples, hs_pool, vc_pool, seed=42):
    """采用域随机化(特征独立联合抽样)生成训练集"""
    np.random.seed(seed)
    params = USV_PARAMS if vehicle_type == 'USV' else UUV_PARAMS
    
    data_list = []
    for _ in tqdm(range(n_samples), desc=f"Generating {vehicle_type}"):
        # 基础任务特征
        U_avg = np.random.uniform(params['U_min'], params['U_max'])
        L = np.random.uniform(500, 5000)
        theta = np.random.uniform(0, 180)
        
        # 核心改动：独立随机抽取真实的波高与流速
        H_s = np.random.choice(hs_pool)
        V_c = np.random.choice(vc_pool)
        
        # 结果计算
        E_steady = compute_steady_energy(params, U_avg, L)
        try:
            E_dynamic = compute_dynamic_energy(params, U_avg, L, H_s, V_c, theta)
        except Exception:
            continue
            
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
    return pd.DataFrame(data_list)

# ======================== 主程序 ========================

if __name__ == "__main__":
    print("=== 1. 初始化真实海洋环境特征池 ===")
    
    # 【注意】在此处替换为你真实下载的 .nc 文件名
    current_nc_file = "cmems_mod_glo_phy_anfc_0.083deg_PT1H-m_1782905670397.nc"  # 替换这里
    wave_nc_file = "cmems_mod_glo_wav_anfc_0.083deg_PT3H-i_1782905289667.nc"      # 替换这里
    
    # 提取打平后的特征池
    vc_pool = load_real_current_data(current_nc_file)
    hs_pool = load_real_wave_data(wave_nc_file)
    
    print("\n=== 2. 开始生成基于历史特征抽样的能耗数据集 ===")
    # 每种航行器生成的数据量，建议 20000~50000 均可
    n_each = 25000 
    
    df_usv = generate_dataset_with_real_env('USV', n_each, hs_pool, vc_pool, seed=42)
    df_uuv = generate_dataset_with_real_env('UUV', n_each, hs_pool, vc_pool, seed=123)
    
    # 导出为 Excel
    output_file = "energy_training_data_real_env.xlsx"
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df_usv.to_excel(writer, sheet_name='USV', index=False)
        df_uuv.to_excel(writer, sheet_name='UUV', index=False)
    
    print(f"\n数据生成完成！文件已保存为: {output_file}")
    
    # 打印 USV 数据的物理特征检查
    print("\n=== 数据集质量检查 (USV前5条) ===")
    print(df_usv[['Wave_Height', 'Flow_Speed', 'E_steady', 'E_dynamic', 'Delta_E']].head())