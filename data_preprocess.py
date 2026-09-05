import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

"""
数据预处理模块：标准化和划分训练集、验证集、测试集
"""

def standardize_and_split(input_file, vehicle_type):
    print(f"\n开始处理 {vehicle_type} 数据集...")
    
    # 1. 读取原始数据
    df = pd.read_excel(input_file, sheet_name=vehicle_type)
    
    # 定义特征列和标签列
    feature_cols = ['Avg_Speed', 'Range', 'Wave_Height', 'Flow_Speed', 'Flow_Angle']
    target_cols = ['E_steady', 'E_dynamic', 'Delta_E']
    
    # 将所有能耗和残差从 焦耳(J) 换算为 千焦(kJ)
    df['E_steady'] = df['E_steady'] / 1000.0
    df['E_dynamic'] = df['E_dynamic'] / 1000.0
    df['Delta_E'] = df['Delta_E'] / 1000.0

    X = df[feature_cols]
    Y = df[target_cols] # 把三个结果都带上，方便后续分析
    
    # 2. 划分数据集 (80% 训练, 10% 验证, 10% 测试)
    # 第一步：划分出 80% 训练集 和 20% 临时集
    X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y, test_size=0.2, random_state=42)
    # 第二步：将临时集对半分为验证集和测试集
    X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.5, random_state=42)
    
    print(f" -> 划分完毕: 训练集 {len(X_train)} 条 | 验证集 {len(X_val)} 条 | 测试集 {len(X_test)} 条")
    
    # 3. 核心步骤：特征标准化 (Standardization)
    scaler = StandardScaler()
    
    # 【严禁数据泄露】：只能用训练集 fit (计算均值和标准差)
    X_train_scaled = scaler.fit_transform(X_train)
    # 验证集和测试集只做 transform (应用训练集的缩放比例)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. 重新拼接成 DataFrame
    df_train = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index).join(Y_train)
    df_val = pd.DataFrame(X_val_scaled, columns=feature_cols, index=X_val.index).join(Y_val)
    df_test = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index).join(Y_test)
    
    # 5. 保存 Scaler 模型 (用于未来推理预测)
    scaler_filename = f"{vehicle_type}_scaler.joblib"
    joblib.dump(scaler, scaler_filename)
    print(f" -> 标准化模型已保存为: {scaler_filename}")
    
    return df_train, df_val, df_test

if __name__ == "__main__":
    input_file = "energy_training_data_real_env.xlsx"
    
    if not os.path.exists(input_file):
        print(f"错误: 找不到输入文件 {input_file}，请检查路径！")
    else:
        # 分别处理 USV 和 UUV
        usv_train, usv_val, usv_test = standardize_and_split(input_file, 'USV')
        uuv_train, uuv_val, uuv_test = standardize_and_split(input_file, 'UUV')
        
        # 将处理好的数据写入新的 Excel，用不同的 Sheet 区分
        output_file = "energy_dataset_optimized.xlsx"
        print(f"\n正在将标准化后的数据集写入 {output_file} ...")
        
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            usv_train.to_excel(writer, sheet_name='USV_Train', index=False)
            usv_val.to_excel(writer, sheet_name='USV_Val', index=False)
            usv_test.to_excel(writer, sheet_name='USV_Test', index=False)
            
            uuv_train.to_excel(writer, sheet_name='UUV_Train', index=False)
            uuv_val.to_excel(writer, sheet_name='UUV_Val', index=False)
            uuv_test.to_excel(writer, sheet_name='UUV_Test', index=False)
            
        print("数据集优化与保存全部完成！")