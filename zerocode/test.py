import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ========================= 参数配置 =========================
xlsx = r"C:\Users\JustinBieber\mmsegmentation\biaozhu_CrackPixels_values.xlsx"
file_path = r"%s" % xlsx
sheet_name = "Sheet1"
remove_outliers = True  # 是否剔除异常值
outlier_threshold = 10  # 剔除异常值的行数

# ================ 全局字体设置 (Times New Roman) ================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'custom'  # 数学公式字体保持与正文一致
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'


# ============================================================

def load_data(file_path, sheet_name):
    """读取Excel文件并解析为实际值、预测值1、预测值2"""
    try:
        df_raw = pd.read_excel(file_path, sheet_name=sheet_name, header=None)
        raw_data = df_raw.values.ravel()

        if len(raw_data) % 3 != 0:
            raise ValueError(f"数据总量必须是3的倍数，当前数据量：{len(raw_data)}")

        df = pd.DataFrame(
            raw_data.reshape(-1, 3),
            columns=['实际值', '预测值1', '预测值2']
        )
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"文件未找到: {file_path}")
    except Exception as e:
        raise RuntimeError(f"数据读取失败: {str(e)}")


def detect_outliers(df, threshold=10):
    """检测并返回误差最大的threshold行数据索引"""
    df['误差'] = (abs(df['预测值1'] - df['实际值']) +
                  abs(df['预测值2'] - df['实际值'])) / 2
    return df.nlargest(threshold, '误差').index


def calculate_metrics(y_true, y_pred):
    """计算R²、MAE、MSE、RMSE"""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2


def plot_scatter(y_true, y_pred, title, filename):
    """生成带趋势线的散点图"""
    plt.figure(figsize=(10, 6))

    # 绘制散点图
    plt.scatter(y_true, y_pred, c='#87CEEB', alpha=0.7,
                edgecolor='k', s=80)

    # 绘制趋势线
    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    plt.plot(y_true, p(y_true), color='#e74c3c', linewidth=2.5,
             label=f'Trendline: y={z[0]:.2f}x+{z[1]:.2f}')

    # 绘制对角线
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)],
             '--', color='#3498db', linewidth=2, label='Perfect Fit')

    # 设置标签和标题
    plt.xlabel('Actual Values(pixel)', fontsize=12, fontweight='bold')
    plt.ylabel('Thinned Values(pixel)', fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    # 强制统一坐标轴范围和刻度
    max_val = 39000
    min_val = 12000
    step = 3000  # 刻度步长固定为5000

    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)

    # 设置刻度位置
    plt.xticks(np.arange(min_val, max_val + step, step))  # 15000,20000,...,35000
    plt.yticks(np.arange(min_val, max_val + step, step))

    # 保证等比例
    plt.gca().set_aspect('equal', adjustable='box')

    plt.savefig(filename, dpi=1000, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    try:
        # 读取数据
        df = load_data(file_path, sheet_name)
        original_count = len(df)

        # 异常值处理
        if remove_outliers:
            outlier_indices = detect_outliers(df, outlier_threshold)
            df = df.drop(outlier_indices)
            print(f"\n已剔除 {outlier_threshold} 行异常值，剩余数据量：{len(df)}/{original_count}")

        # 计算指标
        metrics_pred1 = calculate_metrics(df['实际值'], df['预测值1'])
        metrics_pred2 = calculate_metrics(df['实际值'], df['预测值2'])

        # 打印结果
        print("\n" + "=" * 40)
        print("预测值1 评估指标:")
        print(f"MAE: {metrics_pred1[0]:.4f}  MSE: {metrics_pred1[1]:.4f}")
        print(f"RMSE: {metrics_pred1[2]:.4f}  R²: {metrics_pred1[3]:.4f}")

        print("\n预测值2 评估指标:")
        print(f"MAE: {metrics_pred2[0]:.4f}  MSE: {metrics_pred2[1]:.4f}")
        print(f"RMSE: {metrics_pred2[2]:.4f}  R²: {metrics_pred2[3]:.4f}")
        print("=" * 40)

        # 生成散点图
        plot_scatter(df['实际值'], df['预测值1'],
                     'Actual vs Thinned', 'actual_vs_thin_areatest1.png')
        # plot_scatter(df['实际值'], df['预测值2'],
        #              'Actual vs Predicted', 'actual_vs_pred_areatest1.png')
        print("\n可视化结果已保存为：test*.png")

    except Exception as e:
        print(f"错误: {str(e)}")