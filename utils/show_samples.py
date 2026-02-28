import os
import pandas as pd

# 定义数据文件夹路径和输出txt文件路径
data_dir = "./data"
output_txt = "outputs/数据样例.txt"  # 最终保存的txt文件名称

# 检查文件夹是否存在
if not os.path.exists(data_dir):
    error_msg = f"错误：文件夹 {data_dir} 不存在！"
    print(error_msg)
    # 即使文件夹不存在，也将错误信息写入txt
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(error_msg)
else:
    # 打开txt文件，以写入模式（w），编码utf-8
    with open(output_txt, "w", encoding="utf-8") as f:
        # 遍历文件夹下所有文件
        for filename in os.listdir(data_dir):
            # 仅处理.csv文件
            if filename.endswith(".csv"):
                file_path = os.path.join(data_dir, filename)

                # 定义分隔线和文件名标题（统一格式）
                separator = "=" * 50
                file_title = f"文件名：{filename} - 前十行数据（含标题）："

                # 1. 打印到控制台
                print(separator)
                print(file_title)
                print(separator)
                # 2. 写入到txt文件（加换行符保证格式）
                f.write(f"{separator}\n{file_title}\n{separator}\n")

                try:
                    # 读取CSV文件，仅读取前十行
                    df = pd.read_csv(file_path, nrows=50, encoding="utf-8")
                    # 转换为字符串（去掉索引）
                    df_str = df.to_string(index=False)
                    # 1. 打印到控制台
                    print(df_str)
                    print("\n")
                    # 2. 写入到txt文件（加换行分隔不同文件）
                    f.write(f"{df_str}\n\n")
                except UnicodeDecodeError:
                    # 兼容GBK编码
                    df = pd.read_csv(file_path, nrows=10, encoding="gbk")
                    df_str = df.to_string(index=False)
                    print(df_str)
                    print("\n")
                    f.write(f"{df_str}\n\n")
                except Exception as e:
                    err_msg = f"读取文件 {filename} 出错：{str(e)}\n"
                    # 1. 打印错误信息
                    print(err_msg)
                    # 2. 写入错误信息到txt
                    f.write(f"{err_msg}\n")

print(f"\n所有内容已保存到 {output_txt} 文件！")