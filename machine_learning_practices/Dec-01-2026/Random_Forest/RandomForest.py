"""
Interview Query: Random Forest from Scratch
https://www.interviewquery.com/questions/random-forest-from-scratch

题目（中文转述）：
从零实现一个 random forest，只能用 pandas 和 numpy，不能用 sklearn。
- 输入 data 是一个 DataFrame，所有特征都是 0/1 的 dummy 变量，Target 列是两类 (0/1)。
- 输入 new_point 是一个 0/1 数组，长度等于特征列的数量。
- 和普通 random forest 随机挑特征不同：这里的森林由很多棵决策树组成，
  每一棵树对应“特征列的一种排列顺序”（所有排列都要走一遍）。
  每棵树按这个顺序，一列一列地根据 new_point 在那一列上的取值去切分数据。
- 最后对所有树的预测做多数投票，返回 new_point 的类别。
- 提示：itertools.permutations 可以生成所有排列。

例子：new_point = [0, 1, 0, 1]，data 为 Data/rf.csv（100 行，Var1~Var4 + Target）
期望输出：0
"""
import numpy as np
import pandas as pd
from itertools import permutations
from pathlib import Path


def random_forest(new_point, data):
    data = data.astype(int)  # 把所有列从 float 转成 int 再处理
    features = list(data.columns.drop("Target"))
    orders = list(permutations(features))
    results = np.zeros(len(orders), dtype=int)
    i = 0
    for order in orders:
        df = data.copy()
        for column in order: 
          if shafting(df):
            mask = df [column] == new_point[features.index(column)]
            if len(df[mask]) == 0:
                break
            df = df[mask]
          else:
              break
        if diagnose(df):
            results[i] = 1
        i+=1
          
    if results.sum() >= len(results) / 2:
        return 1
    else:
        return 0

def diagnose(df):
    if df["Target"].sum() >= len(df["Target"])/2:
        return True
    return False
    
def shafting(df):
    if df["Target"].sum() == 0 or df["Target"].sum() == len(df["Target"]):
        return False
    return True

if __name__ == "__main__":
    # 用脚本所在的文件夹定位数据，不管终端在哪个目录运行都能找到
    data_path = Path(__file__).parent / "Data" / "data.csv"
    data = pd.read_csv(data_path)
    new_point = [0, 1, 0, 1]
    print(random_forest(new_point, data))
