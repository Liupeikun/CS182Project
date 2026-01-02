import os
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(train_path: str, test_path: str):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def preprocess(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "subscribe",
    save_encoder_path: str = "model/encoders.pkl",
    fill_missing: bool = True
):
    # 0）做拷贝防止污染源数据
    train_df = train_df.copy()
    test_df = test_df.copy()

    # 1) 标记来源，方便合并后再拆分
    train_df["__is_train__"] = 1
    test_df["__is_train__"] = 0

    # 2) test 集没有标签列，补上占位列“unKown”
    if target_col not in test_df.columns:
        test_df[target_col] = "unknown"

    # 3) 合并，统一处理
    all_df = pd.concat([train_df, test_df], ignore_index=True)

    # 4) 缺失值处理
    if fill_missing:
        cat_cols = all_df.select_dtypes(include=["object"]).columns.tolist()
        num_cols = all_df.select_dtypes(exclude=["object"]).columns.tolist()

        # 类别缺失，补“missing”
        for col in cat_cols:
            all_df[col] = all_df[col].fillna("missing")

        # 数值缺失，补中位数
        for col in num_cols:
            if all_df[col].isnull().any():
                all_df[col] = all_df[col].fillna(all_df[col].median())

    # 5) 处理目标列（只对 train 有效，test 的 unknown 映射为 -1）
    #    确保 yes/no 映射为 1/0
    all_df[target_col] = all_df[target_col].map({"yes": 1, "no": 0, "unknown": -1})

    # 6) 类别特征编码（注意：target_col 已变为数值，避免误编码）
    encoders = {}
    categorical_cols = all_df.select_dtypes(include=["object"]).columns.tolist()

    # 编码 object 列
    for col in categorical_cols:
        le = LabelEncoder()
        all_df[col] = le.fit_transform(all_df[col].astype(str))
        encoders[col] = le

    # 7) 拆回 train/test
    processed_train = all_df[all_df["__is_train__"] == 1].drop(columns=["__is_train__"])
    processed_test = all_df[all_df["__is_train__"] == 0].drop(columns=["__is_train__", target_col])

    # 8) 保存 encoders
    os.makedirs(os.path.dirname(save_encoder_path), exist_ok=True)
    joblib.dump(encoders, save_encoder_path)

    return processed_train, processed_test


def main():
    # 你可以根据你的项目目录调整路径
    BASE_DIR = Path(__file__).resolve().parent.parent
    train_path = BASE_DIR / "raw_data/train.csv"
    test_path = BASE_DIR / "raw_data/test.csv"
    # 输出路径
    out_train_path = "data/processed_train.csv"
    out_test_path = "data/processed_test.csv"

    # encoder 保存路径
    encoder_path = "model/encoders.pkl"

    # 读数据
    train_df, test_df = load_data(train_path, test_path)

    # 预处理
    processed_train, processed_test = preprocess(
        train_df,
        test_df,
        target_col="subscribe",
        save_encoder_path=encoder_path,
        fill_missing=True
    )

    # 保存结果
    os.makedirs(os.path.dirname(out_train_path), exist_ok=True)
    processed_train.to_csv(out_train_path, index=False)

    os.makedirs(os.path.dirname(out_test_path), exist_ok=True)
    processed_test.to_csv(out_test_path, index=False)

    print("✅ Preprocess Done!")
    print(f"Processed train saved to: {out_train_path}, shape={processed_train.shape}")
    print(f"Processed test saved to: {out_test_path}, shape={processed_test.shape}")
    print(f"Encoders saved to: {encoder_path}")
    
    #可视化部分：

    print("📊 Generating basic visualizations...")

    eda_dir = BASE_DIR / "outputs" / "eda"
    os.makedirs(eda_dir, exist_ok=True)

    # 提取特征列
    cat_cols = processed_train.select_dtypes(include=["int64"]).columns.tolist()
    num_cols = processed_train.select_dtypes(include=["float64"]).columns.tolist()

    # 删除 id 和 subscribe 字段
    cat_cols = [col for col in cat_cols if col not in ["id", "subscribe"]]
    num_cols = [col for col in num_cols if col != "id"]

    # 可视化：数值型特征的箱型图
    for col in num_cols:
        plt.figure(figsize=(8, 4))
        sns.boxplot(x=processed_train[col])
        plt.title(f"Boxplot of {col}")
        plt.tight_layout()
        plt.savefig(eda_dir / f"boxplot_{col}.png")
        plt.close()

    # 可视化：类别型特征的频率条形图
    for col in cat_cols:
        plt.figure(figsize=(8, 4))
        sns.countplot(x=processed_train[col])
        plt.title(f"Countplot of {col}")
        plt.tight_layout()
        plt.savefig(eda_dir / f"countplot_{col}.png")
        plt.close()

    print(f"📈 Visualizations saved to: {eda_dir}")

if __name__ == "__main__":
    main()
