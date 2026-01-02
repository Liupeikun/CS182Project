
import os
import joblib
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report


def main():
    #  路径设置
    BASE_DIR = Path(__file__).resolve().parent.parent
    train_path = BASE_DIR / "data" / "processed_train.csv"
    model_path = BASE_DIR / "models" / "lgbm_model.pkl"
    os.makedirs(model_path.parent, exist_ok=True)

    # 加载训练数据
    df = pd.read_csv(train_path)

    # 分离特征和标签
    X = df.drop(columns=["subscribe"])
    y = df["subscribe"]

    # 划分训练集/验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 转成 LightGBM Dataset
    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)

    # LightGBM 参数（可以后续调参优化）
    params = {
        "objective": "binary",
        "metric": ["binary_logloss", "auc"],
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "seed": 42,
        "verbosity": -1
    }

    # 训练模型）
    model = lgb.train(
        params=params,
        train_set=lgb_train,
        num_boost_round=2000,
        valid_sets=[lgb_train, lgb_val],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),   
            lgb.log_evaluation(period=100)           # 每100轮打印一次
        ]
    )

    #  验证集预测
    y_proba = model.predict(X_val, num_iteration=model.best_iteration)
    y_pred = (y_proba >= 0.5).astype(int)

    #  输出评估指标
    auc = roc_auc_score(y_val, y_proba)
    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)

    print("\n Evaluation Results:")
    print(f" Best iteration: {model.best_iteration}")
    print(f" AUC: {auc:.4f}")
    print(f" Accuracy: {acc:.4f}")
    print(f" F1 Score: {f1:.4f}")

    print("\n Classification Report:")
    print(classification_report(y_val, y_pred, target_names=["no", "yes"]))

    # 保存模型
    joblib.dump(model, model_path)
    print(f"\n Model saved to: {model_path}")


if __name__ == "__main__":
    main()