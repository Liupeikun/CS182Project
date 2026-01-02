# src/predict.py

import os
import pandas as pd
import joblib
from pathlib import Path

def main():
    # 📁 设置路径
    BASE_DIR = Path(__file__).resolve().parent.parent
    test_path = BASE_DIR / "data" / "processed_test.csv"
    model_path = BASE_DIR / "models" / "lgbm_model.pkl"
    output_path = BASE_DIR / "outputs" / "submission.csv"

    # ✅ 创建输出目录（如果不存在）
    os.makedirs(output_path.parent, exist_ok=True)

    # 1️⃣ 读取测试集数据
    print("📥 Loading processed test data...")
    test_df = pd.read_csv(test_path)

    # ⚠️ 提取 ID 列
    id_col = test_df["id"] if "id" in test_df.columns else pd.Series(range(len(test_df)))

    # 2️⃣ 加载模型
    print("🔍 Loading trained model...")
    model = joblib.load(model_path)

    # 3️⃣ 模型预测
    print("🤖 Predicting...")
    # 如果模型返回的是概率，需要加阈值转为 0/1
    y_proba = model.predict(test_df)
    y_pred = (y_proba >= 0.5).astype(int)

    # 映射为 yes/no
    label_map = {0: "no", 1: "yes"}
    y_pred_labels = pd.Series(y_pred).map(label_map)


    # 4️⃣ 构建提交结果
    result_df = pd.DataFrame({
        "id": id_col,
        "subscribe": y_pred_labels
    })

    result_df.to_csv(output_path, index=False)
    print(f"✅ Prediction saved to: {output_path}")

    # 🔍 显示样例结果
    print("\n📊 Sample predictions:")
    print(result_df.head())

if __name__ == "__main__":
    main()
