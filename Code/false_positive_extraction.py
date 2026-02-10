import json
import os


def process_datasets():
    # 定义路径
    source_dir = 'dataset3'
    source_file = 'found_error_dataset.json'
    source_path = os.path.join(source_dir, source_file)

    target_dir = 'dataset5'
    target_path = os.path.join(target_dir, 'found_error_dataset.json')

    # 1. 确保目标文件夹存在
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    # 2. 读取原数据集
    try:
        with open(source_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"错误：在 {source_dir} 中找不到 {source_file}")
        return
    except json.JSONDecodeError:
        print(f"错误：{source_file} 文件格式不是有效的 JSON")
        return

    total_count = len(data)
    consistent_data = []

    # 3. 筛选字段一致的数据
    for item in data:
        # 获取两个答案字段，默认为空字符串防止报错
        gt_ans = str(item.get('ground_truth_answer', '')).strip()
        pre_ans = str(item.get('pre_generated_answer', '')).strip()

        # 直接比较
        if gt_ans == pre_ans:
            consistent_data.append(item)

    # 4. 将结果保存到 dataset5
    with open(target_path, 'w', encoding='utf-8') as f:
        json.dump(consistent_data, f, ensure_ascii=False, indent=4)

    # 5. 打印报告
    print("--- 处理统计 ---")
    print(f"原数据集 (dataset3) 总数: {total_count} 条")
    print(f"筛选出一致的数据条数: {len(consistent_data)} 条")
    print(f"结果已保存至: {target_path}")


if __name__ == "__main__":
    process_datasets()