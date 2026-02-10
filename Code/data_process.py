import json
import os


def refine_prm_data_v2():
    # Path Configuration
    input_dir = "dataset2"
    output_dir = "dataset3"
    files_to_process = ["found_error_dataset.json", "solution_dataset.json"]

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("=" * 60)
    print("Starting Advanced Cleaning V2: Field Flattening and Restructuring")
    print("=" * 60)

    for file_name in files_to_process:
        input_path = os.path.join(input_dir, file_name)
        output_path = os.path.join(output_dir, file_name)

        if not os.path.exists(input_path):
            print(f"Warning: Input file not found: {input_path}")
            continue

        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        refined_list = []
        seen_problems = set()  # Problem deduplication
        prefix = "found_error" if "found_error" in file_name else "solution"
        count = 1

        for item in data:
            # 1. Extract raw 'question' dictionary content
            raw_question = item.get("question", {})
            problem_text = raw_question.get("problem", "").strip()

            # 2. Problem deduplication filter
            if not problem_text or problem_text in seen_problems:
                continue
            seen_problems.add(problem_text)

            # 3. Construct the new flattened structure
            # Directly extract internal fields from 'question' to the top level, excluding 'score'
            new_item = {
                "id": f"{prefix}_{count}",
                "problem": problem_text,
                "ground_truth_solution": raw_question.get("ground_truth_solution"),
                "ground_truth_answer": raw_question.get("ground_truth_answer"),
                "pre_generated_steps": raw_question.get("pre_generated_steps"),
                "pre_generated_answer": raw_question.get("pre_generated_answer"),
                "label_steps": []
            }

            # 4. Process 'label_steps': Remove duplicates and redundancies
            seen_step_texts = set()
            raw_steps = item.get("label", {}).get("steps", [])

            for step in raw_steps:
                for comp in step.get("completions", []):
                    step_content = comp.get("text", "").strip()

                    # Ensure step text is not repeated and not empty
                    if step_content and step_content not in seen_step_texts:
                        step_data = {
                            "text": step_content,
                            "rating": comp.get("rating")
                        }
                        new_item["label_steps"].append(step_data)
                        seen_step_texts.add(step_content)

            refined_list.append(new_item)
            count += 1

        # Save to dataset3
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(refined_list, f, ensure_ascii=False, indent=4)

        print(f"File processed successfully: {file_name}")
        print(f" - Original records: {len(data)}")
        print(f" - Final valid: {len(refined_list)} (Duplicates and redundant fields removed)")
        print("-" * 60)

    # Terminal summary output
    print("\n[ Final Statistics Report ]")
    print("-" * 45)
    print(f"{'Filename':<25} | {'Final Count':<10}")
    print("-" * 45)
    total_count = 0
    for f_name in files_to_process:
        out_p = os.path.join(output_dir, f_name)
        if os.path.exists(out_p):
            with open(out_p, 'r', encoding='utf-8') as f:
                final_data = json.load(f)
                print(f"{f_name:<25} | {len(final_data):<10}")
                total_count += len(final_data)
    print("-" * 45)
    print(f"Total valid data items: {total_count}\n")


if __name__ == "__main__":
    refine_prm_data_v2()