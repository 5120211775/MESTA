import json
import os


def process_files(input_files):
    # Initialize containers for four categories
    categories = {
        "found_error": [],
        "solution": [],
        "bad_problem": [],
        "give_up": []
    }

    # Counters for generating IDs
    counters = {key: 1 for key in categories.keys()}

    # Check if input files exist
    valid_files = [f for f in input_files if os.path.exists(f)]
    if not valid_files:
        print("Error: Input files phase2_train.jsonl or phase2_test.jsonl not found.")
        return

    print("=" * 50)
    print(f"Starting to process files: {valid_files}")
    print("=" * 50)

    for file_path in valid_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue

                try:
                    raw_data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Extract finish reason
                finish_reason = raw_data.get("label", {}).get("finish_reason")
                if finish_reason not in categories:
                    continue

                # Build the cleaned data item
                cleaned_item = {
                    "id": f"{finish_reason}_{counters[finish_reason]}",
                    "question": raw_data.get("question", {}),
                    "label": {
                        "steps": [],
                        "finish_reason": finish_reason
                    }
                }

                # Process steps and remove unnecessary fields
                raw_steps = raw_data.get("label", {}).get("steps", [])
                for step in raw_steps:
                    cleaned_step = {
                        "completions": [],
                        "human_completion": step.get("human_completion"),
                        "chosen_completion": step.get("chosen_completion")
                    }

                    for comp in step.get("completions", []):
                        cleaned_comp = {
                            "text": comp.get("text"),
                            "rating": comp.get("rating"),
                            "flagged": comp.get("flagged")
                        }
                        cleaned_step["completions"].append(cleaned_comp)

                    cleaned_item["label"]["steps"].append(cleaned_step)

                categories[finish_reason].append(cleaned_item)
                counters[finish_reason] += 1

    # Output files and print statistical results
    print("\n[ Processing Completed - Statistics ]")
    print("-" * 40)
    print(f"{'Category Name':<15} | {'Count':<10} | {'Output Filename'}")
    print("-" * 40)

    for reason, data_list in categories.items():
        output_filename = f"{reason}_dataset.json"
        count = len(data_list)

        # Write to file
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(data_list, f, ensure_ascii=False, indent=4)

        # Display in terminal
        print(f"{reason:<15} | {count:<10} | {output_filename}")

    print("-" * 40)
    print(f"Total processed items: {sum(len(v) for v in categories.values())}\n")


if __name__ == "__main__":
    # Specify input files
    files_to_process = ["phase2_train.jsonl", "phase2_test.jsonl"]
    process_files(files_to_process)