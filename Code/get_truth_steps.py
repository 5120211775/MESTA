import json
import os
import time
import asyncio
import aiohttp
from openai import AsyncOpenAI  # Requires async client
from typing import List, Dict

# ================= CONFIGURATION =================
# 1. Enter your SiliconFlow API Key
API_KEY = "...."

# 2. Base URL
BASE_URL = "https://api.siliconflow.cn/v1"
MODEL_NAME = "deepseek-ai/DeepSeek-V3"



# 3. File Paths
INPUT_DIR = "dataset3"
OUTPUT_DIR = "dataset4"
FILES_TO_PROCESS = ["found_error_dataset.json", "solution_dataset.json"]

# 4. [High-Speed Concurrency Config]
# BATCH_SIZE: Keep unchanged
BATCH_SIZE = 5
# MAX_CONCURRENT_REQUESTS: Number of simultaneous requests
# Recommended 10-30. If you see 429 Too Many Requests, decrease this number.
MAX_CONCURRENT_REQUESTS = 3
# =================================================

# Initialize Async Client
client = AsyncOpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
)


# === Basic Utility Functions ===

def load_existing_data(file_path: str) -> List[Dict]:
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if not content: return []
            return json.loads(content)
    except json.JSONDecodeError:
        return []


def save_checkpoint(file_path: str, data: List[Dict]):
    """Standard save function. IO is fast compared to network requests; no need for async."""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def extract_json_from_text(text: str):
    start_list = text.find('[')
    end_list = text.rfind(']')
    if start_list != -1 and end_list != -1:
        return text[start_list:end_list + 1]

    start_obj = text.find('{')
    end_obj = text.rfind('}')
    if start_obj != -1 and end_obj != -1:
        return text[start_obj:end_obj + 1]
    return text


def get_pre_generated_step_count(item: Dict) -> int:
    steps = item.get("pre_generated_steps", [])
    if isinstance(steps, list):
        return len(steps)
    return 5


async def test_api_connection():
    print("Testing API connection...")
    try:
        await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1
        )
        print("API Connection Successful!")
        return True
    except Exception as e:
        print(f"API Connection Failed: {e}")
        return False


# === Core Processing Logic (Async) ===

async def process_batch_task_async(batch_items: List[Dict], semaphore: asyncio.Semaphore, retry_count=3):
    """
    Process a single batch asynchronously, using a semaphore to limit concurrency.
    """
    async with semaphore:  # Limits number of simultaneous coroutines

        batch_input_data = []
        for item in batch_items:
            ref_count = get_pre_generated_step_count(item)
            target_min = max(2, ref_count - 2)
            target_max = ref_count + 3

            batch_input_data.append({
                "id": item.get("id"),
                "problem": item.get("problem"),
                "solution": item.get("ground_truth_solution"),
                "answer": item.get("ground_truth_answer"),
                "granularity_instruction": f"Split into approx {target_min} to {target_max} steps."
            })

        system_prompt = """
        You are a Logic Splitter for math solutions.
        Your goal is to split a BATCH of "Ground Truth Solutions" into logical steps.

        ### CRITICAL RULES (Apply to EACH item):

        1. **TARGET GRANULARITY**:
           - Follow the "granularity_instruction" provided for each item.
           - If a sentence says "A=B, so C=D, which implies E", split it into 3 steps.
           - Do NOT group independent premises (e.g., "x=2 and y=3" -> Split into two steps).
           - Find a balance. Split where a human would naturally pause to think.

        2. **MINIMAL EDITING ALLOWED**:
           - While you should prioritize using original substrings, **you ARE ALLOWED to add small connectives** (e.g., "Then", "We have", "Note that") to make split steps grammatically correct.
           - Do not rewrite the core logic or math, just ensure specific split steps stand alone.
           - Do not change the meaning.
           - **Minor Punctuation Adjustments**: You may remove trailing commas or leading conjunctions (like "and") if they are awkward at the start/end of a split step.

        3. **KEY ELEMENTS**:
           - Extract values, formulas, or key concepts.
           - **Variable Stripping**: If text is "x = 14", extract "14". If "3x", extract "3".
           - **Formulas**: If text is "x - 3y", extract "x - 3y" (keep structure).
           - **Text**: Text concepts like "integer", "units digit" are allowed.    

        4. **ENDING**:
           - The final step must conclude with the answer provided by the user.
           - It must contain the specific Ground Truth Answer value.

        5. **FORMAT**: 
           - You must output a valid JSON LIST of objects.
           - It can be simple like "The answer is 14" or "So X is 14".
           - It must contain the specific Ground Truth Answer value.
           - Each object must contain the original "id" and the "steps".
        """

        user_content = f"""
        Please process the following batch of {len(batch_items)} items.
        INPUT DATA:
        {json.dumps(batch_input_data, ensure_ascii=False, indent=2)}

        ### JSON Output Format Example:
        [
          {{ "id": "item_id_1", "steps": [ {{ "text": "...", "key_elements": [] }} ] }},
          {{ "id": "item_id_2", "steps": [...] }}
        ]
        """

        for attempt in range(retry_count):
            try:
                # Async API call
                response = await client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=0.1,
                    max_tokens=8192
                )

                raw_content = response.choices[0].message.content
                cleaned_json = extract_json_from_text(raw_content)
                parsed_data = json.loads(cleaned_json)

                if not isinstance(parsed_data, list):
                    if isinstance(parsed_data, dict):
                        parsed_data = [parsed_data]
                    else:
                        raise ValueError("Output is not a list")

                results_map = {res["id"]: res["steps"] for res in parsed_data if "id" in res and "steps" in res}

                final_results = []
                for item in batch_items:
                    original_id = item.get("id")
                    if original_id in results_map:
                        final_results.append({
                            "status": "success",
                            "id": original_id,
                            "ground_truth_steps": results_map[original_id]
                        })
                    else:
                        final_results.append({
                            "status": "failed",
                            "id": original_id,
                            "error": "Missing from batch response"
                        })
                return final_results

            except Exception as e:
                err_str = str(e)
                if "429" in err_str:  # Rate Limit
                    wait_time = 5 * (attempt + 1)
                    # print(f"429 Rate Limit, sleeping {wait_time}s...")
                    await asyncio.sleep(wait_time)  # Async sleep, doesn't block other tasks
                else:
                    # print(f"Error: {e}, retrying...")
                    await asyncio.sleep(1)

        return [{"status": "failed", "id": item["id"], "error": "Batch failed"} for item in batch_items]


# === Main Program (Async) ===

async def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    if not await test_api_connection():
        return

    print(f"Starting AsyncIO High-Speed Version | Model: {MODEL_NAME}")
    print(f"Batch Size: {BATCH_SIZE} | Concurrent Requests: {MAX_CONCURRENT_REQUESTS}")
    print(f"Theoretical Instant Throughput: {BATCH_SIZE * MAX_CONCURRENT_REQUESTS} items")
    print("=" * 60)

    total_stats = {"processed": 0, "skipped": 0, "failed": 0}

    # Create semaphore to control concurrent requests and prevent overloading the API
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    for file_name in FILES_TO_PROCESS:
        input_path = os.path.join(INPUT_DIR, file_name)
        # Keep filename consistent for seamless progress resumption
        output_path = os.path.join(OUTPUT_DIR, file_name.replace(".json", "_balanced.json"))

        if not os.path.exists(input_path):
            continue

        with open(input_path, 'r', encoding='utf-8') as f:
            input_data = json.load(f)

        current_results = load_existing_data(output_path)
        processed_ids = {item.get("id") for item in current_results}

        pending_items = [item for item in input_data if item.get("id") not in processed_ids]
        total_stats["skipped"] += (len(input_data) - len(pending_items))

        print(f"File: {file_name}")
        print(f"  - Total: {len(input_data)} | Completed: {len(processed_ids)} | Pending: {len(pending_items)}")

        if not pending_items:
            continue

        # Create Batches
        batches = [pending_items[i:i + BATCH_SIZE] for i in range(0, len(pending_items), BATCH_SIZE)]
        print(f"  > Grouped into {len(batches)} batches, starting async processing...")

        # Create task list
        tasks = []
        for batch in batches:
            task = asyncio.create_task(process_batch_task_async(batch, semaphore))
            tasks.append(task)

        # Use asyncio.as_completed to get results in real-time
        completed_count = 0

        # Batch save counter
        save_counter = 0

        for coro in asyncio.as_completed(tasks):
            batch_results = await coro

            # Process results and save
            has_new_data = False
            for res in batch_results:
                if res["status"] == "success":
                    new_entry = {
                        "id": res["id"],
                        "ground_truth_steps": res["ground_truth_steps"]
                    }
                    current_results.append(new_entry)
                    total_stats["processed"] += 1
                    has_new_data = True
                else:
                    total_stats["failed"] += 1

            # Save after each batch (for efficiency, save every 5 batches)
            if has_new_data:
                save_counter += 1
                # Save to disk every 5 batches to reduce IO overhead
                if save_counter % 5 == 0:
                    save_checkpoint(output_path, current_results)

            completed_count += 1

            # Print simple progress
            success_in_batch = sum(1 for r in batch_results if r["status"] == "success")
            print(
                f"    [{completed_count}/{len(batches)}] Done. Batch success: {success_in_batch}/{len(batch_results)}")

        # Ensure final data is saved after loop ends
        save_checkpoint(output_path, current_results)
        print("-" * 40)

    print("\nFinal Statistics:")
    print(f"Success: {total_stats['processed']}")
    print(f"Skipped: {total_stats['skipped']}")
    print(f"Failed: {total_stats['failed']}")


if __name__ == "__main__":
    asyncio.run(main())