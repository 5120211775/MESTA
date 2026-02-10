# MESTA

This is the official repository for paper "[A Comprehensive Evaluation Framework for Mechanistic Reasoning in LLMs](https://openreview.net/forum?id=dQBtFsQHgm&referrer=%5BAuthor%20Console%5D(%2Fgroup%3Fid%3DKDD.org%2F2026%2FResearch_Track_Cycle_2%2FAuthors%23your-submissions))". Our work shifts the evaluation paradigm from **Outcome-oriented** to **traceable verification** of reasoning paths, specifically addressing the risk of "False Positives" where models achieve correct answers through flawed logic.

At the core of our framework is **MESTA** (Mechanism Evaluation via Semantic Trajectory Alignment). It projects model-generated reasoning steps and expert-validated canonical causal chains into a high-dimensional semantic space to quantify logical flow integrity and identify deep-seated flaws like **causal inversion** and **mechanism stagnation**.

------

## 📊 Data

We utilize the PRM800K dataset as our primary evaluation source, which includes fine-grained expert annotations for each intermediate reasoning step. To make this data processable by the MESTA algorithm, we perform a structured preprocessing workflow:

- **Semantic Decomposition:** Raw solution texts are parsed into atomic, logically independent steps $\{v_1, ..., v_n\}$ using DeepSeek-V3.
- **Mechanism Extraction:** Core domain elements $\{E_1, ..., E_n\}$ (e.g., physical constants or logical constraints) are identified for each step.
- **Evaluation Subsets:**
	- **Solution Dataset (N=8264):** Contains error-free inference samples to validate metric stability.
	- **Abnormal Dataset (N=10,214):** Contains samples with at least one logical error (-1 label) to test sensitivity to mechanistic flaws.

The processed data is formatted as standard casual chains $C_{std} = \{(v_i, E_i)\}_{i=1}^N$.

```
 {
        "id": "solution_341",
        "problem": "Without using a calculator, find the largest prime factor of $15^4+2\\times15^2+1-14^4$.",
        "ground_truth_solution": "Using the difference of squares factorization, we have  \\begin{align*}\n15^4+2\\times15^2+1-14^4&=(15^2+1)^2-(14^2)^2 \\\\\n&=(15^2+1-14^2)(15^2+1+14^2)\\\\\n&=(15^2-14^2+1)(422)\\\\\n&=((15-14)(15+14)+1)(2\\cdot 211)\\\\\n&=30\\cdot2\\cdot211.\n\\end{align*}Since $211$ is a prime and is larger than the other factor, we see that $\\boxed{211}$ is the largest prime factor.",
         "ground_truth_steps": [
            {
                "text": "Using the difference of squares factorization, we have 15^4+2×15^2+1-14^4 = (15^2+1)^2-(14^2)^2.",
                "key_elements": [
                    "difference of squares",
                    "15^4",
                    "2×15^2",
                    "1",
                    "14^4",
                    "(15^2+1)^2",
                    "(14^2)^2"
                ]
            },
            {
                "text": "Then, (15^2+1)^2-(14^2)^2 = (15^2+1-14^2)(15^2+1+14^2).",
                "key_elements": [
                    "15^2+1-14^2",
                    "15^2+1+14^2"
                ]
            },
            {
                "text": "We have (15^2+1-14^2)(15^2+1+14^2) = (15^2-14^2+1)(422).",
                "key_elements": [
                    "15^2-14^2+1",
                    "422"
                ]
            },
            {
                "text": "Note that 15^2-14^2+1 = ((15-14)(15+14)+1).",
                "key_elements": [
                    "15-14",
                    "15+14"
                ]
            },
            {
                "text": "Then, ((15-14)(15+14)+1) = (1×29+1) = 30.",
                "key_elements": [
                    "1",
                    "29",
                    "30"
                ]
            },
            {
                "text": "So, the expression becomes 30×2×211.",
                "key_elements": [
                    "30",
                    "2",
                    "211"
                ]
            },
            {
                "text": "Since 211 is a prime and is larger than the other factor, we see that 211 is the largest prime factor.",
                "key_elements": [
                    "211",
                    "prime",
                    "largest prime factor"
                ]
            },
            {
                "text": "The answer is 211.",
                "key_elements": [
                    "211"
                ]
            }
        ],
        "ground_truth_answer": "211",
        "pre_generated_steps": [
            "I notice that the expression has a familiar form: it is a difference of two squares, since $15^4+2\\times15^2+1=(15^2+1)^2$ and $14^4=(14^2)^2$.",
            "Using the identity $a^2-b^2=(a+b)(a-b)$, I can factor the expression as $(15^2+1+14^2)(15^2+1-14^2)$.",
            "Now I need to find the largest prime factor of these two factors.",
            "The first factor, $15^2+1+14^2$, is equal to 225+1+196, which is 422. I can divide this by 2 to get 211, which is a prime number.",
            "The second factor, $15^2+1-14^2$, is equal to 225+1-196, which is 30. I can divide this by 2, 3, and 5 to get 1, which is not a prime number.",
            "Therefore, the largest prime factor of the original expression is 211.\n\n# Answer\n\n211"
        ],
        "pre_generated_answer": "211",
        "label_steps": [
            {
                "text": "I notice that the expression has a familiar form: it is a difference of two squares, since $15^4+2\\times15^2+1=(15^2+1)^2$ and $14^4=(14^2)^2$.",
                "rating": 1
            },
            {
                "text": "Using the identity $a^2-b^2=(a+b)(a-b)$, I can factor the expression as $(15^2+1+14^2)(15^2+1-14^2)$.",
                "rating": 1
            },
            {
                "text": "Now I need to find the largest prime factor of these two factors.",
                "rating": 1
            },
            {
                "text": "The first factor, $15^2+1+14^2$, is equal to 225+1+196, which is 422. I can divide this by 2 to get 211, which is a prime number.",
                "rating": 1
            },
            {
                "text": "The second factor, $15^2+1-14^2$, is equal to 225+1-196, which is 30. I can divide this by 2, 3, and 5 to get 1, which is not a prime number.",
                "rating": 1
            },
            {
                "text": "Therefore, the largest prime factor of the original expression is 211.\n\n# Answer\n\n211",
                "rating": 1
            }
        ]
    }
```



------

## ⚖️ Evaluation

Our evaluation framework adopts a vertically progressive architecture across three layers:

1. **Outcome Layer:** Measures `Result Correctness` ($S_{res}$) via hybrid rule-semantic matching.
2. **Process Layer:** Measures `Steps Completeness` ($S_{step}$) using a modified semantic LCS algorithm.
3. **Mechanism Layer:** The core layer utilizing MESTA to calculate `Causal Logical Rigorousness` ($S_{causal}$) and `Key Elements Identification` ($S_{key}$).

> [!TIP] You can refer to the **`Code`** folder for the evaluation code and the prompt templates we use in this work.