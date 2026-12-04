# Making Memory Count: Combining Real and Generated Replay Against Catastrophic Forgetting

**Research Project – CaRINE**

| Project Information | Details |
|---|---|
| **Student** | Sebenemaryam Ashebir Asnake |
| **Institution** | Ashesi University |
| **Programme** | Management Information Systems (MIS) |
| **Course** | SOAN326 – CaRINE Research Project |
| **Supervisor** | Dr. Albert Dede |
| **Submission Date** | December 11, 2026 |
| **Research Area** | Continual Learning and Artificial Intelligence |

---

## 1. Project Overview

Continual learning allows machine learning models to learn new information over time without completely losing previously acquired knowledge. However, when a model learns new tasks sequentially, it may forget information learned from earlier tasks. This problem is known as **catastrophic forgetting**.

One approach to reducing catastrophic forgetting is **experience replay**, where previously learned examples are stored and reused during training. Real replay stores actual training examples, while generative replay uses a generator to produce synthetic examples resembling previously learned data.

This project investigates whether combining stored real examples with generated examples can reduce catastrophic forgetting in text classification under a fixed memory budget.

The research focuses on the following question:

> Under a fixed memory budget, can an adaptive mix of stored real and generated replay samples reduce catastrophic forgetting in text classification better than fixed mixes?

The project uses the Banking77 dataset and compares different replay strategies, including fine-tuning, real-only replay, generative replay, fixed real/generated combinations and adaptive replay.

## 2. Research Objectives

The main objectives of the project are to:

1. Examine the effect of catastrophic forgetting in class-incremental text classification.
2. Establish baseline performance using fine-tuning and real-only replay.
3. Investigate the effectiveness of generative replay using a conditional Variational Autoencoder (VAE).
4. Compare fixed combinations of real and generated replay under equal memory budgets.
5. Investigate whether an adaptive controller can improve the allocation of real and generated replay samples.
6. Validate promising experimental configurations using fresh random seeds.

## 3. Dataset and Experimental Setup

### Dataset

The project uses **Banking77**, a publicly available text classification dataset introduced by Casanueva et al. (2020).

The dataset contains customer-service queries belonging to 77 different intent categories.

| Dataset property | Description |
|---|---|
| Training examples | 10,003 |
| Testing examples | 3,080 |
| Number of classes | 77 |
| Number of tasks | 7 |
| Classes per task | 11 |

The experiments use a class-incremental learning setting. The model learns seven tasks sequentially, with 11 new classes introduced in each task. At test time, the model is not given the task identity.

### Model Architecture

The experimental pipeline consists of three main components:

- **Text encoder:** `all-MiniLM-L6-v2`, a pretrained sentence-transformer used to convert text into 384-dimensional embeddings. Its parameters remain frozen throughout the experiments.
- **Classifier:** A small Multi-Layer Perceptron (MLP) trained on the sentence embeddings.
- **Generator:** A conditional Variational Autoencoder (VAE) that learns to generate synthetic sentence embeddings based on class labels.

Using frozen embeddings reduces computational requirements and allows the experiments to focus on the replay strategies rather than repeatedly training a large language model.

### Evaluation Metrics

Two main metrics are used:

- **Final average accuracy:** Measures the model's classification performance across the learned tasks. Higher values indicate better performance.
- **Average forgetting:** Measures how much performance on previously learned tasks decreases after learning subsequent tasks. Lower values indicate less forgetting.

The experiments also consider memory budgets, which represent the number of stored sentence-vector equivalents available for replay. They do not represent the computer's RAM usage.

## 4. Experimental Design

The research was conducted in three main experimental rounds. Each round built on the previous one.

### Experiment 1: Baseline and Replay Strategy Comparison

The first experiment established the baseline performance of different continual learning approaches.

The following methods were compared:

| Method | Description |
|---|---|
| Fine-tuning | The model learns each new task without replaying previous examples. |
| Real-only replay | Previously stored real examples are mixed with new training data. |
| Generative replay | A trained VAE generates synthetic embeddings from previously learned classes. |
| Fixed real/generated replay | Stored real examples and generated examples are combined under a fixed memory budget. |
| Adaptive replay | A controller adjusts the proportion of real and generated examples used in replay batches. |
| Joint training | The model is trained on all available training data together. This serves as an upper-bound reference rather than a continual learning method. |

The baseline experiments used five different class orders to reduce dependence on a single experimental run.

Real-only replay was tested with memory budgets of 77, 385 and 770. Generative replay was also investigated using different generator sizes.

The first experiment established the performance differences between replay methods and provided a foundation for the subsequent experiments.

### Experiment 2: Replay Configuration Comparison

The second experiment explored different ways of improving the combination of real and generated replay.

It consisted of five experimental groups:

| Group | Investigation | Purpose |
|---|---|---|
| A – Budget Sweep | Compared memory budgets of 150, 230 and 385 using different real/generated allocations. | Investigated how the memory budget and replay composition affect performance. |
| B – Improved Generator | Tested an improved generator configuration, including changes to its training settings. | Investigated whether better generated samples could improve replay performance. |
| C – Increased Generated Replay | Used three times more generated replay per batch. | Examined whether increasing the amount of generated replay could improve learning. |
| D – Decoupled Replay Allocation | Separated the replay-batch proportion from the real/generated memory allocation. | Investigated whether the best replay-batch composition differs from the stored memory composition. |
| E – Class Prioritisation | Prioritised real examples for classes that the generator reproduced less effectively. | Investigated whether selective use of real examples could improve replay quality. |

These experiments used three random seeds (0, 1 and 2).

The results were compared at equivalent memory budgets. Improvements were assessed against the best single replay method at the same budget, with comparisons paired by seed.

The second round was exploratory. Differences within the variation across runs were not treated as reliable improvements. Promising configurations were considered for further validation using fresh seeds.

### Experiment 3: Fresh-Seed Validation

The third experiment focused on validating the promising **90% real and 10% generated replay configuration (90/10)** identified during the earlier experiments.

The purpose was to investigate whether this combination could outperform the best single replay method under the same memory budget.

The experiment used:

- **10 fresh random seeds:** Seeds 10–19.
- **Memory budgets:** 150, 230 and 385.
- **Primary configuration:** 90% real and 10% generated memory allocation.
- **Comparison:** The 90/10 configuration against the best single replay method at the corresponding budget.

The evaluation used paired comparisons across seeds, an exact sign-flip test and bootstrap 95% confidence intervals.

This round was designed to provide a stronger assessment of whether the promising configuration from the earlier experiments offered a consistent improvement.

## 5. Key Findings and Research Insights

The experiments provided several insights into the use of real and generated replay for continual learning.

- Fine-tuning without replay demonstrated the challenge of catastrophic forgetting.
- Real replay generally provided stronger protection against forgetting as the available memory budget increased.
- Generative replay provided an alternative to storing actual training examples, although its effectiveness depended on the generator configuration.
- Combining real and generated replay did not automatically produce better results. The proportion of each type of replay and the available memory budget mattered.
- The adaptive controller did not consistently outperform its corresponding fixed replay configuration. This showed that introducing an adaptive mechanism does not necessarily guarantee improved performance.
- The 90/10 configuration was selected for further investigation through fresh-seed validation.

Overall, the findings highlight the importance of evaluating replay strategies under equal memory constraints rather than assuming that combining different replay methods will always lead to better performance.

*Note: Detailed numerical results and statistical conclusions should be reported using the generated experiment reports. The uploaded project archives currently contain placeholder `results` folders rather than the generated result tables and plots.*

## 6. Repository Structure

The repository contains the experiment notebooks and three project archives corresponding to the three experimental rounds.

```text
carine-continual-learning/
│
├── README.md
├── AI_Usage_Declaration.docx
│
├── experiment_1_baseline.ipynb
├── experiment_2_replay_configuration_comparison.ipynb
├── experiment_3_fresh_seed_validation.ipynb
│
├── cl_replay_project_round1.zip
├── cl_replay_project_round2.zip
├── cl_replay_project_round3.zip
│
├── cl_replay_results_round2.zip
└── cl_replay_results_round3.zip
```

Each ZIP archive contains the corresponding project files, including:

```text
cl_replay_project/
│
├── config.py
├── README.md
├── requirements.txt
│
├── data/
│
├── results/
│
└── src/
    ├── common.py
    ├── controller.py
    ├── generator.py
    ├── prepare_data.py
    ├── run_baselines.py
    ├── run_generative.py
    ├── run_mix.py
    ├── run_adaptive.py
    └── ...
```

The source files differ slightly between rounds because new experimental scripts were added as the project developed.

The notebooks document the execution of the corresponding experimental stages, while the ZIP archives preserve the project code and configuration files.

## 7. Tools and Technologies

The project used the following tools and technologies:

| Tool / Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Experiment execution |
| Banking77 | Text classification dataset |
| Sentence Transformers | Generating sentence embeddings |
| all-MiniLM-L6-v2 | Pretrained text encoder |
| PyTorch | Neural network and VAE implementation |
| Scikit-learn | Machine learning utilities and evaluation |
| Pandas | Data processing and results analysis |
| NumPy | Numerical operations |
| Matplotlib | Results visualisation |
| GitHub | Source code and experiment documentation |

## 8. Running the Experiments

The experiments were developed to run in Google Colab using a CPU runtime.

### Step 1: Set Up the Environment

1. Open [Google Colab](https://colab.research.google.com/).
2. Create a new notebook.
3. Upload and extract the relevant project ZIP archive.
4. Open the extracted project directory.

### Step 2: Install Dependencies

```python
!pip install -q sentence-transformers pandas scikit-learn
```

### Step 3: Prepare the Dataset

```python
!python src/prepare_data.py
```

This prepares the Banking77 dataset and generates the sentence embeddings used in the experiments.

### Step 4: Run the Experiments

For the first experimental round:

```python
!python src/run_all.py
```

For the second experimental round:

```python
!python src/run_all2.py
```

For the third experimental round:

```python
!python src/run_all3.py
```

The experiment scripts also support report-only execution, allowing reports to be rebuilt from completed result files without rerunning the experiments.

For example:

```python
!python src/run_all3.py --report_only
```

Refer to the README inside each project archive for the specific configuration options and instructions for individual experiments.

## 9. Limitations

The project has several limitations:

1. **Embedding-based learning:** The classifier operates on frozen sentence embeddings rather than fine-tuning the full language model. Therefore, the findings are specific to this experimental setup.
2. **Synthetic data quality:** The effectiveness of generative replay depends on how well the VAE represents previously learned classes.
3. **Computational constraints:** The experiments were designed to run with limited computational resources, using a small classifier and generator.
4. **Dataset scope:** The experiments use Banking77, so the findings may not generalise to all text classification datasets or domains.
5. **Adaptive controller:** The controller's performance depends on its forgetting probes and adjustment rule. It did not consistently provide an advantage over fixed replay configurations.

## 10. Conclusion

This project investigated the use of real and generated replay to address catastrophic forgetting in continual text classification.

Through three experimental rounds, the research moved from establishing baseline performance to exploring different replay configurations and validating a promising real/generated combination using fresh random seeds.

The findings demonstrate that replay composition, memory constraints and generator quality are important considerations when designing continual learning systems. They also show that adaptive replay is not automatically better than fixed replay and that proposed improvements need to be tested carefully.

The project contributes an experimental comparison of real, generated and combined replay strategies under controlled memory budgets, providing insights into the opportunities and limitations of combining stored and synthetic experiences in continual learning.

---

## 11. References

Casanueva, I., Temcinas, T., Gerz, D., Henderson, M., and Vulic, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders*. Proceedings of the 2nd Workshop on NLP for Conversational AI.

Rebuffi, S.-A., Kolesnikov, A., Sperl, G., and Lampert, C. H. (2017). *iCaRL: Incremental Classifier and Representation Learning*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition.

---

**Project:** Making Memory Count: Combining Real and Generated Replay Against Catastrophic Forgetting  
**Institution:** Ashesi University  
**Course:** SOAN326 – CaRINE Research Project  
**Submission Date:** December 11, 2026
