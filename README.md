NASA EVA Command-Action Dataset

This repository contains a comprehensive dataset of 20,000+ dialogue lines from 7 major Apollo missions (11, 12, 13, 14, 15, 16, 17), classified into structured Command-Action pairs for training AI models.

Dataset Structure 

The data is organized by semantic classification category, stored as individual JSONL files directly in the Data folder:

- navigation_commands.jsonl: Commands related to movement, heading, or traversing (e.g., "Go to Station 2", "Yaw 180").
- system_commands.jsonl: Technical commands for vehicle/suit configuration (e.g., "Switch to Omni C", "Open valve").
- verification_checks.jsonl: Status checks and readouts (e.g., "Check O2 pressure", "Confirm latch locked").
- observation_reports.jsonl: Scientific observations (e.g., "I see a vesicular rock", "Looks like basalt").
- coordination_events.jsonl: Workflow management (e.g., "Mark", "Stand by", "Copy").
- chatter_logs.jsonl: General conversation and non-actionable dialogue.

How the labels were made

Each line was labelled by rule-based regular expressions (DataRetrievalSRC/extract_commands.py), not by people. A line goes to the first category whose keywords it contains, and to Chatter if it matches none. Every score below therefore measures agreement with those rules, not with human judgement.

The original regex strings were lost before the first commit. The current ones were reconstructed from the surviving code and fitted to the labels in Data/. They reproduce all 20,360 labels, but the original wording may have differed.

Models

- DecisionTree/: a random forest on TF-IDF features. train_model.py is the baseline; train_enhanced.py adds bigrams and extra stop words.
- SimpleNeuralNetwork/: a small feed-forward network (768 -> 512 -> 256 -> 6) on frozen DistilBERT embeddings. Run generate_embeddings.py, then train.py.
- Transformer/: DistilBERT fine-tuned for classification, with the embeddings and first four layers frozen.

Run each script from its own src/ folder.

De-duplication

About 22% of the non-empty rows share their text with another row (radio calls such as "Roger." repeat constantly). The original random 80/20 split ignored this, so about 21% of test rows also appeared in the training set. All three pipelines now keep one row per text before splitting, comparing lowercased words and ignoring punctuation. This takes 20,199 non-empty rows down to 16,318.

If a text ever carries conflicting labels, all of its rows are dropped: the labels come from rules applied to the text, so a conflict means a labelling error. The current data has no such conflicts.

Results

Random forest, re-run before and after the fix in the same environment (seed 42):

| Model | Split | Test rows | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| Baseline | original | 4,040 | 85.9% | 79.8% |
| Baseline | de-duplicated | 3,264 | 89.2% | 80.4% |
| Enhanced | original | 4,040 | 83.6% | 74.4% |
| Enhanced | de-duplicated | 3,264 | 83.6% | 74.5% |
| Baseline without class weights (best in tuning) | original | 4,040 | 93.1% | 84.0% |
| Baseline without class weights (best in tuning) | de-duplicated | 3,264 | 91.9% | 82.3% |

The two splits have different test sets, so these rows are not a like-for-like measure of the leak. Over ten other split seeds, mean macro F1 was 79.6% before and 79.5% after for the baseline, 73.9% both times for the enhanced model, and 83.9% before and 82.0% after for the baseline without class weights.

The published DistilBERT score (97.9% macro F1, 99.1% accuracy) predates the de-duplication fix. The neural network's saved results do too. Neither model has been retrained since, and the DistilBERT run also picked its best epoch on the test set, so treat its score as optimistic. Everything under results/ and Transformer/NewResults/ comes from the original split, as do the tuning and comparison figures hard-coded in the visualize.py scripts. Retrain a model before running its visualize script, because the test split has changed.
