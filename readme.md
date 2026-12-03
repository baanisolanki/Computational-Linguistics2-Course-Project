to run:
python3 -m venv .venv
source .venv/bin/activate
pip install nltk scikit-learn numpy
python3 -c "import nltk; nltk.download(['punkt', 'punkt_tab', 'averaged_perceptron_tagger_eng', 'wordnet', 'opinion_lexicon'])"
python3 test_components.py
python3 run_mid_evaluation.py

we run the full project in full_project folder:
python3 -m venv .venv
source .venv/bin/activate
pip install nltk scikit-learn numpy
python3 -c "import nltk; nltk.download(['punkt', 'punkt_tab', 'averaged_perceptron_tagger_eng', 'wordnet', 'opinion_lexicon', 'names'])"
python3 main.py

Dataset Curation & Linguistic Preprocessing (preprocess.py)
This is basically the first step of the entire pipeline. We preprocess the reviews by splitting them into sentences and words, performing Penn Treebank POS tagging, and lemmatizing them using WordNet (with POS guidance). We also keep track of clause boundaries within sentences using clause_id, since negation and other sentiment shifters should not affect words across different clauses. Additionally, third-person pronouns (PRP, PRP$) are identified and stored as part of the token information for further linguistic analysis.

Model M0 — Surface Bag-of-Words Baseline (features.py)
M0 is our basic baseline model. It uses unigram (UNI_<lemma>) and adjacent bigram (BI_<lemma1>_<lemma2>) frequency counts to represent each review. Basically, it looks at which words and word combinations occur and how frequently they appear, without taking their actual sentiment or linguistic context into account.

Model M1 — Prior Polarity Lexicon Semantics (lexicon_semantics.py)
M1 adds actual sentiment information to the features extracted in M0. We use the Hu & Liu Opinion Lexicon to assign prior polarity values to words (+1.0 for positive words and -1.0 for negative words). There is also a surface-word fallback for cases where words ending in -ing or -ed are lemmatized as verbs and might otherwise be missed during lexicon lookup.

Instead of simply counting positive and negative words, we calculate length-normalized document density features. This helps account for differences in review lengths and gives us a better idea of how much sentiment is present in a review.

Model M2 — Compositional Semantic Shifters (compositional_rules.py & config.py)
M2 builds on M1 by trying to capture some of the context in which opinion words are used. Just identifying a positive or negative word is not always enough, since its polarity can change depending on the words around it.

We implement three types of compositional shifters:
Intensifiers and downtoners: Words like "very" and "slightly" increase or decrease the polarity of the next opinion word within a 3-token window.
Negation: Words like "not", "never", and "hardly" shift the polarity of opinion words within the same clause and a 6-token window. We use an additive negation shift (NEGATION_SHIFT = 1.5) instead of simply flipping the polarity.
Irrealis modals: Words like "would", "could", and "might" dampen the polarity of opinion words that fall within their scope, using IRREALIS_FACTOR = 0.35.

The main idea here is to make the sentiment features a little more context-aware, rather than treating every opinion word independently.

Discourse Connective Taxonomy & Statistical/Rule-Based Classifiers (connectives.py, logistic_regression_model.py, naive_bayes_model.py, socal.py)
We also include an explicit discourse connective taxonomy based on RST-style rhetorical relations. The connectives are grouped into categories like Cause, Result, Contrast, Concession, Condition, Temporal, and Addition. This gives us a way to categorise discourse markers according to the kind of relationship they express.

For the classification part, we evaluate three different approaches:
L2-Regularized Logistic Regression: A statistical classifier trained on the extracted feature dictionaries.
Multinomial Naive Bayes: Another statistical classifier, which is evaluated using the same M0, M1, and M2 feature sets.
SO-CAL: A rule-based sentiment scorer that uses lexicon polarity, clause-bounded negation, and intensifier/downtoner adjustments to calculate the overall sentiment of a review.

Finally, we compare the different models across the train, validation, and test splits using metrics like accuracy, precision, recall, and F1-score. This lets us see whether adding linguistic information and compositional features actually improves sentiment classification, instead of just assuming that more features will give us better results.

Updates made for the final submission:

Updated Feature Pipeline for M0 to M4 (features.py)
Updated the earlier feature extraction code to support all five models (M0 to M4) in one pipeline. Earlier, it only handled M0 (Bag-of-Words), M1 (lexicon features), and M2 (compositional shifters). Now it also includes M3 (anaphora and entity salience) and M4 (RST discourse features).

Model M3 — Pronominal Anaphora Resolution and Entity Salience (anaphora_salience.py)
In movie reviews, people often use pronouns like "he", "she", "it", and "they" instead of repeating the names of actors, directors, or the movie itself. M3 tries to handle this by identifying noun phrases using NLTK's RegexpParser and a simple CFG rule. It then tries to resolve third-person pronouns by looking at the previous two sentences and checking gender and number agreement. It also uses gendered noun lists, NLTK's names corpus, and some basic Binding Theory rules. Dummy uses of "it", like "it is obvious that", are ignored.
After resolving the pronouns, the model identifies the most frequently mentioned entities in the review. These are treated as the main topics of the review. Opinion words in clauses referring to these entities are given more importance, and normalized entity salience features are extracted.

Model M4 — Rule-Based RST Discourse Segmentation and Weighting (rst_discourse.py)
M4 builds on M3 by considering that not all parts of a sentence contribute equally to the overall sentiment of a review. For example, in a sentence like "The acting was good, but the story was terrible", the two clauses express different opinions.
To handle this, sentences are split into smaller units called Elementary Discourse Units (EDUs), using discourse connectives and punctuation. We consider relations like Concession, Contrast, Result, Cause, and Condition. POS tags are also used to handle cases where the same word can have different meanings depending on the context. For example, "while watching the movie" is different from "while the acting was good".
Following Rhetorical Structure Theory (RST), the main claims and contrast/result clauses are treated as Nuclei and get a higher weight of 1.5. Conceded and conditional clauses are treated as Satellites and get a lower weight of 0.5.

Full M0–M4 Model Evaluation (evaluate_models.py)
This script runs the complete evaluation for all five models across the training, validation, and test sets. It extracts the features for each review in a single pass, trains and evaluates both L2-Regularized Logistic Regression and Multinomial Naive Bayes, and compares the original SO-CAL scorer (M2) with the discourse-weighted SO-CAL scorer (M4).
The final evaluation metrics and confusion matrices are saved as CSV files.

Hard Contrastive Subset and Ablation Study (hard_subset_ablation.py)
Since basic Bag-of-Words already performs well on simple reviews where the sentiment is mostly the same throughout, we wanted to test how the models perform on more difficult reviews.
For this, the script selects 60 reviews from the test set that contain a high number of contrastive and concessive connectives, pronouns, and clauses with both positive and negative sentiment.
It also runs an ablation study on M4, where we remove one feature group at a time (RST, anaphora, shifters, lexicon, and BoW) to see how much each component contributes to the model's performance.

Statistical Significance Tests and 5-Fold Cross-Validation (statistical_tests_cv.py)
This script checks whether the improvements made by our models are actually reliable and not just limited to one particular test split of 200 reviews.
It runs 5-fold stratified cross-validation on all 2,000 movie reviews for models M0 to M4. It also uses McNemar's test and paired bootstrap resampling (with 1,000 resamples) to check whether the differences between the baseline and discourse-aware models are statistically significant.

Feature Weight Inspection and Error Analysis (error_analysis.py)
This script looks at the learned weights of the linguistic features and the most important positive and negative words in the M4 Logistic Regression model.
It also finds examples from the test set where M4 corrected mistakes made by the M0 and M2 baseline models. Along with these, it collects the remaining false positive and false negative predictions. All these examples are written into error_analysis_report.md for further analysis.

Main Project Runner (main.py)
This is the main file that runs the entire project from start to finish. It runs the component sanity tests, trains and evaluates all five models (M0 to M4), performs the hard-subset and ablation experiments, runs the statistical significance tests and 5-fold cross-validation, and finally performs the qualitative error analysis.