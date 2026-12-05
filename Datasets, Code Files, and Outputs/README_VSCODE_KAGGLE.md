# Crisp vs Fuzzy Nutrition Recommendation Analysis

## What's included
- `nutrition_analysis.py`: complete pandas preprocessing, crisp IF-THEN model, Mamdani fuzzy inference model, comparisons, and plots.
- `requirements.txt`: required Python packages, including scikit-learn for the decision-tree diagrams.
- `outputs/`: generated cleaned data, model predictions, comparison tables, audit log, PNG charts, and scikit-learn decision-tree surrogate diagrams (plus text versions).
- `kaggle_notebook.ipynb`: notebook launcher for Kaggle.

## Run in VS Code (Windows)
1. Extract this ZIP into a folder.
2. Put the three original CSV files in the same folder as `nutrition_analysis.py` (or a subfolder).
3. Open that folder in VS Code.
4. Open Terminal → New Terminal.
5. Create/activate a virtual environment if desired:
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```
6. Install packages:
   ```powershell
   py -m pip install -r requirements.txt
   ```
7. Run:
   ```powershell
   py nutrition_analysis.py --data_dir . --output_dir outputs
   ```
8. Open the `outputs` folder for all CSVs, JSON audit information, and PNG charts.

## Run in Kaggle
1. Create a new Kaggle Notebook.
2. Add the three CSV files as notebook input data (or add the ZIP as a Kaggle Dataset).
3. Upload/add `nutrition_analysis.py` as an input file alongside the CSVs.
4. Open `kaggle_notebook.ipynb` or copy its cells into the notebook.
5. Run all cells. Outputs are written to `/kaggle/working/nutrition_outputs` and can be downloaded from the notebook Output panel.

## Method notes for the paper
- The three inputs contain 204 + 204 + 551 = 959 records. They are concatenated (row-wise), not joined side-by-side.
- Column names are standardized to snake_case. Units are kept in canonical names (`*_g`, `*_mg`, `calories_kcal`).
- The third dataset's cholesterol values are on an mg-like scale (e.g. 14.6), whereas the first two are on a g-like scale (e.g. 0.0146). The script converts the third source's cholesterol to grams when its median exceeds 1. This is a data-driven scale diagnostic and is recorded in `cleaning_audit.json`.
- Exact duplicate nutrient profiles are removed. Repeated food names with different nutrient profiles are not automatically deleted because they may represent distinct preparations or measurements. This run found no exact duplicate profiles.
- Missing numeric values are median-imputed after negative nutrient values are marked missing. Review `cleaning_audit.json` for missing-value counts.
- No serving-size metadata is supplied, so the analysis uses the dataset's recorded reference basis. Do not claim these are per-100-g values unless the dataset documentation confirms it.
- Crisp thresholds are explicit rule-based heuristics. The fuzzy model uses Mamdani min/max inference, fuzzy membership functions, and centroid defuzzification.
- The data contain no independent expert/ground-truth recommendation labels. Therefore accuracy, precision, recall, F1, and ROC-AUC are not valid measures here. The script reports category agreement, score correlation, and category distributions as descriptive comparisons, not predictive accuracy.
- Crisp score and fuzzy score are different scales and should not be compared by their raw means. Compare category agreement, distributions, and individual examples instead.
- These are educational food-screening heuristics, not personalized medical or dietary advice.


## Scikit-learn diagrams (important)
The script creates `crisp_surrogate_tree.png` and `fuzzy_surrogate_tree.png` using scikit-learn's `DecisionTreeClassifier` and `plot_tree`. Each is a shallow decision-tree **surrogate** trained to approximate the category labels produced by the corresponding rule-based model. These diagrams help visualize patterns in the model outputs, but they are not the original IF-THEN rules and they do not replace the Mamdani fuzzy inference system. The accompanying `.txt` files show the surrogate tree's splits in text form.

## How to read the diagrams
Each box is a decision. For example, `sugars_g <= ...` means the tree splits foods according to sugar content. Follow the left branch when the condition is true and the right branch when it is false. The final boxes show the category the surrogate predicts. Because the tree is limited to three levels, it is a simplified explanation and may not reproduce every original model decision.
