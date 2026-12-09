"""Crisp and Mamdani fuzzy nutrition recommendation analysis.
Run: python nutrition_analysis.py --data_dir . --output_dir outputs
Requires: pandas, numpy, matplotlib
"""
from pathlib import Path
import argparse, re, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import roc_curve, auc, confusion_matrix

ALIASES = {
 'food':'food','caloric value':'calories_kcal','caloric value kcal':'calories_kcal',
 'fat':'fat_g','fat g':'fat_g','saturated fats':'saturated_fat_g','saturated fats g':'saturated_fat_g',
 'monounsaturated fats':'monounsaturated_fat_g','monounsaturated fats g':'monounsaturated_fat_g',
 'polyunsaturated fats':'polyunsaturated_fat_g','polyunsaturated fats g':'polyunsaturated_fat_g',
 'carbohydrates':'carbohydrates_g','carbohydrates g':'carbohydrates_g','sugars':'sugars_g','sugars g':'sugars_g',
 'protein':'protein_g','protein g':'protein_g','dietary fiber':'fiber_g','dietary fiber g':'fiber_g',
 'cholesterol':'cholesterol_g','cholesterol g':'cholesterol_g','sodium':'sodium_g','sodium g':'sodium_g','water':'water_g','water g':'water_g',
 'vitamin a':'vitamin_a_mg','vitamin a mg':'vitamin_a_mg','vitamin b1':'vitamin_b1_mg','vitamin b1 thiamine mg':'vitamin_b1_mg',
 'vitamin b11':'vitamin_b11_mg','vitamin b11 folic acid mg':'vitamin_b11_mg','vitamin b12':'vitamin_b12_mg','vitamin b12 mg':'vitamin_b12_mg',
 'vitamin b2':'vitamin_b2_mg','vitamin b2 riboflavin mg':'vitamin_b2_mg','vitamin b3':'vitamin_b3_mg','vitamin b3 niacin mg':'vitamin_b3_mg',
 'vitamin b5':'vitamin_b5_mg','vitamin b5 pantothenic acid mg':'vitamin_b5_mg','vitamin b6':'vitamin_b6_mg','vitamin b6 mg':'vitamin_b6_mg',
 'vitamin c':'vitamin_c_mg','vitamin c mg':'vitamin_c_mg','vitamin d':'vitamin_d_mg','vitamin d mg':'vitamin_d_mg',
 'vitamin e':'vitamin_e_mg','vitamin e mg':'vitamin_e_mg','vitamin k':'vitamin_k_mg','vitamin k mg':'vitamin_k_mg',
 'calcium':'calcium_mg','calcium mg':'calcium_mg','copper':'copper_mg','copper mg':'copper_mg','iron':'iron_mg','iron mg':'iron_mg',
 'magnesium':'magnesium_mg','magnesium mg':'magnesium_mg','manganese':'manganese_mg','manganese mg':'manganese_mg',
 'phosphorus':'phosphorus_mg','phosphorus mg':'phosphorus_mg','potassium':'potassium_mg','potassium mg':'potassium_mg',
 'selenium':'selenium_mg','selenium mg':'selenium_mg','zinc':'zinc_mg','zinc mg':'zinc_mg','nutrition density':'nutrition_density'
}


def norm_col(c):
    s = re.sub(r'\s+', ' ', str(c).strip().lower())
    s = s.replace('(', '').replace(')', '')
    return ALIASES.get(s, re.sub(r'[^a-z0-9]+','_',s).strip('_'))


def load_and_clean(data_dir):
    data_dir = Path(data_dir)
    # Use the three named source datasets only. This avoids accidentally loading
    # unrelated CSV files (for example, data_x_x2_x3.csv) from the same folder.
    expected_files = [
        'food_nutrition_dataset_1.csv',
        'food_nutrition_dataset_2.csv',
        'FOOD-DATA-GROUP1.csv',
    ]
    paths = [data_dir / name for name in expected_files]
    missing_files = [p.name for p in paths if not p.is_file()]
    if missing_files:
        raise FileNotFoundError(
            'The following original nutrition CSV files were not found in '
            f'{data_dir.resolve()}: {missing_files}. Put all three files in the project folder.'
        )
    frames=[]; audit=[]
    for p in paths:
        df=pd.read_csv(p)
        original_rows=len(df)
        df.columns=[norm_col(c) for c in df.columns]
        df['source_dataset']=p.name
        if 'food' not in df: raise ValueError(f'{p.name} has no Food column')
        df['food']=df['food'].astype(str).str.strip().str.replace(r'\s+',' ',regex=True)
        # All numeric columns are parsed as numbers; invalid text becomes missing.
        for c in df.columns:
            if c not in ('food','source_dataset'):
                df[c]=pd.to_numeric(df[c],errors='coerce')
        # The third source stores cholesterol as mg (e.g. 14.6), while the first
        # two store it as g (e.g. 0.0146). Convert only when its scale is clearly mg.
        if 'cholesterol_g' in df and df['cholesterol_g'].median(skipna=True)>1:
            df['cholesterol_g']=df['cholesterol_g']/1000.0
            conversion='cholesterol mg -> g (median > 1; source scale diagnostic)'
        else: conversion='none'
        audit.append({'file':p.name,'rows_read':original_rows,'columns_after_standardization':len(df.columns),'cholesterol_conversion':conversion})
        frames.append(df)
    combined=pd.concat(frames,ignore_index=True,sort=False)
    # Remove empty food labels and exact duplicate food+n nutrient profiles; retain source provenance.
    combined=combined[combined.food.notna() & combined.food.ne('')].copy()
    numeric=[c for c in combined.select_dtypes(include='number').columns if c!='index']
    combined[numeric]=combined[numeric].replace([np.inf,-np.inf],np.nan)
    # Negative nutrient measurements are invalid; mark missing rather than silently retaining.
    nutrient_cols=[c for c in numeric if c not in ('nutrition_density',)]
    for c in nutrient_cols: combined.loc[combined[c]<0,c]=np.nan
    # Drop rows with no usable core nutritional values.
    core=[c for c in ['calories_kcal','protein_g','carbohydrates_g','fat_g'] if c in combined]
    combined=combined.dropna(subset=core,how='all')
    # Deduplicate same food and identical numeric profile; source_dataset excluded from key.
    before=len(combined)
    key=['food']+numeric
    combined=combined.drop_duplicates(subset=[c for c in key if c in combined],keep='first').reset_index(drop=True)
    duplicates_removed=before-len(combined)
    # Median imputation for missing numeric fields is transparent and preserves records.
    missing_before=combined[numeric].isna().sum().to_dict()
    for c in numeric:
        med=combined[c].median()
        if pd.notna(med): combined[c]=combined[c].fillna(med)
    return combined,audit,duplicates_removed,missing_before


def crisp_model(df):
    out=df[['food']].copy()
    # Fixed thresholds are transparent operational rules, not clinical dietary advice.
    rules=[]
    for _,r in df.iterrows():
        positives=[]; cautions=[]
        if r.get('protein_g',0)>=10: positives.append('Higher protein')
        if r.get('fiber_g',0)>=3: positives.append('Higher fibre')
        if r.get('sugars_g',0)<=5: positives.append('Lower sugar')
        if r.get('sodium_g',0)<=0.12: positives.append('Lower sodium')
        if r.get('saturated_fat_g',0)<=2: positives.append('Lower saturated fat')
        if r.get('calories_kcal',0)>300: cautions.append('Higher energy')
        if r.get('sugars_g',0)>15: cautions.append('Higher sugar')
        if r.get('sodium_g',0)>0.4: cautions.append('Higher sodium')
        if r.get('saturated_fat_g',0)>5: cautions.append('Higher saturated fat')
        score=len(positives)-len(cautions)
        category='Recommended' if score>=3 else ('Moderate' if score>=0 else 'Limit')
        rules.append((score,category,'; '.join(positives) if positives else 'No positive rule triggered','; '.join(cautions) if cautions else 'No caution rule triggered'))
    out[['crisp_score','crisp_category','crisp_positive_rules','crisp_cautions']]=pd.DataFrame(rules,index=df.index)
    return out


def trapmf(x,a,b,c,d):
    x=np.asarray(x,dtype=float); y=np.zeros_like(x)
    if b>a: y=np.maximum(y,np.minimum((x-a)/(b-a),1))
    else: y=np.maximum(y,(x>=b).astype(float))
    if d>c: y=np.minimum(y,np.maximum((d-x)/(d-c),0))
    else: y=np.minimum(y,(x<=c).astype(float))
    return np.clip(y,0,1)

def trimf(x,a,b,c):
    return trapmf(x,a,b,b,c)

def fuzzy_model(df):
    # Mamdani min-AND/max-OR inference with centroid defuzzification.
    universe=np.linspace(0,100,1001)
    low=trapmf(universe,0,0,25,50); medium=trimf(universe,25,50,75); high=trapmf(universe,50,75,100,100)
    rows=[]
    for _,r in df.iterrows():
        # Normalize input features onto 0..100 using interpretable breakpoints.
        protein=np.clip(r.get('protein_g',0)/20*100,0,100)
        fiber=np.clip(r.get('fiber_g',0)/10*100,0,100)
        sugar=np.clip(r.get('sugars_g',0)/25*100,0,100)
        sodium=np.clip(r.get('sodium_g',0)/1*100,0,100)
        satfat=np.clip(r.get('saturated_fat_g',0)/10*100,0,100)
        pL,pM,pH=trapmf([protein],0,0,20,45)[0],trimf([protein],20,50,80)[0],trapmf([protein],55,80,100,100)[0]
        fL,fM,fH=trapmf([fiber],0,0,20,45)[0],trimf([fiber],20,50,80)[0],trapmf([fiber],55,80,100,100)[0]
        sL,sM,sH=trapmf([sugar],0,0,20,45)[0],trimf([sugar],20,50,80)[0],trapmf([sugar],55,80,100,100)[0]
        nL,nM,nH=trapmf([sodium],0,0,20,45)[0],trimf([sodium],20,50,80)[0],trapmf([sodium],55,80,100,100)[0]
        tL,tM,tH=trapmf([satfat],0,0,20,45)[0],trimf([satfat],20,50,80)[0],trapmf([satfat],55,80,100,100)[0]
        # Output membership sets: low recommendation, medium recommendation, high recommendation.
        # Rule strengths aggregated by max; each consequent clipped by min.
        rec=np.zeros_like(universe)
        caution=np.zeros_like(universe)
        positive=np.zeros_like(universe)
        # Rule 1: high protein AND high fibre AND low sugar -> high recommendation.
        a=min(pH,fH,sL); positive=np.maximum(positive,np.minimum(a,high))
        # Rule 2: medium/high protein AND medium/high fibre AND low/medium sodium -> high.
        a=min(max(pM,pH),max(fM,fH),max(nL,nM)); positive=np.maximum(positive,np.minimum(a,high))
        # Rule 3: low sugar AND low saturated fat -> medium-to-high.
        a=min(sL,tL); positive=np.maximum(positive,np.minimum(a,medium))
        # Rule 4: high sugar OR high sodium OR high saturated fat -> low recommendation.
        a=max(sH,nH,tH); caution=np.maximum(caution,np.minimum(a,low))
        # Rule 5: moderate nutrient profile -> medium.
        a=min(max(pL,pM),max(fL,fM),max(sL,sM),max(nL,nM),max(tL,tM)); caution=np.maximum(caution,np.minimum(a,medium))
        aggregate=np.maximum(positive,caution)
        score=float(np.trapezoid(aggregate*universe,universe)/np.trapezoid(aggregate,universe)) if np.trapezoid(aggregate,universe)>0 else 50.0
        category='Recommended' if score>=65 else ('Moderate' if score>=35 else 'Limit')
        rows.append((score,category))
    return pd.DataFrame(rows,columns=['fuzzy_score','fuzzy_category'])


def plot_surrogate_tree(df, target, model_name, output_path):
    """Draw a small sklearn decision-tree surrogate for a rule model's labels.

    This tree approximates the labels produced by the rule-based model. It is
    a visual aid, not the original crisp rules or the Mamdani fuzzy system.
    """
    feature_candidates = [
        'calories_kcal', 'protein_g', 'fiber_g', 'sugars_g',
        'sodium_g', 'saturated_fat_g'
    ]
    features = [c for c in feature_candidates if c in df.columns]
    if len(features) < 2:
        print(f'Skipping {model_name} tree: not enough nutrient columns found.')
        return

    X = df[features].copy()
    y = target.astype(str)
    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X, y)

    plt.figure(figsize=(16, 8))
    plot_tree(
        tree,
        feature_names=features,
        class_names=[str(c) for c in tree.classes_],
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        fontsize=8
    )
    plt.title(f'{model_name} model: simplified decision-tree surrogate')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close()

    # Save the same surrogate as readable text rules as well.
    text_rules = export_text(tree, feature_names=features)
    text_path = Path(output_path).with_suffix('.txt')
    text_path.write_text(
        f'{model_name} decision-tree surrogate\n'
        'This is an approximation of the rule model output, not the original model rules.\n\n'
        + text_rules,
        encoding='utf-8'
    )


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data_dir',default='.'); ap.add_argument('--output_dir',default='outputs'); args=ap.parse_args()
    outdir=Path(args.output_dir); outdir.mkdir(parents=True,exist_ok=True)
    data,audit,dups,missing=load_and_clean(args.data_dir)
    crisp=crisp_model(data); fuzzy=fuzzy_model(data)
    results=pd.concat([data.reset_index(drop=True),crisp,fuzzy],axis=1)
    results['category_agreement']=results.crisp_category.eq(results.fuzzy_category)

    # CONFUSION MATRIX: compare fuzzy categories against crisp categories.
    # The crisp model is used as the reference, not as independent ground truth.
    category_order = ['Limit', 'Moderate', 'Recommended']
    cm = confusion_matrix(
        results['crisp_category'],
        results['fuzzy_category'],
        labels=category_order
    )
    cm_df = pd.DataFrame(
        cm,
        index=[f'Crisp: {label}' for label in category_order],
        columns=[f'Fuzzy: {label}' for label in category_order]
    )
    cm_df.to_csv(outdir / 'confusion_matrix.csv')

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(category_order)), category_order)
    ax.set_yticks(range(len(category_order)), category_order)
    ax.set_xlabel('Fuzzy model classification')
    ax.set_ylabel('Crisp model reference classification')
    ax.set_title('Confusion Matrix: Fuzzy vs Crisp Model')
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, f'{cm[row, col]}', ha='center', va='center')
    fig.colorbar(image, ax=ax, label='Number of food records')
    fig.tight_layout()
    fig.savefig(outdir / 'confusion_matrix.png', dpi=180)
    plt.close(fig)
    print('Confusion matrix (rows = crisp reference, columns = fuzzy prediction):')
    print(cm_df.to_string())
        # ROC CURVE: Compare fuzzy model scores against crisp model categories

    # Crisp categories are used as reference labels.
    y_true = results['crisp_category']

    # Convert fuzzy scores into class confidence scores.
    fuzzy_scores = results['fuzzy_score']

    class_scores = pd.DataFrame({
        'Limit': np.clip((35 - fuzzy_scores) / 35, 0, 1),
        'Moderate': np.clip(1 - abs(fuzzy_scores - 50) / 15, 0, 1),
        'Recommended': np.clip((fuzzy_scores - 65) / 35, 0, 1)
    })

    plt.figure(figsize=(8, 6))

    for category in ['Limit', 'Moderate', 'Recommended']:

        # One category is positive; the other two are negative.
        y_binary = (y_true == category).astype(int)

        # Calculate false positive and true positive rates.
        fpr, tpr, thresholds = roc_curve(
            y_binary,
            class_scores[category]
        )

        # Calculate area under the ROC curve.
        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            label=f'{category} (AUC = {roc_auc:.2f})'
        )

    # Random classification reference line.
    plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve: Fuzzy Model Compared with Crisp Model')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        outdir / 'roc_curve_fuzzy_vs_crisp.png',
        dpi=180
    )

    plt.close()

    print("ROC curve saved successfully!")
    results.to_csv(outdir/'model_predictions_all_foods.csv',index=False)
    data.to_csv(outdir/'cleaned_combined_dataset.csv',index=False)
    crisp.to_csv(outdir/'crisp_model_results.csv',index=False)
    fuzzy.to_csv(outdir/'fuzzy_model_results.csv',index=False)
    summary=pd.DataFrame({
      'metric':['Records after cleaning','Exact duplicate rows removed','Crisp/fuzzy category agreement (%)','Mean crisp score','Mean fuzzy score','Correlation of model scores'],
      'value':[len(data),dups,results.category_agreement.mean()*100,results.crisp_score.mean(),results.fuzzy_score.mean(),results[['crisp_score','fuzzy_score']].corr().iloc[0,1]]})
    summary.to_csv(outdir/'comparison_summary.csv',index=False)
    counts=pd.concat([results.crisp_category.value_counts().rename('crisp_count'),results.fuzzy_category.value_counts().rename('fuzzy_count')],axis=1).fillna(0).astype(int)
    counts.to_csv(outdir/'category_distribution_comparison.csv')
    audit_obj={'source_audit':audit,'duplicates_removed':dups,'missing_values_before_median_imputation':missing,
      'note':'Median imputation was applied to numeric columns after invalid negatives were converted to missing. Interpret nutritional values on the source dataset reference basis; serving size was not provided.'}
    (outdir/'cleaning_audit.json').write_text(json.dumps(audit_obj,indent=2))
    # Visual 1: category distribution
    ax=counts.plot(kind='bar',figsize=(8,5)); ax.set_title('Crisp vs fuzzy recommendation categories'); ax.set_xlabel('Recommendation'); ax.set_ylabel('Number of foods'); plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(outdir/'category_distribution.png',dpi=180); plt.close()
    # Visual 2: score scatter
    plt.figure(figsize=(6,6)); plt.scatter(results.crisp_score,results.fuzzy_score,alpha=.55); plt.xlabel('Crisp rule score'); plt.ylabel('Fuzzy recommendation score'); plt.title('Crisp and fuzzy model score comparison'); plt.tight_layout(); plt.savefig(outdir/'score_comparison_scatter.png',dpi=180); plt.close()
    # Visual 3: category agreement
    plt.figure(figsize=(6,4)); results.category_agreement.value_counts().reindex([True,False],fill_value=0).plot(kind='bar'); plt.xticks([0,1],['Agreement','Disagreement'],rotation=0); plt.ylabel('Number of foods'); plt.title('Agreement between model categories'); plt.tight_layout(); plt.savefig(outdir/'model_agreement.png',dpi=180); plt.close()
    # Visual 4: input distributions
    cols=[c for c in ['calories_kcal','protein_g','fiber_g','sugars_g','sodium_g'] if c in data]
    data[cols].hist(figsize=(10,7),bins=20); plt.suptitle('Distributions of selected nutritional attributes'); plt.tight_layout(); plt.savefig(outdir/'nutrient_distributions.png',dpi=180); plt.close()
    # Scikit-learn diagrams: shallow surrogate trees that approximate each model's labels.
    plot_surrogate_tree(data, crisp.crisp_category, 'Crisp', outdir/'crisp_surrogate_tree.png')
    plot_surrogate_tree(data, fuzzy.fuzzy_category, 'Fuzzy', outdir/'fuzzy_surrogate_tree.png')
    print('SOURCE AUDIT'); print(pd.DataFrame(audit).to_string(index=False)); print('\nCLEANING'); print(f'Combined unique records: {len(data)} | exact duplicate profiles removed: {dups}')
    print('\nCOMPARISON'); print(summary.to_string(index=False)); print('\nCATEGORY COUNTS'); print(counts)
    print(f'\nFiles saved to: {outdir.resolve()}')
if __name__=='__main__': main()
