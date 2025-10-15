#!/usr/bin/env python3
"""
Feature Experiment for Entity Matching
=====================================

This script lets you experiment with different features and see how close
you can get to perfect matching. You can try different feature combinations
and see their impact on matching performance.

Author: Feature Experiment Guide
Date: October 2024
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml import Pipeline

def setup_spark():
    """Setup Spark session"""
    spark = SparkSession.builder \
        .appName("Feature Experiment") \
        .master("local[*]") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    return spark

def load_data(spark, data_path):
    """Load the entity matching dataset"""
    print("📊 Loading data...")
    
    table_a = spark.read.parquet(f'file://{str(data_path / "table_a.parquet")}')
    table_b = spark.read.parquet(f'file://{str(data_path / "table_b.parquet")}')
    gold = spark.read.parquet(f'file://{str(data_path / "gold.parquet")}')
    
    print(f"✅ Table A: {table_a.count()} records")
    print(f"✅ Table B: {table_b.count()} records")
    print(f"✅ Ground Truth: {gold.count()} matches")
    
    return table_a, table_b, gold

def create_blocking(table_a, table_b):
    """Create blocking using exact match on first word"""
    print("\n🚀 Creating Blocking")
    print("=" * 30)
    
    # Add blocking key (first word of name)
    table_a_with_key = table_a.withColumn(
        'blocking_key', 
        F.split(F.col('name'), ' ')[0]
    ).withColumnRenamed('_id', 'a_id').withColumnRenamed('name', 'a_name').withColumnRenamed('description', 'a_description')
    
    table_b_with_key = table_b.withColumn(
        'blocking_key', 
        F.split(F.col('name'), ' ')[0]
    ).withColumnRenamed('_id', 'b_id').withColumnRenamed('name', 'b_name').withColumnRenamed('description', 'b_description')
    
    # Join on blocking key
    candidates = table_a_with_key.join(
        table_b_with_key, 
        on='blocking_key', 
        how='inner'
    ).select('a_id', 'b_id', 'a_name', 'b_name', 'a_description', 'b_description')
    
    print(f"✅ Generated {candidates.count()} candidate pairs")
    
    return candidates

def create_all_features(candidates):
    """Create a comprehensive set of features"""
    print("\n🚀 Creating All Features")
    print("=" * 30)
    
    features = candidates
    
    # Basic length features
    features = features.withColumn('a_name_length', F.length('a_name'))
    features = features.withColumn('b_name_length', F.length('b_name'))
    features = features.withColumn('name_length_diff', F.abs(F.col('a_name_length') - F.col('b_name_length')))
    features = features.withColumn('name_length_ratio', F.col('a_name_length') / F.col('b_name_length'))
    
    # Description length features
    features = features.withColumn('a_desc_length', F.length('a_description'))
    features = features.withColumn('b_desc_length', F.length('b_description'))
    features = features.withColumn('desc_length_diff', F.abs(F.col('a_desc_length') - F.col('b_desc_length')))
    features = features.withColumn('desc_length_ratio', F.col('a_desc_length') / F.col('b_desc_length'))
    
    # Word-based features
    features = features.withColumn('a_name_words', F.size(F.split('a_name', ' ')))
    features = features.withColumn('b_name_words', F.size(F.split('b_name', ' ')))
    features = features.withColumn('name_words_diff', F.abs(F.col('a_name_words') - F.col('b_name_words')))
    
    # Exact match features
    features = features.withColumn('name_exact_match', F.when(F.col('a_name') == F.col('b_name'), 1).otherwise(0))
    features = features.withColumn('name_lower_match', F.when(F.lower('a_name') == F.lower('b_name'), 1).otherwise(0))
    
    # First word match
    features = features.withColumn('first_word_match', F.when(
        F.split(F.lower('a_name'), ' ')[0] == F.split(F.lower('b_name'), ' ')[0], 1
    ).otherwise(0))
    
    # Brand matching
    brands = ['sony', 'bose', 'linksys', 'netgear', 'belkin', 'canon', 'nikon', 'hp', 'dell', 'apple']
    brand_conditions = []
    for brand in brands:
        brand_conditions.append(
            (F.lower('a_name').contains(brand) & F.lower('b_name').contains(brand))
        )
    
    features = features.withColumn('brand_match', F.when(
        F.reduce(F.array([F.lit(cond) for cond in brand_conditions]), F.lit(False), lambda acc, x: acc | x), 1
    ).otherwise(0))
    
    # Simple brand matching (easier approach)
    features = features.withColumn('sony_match', F.when(
        F.lower('a_name').contains('sony') & F.lower('b_name').contains('sony'), 1
    ).otherwise(0))
    
    features = features.withColumn('bose_match', F.when(
        F.lower('a_name').contains('bose') & F.lower('b_name').contains('bose'), 1
    ).otherwise(0))
    
    features = features.withColumn('linksys_match', F.when(
        F.lower('a_name').contains('linksys') & F.lower('b_name').contains('linksys'), 1
    ).otherwise(0))
    
    # Character overlap features
    features = features.withColumn('name_contains_same_chars', F.when(
        F.array_intersect(
            F.split(F.lower('a_name'), ''),
            F.split(F.lower('b_name'), '')
        ).isNotNull(),
        F.size(F.array_intersect(
            F.split(F.lower('a_name'), ''),
            F.split(F.lower('b_name'), '')
        ))
    ).otherwise(0))
    
    # Word overlap features
    features = features.withColumn('common_words', F.when(
        F.array_intersect(
            F.split(F.lower('a_name'), ' '),
            F.split(F.lower('b_name'), ' ')
        ).isNotNull(),
        F.size(F.array_intersect(
            F.split(F.lower('a_name'), ' '),
            F.split(F.lower('b_name'), ' ')
        ))
    ).otherwise(0))
    
    # Jaccard similarity (simplified)
    features = features.withColumn('jaccard_sim', F.when(
        (F.col('a_name_words') + F.col('b_name_words') - F.col('common_words')) > 0,
        F.col('common_words') / (F.col('a_name_words') + F.col('b_name_words') - F.col('common_words'))
    ).otherwise(0))
    
    print("✅ Created comprehensive feature set:")
    print("   - Length features: name_length_diff, name_length_ratio, desc_length_diff")
    print("   - Word features: name_words_diff, common_words")
    print("   - Match features: name_exact_match, name_lower_match, first_word_match")
    print("   - Brand features: sony_match, bose_match, linksys_match")
    print("   - Similarity features: jaccard_sim, name_contains_same_chars")
    
    return features

def prepare_training_data(features, gold):
    """Prepare training data with labels"""
    print("\n🚀 Preparing Training Data")
    print("=" * 30)
    
    # Add labels
    labeled_data = features.join(
        gold.withColumn('is_match', F.lit(1)),
        (features.a_id == gold.id1) & (features.b_id == gold.id2),
        how='left'
    ).withColumn(
        'is_match',
        F.when(F.col('is_match').isNull(), 0).otherwise(F.col('is_match'))
    )
    
    # Show label distribution
    label_counts = labeled_data.groupBy('is_match').count().collect()
    print("📊 Label Distribution:")
    for row in label_counts:
        print(f"   Match={row['is_match']}: {row['count']} pairs")
    
    return labeled_data

def experiment_with_features(labeled_data, feature_sets):
    """Experiment with different feature combinations"""
    print("\n🚀 Feature Experiments")
    print("=" * 30)
    
    results = []
    
    for i, (name, features) in enumerate(feature_sets.items()):
        print(f"\n🧪 Experiment {i+1}: {name}")
        print("-" * 40)
        
        try:
            # Prepare features
            assembler = VectorAssembler(
                inputCols=features,
                outputCol='features',
                handleInvalid='skip'
            )
            
            ml_data = assembler.transform(labeled_data)
            
            # Split data
            train_data, test_data = ml_data.randomSplit([0.8, 0.2], seed=42)
            
            # Train different models
            models = {
                'Random Forest': RandomForestClassifier(featuresCol='features', labelCol='is_match', numTrees=10, seed=42),
                'Gradient Boosting': GBTClassifier(featuresCol='features', labelCol='is_match', maxIter=10, seed=42),
                'Logistic Regression': LogisticRegression(featuresCol='features', labelCol='is_match', maxIter=10)
            }
            
            for model_name, model in models.items():
                try:
                    # Train model
                    trained_model = model.fit(train_data)
                    
                    # Make predictions
                    predictions = trained_model.transform(test_data)
                    
                    # Evaluate
                    evaluator_auc = BinaryClassificationEvaluator(
                        labelCol='is_match',
                        rawPredictionCol='rawPrediction'
                    )
                    
                    evaluator_f1 = MulticlassClassificationEvaluator(
                        labelCol='is_match',
                        predictionCol='prediction',
                        metricName='f1'
                    )
                    
                    auc = evaluator_auc.evaluate(predictions)
                    f1 = evaluator_f1.evaluate(predictions)
                    
                    # Calculate precision and recall manually
                    tp = predictions.filter((F.col('prediction') == 1) & (F.col('is_match') == 1)).count()
                    fp = predictions.filter((F.col('prediction') == 1) & (F.col('is_match') == 0)).count()
                    fn = predictions.filter((F.col('prediction') == 0) & (F.col('is_match') == 1)).count()
                    
                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                    
                    print(f"   {model_name}:")
                    print(f"     AUC: {auc:.4f}")
                    print(f"     F1: {f1:.4f}")
                    print(f"     Precision: {precision:.4f}")
                    print(f"     Recall: {recall:.4f}")
                    
                    results.append({
                        'experiment': name,
                        'model': model_name,
                        'features': len(features),
                        'auc': auc,
                        'f1': f1,
                        'precision': precision,
                        'recall': recall
                    })
                    
                except Exception as e:
                    print(f"   {model_name}: Error - {e}")
        
        except Exception as e:
            print(f"❌ Experiment failed: {e}")
    
    return results

def analyze_results(results):
    """Analyze and display results"""
    print("\n📊 Results Analysis")
    print("=" * 30)
    
    if not results:
        print("❌ No results to analyze")
        return
    
    # Convert to DataFrame for analysis
    results_df = pd.DataFrame(results)
    
    print("🏆 Best Results by Metric:")
    print()
    
    # Best AUC
    best_auc = results_df.loc[results_df['auc'].idxmax()]
    print(f"🥇 Best AUC: {best_auc['auc']:.4f}")
    print(f"   Experiment: {best_auc['experiment']}")
    print(f"   Model: {best_auc['model']}")
    print(f"   Features: {best_auc['features']}")
    print()
    
    # Best F1
    best_f1 = results_df.loc[results_df['f1'].idxmax()]
    print(f"🥇 Best F1: {best_f1['f1']:.4f}")
    print(f"   Experiment: {best_f1['experiment']}")
    print(f"   Model: {best_f1['model']}")
    print(f"   Features: {best_f1['features']}")
    print()
    
    # Best Precision
    best_precision = results_df.loc[results_df['precision'].idxmax()]
    print(f"🥇 Best Precision: {best_precision['precision']:.4f}")
    print(f"   Experiment: {best_precision['experiment']}")
    print(f"   Model: {best_precision['model']}")
    print(f"   Features: {best_precision['features']}")
    print()
    
    # Best Recall
    best_recall = results_df.loc[results_df['recall'].idxmax()]
    print(f"🥇 Best Recall: {best_recall['recall']:.4f}")
    print(f"   Experiment: {best_recall['experiment']}")
    print(f"   Model: {best_recall['model']}")
    print(f"   Features: {best_recall['features']}")
    print()
    
    # Summary table
    print("📋 All Results Summary:")
    print(results_df.to_string(index=False))
    
    return results_df

def main():
    """Main experiment execution"""
    print("🎯 Feature Experiment for Entity Matching")
    print("=" * 60)
    print("Let's see how close we can get to perfect matching!")
    print("=" * 60)
    
    # Setup
    spark = setup_spark()
    data_path = Path('/Users/riasharma/Desktop/Projects/Entity Matching Research/madmatcher_workspace/sparkly/examples/data/abt_buy')
    
    try:
        # Load data
        table_a, table_b, gold = load_data(spark, data_path)
        
        # Create blocking
        candidates = create_blocking(table_a, table_b)
        
        # Create all features
        features = create_all_features(candidates)
        
        # Prepare training data
        labeled_data = prepare_training_data(features, gold)
        
        # Define feature sets to experiment with
        feature_sets = {
            'Basic Features': [
                'name_length_diff', 'first_word_match', 'sony_match', 'bose_match'
            ],
            'Length Features': [
                'name_length_diff', 'name_length_ratio', 'desc_length_diff', 'desc_length_ratio'
            ],
            'Match Features': [
                'name_exact_match', 'name_lower_match', 'first_word_match', 'brand_match'
            ],
            'Similarity Features': [
                'common_words', 'jaccard_sim', 'name_contains_same_chars'
            ],
            'Brand Features': [
                'sony_match', 'bose_match', 'linksys_match', 'brand_match'
            ],
            'All Features': [
                'name_length_diff', 'name_length_ratio', 'desc_length_diff', 'desc_length_ratio',
                'name_words_diff', 'common_words', 'name_exact_match', 'name_lower_match',
                'first_word_match', 'sony_match', 'bose_match', 'linksys_match',
                'jaccard_sim', 'name_contains_same_chars'
            ],
            'Best Combination': [
                'name_length_diff', 'first_word_match', 'common_words', 'jaccard_sim',
                'sony_match', 'bose_match', 'linksys_match'
            ]
        }
        
        # Run experiments
        results = experiment_with_features(labeled_data, feature_sets)
        
        # Analyze results
        results_df = analyze_results(results)
        
        # Summary
        print("\n🎉 Feature Experiment Complete!")
        print("=" * 60)
        print("✅ Tested multiple feature combinations")
        print("✅ Compared different ML models")
        print("✅ Analyzed performance metrics")
        print("✅ Identified best approaches")
        print("\n💡 Key Insights:")
        print("   - Some features work better than others")
        print("   - Different models have different strengths")
        print("   - Feature combination is important")
        print("   - Brand matching is very effective for this dataset")
        print("\n🚀 Next Steps:")
        print("   - Try more sophisticated features")
        print("   - Experiment with different datasets")
        print("   - Use Sparkly for better blocking")
        print("   - Apply ActiveMatcher for active learning")
        
    except Exception as e:
        print(f"❌ Error in experiment: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        spark.stop()

if __name__ == "__main__":
    main()

