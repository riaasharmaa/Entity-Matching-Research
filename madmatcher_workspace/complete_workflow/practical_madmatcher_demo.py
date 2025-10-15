#!/usr/bin/env python3
"""
Practical MadMatcher Demo
=========================

This script demonstrates a practical approach to using the MadMatcher ecosystem
with the packages we have available. It focuses on what can actually be run
without requiring complex installations.

The demo shows:
1. Data exploration and preparation
2. Basic blocking concepts (simulated)
3. Feature engineering concepts
4. Machine learning pipeline concepts

Author: MadMatcher Practical Demo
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
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

def setup_spark_session():
    """Initialize Spark session"""
    spark = SparkSession.builder \
        .appName("MadMatcher Practical Demo") \
        .master("local[*]") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    return spark

def load_and_explore_data(spark, data_path):
    """Load and explore the entity matching dataset"""
    print("📊 Step 1: Data Loading and Exploration")
    print("=" * 50)
    
    # Load datasets
    table_a_path = data_path / 'table_a.parquet'
    table_b_path = data_path / 'table_b.parquet'
    gold_path = data_path / 'gold.parquet'
    
    table_a = spark.read.parquet(f'file://{str(table_a_path)}')
    table_b = spark.read.parquet(f'file://{str(table_b_path)}')
    gold = spark.read.parquet(f'file://{str(gold_path)}')
    
    print(f"📋 Table A (Products): {table_a.count()} records")
    print(f"📋 Table B (Products): {table_b.count()} records")
    print(f"📋 Ground Truth: {gold.count()} matches")
    
    # Show schema and sample data
    print("\n🔍 Table A Schema:")
    table_a.printSchema()
    
    print("\n🔍 Table A Sample:")
    table_a.show(5, truncate=False)
    
    print("\n🔍 Table B Sample:")
    table_b.show(5, truncate=False)
    
    print("\n🔍 Ground Truth Sample:")
    gold.show(5, truncate=False)
    
    return table_a, table_b, gold

def simulate_blocking(table_a, table_b, gold):
    """Simulate blocking by creating candidate pairs"""
    print("\n🚀 Step 2: Simulated Blocking (TF/IDF-like)")
    print("=" * 50)
    
    # Create a simple blocking strategy: exact match on first word of name
    table_a_with_key = table_a.withColumn(
        'blocking_key', 
        F.split(F.col('name'), ' ')[0]
    )
    
    table_b_with_key = table_b.withColumn(
        'blocking_key', 
        F.split(F.col('name'), ' ')[0]
    )
    
    # Join on blocking key to create candidates
    candidates = table_a_with_key.join(
        table_b_with_key, 
        on='blocking_key', 
        how='inner'
    ).select(
        F.col('table_a._id').alias('a_id'),
        F.col('table_b._id').alias('b_id'),
        F.col('table_a.name').alias('a_name'),
        F.col('table_b.name').alias('b_name'),
        F.col('table_a.description').alias('a_description'),
        F.col('table_b.description').alias('b_description')
    )
    
    print(f"✅ Generated {candidates.count()} candidate pairs")
    print(f"📊 Reduction ratio: {candidates.count() / (table_a.count() * table_b.count()):.6f}")
    
    # Show sample candidates
    print("\n🔍 Sample Candidates:")
    candidates.show(10, truncate=False)
    
    return candidates

def create_features(candidates):
    """Create features for machine learning"""
    print("\n🚀 Step 3: Feature Engineering")
    print("=" * 50)
    
    # Create similarity features
    features = candidates.withColumn(
        'name_length_diff', 
        F.abs(F.length('a_name') - F.length('b_name'))
    ).withColumn(
        'name_contains_same_words',
        F.when(
            F.array_intersect(
                F.split(F.lower('a_name'), ' '),
                F.split(F.lower('b_name'), ' ')
            ).isNotNull(),
            F.size(F.array_intersect(
                F.split(F.lower('a_name'), ' '),
                F.split(F.lower('b_name'), ' ')
            ))
        ).otherwise(0)
    ).withColumn(
        'description_length_diff',
        F.abs(F.length('a_description') - F.length('b_description'))
    ).withColumn(
        'name_starts_same',
        F.when(
            F.split(F.lower('a_name'), ' ')[0] == F.split(F.lower('b_name'), ' ')[0],
            1
        ).otherwise(0)
    )
    
    # Add more sophisticated features
    features = features.withColumn(
        'name_jaccard_sim',
        F.when(
            (F.size(F.split('a_name', ' ')) + F.size(F.split('b_name', ' '))) > 0,
            F.col('name_contains_same_words') / 
            (F.size(F.split('a_name', ' ')) + F.size(F.split('b_name', ' ')) - F.col('name_contains_same_words'))
        ).otherwise(0)
    )
    
    print("✅ Created features:")
    print("   - name_length_diff: Absolute difference in name lengths")
    print("   - name_contains_same_words: Number of common words")
    print("   - description_length_diff: Absolute difference in description lengths")
    print("   - name_starts_same: Whether names start with same word")
    print("   - name_jaccard_sim: Jaccard similarity of name words")
    
    # Show feature statistics
    print("\n📊 Feature Statistics:")
    features.select(
        'name_length_diff', 'name_contains_same_words', 'description_length_diff',
        'name_starts_same', 'name_jaccard_sim'
    ).describe().show()
    
    return features

def prepare_training_data(features, gold):
    """Prepare training data with labels"""
    print("\n🚀 Step 4: Training Data Preparation")
    print("=" * 50)
    
    # Add labels based on ground truth
    labeled_data = features.join(
        gold.withColumn('is_match', F.lit(1)),
        on=['a_id', 'b_id'],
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
    
    # Prepare features for ML
    feature_cols = ['name_length_diff', 'name_contains_same_words', 
                   'description_length_diff', 'name_starts_same', 'name_jaccard_sim']
    
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol='features'
    )
    
    ml_data = assembler.transform(labeled_data)
    
    # Split into train/test
    train_data, test_data = ml_data.randomSplit([0.8, 0.2], seed=42)
    
    print(f"✅ Training set: {train_data.count()} pairs")
    print(f"✅ Test set: {test_data.count()} pairs")
    
    return train_data, test_data, feature_cols

def train_and_evaluate_model(train_data, test_data):
    """Train and evaluate a machine learning model"""
    print("\n🚀 Step 5: Machine Learning Model")
    print("=" * 50)
    
    # Train Random Forest
    rf = RandomForestClassifier(
        featuresCol='features',
        labelCol='is_match',
        numTrees=10,
        maxDepth=5,
        seed=42
    )
    
    print("🔨 Training Random Forest model...")
    model = rf.fit(train_data)
    
    # Make predictions
    predictions = model.transform(test_data)
    
    # Evaluate
    evaluator = BinaryClassificationEvaluator(
        labelCol='is_match',
        rawPredictionCol='rawPrediction'
    )
    
    auc = evaluator.evaluate(predictions)
    
    print(f"✅ Model AUC: {auc:.4f}")
    
    # Show feature importance
    feature_importance = model.featureImportances
    print("\n📊 Feature Importance:")
    for i, importance in enumerate(feature_importance):
        print(f"   Feature {i}: {importance:.4f}")
    
    # Show prediction distribution
    pred_counts = predictions.groupBy('prediction').count().collect()
    print("\n📊 Prediction Distribution:")
    for row in pred_counts:
        print(f"   Prediction={row['prediction']}: {row['count']} pairs")
    
    return model, predictions

def demonstrate_active_learning_concept(predictions):
    """Demonstrate active learning concept"""
    print("\n🚀 Step 6: Active Learning Concept")
    print("=" * 50)
    
    # Simulate active learning by selecting uncertain predictions
    uncertain_predictions = predictions.filter(
        (F.col('probability')[1] > 0.3) & (F.col('probability')[1] < 0.7)
    ).limit(20)
    
    print(f"✅ Selected {uncertain_predictions.count()} uncertain pairs for labeling")
    print("💡 In ActiveMatcher, these would be presented to you for labeling")
    
    # Show sample uncertain pairs
    print("\n🔍 Sample Uncertain Pairs (for labeling):")
    uncertain_predictions.select(
        'a_name', 'b_name', 'prediction', 'probability'
    ).show(10, truncate=False)
    
    print("\n💡 Active Learning Process:")
    print("   1. Model identifies uncertain predictions")
    print("   2. User labels these uncertain pairs")
    print("   3. Model retrains with new labels")
    print("   4. Process repeats until desired accuracy")
    print("   5. Typically requires 2-3 hours of labeling")

def main():
    """Main demo execution"""
    print("🎯 MadMatcher Practical Demo")
    print("=" * 60)
    print("This demonstrates practical entity matching concepts:")
    print("1. Data exploration and preparation")
    print("2. Blocking (candidate generation)")
    print("3. Feature engineering")
    print("4. Machine learning pipeline")
    print("5. Active learning concepts")
    print("=" * 60)
    
    # Setup
    spark = setup_spark_session()
    data_path = Path('/Users/riasharma/Desktop/Projects/Entity Matching Research/madmatcher_workspace/sparkly/examples/data/abt_buy')
    
    try:
        # Step 1: Load and explore data
        table_a, table_b, gold = load_and_explore_data(spark, data_path)
        
        # Step 2: Simulate blocking
        candidates = simulate_blocking(table_a, table_b, gold)
        
        # Step 3: Create features
        features = create_features(candidates)
        
        # Step 4: Prepare training data
        train_data, test_data, feature_cols = prepare_training_data(features, gold)
        
        # Step 5: Train and evaluate model
        model, predictions = train_and_evaluate_model(train_data, test_data)
        
        # Step 6: Demonstrate active learning
        demonstrate_active_learning_concept(predictions)
        
        # Summary
        print("\n🎉 MadMatcher Practical Demo Complete!")
        print("=" * 60)
        print("✅ Demonstrated complete entity matching pipeline")
        print("✅ Showed blocking, feature engineering, and ML concepts")
        print("✅ Ready to apply to real-world entity matching problems!")
        print("\n💡 Next Steps:")
        print("   - Install PyLucene for full Sparkly functionality")
        print("   - Explore Delex for advanced blocking strategies")
        print("   - Use MadLib for sophisticated feature engineering")
        print("   - Apply ActiveMatcher for active learning workflows")
        
    except Exception as e:
        print(f"❌ Error in demo: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
