#!/usr/bin/env python3
"""
Simple MadMatcher Demo
======================

This script demonstrates the MadMatcher ecosystem concepts with a working example.
It shows the complete entity matching pipeline without complex dependencies.

Author: MadMatcher Simple Demo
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
        .appName("MadMatcher Simple Demo") \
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
    
    # Show sample data
    print("\n🔍 Table A Sample:")
    table_a.show(3, truncate=False)
    
    print("\n🔍 Table B Sample:")
    table_b.show(3, truncate=False)
    
    return table_a, table_b, gold

def create_simple_blocking(table_a, table_b):
    """Create simple blocking using exact match on first word"""
    print("\n🚀 Step 2: Simple Blocking Strategy")
    print("=" * 50)
    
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
    print(f"📊 Reduction ratio: {candidates.count() / (table_a.count() * table_b.count()):.6f}")
    
    # Show sample candidates
    print("\n🔍 Sample Candidates:")
    candidates.show(5, truncate=False)
    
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
        'name_starts_same',
        F.when(
            F.split(F.lower('a_name'), ' ')[0] == F.split(F.lower('b_name'), ' ')[0],
            1
        ).otherwise(0)
    ).withColumn(
        'description_length_diff',
        F.abs(F.length('a_description') - F.length('b_description'))
    ).withColumn(
        'name_contains_brand',
        F.when(
            (F.lower('a_name').contains('sony') & F.lower('b_name').contains('sony')) |
            (F.lower('a_name').contains('bose') & F.lower('b_name').contains('bose')) |
            (F.lower('a_name').contains('linksys') & F.lower('b_name').contains('linksys')) |
            (F.lower('a_name').contains('netgear') & F.lower('b_name').contains('netgear')),
            1
        ).otherwise(0)
    )
    
    print("✅ Created features:")
    print("   - name_length_diff: Absolute difference in name lengths")
    print("   - name_starts_same: Whether names start with same word")
    print("   - description_length_diff: Absolute difference in description lengths")
    print("   - name_contains_brand: Whether both names contain same brand")
    
    # Show feature statistics
    print("\n📊 Feature Statistics:")
    features.select(
        'name_length_diff', 'name_starts_same', 'description_length_diff', 'name_contains_brand'
    ).describe().show()
    
    return features

def prepare_training_data(features, gold):
    """Prepare training data with labels"""
    print("\n🚀 Step 4: Training Data Preparation")
    print("=" * 50)
    
    # Add labels based on ground truth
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
    
    # Prepare features for ML
    feature_cols = ['name_length_diff', 'name_starts_same', 
                   'description_length_diff', 'name_contains_brand']
    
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
    
    # Show prediction distribution
    pred_counts = predictions.groupBy('prediction').count().collect()
    print("\n📊 Prediction Distribution:")
    for row in pred_counts:
        print(f"   Prediction={row['prediction']}: {row['count']} pairs")
    
    return model, predictions

def demonstrate_madmatcher_concepts():
    """Demonstrate MadMatcher ecosystem concepts"""
    print("\n🚀 Step 6: MadMatcher Ecosystem Concepts")
    print("=" * 50)
    
    print("🎯 MadMatcher Ecosystem Overview:")
    print("   1. SPARKLY - TF/IDF Blocking")
    print("      - Uses BM25 similarity for fast top-k search")
    print("      - Builds Lucene indexes for scalability")
    print("      - Best for: Single blocking strategy, large datasets")
    print()
    print("   2. DELEX - Advanced Blocking")
    print("      - Combines multiple blocking strategies")
    print("      - Built on top of Sparkly")
    print("      - Best for: Complex blocking requirements")
    print()
    print("   3. MADLIB - Feature Engineering & Matching")
    print("      - Library of EM functions")
    print("      - Supports multiple runtime environments")
    print("      - Best for: Custom feature engineering")
    print()
    print("   4. ACTIVEMATCHER - Active Learning")
    print("      - Solves labeling data problem")
    print("      - Scales to 100M-1B tuple pairs")
    print("      - Best for: No existing training data")
    print()
    print("💡 Recommended Workflow:")
    print("   1. Start with Sparkly for blocking")
    print("   2. Use MadLib for feature engineering")
    print("   3. Use ActiveMatcher for match prediction")
    print("   4. Consider Delex if Sparkly is insufficient")

def main():
    """Main demo execution"""
    print("🎯 MadMatcher Simple Demo")
    print("=" * 60)
    print("This demonstrates practical entity matching concepts:")
    print("1. Data exploration and preparation")
    print("2. Simple blocking (candidate generation)")
    print("3. Feature engineering")
    print("4. Machine learning pipeline")
    print("5. MadMatcher ecosystem concepts")
    print("=" * 60)
    
    # Setup
    spark = setup_spark_session()
    data_path = Path('/Users/riasharma/Desktop/Projects/Entity Matching Research/madmatcher_workspace/sparkly/examples/data/abt_buy')
    
    try:
        # Step 1: Load and explore data
        table_a, table_b, gold = load_and_explore_data(spark, data_path)
        
        # Step 2: Create simple blocking
        candidates = create_simple_blocking(table_a, table_b)
        
        # Step 3: Create features
        features = create_features(candidates)
        
        # Step 4: Prepare training data
        train_data, test_data, feature_cols = prepare_training_data(features, gold)
        
        # Step 5: Train and evaluate model
        model, predictions = train_and_evaluate_model(train_data, test_data)
        
        # Step 6: Demonstrate MadMatcher concepts
        demonstrate_madmatcher_concepts()
        
        # Summary
        print("\n🎉 MadMatcher Simple Demo Complete!")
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
