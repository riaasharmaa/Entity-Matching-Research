#!/usr/bin/env python3
"""
Quick Start Example for Entity Matching
=======================================

This is a simple, working example that you can run immediately to get started
with entity matching. It demonstrates the core concepts without complex dependencies.

Author: Quick Start Guide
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

def setup_spark():
    """Setup Spark session"""
    spark = SparkSession.builder \
        .appName("Entity Matching Quick Start") \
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

def simple_blocking(table_a, table_b):
    """Simple blocking using exact match on first word"""
    print("\n🚀 Step 1: Simple Blocking")
    print("=" * 30)
    
    # Add blocking key (first word of name)
    table_a_with_key = table_a.withColumn(
        'blocking_key', 
        F.split(F.col('name'), ' ')[0]
    ).withColumnRenamed('_id', 'a_id').withColumnRenamed('name', 'a_name')
    
    table_b_with_key = table_b.withColumn(
        'blocking_key', 
        F.split(F.col('name'), ' ')[0]
    ).withColumnRenamed('_id', 'b_id').withColumnRenamed('name', 'b_name')
    
    # Join on blocking key
    candidates = table_a_with_key.join(
        table_b_with_key, 
        on='blocking_key', 
        how='inner'
    ).select('a_id', 'b_id', 'a_name', 'b_name')
    
    print(f"✅ Generated {candidates.count()} candidate pairs")
    
    return candidates

def create_features(candidates):
    """Create simple features for matching"""
    print("\n🚀 Step 2: Feature Engineering")
    print("=" * 30)
    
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
    print("   - name_length_diff: Difference in name lengths")
    print("   - name_starts_same: Whether names start with same word")
    print("   - name_contains_brand: Whether both names contain same brand")
    
    return features

def prepare_training_data(features, gold):
    """Prepare training data with labels"""
    print("\n🚀 Step 3: Training Data Preparation")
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

def train_model(labeled_data):
    """Train a simple ML model"""
    print("\n🚀 Step 4: Machine Learning")
    print("=" * 30)
    
    # Prepare features
    feature_cols = ['name_length_diff', 'name_starts_same', 'name_contains_brand']
    
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol='features',
        handleInvalid='skip'  # Handle null values
    )
    
    ml_data = assembler.transform(labeled_data)
    
    # Split data
    train_data, test_data = ml_data.randomSplit([0.8, 0.2], seed=42)
    
    # Train model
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
    
    return model, predictions

def main():
    """Main execution"""
    print("🎯 Entity Matching Quick Start")
    print("=" * 50)
    print("This example shows the core entity matching workflow:")
    print("1. Load data")
    print("2. Create blocking (candidate generation)")
    print("3. Engineer features")
    print("4. Train ML model")
    print("5. Evaluate results")
    print("=" * 50)
    
    # Setup
    spark = setup_spark()
    data_path = Path('/Users/riasharma/Desktop/Projects/Entity Matching Research/madmatcher_workspace/sparkly/examples/data/abt_buy')
    
    try:
        # Load data
        table_a, table_b, gold = load_data(spark, data_path)
        
        # Simple blocking
        candidates = simple_blocking(table_a, table_b)
        
        # Create features
        features = create_features(candidates)
        
        # Prepare training data
        labeled_data = prepare_training_data(features, gold)
        
        # Train model
        model, predictions = train_model(labeled_data)
        
        # Summary
        print("\n🎉 Quick Start Complete!")
        print("=" * 50)
        print("✅ Demonstrated complete entity matching pipeline")
        print("✅ Showed blocking, feature engineering, and ML")
        print("✅ Ready to apply to your own data!")
        print("\n💡 Next Steps:")
        print("   - Try with your own dataset")
        print("   - Experiment with different features")
        print("   - Use Sparkly for better blocking")
        print("   - Apply ActiveMatcher for active learning")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
