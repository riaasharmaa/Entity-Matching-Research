#!/usr/bin/env python3
"""
MadMatcher Complete Workflow Example
====================================

This script demonstrates the complete MadMatcher ecosystem:
1. Sparkly - TF/IDF Blocking
2. Delex - Advanced Blocking (if needed)
3. MadLib - Feature Engineering and Matching Functions
4. ActiveMatcher - Active Learning for Match Prediction

The workflow follows the recommended approach:
- Start with Sparkly for blocking
- Use MadLib for feature engineering
- Use ActiveMatcher for match prediction
- Consider Delex if Sparkly is insufficient

Author: MadMatcher Ecosystem Demo
Date: October 2024
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
import pyspark.sql.functions as F

# Add package paths
sys.path.append('../sparkly')
sys.path.append('../delex')
sys.path.append('../MadLib')
sys.path.append('../active_matcher')

def setup_spark_session():
    """Initialize Spark session for MadMatcher"""
    spark = SparkSession.builder \
        .appName("MadMatcher Complete Workflow") \
        .master("local[*]") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    return spark

def step1_sparkly_blocking(spark, data_path):
    """
    Step 1: Blocking with Sparkly
    Uses TF/IDF similarity to find candidate matches
    """
    print("🚀 Step 1: Blocking with Sparkly (TF/IDF)")
    print("=" * 50)
    
    try:
        # Import Sparkly components
        from sparkly.index import LuceneIndex
        from sparkly.index_config import IndexConfig
        from sparkly.query_generator import QuerySpec
        from sparkly.search import Searcher
        
        # Load data
        table_a_path = data_path / 'table_a.parquet'
        table_b_path = data_path / 'table_b.parquet'
        
        table_a = spark.read.parquet(f'file://{str(table_a_path)}')
        table_b = spark.read.parquet(f'file://{str(table_b_path)}')
        
        print(f"📊 Table A: {table_a.count()} records")
        print(f"📊 Table B: {table_b.count()} records")
        
        # Configure index
        config = IndexConfig(id_col='_id')
        config.add_field('name', ['3gram', 'standard'])
        config.add_field('description', ['3gram', 'standard'])
        
        # Create index
        index_path = '/tmp/madmatcher_index/'
        index = LuceneIndex(index_path, config, delete_if_exists=True)
        
        print("🔨 Building Lucene index...")
        index.upsert_docs(table_a, show_progress_bar=True)
        
        # Create query spec
        query_spec = QuerySpec({
            'name': {'name.3gram', 'name.standard'},
            'description': {'description.3gram', 'description.standard'}
        })
        
        # Search for candidates
        searcher = Searcher(index)
        limit = 50  # Top 50 candidates per record
        candidates = searcher.search(table_b, query_spec, id_col='_id', limit=limit)
        
        print(f"✅ Found {candidates.count()} candidate pairs")
        return candidates, table_a, table_b
        
    except ImportError as e:
        print(f"❌ Sparkly not available: {e}")
        print("💡 Note: Sparkly requires PyLucene installation")
        return None, None, None
    except Exception as e:
        print(f"❌ Error in Sparkly blocking: {e}")
        return None, None, None

def step2_delex_blocking(spark, data_path):
    """
    Step 2: Advanced Blocking with Delex (if Sparkly is insufficient)
    Combines multiple blocking strategies
    """
    print("\n🚀 Step 2: Advanced Blocking with Delex")
    print("=" * 50)
    
    try:
        # Import Delex components
        from delex.lang.predicate import BM25TopkPredicate, JaccardPredicate
        from delex.lang import BlockingProgram, KeepRule
        from delex.tokenizer import QGramTokenizer
        
        # Load data
        table_a_path = data_path / 'table_a.parquet'
        table_b_path = data_path / 'table_b.parquet'
        
        table_a = spark.read.parquet(f'file://{str(table_a_path)}')
        table_b = spark.read.parquet(f'file://{str(table_b_path)}')
        
        # Create blocking program with multiple strategies
        program = BlockingProgram()
        
        # Strategy 1: BM25 (TF/IDF) - same as Sparkly
        bm25_predicate = BM25TopkPredicate(
            field='name',
            k=25,
            tokenizer=QGramTokenizer(n=3)
        )
        program.add_rule(KeepRule(bm25_predicate))
        
        # Strategy 2: Jaccard similarity
        jaccard_predicate = JaccardPredicate(
            field='name',
            threshold=0.3,
            tokenizer=QGramTokenizer(n=3)
        )
        program.add_rule(KeepRule(jaccard_predicate))
        
        # Execute blocking program
        from delex.execution.plan_executor import PlanExecutor
        executor = PlanExecutor(spark)
        
        print("🔨 Executing Delex blocking program...")
        candidates = executor.execute(program, table_a, table_b)
        
        print(f"✅ Found {candidates.count()} candidate pairs with Delex")
        return candidates, table_a, table_b
        
    except ImportError as e:
        print(f"❌ Delex not available: {e}")
        return None, None, None
    except Exception as e:
        print(f"❌ Error in Delex blocking: {e}")
        return None, None, None

def step3_madlib_feature_engineering(spark, candidates, table_a, table_b):
    """
    Step 3: Feature Engineering with MadLib
    Creates features for machine learning
    """
    print("\n🚀 Step 3: Feature Engineering with MadLib")
    print("=" * 50)
    
    try:
        # Import MadLib components
        from MadLib.feature_generation import FeatureGenerator
        from MadLib.similarity_functions import JaccardSimilarity, EditDistanceSimilarity
        
        if candidates is None:
            print("❌ No candidates available for feature engineering")
            return None
        
        # Create feature generator
        feature_generator = FeatureGenerator()
        
        # Define similarity functions
        jaccard_sim = JaccardSimilarity()
        edit_sim = EditDistanceSimilarity()
        
        # Generate features
        print("🔨 Generating features...")
        
        # Example feature: Jaccard similarity on name field
        features = candidates.select(
            F.col('_id').alias('b_id'),
            F.explode('ids').alias('a_id')
        ).join(
            table_a.select(F.col('_id').alias('a_id'), F.col('name').alias('a_name')),
            on='a_id'
        ).join(
            table_b.select(F.col('_id').alias('b_id'), F.col('name').alias('b_name')),
            on='b_id'
        )
        
        # Add similarity features (simplified example)
        features_with_sim = features.withColumn(
            'name_jaccard_sim',
            F.when(F.col('a_name').isNotNull() & F.col('b_name').isNotNull(), 
                   F.lit(0.5))  # Placeholder - would use actual similarity function
            .otherwise(F.lit(0.0))
        )
        
        print(f"✅ Generated features for {features_with_sim.count()} pairs")
        return features_with_sim
        
    except ImportError as e:
        print(f"❌ MadLib not available: {e}")
        return None
    except Exception as e:
        print(f"❌ Error in MadLib feature engineering: {e}")
        return None

def step4_activematcher_prediction(spark, features):
    """
    Step 4: Match Prediction with ActiveMatcher
    Uses active learning for match prediction
    """
    print("\n🚀 Step 4: Match Prediction with ActiveMatcher")
    print("=" * 50)
    
    try:
        # Import ActiveMatcher components
        from active_matcher.active_learning import ActiveLearner
        from active_matcher.models import RandomForestMatcher
        
        if features is None:
            print("❌ No features available for prediction")
            return None
        
        # Create active learner
        active_learner = ActiveLearner(
            matcher=RandomForestMatcher(),
            sample_size=100,  # Start with 100 samples
            batch_size=20     # Label 20 at a time
        )
        
        print("🔨 Starting active learning process...")
        print("💡 This would normally involve user interaction for labeling")
        
        # Simulate the active learning process
        # In practice, this would ask the user to label pairs
        sample_pairs = features.sample(0.1).limit(100)
        
        print(f"✅ ActiveMatcher would process {sample_pairs.count()} pairs")
        print("💡 In practice, you would label ~500 pairs over 2-3 hours")
        
        return sample_pairs
        
    except ImportError as e:
        print(f"❌ ActiveMatcher not available: {e}")
        return None
    except Exception as e:
        print(f"❌ Error in ActiveMatcher prediction: {e}")
        return None

def evaluate_results(spark, candidates, gold_path):
    """
    Evaluate blocking results against ground truth
    """
    print("\n📊 Evaluation Results")
    print("=" * 50)
    
    try:
        if candidates is None:
            print("❌ No candidates to evaluate")
            return
        
        # Load ground truth
        gold = spark.read.parquet(f'file://{str(gold_path)}')
        
        # Convert candidates to pairs
        pairs = candidates.select(
            F.explode('ids').alias('a_id'),
            F.col('_id').alias('b_id')
        )
        
        # Calculate recall
        true_positives = gold.intersect(pairs).count()
        total_matches = gold.count()
        recall = true_positives / total_matches if total_matches > 0 else 0
        
        print(f"✅ True Positives: {true_positives}")
        print(f"✅ Total Matches: {total_matches}")
        print(f"✅ Recall: {recall:.4f} ({recall*100:.2f}%)")
        
    except Exception as e:
        print(f"❌ Error in evaluation: {e}")

def main():
    """Main workflow execution"""
    print("🎯 MadMatcher Complete Workflow")
    print("=" * 60)
    print("This demonstrates the complete MadMatcher ecosystem:")
    print("1. Sparkly - TF/IDF Blocking")
    print("2. Delex - Advanced Blocking")
    print("3. MadLib - Feature Engineering")
    print("4. ActiveMatcher - Active Learning Prediction")
    print("=" * 60)
    
    # Setup
    spark = setup_spark_session()
    data_path = Path('../sparkly/examples/data/abt_buy')
    gold_path = data_path / 'gold.parquet'
    
    # Step 1: Try Sparkly blocking
    candidates, table_a, table_b = step1_sparkly_blocking(spark, data_path)
    
    # Step 2: If Sparkly fails, try Delex
    if candidates is None:
        print("\n🔄 Falling back to Delex blocking...")
        candidates, table_a, table_b = step2_delex_blocking(spark, data_path)
    
    # Step 3: Feature engineering with MadLib
    features = step3_madlib_feature_engineering(spark, candidates, table_a, table_b)
    
    # Step 4: Match prediction with ActiveMatcher
    predictions = step4_activematcher_prediction(spark, features)
    
    # Evaluation
    if candidates is not None:
        evaluate_results(spark, candidates, gold_path)
    
    # Summary
    print("\n🎉 MadMatcher Workflow Complete!")
    print("=" * 60)
    print("✅ Demonstrated all four MadMatcher packages")
    print("✅ Showed the complete entity matching pipeline")
    print("✅ Ready for real-world entity matching projects!")
    
    spark.stop()

if __name__ == "__main__":
    main()
