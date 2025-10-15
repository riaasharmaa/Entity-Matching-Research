#!/usr/bin/env python3
"""
Sparkly Tutorial Implementation
==============================

This script follows the exact step-by-step tutorial you provided for using Sparkly.
It demonstrates both Sparkly Manual and Sparkly Auto approaches.

Based on: Sparkly Tutorial Version 1.0, July 7, 2025, by Dev Ahluwalia
"""

import sys
import os
from pathlib import Path
from pyspark.sql import SparkSession
import pyspark.sql.functions as F

# Add Sparkly to path
sys.path.append('../sparkly')

def step1_create_spark_session():
    """Step 1: Creating a Spark Session"""
    print("🚀 Step 1: Creating a Spark Session")
    print("=" * 50)
    
    spark = SparkSession.builder\
        .master('local[*]')\
        .appName('Sparkly Tutorial')\
        .getOrCreate()
    
    print("✅ Spark session created successfully!")
    print(f"   - Master: local[*]")
    print(f"   - App Name: Sparkly Tutorial")
    
    return spark

def step2_loading_data_preprocessing(spark, data_path):
    """Step 2: Loading Data + Preprocessing"""
    print("\n🚀 Step 2: Loading Data + Preprocessing")
    print("=" * 50)
    
    # Load data from Parquet files
    table_a_path = data_path / 'table_a.parquet'
    table_b_path = data_path / 'table_b.parquet'
    gold_path = data_path / 'gold.parquet'
    
    print("📊 Loading data from Parquet files...")
    table_a = spark.read.parquet(f'file://{str(table_a_path)}')
    table_b = spark.read.parquet(f'file://{str(table_b_path)}')
    gold = spark.read.parquet(f'file://{str(gold_path)}')
    
    print(f"✅ Table A: {table_a.count()} records")
    print(f"✅ Table B: {table_b.count()} records")
    print(f"✅ Ground Truth: {gold.count()} matches")
    
    # Show schemas
    print("\n🔍 Table A Schema:")
    table_a.printSchema()
    
    print("\n🔍 Table B Schema:")
    table_b.printSchema()
    
    # Show sample data
    print("\n🔍 Table A Sample:")
    table_a.show(3, truncate=False)
    
    print("\n🔍 Table B Sample:")
    table_b.show(3, truncate=False)
    
    return table_a, table_b, gold

def step3a_sparkly_manual(spark, table_a, table_b):
    """Step 3a: Sparkly Manual - Building Index + Creating Query Spec"""
    print("\n🚀 Step 3a: Sparkly Manual")
    print("=" * 50)
    
    try:
        # Import Sparkly components
        from sparkly.index import LuceneIndex
        from sparkly.index_config import IndexConfig
        from sparkly.query_generator import QuerySpec
        from sparkly.search import Searcher
        
        print("✅ Sparkly components imported successfully!")
        
        # Step 3.1: Choosing Index Fields
        print("\n📋 Step 3.1: Choosing Index Fields")
        print("   - We'll index 'name' and 'description' fields")
        print("   - These fields exist in both tables A and B")
        
        # Step 3.2: Choosing Analyzers
        print("\n📋 Step 3.2: Choosing Analyzers")
        print("   - Using '3gram' and 'standard' analyzers")
        print("   - 3gram: Good for short strings and misspellings")
        print("   - standard: Good for longer strings")
        analyzers = ['3gram', 'standard']
        
        # Step 3.3.1: Creating the Index Configuration
        print("\n📋 Step 3.3.1: Creating the Index Configuration")
        config = IndexConfig(id_col='_id')
        config.add_field('name', analyzers)
        config.add_field('description', analyzers)
        print("✅ Index configuration created!")
        print("   - ID column: _id")
        print("   - Indexed fields: name, description")
        print("   - Analyzers: 3gram, standard")
        
        # Step 3.4: Creating the Index
        print("\n📋 Step 3.4: Creating the Index")
        index_path = '/tmp/sparkly_tutorial_index/'
        index = LuceneIndex(index_path=index_path, config=config, delete_if_exists=True)
        print(f"✅ Index object created at: {index_path}")
        
        print("🔨 Building index on table A...")
        index.upsert_docs(df=table_a, show_progress_bar=True)
        print("✅ Index built successfully!")
        
        # Step 3.5: Creating the Query Specification
        print("\n📋 Step 3.5: Creating the Query Specification")
        query_spec = QuerySpec({
            'name': {'name.3gram', 'name.standard'},
            'description': {'description.3gram', 'description.standard'}
        })
        print("✅ Query specification created!")
        print("   - name field: searches name.3gram and name.standard")
        print("   - description field: searches description.3gram and description.standard")
        
        return index, query_spec
        
    except ImportError as e:
        print(f"❌ Sparkly not available: {e}")
        print("💡 Note: This requires PyLucene installation")
        return None, None
    except Exception as e:
        print(f"❌ Error in Sparkly Manual: {e}")
        return None, None

def step3b_sparkly_auto(spark, table_a, table_b):
    """Step 3b: Sparkly Auto - Automatic Index and Query Spec"""
    print("\n🚀 Step 3b: Sparkly Auto")
    print("=" * 50)
    
    try:
        # Import Sparkly components
        from sparkly.index import LuceneIndex
        from sparkly.index_optimizer import IndexOptimizer
        
        print("✅ Sparkly Auto components imported successfully!")
        
        # Step 3.1: Creating the Index
        print("\n📋 Step 3.1: Creating the Index with Sparkly Auto")
        index_optimizer = IndexOptimizer(False)  # False because tables A and B are different
        
        print("🔨 Generating optimal index configuration...")
        config = index_optimizer.make_index_config(table_a, id_col='_id')
        print("✅ Optimal index configuration generated!")
        
        # Create the index
        index_path = '/tmp/sparkly_auto_index/'
        index = LuceneIndex(index_path=index_path, config=config, delete_if_exists=True)
        print(f"✅ Index object created at: {index_path}")
        
        print("🔨 Building index on table A...")
        index.upsert_docs(df=table_a, show_progress_bar=True)
        print("✅ Index built successfully!")
        
        # Step 3.2: Creating the Query Specification
        print("\n📋 Step 3.2: Creating the Query Specification with Sparkly Auto")
        print("🔨 Optimizing query specification...")
        query_spec = index_optimizer.optimize(index=index, table=table_b)
        print("✅ Optimal query specification generated!")
        
        # Show what the optimizer chose
        print(f"📊 Optimizer chose: {query_spec.to_dict()}")
        
        return index, query_spec
        
    except ImportError as e:
        print(f"❌ Sparkly Auto not available: {e}")
        print("💡 Note: This requires PyLucene installation")
        return None, None
    except Exception as e:
        print(f"❌ Error in Sparkly Auto: {e}")
        return None, None

def step4_performing_blocking(index, query_spec, table_b, limit=50):
    """Step 4: Performing Blocking"""
    print("\n🚀 Step 4: Performing Blocking")
    print("=" * 50)
    
    try:
        from sparkly.search import Searcher
        
        # Create searcher
        searcher = Searcher(index)
        print("✅ Searcher created successfully!")
        
        # Perform blocking
        print(f"🔍 Searching for top-{limit} candidates for each record in table B...")
        candidates = searcher.search(table_b, query_spec, id_col='_id', limit=limit)
        
        print(f"✅ Blocking completed!")
        print(f"   - Found candidates for {candidates.count()} records in table B")
        print(f"   - Each record has up to {limit} candidate matches")
        
        # Show sample results
        print("\n🔍 Sample Blocking Results:")
        candidates.show(5, truncate=False)
        
        return candidates
        
    except Exception as e:
        print(f"❌ Error in blocking: {e}")
        return None

def step5_saving_blocking_output(candidates, output_path='./blocking_output.parquet'):
    """Step 5: Saving Blocking Output"""
    print("\n🚀 Step 5: Saving Blocking Output")
    print("=" * 50)
    
    try:
        candidates.write.mode("overwrite").parquet(output_path)
        print(f"✅ Blocking output saved to: {output_path}")
        print("   - Format: Parquet (recommended for performance)")
        print("   - Mode: overwrite (replaces existing file)")
        
        return True
        
    except Exception as e:
        print(f"❌ Error saving output: {e}")
        return False

def evaluate_blocking_results(candidates, gold):
    """Evaluate blocking results against ground truth"""
    print("\n📊 Evaluating Blocking Results")
    print("=" * 50)
    
    try:
        # Convert candidates to pairs
        pairs = candidates.select(
            F.explode('ids').alias('a_id'),
            F.col('_id').alias('b_id')
        )
        
        # Calculate recall
        true_positives = gold.intersect(pairs).count()
        total_matches = gold.count()
        recall = true_positives / total_matches if total_matches > 0 else 0
        
        print(f"✅ Evaluation Results:")
        print(f"   - True Positives: {true_positives}")
        print(f"   - Total Matches: {total_matches}")
        print(f"   - Recall: {recall:.4f} ({recall*100:.2f}%)")
        
        # Calculate reduction ratio
        total_pairs = candidates.count() * candidates.select('ids').first()['ids'].__len__() if candidates.count() > 0 else 0
        original_pairs = 1081 * 1092  # Table A * Table B sizes
        reduction_ratio = total_pairs / original_pairs if original_pairs > 0 else 0
        
        print(f"   - Reduction Ratio: {reduction_ratio:.6f}")
        print(f"   - Search Space Reduced by: {(1-reduction_ratio)*100:.2f}%")
        
    except Exception as e:
        print(f"❌ Error in evaluation: {e}")

def demonstrate_boost_map(query_spec):
    """Demonstrate boost map usage"""
    print("\n🚀 Optional: Boost Map Usage")
    print("=" * 50)
    
    try:
        # Add boost map to give more weight to name field
        query_spec.boost_map = {
            ('name', 'name.3gram'): 0.6,
            ('name', 'name.standard'): 0.4,
            ('description', 'description.3gram'): 0.3,
            ('description', 'description.standard'): 0.2
        }
        
        print("✅ Boost map applied!")
        print("   - name.3gram: weight 0.6 (highest priority)")
        print("   - name.standard: weight 0.4")
        print("   - description.3gram: weight 0.3")
        print("   - description.standard: weight 0.2")
        print("💡 This gives more importance to name matching than description matching")
        
    except Exception as e:
        print(f"❌ Error applying boost map: {e}")

def main():
    """Main tutorial execution"""
    print("🎯 Sparkly Tutorial Implementation")
    print("=" * 60)
    print("Following the step-by-step tutorial for Sparkly blocking")
    print("=" * 60)
    
    # Setup
    spark = step1_create_spark_session()
    data_path = Path('/Users/riasharma/Desktop/Projects/Entity Matching Research/madmatcher_workspace/sparkly/examples/data/abt_buy')
    
    try:
        # Step 2: Load data
        table_a, table_b, gold = step2_loading_data_preprocessing(spark, data_path)
        
        # Step 3: Try Sparkly Manual first
        print("\n" + "="*60)
        print("TRYING SPARKLY MANUAL APPROACH")
        print("="*60)
        index, query_spec = step3a_sparkly_manual(spark, table_a, table_b)
        
        # If Sparkly Manual fails, try Sparkly Auto
        if index is None:
            print("\n" + "="*60)
            print("FALLING BACK TO SPARKLY AUTO APPROACH")
            print("="*60)
            index, query_spec = step3b_sparkly_auto(spark, table_a, table_b)
        
        # If we have a working index, continue with blocking
        if index is not None and query_spec is not None:
            # Optional: Demonstrate boost map
            demonstrate_boost_map(query_spec)
            
            # Step 4: Perform blocking
            candidates = step4_performing_blocking(index, query_spec, table_b, limit=50)
            
            if candidates is not None:
                # Step 5: Save output
                step5_saving_blocking_output(candidates)
                
                # Evaluate results
                evaluate_blocking_results(candidates, gold)
                
                # Summary
                print("\n🎉 Sparkly Tutorial Complete!")
                print("=" * 60)
                print("✅ Successfully demonstrated:")
                print("   - Spark session creation")
                print("   - Data loading and preprocessing")
                print("   - Index building (Manual or Auto)")
                print("   - Query specification creation")
                print("   - Blocking execution")
                print("   - Results saving and evaluation")
                print("\n💡 Next Steps:")
                print("   - Experiment with different analyzers")
                print("   - Try different k values (limit)")
                print("   - Test boost maps for field weighting")
                print("   - Apply to your own datasets")
            else:
                print("❌ Blocking failed - cannot proceed")
        else:
            print("❌ Index creation failed - PyLucene required")
            print("💡 Install PyLucene to use full Sparkly functionality")
    
    except Exception as e:
        print(f"❌ Error in tutorial: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
