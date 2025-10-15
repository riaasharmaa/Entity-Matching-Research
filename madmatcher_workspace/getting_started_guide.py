#!/usr/bin/env python3
"""
Getting Started with Entity Matching
====================================

This guide helps you get started with entity matching problems using the MadMatcher ecosystem.
It provides practical examples and step-by-step instructions for different scenarios.

Author: MadMatcher Getting Started Guide
Date: October 2024
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
import pyspark.sql.functions as F

def setup_spark_session():
    """Initialize Spark session"""
    spark = SparkSession.builder \
        .appName("Entity Matching Getting Started") \
        .master("local[*]") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    return spark

def scenario_1_research_experimentation():
    """Scenario 1: Research & Experimentation"""
    print("🔬 SCENARIO 1: Research & Experimentation")
    print("=" * 50)
    print()
    print("🎯 Goal: Understand and experiment with entity matching")
    print()
    print("📋 What to do:")
    print("   1. Start with the demo datasets (ABT-Buy, DBLP-ACM)")
    print("   2. Try different blocking strategies")
    print("   3. Experiment with feature engineering")
    print("   4. Compare different ML algorithms")
    print("   5. Analyze performance metrics")
    print()
    print("🛠️ Tools to use:")
    print("   - Sparkly: Try different analyzers (3gram, standard, etc.)")
    print("   - MadLib: Experiment with similarity functions")
    print("   - ActiveMatcher: Test active learning")
    print("   - Delex: Try complex blocking programs")
    print()
    print("📊 Metrics to track:")
    print("   - Recall: How many true matches did we find?")
    print("   - Precision: How many of our matches are correct?")
    print("   - F1-Score: Harmonic mean of precision and recall")
    print("   - Runtime: How long does processing take?")
    print()
    print("💡 Example experiments:")
    print("   - Compare 3gram vs standard tokenizers")
    print("   - Test different k values in top-k blocking")
    print("   - Try different similarity functions")
    print("   - Experiment with feature combinations")

def scenario_2_production_application():
    """Scenario 2: Production Application"""
    print("\n🏭 SCENARIO 2: Production Application")
    print("=" * 50)
    print()
    print("🎯 Goal: Build a production-ready entity matching system")
    print()
    print("📋 What to do:")
    print("   1. Understand your specific data and requirements")
    print("   2. Build and test on sample data")
    print("   3. Optimize for your use case")
    print("   4. Deploy and monitor")
    print("   5. Iterate and improve")
    print()
    print("🛠️ Tools to use:")
    print("   - Sparkly: For scalable blocking")
    print("   - MadLib: For custom feature engineering")
    print("   - ActiveMatcher: For minimal labeling")
    print("   - Delex: For complex business rules")
    print()
    print("📊 Production considerations:")
    print("   - Scalability: Can it handle your data size?")
    print("   - Accuracy: Does it meet your requirements?")
    print("   - Latency: How fast does it need to be?")
    print("   - Maintenance: How easy is it to update?")
    print()
    print("💡 Example use cases:")
    print("   - Customer deduplication")
    print("   - Product matching across catalogs")
    print("   - Record linkage in healthcare")
    print("   - Fraud detection")

def scenario_3_academic_research():
    """Scenario 3: Academic Research"""
    print("\n🎓 SCENARIO 3: Academic Research")
    print("=" * 50)
    print()
    print("🎯 Goal: Contribute to entity matching research")
    print()
    print("📋 What to do:")
    print("   1. Identify research gaps")
    print("   2. Develop new algorithms or improvements")
    print("   3. Evaluate on standard benchmarks")
    print("   4. Publish and share results")
    print("   5. Contribute to open source")
    print()
    print("🛠️ Tools to use:")
    print("   - MadMatcher ecosystem as baseline")
    print("   - Standard datasets for evaluation")
    print("   - Research papers for inspiration")
    print("   - Academic collaborations")
    print()
    print("📊 Research areas:")
    print("   - New blocking algorithms")
    print("   - Advanced similarity functions")
    print("   - Deep learning approaches")
    print("   - Active learning improvements")
    print("   - Scalability optimizations")
    print()
    print("💡 Example research directions:")
    print("   - Transformer-based entity matching")
    print("   - Federated entity matching")
    print("   - Real-time entity matching")
    print("   - Multi-modal entity matching")

def practical_next_steps():
    """Practical next steps for getting started"""
    print("\n🚀 PRACTICAL NEXT STEPS")
    print("=" * 50)
    print()
    print("1️⃣ IMMEDIATE ACTIONS (Today):")
    print("   - Run the demo scripts we created")
    print("   - Explore the example datasets")
    print("   - Try different parameters")
    print("   - Read the MadMatcher documentation")
    print()
    print("2️⃣ SHORT TERM (This Week):")
    print("   - Install PyLucene for full Sparkly functionality")
    print("   - Try the MadLib examples")
    print("   - Experiment with ActiveMatcher")
    print("   - Join the MadMatcher community")
    print()
    print("3️⃣ MEDIUM TERM (This Month):")
    print("   - Apply to your own dataset")
    print("   - Build a complete pipeline")
    print("   - Optimize for your use case")
    print("   - Document your findings")
    print()
    print("4️⃣ LONG TERM (Ongoing):")
    print("   - Contribute to open source")
    print("   - Share your experiences")
    print("   - Help others get started")
    print("   - Stay updated with research")

def create_your_own_experiment():
    """Guide for creating your own experiment"""
    print("\n🧪 CREATE YOUR OWN EXPERIMENT")
    print("=" * 50)
    print()
    print("📋 Step-by-step guide:")
    print()
    print("1. Choose your dataset:")
    print("   - Use ABT-Buy or DBLP-ACM for learning")
    print("   - Or prepare your own data")
    print()
    print("2. Define your experiment:")
    print("   - What are you trying to improve?")
    print("   - What metrics will you use?")
    print("   - What are your hypotheses?")
    print()
    print("3. Set up your environment:")
    print("   - Use the MadMatcher workspace")
    print("   - Install required dependencies")
    print("   - Prepare your data")
    print()
    print("4. Run your experiment:")
    print("   - Start with baseline (Sparkly + simple features)")
    print("   - Try different configurations")
    print("   - Record your results")
    print()
    print("5. Analyze and iterate:")
    print("   - Compare results")
    print("   - Identify what works")
    print("   - Try new approaches")
    print("   - Document findings")

def main():
    """Main guide execution"""
    print("🎯 Getting Started with Entity Matching")
    print("=" * 60)
    print("Welcome to the world of entity matching!")
    print("This guide will help you get started with practical entity matching work.")
    print("=" * 60)
    
    # Show different scenarios
    scenario_1_research_experimentation()
    scenario_2_production_application()
    scenario_3_academic_research()
    practical_next_steps()
    create_your_own_experiment()
    
    print("\n🎉 You're Ready to Start!")
    print("=" * 60)
    print("✅ You have the MadMatcher ecosystem set up")
    print("✅ You understand the different approaches")
    print("✅ You know the practical next steps")
    print("✅ You're ready to tackle entity matching problems!")
    print()
    print("💡 Remember:")
    print("   - Start simple and iterate")
    print("   - Experiment and learn")
    print("   - Share your experiences")
    print("   - Have fun with the process!")

if __name__ == "__main__":
    main()
