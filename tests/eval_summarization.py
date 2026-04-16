"""
tests/eval_summarization.py
Quantitative evaluation script for the summarization tool.
Uses ROUGE scores to measure summary overlap against a reference text.

Usage:
    python -m tests.eval_summarization
"""

import sys
from rouge_score import rouge_scorer
from tools.summarizer import summarizer

def evaluate_summary(text: str, reference_summary: str):
    print("Generating summary via Agent LLM (this may take a moment)...")
    try:
        # The summarizer tool expects a dictionary with a single key 'text' 
        # or a single string if we invoke it directly. Let's pass the string.
        generated_summary = summarizer.invoke(text)
    except Exception as e:
        print(f"Error invoking summarizer: {e}")
        sys.exit(1)
    
    print("\n" + "="*50)
    print("--- Generated Summary ---")
    print(generated_summary)
    
    print("\n" + "="*50)
    print("--- Reference Summary ---")
    print(reference_summary)
    
    print("\n" + "="*50)
    print("--- ROUGE Scores ---")
    
    # Calculate ROUGE scores
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference_summary, generated_summary)
    
    for key, score in scores.items():
        print(f"{key.upper()}:")
        print(f"  Precision: {score.precision:.4f}")
        print(f"  Recall:    {score.recall:.4f}")
        print(f"  F1-Score:  {score.fmeasure:.4f}")

if __name__ == "__main__":
    sample_text = """
    Few-shot learning (FSL) is a subfield of machine learning that aims to train models 
    to recognize fresh objects or ideas given minimal training examples. FSL holds a lot of 
    promise in domains where data is sparse or expensive to collect, such as medical imaging. 
    In medical imaging, acquiring large datasets of labeled CT or MRI scans is often hindered 
    by privacy concerns and high annotation costs by clinical experts. By deploying FSL, 
    neural networks can generalise to detect rare diseases from only a handful of examples, 
    significantly reducing the barrier to entry for AI-assisted diagnostics.
    """
    
    reference = """
    Few-shot learning (FSL) trains machine learning models with minimal examples. It is 
    especially valuable in medical imaging, where large, expertly-labeled datasets are 
    difficult to collect due to privacy issues and high costs. Utilizing FSL allows neural 
    networks to identify rare diseases from minimal data, lowering the barrier for 
    AI diagnostics.
    """
    
    evaluate_summary(sample_text, reference)
