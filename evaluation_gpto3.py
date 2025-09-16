#!/usr/bin/env python3
"""
LLM Response Evaluation Script
Evaluates LLM responses against ground truth answers using Precision, Recall, and F1-score.
Saves results in organized Excel files with two sheets: metrics and detailed results.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re
import json
import logging
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LLMEvaluator:
    def __init__(self, 
                 llm_results_dir: str = "gpto3_results",
                 answers_dir: str = "datasets_answer", 
                 output_dir: str = "gpto3_evaluation"):
        self.llm_results_dir = Path(llm_results_dir)
        self.answers_dir = Path(answers_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Dataset name mapping. The files have to be in same folder as the script
        self.dataset_mapping = {
    'gsm8k': 'gsm8k_original',
    'gsm8k_symbolic': 'gsm_symbolic',  
    'gsm': 'gsm_symbolic',             
    'omni_math': 'omni_math',
    'math_500': 'math_500',
    
}
        
    

    def sanitize_for_excel(self, text: str) -> str:
        """Sanitize any text for Excel compatibility while preserving answer tags"""
        if pd.isna(text) or text == '':
            return ''
        
        text = str(text)
        
        
        text = re.sub(r'\\[a-zA-Z]+\{[^}]*\}', '', text)  
        text = re.sub(r'\\[a-zA-Z]+', '', text)           
        
        
        problematic_chars = ['$', '{', '}', '\\', '^', '_', '|', '"', '\n', '\r', '\t']
        for char in problematic_chars:
            text = text.replace(char, '')
        
        # Clean up extra spaces
        text = re.sub(r'\s+', ' ', text.strip())
        
        return text

    def extract_llm_answer(self, response: str) -> Optional[str]:
        """Extract numerical answer from LLM response using <answer> tags and fallback patterns"""
        
        if pd.isna(response) or response == '':
            return None
        
        response = str(response)
        
        # First, try to extract from <answer> tags
        answer_pattern = r"<answer>(.*?)</answer>"
        matches = re.findall(answer_pattern, response, re.IGNORECASE | re.DOTALL)
        if matches:
            answer_text = matches[-1].strip()
            # Extract number from the answer tag content
            numbers = re.findall(r"([+-]?\d+(?:\.\d+)?)", answer_text)
            if numbers:
                return numbers[-1]
        
        # Fallback patterns
        patterns = [
            r'"final_answer":\s*"<answer>(.*?)</answer>"',
            r'"final_answer":\s*"(.*?)"',
            r"The final answer is\s*([+-]?\d+(?:\.\d+)?)",
            r"#### ([+-]?\d+(?:\.\d+)?)",
            r"Answer:\s*([+-]?\d+(?:\.\d+)?)",
            r"Final answer:\s*([+-]?\d+(?:\.\d+)?)",
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            if matches:
                match_text = matches[-1].strip()
                numbers = re.findall(r"([+-]?\d+(?:\.\d+)?)", match_text)
                if numbers:
                    return numbers[-1]
        
        # Last resort: find the last number in the response
        numbers = re.findall(r"([+-]?\d+(?:\.\d+)?)", response)
        if numbers:
            return numbers[-1]
        
        return None
    
    def extract_ground_truth_answer(self, answer: str) -> Optional[str]:
        """Extract numerical answer from ground truth answer"""
        
        if pd.isna(answer) or answer == '':
            return None
        
        answer = str(answer)
        
        # Common patterns in mathematical answers
        patterns = [
            r"#### ([+-]?\d+(?:\.\d+)?)",  # GSM8K format
            r"The answer is\s*([+-]?\d+(?:\.\d+)?)",
            r"Answer:\s*([+-]?\d+(?:\.\d+)?)",
            r"Final answer:\s*([+-]?\d+(?:\.\d+)?)",
            r"\$([+-]?\d+(?:\.\d+)?)\$",  # LaTeX format
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, answer, re.IGNORECASE)
            if matches:
                return matches[-1]
        
        # Last resort: find the last number in the answer
        numbers = re.findall(r"([+-]?\d+(?:\.\d+)?)", answer)
        if numbers:
            return numbers[-1]
        
        return None
    
    def compare_answers(self, llm_answer: str, ground_truth: str) -> bool:
        """Compare LLM answer with ground truth"""
        
        if llm_answer is None or ground_truth is None:
            return False
        
        try:
            llm_num = float(llm_answer)
            gt_num = float(ground_truth)
            # Allow small floating point differences
            return abs(llm_num - gt_num) < 0.01
        except (ValueError, TypeError):
            # If not numbers, do string comparison
            return str(llm_answer).strip().lower() == str(ground_truth).strip().lower()
    
    def load_ground_truth(self, dataset_name: str) -> pd.DataFrame:
        """Load ground truth answers for a dataset"""
        
        answer_dataset_name = self.dataset_mapping.get(dataset_name, dataset_name)
        dataset_path = self.answers_dir / answer_dataset_name
        
        if not dataset_path.exists():
            logger.error(f"Ground truth directory not found: {dataset_path}")
            return pd.DataFrame()
        
        # Try to load combined.csv first, then individual files
        combined_file = dataset_path / "combined.csv"
        if combined_file.exists():
            logger.info(f"Loading ground truth from {combined_file}")
            return pd.read_csv(combined_file)
        
        # Load individual files and combine
        csv_files = list(dataset_path.glob("*.csv"))
        if not csv_files:
            logger.error(f"No CSV files found in {dataset_path}")
            return pd.DataFrame()
        
        all_data = []
        for csv_file in csv_files:
            if csv_file.name != "combined.csv":  # Skip combined file if it exists
                df = pd.read_csv(csv_file)
                all_data.append(df)
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            logger.info(f"Loaded ground truth: {len(combined_df)} records from {len(all_data)} files")
            return combined_df
        
        return pd.DataFrame()
    
    def load_llm_responses(self, dataset_name: str) -> Dict[str, pd.DataFrame]:
        """Load all LLM response files for a dataset"""
        
        dataset_path = self.llm_results_dir / dataset_name
        if not dataset_path.exists():
            logger.error(f"LLM results directory not found: {dataset_path}")
            return {}
        
        csv_files = list(dataset_path.glob("*.csv"))
        if not csv_files:
            logger.error(f"No CSV files found in {dataset_path}")
            return {}
        
        results = {}
        for csv_file in csv_files:
            # Extract configuration from filename
            # Format: dataset_noiselevel_method.csv
            config_name = csv_file.stem
            if config_name.startswith(f"{self.dataset_mapping.get(dataset_name, dataset_name)}_"):
                config_key = config_name[len(f"{self.dataset_mapping.get(dataset_name, dataset_name)}_"):]
            else:
                config_key = config_name
            
            df = pd.read_csv(csv_file)
            results[config_key] = df
            logger.info(f"Loaded LLM responses: {config_key} ({len(df)} records)")
        
        return results
    
    def evaluate_responses(self, llm_df: pd.DataFrame, ground_truth_df: pd.DataFrame, 
                          config_name: str) -> Tuple[Dict, pd.DataFrame]:
        """Evaluate LLM responses against ground truth"""
        
        logger.info(f"Evaluating {config_name}...")
        
        # Merge based on index (assuming same order)
        if len(llm_df) != len(ground_truth_df):
            logger.warning(f"Length mismatch: LLM({len(llm_df)}) vs Ground Truth({len(ground_truth_df)})")
            # Take minimum length
            min_len = min(len(llm_df), len(ground_truth_df))
            llm_df = llm_df.head(min_len)
            ground_truth_df = ground_truth_df.head(min_len)
        
        detailed_results = []
        y_true = []
        y_pred = []
        
        for idx in range(len(llm_df)):
            llm_row = llm_df.iloc[idx]
            gt_row = ground_truth_df.iloc[idx]
            
            # Extract answers
            llm_response = llm_row.get('llm_response', '')
            llm_answer = self.extract_llm_answer(llm_response)
            ground_truth = self.extract_ground_truth_answer(gt_row.get('answer', ''))
            
            # Compare answers
            is_correct = self.compare_answers(llm_answer, ground_truth)
            
            # Store detailed result
            detailed_result = {
    'index': idx,
    'question': self.sanitize_for_excel(gt_row.get('question', '')),           # Sanitize question
    'llm_response': self.sanitize_for_excel(llm_response),                     # Sanitize LLM response  
    'actual_answer': self.sanitize_for_excel(gt_row.get('answer', '')),        # Sanitize actual answer
    'llm_answer': llm_answer if llm_answer is not None else 'NOT_EXTRACTED',
    'ground_truth_numeric': ground_truth if ground_truth is not None else 'NOT_EXTRACTED',
    'is_correct': is_correct,
    'config': config_name
}
            detailed_results.append(detailed_result)
            
            # For sklearn metrics (1 = correct, 0 = incorrect)
            y_true.append(1)  # Ground truth is always correct
            y_pred.append(1 if is_correct else 0)
        
        # Calculate metrics
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Since we're evaluating correctness (binary classification)
        # Precision = TP / (TP + FP) = Correct predictions / Total predictions
        # Recall = TP / (TP + FN) = Correct predictions / Total ground truth
        # F1 = 2 * (precision * recall) / (precision + recall)
        
        accuracy = accuracy_score(y_true, y_pred)
        
        # For binary classification where all true labels are 1:
        correct_count = sum(y_pred)
        total_count = len(y_pred)
        
        precision = correct_count / total_count if total_count > 0 else 0
        recall = correct_count / total_count if total_count > 0 else 0  # Same as accuracy in this case
        f1 = f1_score(y_true, y_pred, average='binary') if total_count > 0 else 0
        
        metrics = {
            'config': config_name,
            'total_questions': total_count,
            'correct_answers': correct_count,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'error_rate': 1 - accuracy
        }
        
        detailed_df = pd.DataFrame(detailed_results)
        
        logger.info(f"  Results: {correct_count}/{total_count} correct (Accuracy: {accuracy:.3f}, F1: {f1:.3f})")
        
        return metrics, detailed_df
    
    def evaluate_dataset(self, dataset_name: str):
        """Evaluate all configurations for a single dataset"""
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating dataset: {dataset_name}")
        logger.info(f"{'='*60}")
        
        # Load ground truth
        ground_truth_df = self.load_ground_truth(dataset_name)
        if ground_truth_df.empty:
            logger.error(f"No ground truth data found for {dataset_name}")
            return
        
        # Load LLM responses
        llm_responses = self.load_llm_responses(dataset_name)
        if not llm_responses:
            logger.error(f"No LLM responses found for {dataset_name}")
            return
        
        # Create output directory for this dataset
        dataset_output_dir = self.output_dir / dataset_name
        dataset_output_dir.mkdir(exist_ok=True)
        
        all_metrics = []
        all_detailed_results = []
        
        # Evaluate each configuration
        for config_name, llm_df in llm_responses.items():
            metrics, detailed_df = self.evaluate_responses(llm_df, ground_truth_df, config_name)
            all_metrics.append(metrics)
            all_detailed_results.append(detailed_df)
        
        # Combine results
        metrics_df = pd.DataFrame(all_metrics)
        detailed_combined_df = pd.concat(all_detailed_results, ignore_index=True)
        
        # Save to Excel with two sheets
        excel_path = dataset_output_dir / f"{dataset_name}_evaluation.xlsx"
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # Sheet 1: Overall metrics
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
            
            # Sheet 2: Detailed results
            detailed_combined_df.to_excel(writer, sheet_name='Detailed_Results', index=False)
        
        # Also save as CSV files
        metrics_df.to_csv(dataset_output_dir / f"{dataset_name}_metrics.csv", index=False)
        detailed_combined_df.to_csv(dataset_output_dir / f"{dataset_name}_detailed.csv", index=False)
        
        logger.info(f"✅ Saved results to {excel_path}")
        logger.info(f"   - Metrics sheet: {len(metrics_df)} configurations")
        logger.info(f"   - Detailed sheet: {len(detailed_combined_df)} evaluations")
        
        return metrics_df, detailed_combined_df
    
    def evaluate_all_datasets(self):
        """Evaluate all available datasets"""
        
        logger.info("Starting evaluation of all datasets...")
        logger.info(f"LLM results directory: {self.llm_results_dir}")
        logger.info(f"Ground truth directory: {self.answers_dir}")
        logger.info(f"Output directory: {self.output_dir}")
        
        # Find available datasets
        available_datasets = [d.name for d in self.llm_results_dir.iterdir() if d.is_dir()]
        logger.info(f"Available datasets: {available_datasets}")
        
        successful = 0
        failed = 0
        overall_summary = []
        
        for dataset_name in available_datasets:
            try:
                logger.info(f"\n🔍 Processing {dataset_name}...")
                metrics_df, detailed_df = self.evaluate_dataset(dataset_name)
                
                if metrics_df is not None and not metrics_df.empty:
                    successful += 1
                    
                    # Add to overall summary
                    for _, row in metrics_df.iterrows():
                        summary_entry = {
                            'dataset': dataset_name,
                            'configuration': row['config'],
                            'accuracy': row['accuracy'],
                            'precision': row['precision'],
                            'recall': row['recall'],
                            'f1_score': row['f1_score'],
                            'total_questions': row['total_questions'],
                            'correct_answers': row['correct_answers']
                        }
                        overall_summary.append(summary_entry)
                else:
                    failed += 1
                    
            except Exception as e:
                logger.error(f"Failed to evaluate {dataset_name}: {e}")
                failed += 1
        
        # Save overall summary
        if overall_summary:
            summary_df = pd.DataFrame(overall_summary)
            summary_path = self.output_dir / "overall_summary.xlsx"
            
            with pd.ExcelWriter(summary_path, engine='openpyxl') as writer:
                summary_df.to_excel(writer, sheet_name='Overall_Results', index=False)
                
                # Create pivot table for easier analysis
                pivot_df = summary_df.pivot_table(
                    index=['dataset'], 
                    columns=['configuration'], 
                    values=['accuracy', 'f1_score'], 
                    aggfunc='mean'
                ).round(4)
                
                pivot_df.to_excel(writer, sheet_name='Summary_Pivot')
            
            summary_df.to_csv(self.output_dir / "overall_summary.csv", index=False)
            logger.info(f"📊 Overall summary saved to {summary_path}")
        
        logger.info(f"\n{'='*60}")
        logger.info("EVALUATION COMPLETE!")
        logger.info(f"{'='*60}")
        logger.info(f"Successfully evaluated: {successful} datasets")
        logger.info(f"Failed: {failed} datasets")
        logger.info(f"Results saved to: {self.output_dir}")

def main():
    """Main function to run the evaluation"""
    
    print("LLM Response Evaluation Script")
    print("=" * 60)
    
    # Configuration
    llm_results_dir = "gpto3_results"
    answers_dir = "datasets_answer"
    output_dir = "gpto3_evaluation"
    
    print(f"LLM Results: {llm_results_dir}")
    print(f"Ground Truth: {answers_dir}")
    print(f"Output: {output_dir}")
    print()
    
    # Check directories
    if not Path(llm_results_dir).exists():
        print(f"❌ LLM results directory not found: {llm_results_dir}")
        return
    
    if not Path(answers_dir).exists():
        print(f"❌ Ground truth directory not found: {answers_dir}")
        return
    
    # Initialize evaluator
    evaluator = LLMEvaluator(llm_results_dir, answers_dir, output_dir)
    
    # Run evaluation
    evaluator.evaluate_all_datasets()
    
    print(f"\n🎉 Evaluation complete!")
    print(f"Check '{output_dir}' for results:")
    print(f"  - Individual dataset folders with Excel files")
    print(f"  - overall_summary.xlsx with combined results")

if __name__ == "__main__":
    main()