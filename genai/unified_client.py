"""
Unified GenAI Client with Automatic Fallback

Purpose:
    Single interface that tries Gemini → Ollama → Rule-based fallback.
    Always returns an explanation, never crashes.

Fallback Strategy:
    1. Try Gemini (if API key exists)
    2. If Gemini fails → Try Ollama (if server available)
    3. If both fail → Use rule-based templates
    4. Always return something actionable
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_TEMPERATURE,
    GEMINI_MAX_TOKENS,
    OLLAMA_URL,
    OLLAMA_MODEL,
    OLLAMA_TEMPERATURE,
    OLLAMA_MAX_TOKENS,
    GENAI_SYSTEM_INSTRUCTION,
    EXPLANATION_PROMPT_TEMPLATE,
    BULK_EXPLANATION_PROMPT_TEMPLATE,
    get_fallback_explanation,
    get_fallback_bulk_explanation,
    get_audit_context,
    ENABLE_AUTO_FALLBACK
)


class UnifiedGenAIClient:
    """
    Unified client that automatically falls back between backends.
    
    Priority order:
        1. Gemini (cloud, fast)
        2. Ollama (local, private)
        3. Rule-based (always works)
    """
    
    def __init__(self):
        """Initialize with backend detection."""
        
        self.gemini_available = False
        self.ollama_available = False
        self.gemini_client = None
        self.ollama_client = None
        
        print("\n" + "="*60)
        print("INITIALIZING GENAI CLIENT WITH AUTO-FALLBACK")
        print("="*60)
        
        # Try to initialize Gemini
        if GEMINI_API_KEY:
            try:
                from genai.gemini_client import GeminiClient
                self.gemini_client = GeminiClient()
                success, msg = self.gemini_client.test_connection()
                if success:
                    self.gemini_available = True
                    print("✓ Gemini available (primary)")
                else:
                    print(f"✗ Gemini unavailable: {msg}")
            except Exception as e:
                print(f"✗ Gemini initialization failed: {str(e)[:100]}")
        else:
            print("✗ Gemini API key not set")
        
        # Try to initialize Ollama
        if ENABLE_AUTO_FALLBACK:
            try:
                from genai.ollama_client import OllamaClient
                self.ollama_client = OllamaClient()
                success, msg = self.ollama_client.test_connection()
                if success:
                    self.ollama_available = True
                    print("✓ Ollama available (fallback)")
                else:
                    print(f"✗ Ollama unavailable: {msg[:100]}")
            except Exception as e:
                print(f"✗ Ollama initialization failed: {str(e)[:100]}")
        
        # Fallback to rule-based
        if not self.gemini_available and not self.ollama_available:
            print("⚠ Using rule-based explanations (no GenAI available)")
        
        print("="*60 + "\n")
    
    
    def explain_risk(self, prediction_dict):
        """
        Generate explanation with automatic fallback.
        
        Args:
            prediction_dict: Prediction data
        
        Returns:
            tuple: (explanation_text, backend_used)
        """
        
        # Try Gemini first
        if self.gemini_available:
            try:
                start = time.time()
                explanation = self.gemini_client.explain_risk(prediction_dict)
                elapsed = time.time() - start
                
                if explanation and len(explanation) > 50:  # Sanity check
                    return explanation, f"Gemini ({elapsed:.1f}s)"
            except Exception as e:
                print(f"Gemini failed: {str(e)[:100]}")
        
        # Try Ollama if Gemini failed
        if self.ollama_available and ENABLE_AUTO_FALLBACK:
            try:
                start = time.time()
                explanation = self.ollama_client.explain_risk(prediction_dict)
                elapsed = time.time() - start
                
                if explanation and len(explanation) > 50:
                    return explanation, f"Ollama ({elapsed:.1f}s)"
            except Exception as e:
                print(f"Ollama failed: {str(e)[:100]}")
        
        # Fallback to rule-based
        explanation = get_fallback_explanation(prediction_dict)
        return explanation, "Rule-based"
    
    
    def explain_bulk(self, predictions, module_name, audit_standard):
        """
        Generate bulk testing strategy with automatic fallback.
        
        Args:
            predictions: List of predictions
            module_name: Module name
            audit_standard: Standard name
        
        Returns:
            tuple: (strategy_text, backend_used)
        """
        
        # Try Gemini first
        if self.gemini_available:
            try:
                start = time.time()
                strategy = self.gemini_client.explain_bulk(
                    predictions, module_name, audit_standard
                )
                elapsed = time.time() - start
                
                if strategy and len(strategy) > 50:
                    return strategy, f"Gemini ({elapsed:.1f}s)"
            except Exception as e:
                print(f"Gemini failed: {str(e)[:100]}")
        
        # Try Ollama if Gemini failed
        if self.ollama_available and ENABLE_AUTO_FALLBACK:
            try:
                start = time.time()
                strategy = self.ollama_client.explain_bulk(
                    predictions, module_name, audit_standard
                )
                elapsed = time.time() - start
                
                if strategy and len(strategy) > 50:
                    return strategy, f"Ollama ({elapsed:.1f}s)"
            except Exception as e:
                print(f"Ollama failed: {str(e)[:100]}")
        
        # Fallback to rule-based
        strategy = get_fallback_bulk_explanation(
            predictions, module_name, audit_standard
        )
        return strategy, "Rule-based"
    
    
    def get_status(self):
        """
        Get current backend availability status.
        
        Returns:
            dict with availability info
        """
        return {
            'gemini_available': self.gemini_available,
            'ollama_available': self.ollama_available,
            'primary_backend': 'Gemini' if self.gemini_available else 'Ollama' if self.ollama_available else 'Rule-based'
        }


def main():
    """Test the unified client."""
    
    print("\n" + "="*70)
    print("UNIFIED GENAI CLIENT TEST")
    print("="*70)
    
    # Initialize
    client = UnifiedGenAIClient()
    
    # Show status
    status = client.get_status()
    print("\nBackend Status:")
    print(f"  Gemini: {'✓ Available' if status['gemini_available'] else '✗ Unavailable'}")
    print(f"  Ollama: {'✓ Available' if status['ollama_available'] else '✗ Unavailable'}")
    print(f"  Primary: {status['primary_backend']}")
    
    # Test single explanation
    print("\n" + "="*70)
    print("TEST 1: Single Sub-Module Explanation")
    print("="*70)
    
    sample_prediction = {
        'Submodule_Name': 'Revenue Recognition',
        'Module_Name': 'Financial Reporting',
        'Audit_Standard': 'PCAOB',
        'Risk_Level': 'High',
        'Confidence': 0.97,
        'Historical_Defect_Count': 15,
        'Avg_Defect_Severity': 4.2,
        'Avg_Time_To_Fix_Days': 9,
        'Change_Frequency': 8,
        'Dependency_Impact': 9
    }
    
    explanation, backend = client.explain_risk(sample_prediction)
    
    print(f"\nUsing: {backend}")
    print("\nExplanation:")
    print("-" * 70)
    print(explanation)
    print("-" * 70)
    
    # Test bulk strategy
    print("\n" + "="*70)
    print("TEST 2: Bulk Testing Strategy")
    print("="*70)
    
    sample_predictions = [
        {
            'Submodule_Name': 'Revenue Recognition',
            'Risk_Level': 'High',
            'Confidence': 0.97,
            'Historical_Defect_Count': 15,
            'Avg_Defect_Severity': 4.2,
            'Avg_Time_To_Fix_Days': 9,
            'Change_Frequency': 8,
            'Dependency_Impact': 9
        },
        {
            'Submodule_Name': 'Tax Computation',
            'Risk_Level': 'High',
            'Confidence': 0.94,
            'Historical_Defect_Count': 17,
            'Avg_Defect_Severity': 4.4,
            'Avg_Time_To_Fix_Days': 12,
            'Change_Frequency': 9,
            'Dependency_Impact': 8
        },
        {
            'Submodule_Name': 'Expense Allocation',
            'Risk_Level': 'Medium',
            'Confidence': 0.88,
            'Historical_Defect_Count': 8,
            'Avg_Defect_Severity': 3.1,
            'Avg_Time_To_Fix_Days': 5,
            'Change_Frequency': 6,
            'Dependency_Impact': 7
        },
        {
            'Submodule_Name': 'Client Onboarding',
            'Risk_Level': 'Low',
            'Confidence': 0.92,
            'Historical_Defect_Count': 4,
            'Avg_Defect_Severity': 2.2,
            'Avg_Time_To_Fix_Days': 3,
            'Change_Frequency': 3,
            'Dependency_Impact': 4
        }
    ]
    
    strategy, backend = client.explain_bulk(
        sample_predictions,
        module_name="Financial Reporting",
        audit_standard="PCAOB"
    )
    
    print(f"\nUsing: {backend}")
    print("\nTesting Strategy:")
    print("-" * 70)
    print(strategy)
    print("-" * 70)
    
    print("\n" + "="*70)
    print("TEST COMPLETE")
    print("="*70)
    print("\nThe unified client successfully provides explanations")
    print("regardless of which backend is available.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()