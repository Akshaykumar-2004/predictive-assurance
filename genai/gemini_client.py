"""
Gemini API Client - Production Ready

Features:
- Graceful error handling
- Retry logic with exponential backoff
- Response validation
- Timeout handling
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time

# Try to import google-genai
try:
    import google.genai as genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_TEMPERATURE,
    GEMINI_MAX_TOKENS,
    GENAI_SYSTEM_INSTRUCTION,
    EXPLANATION_PROMPT_TEMPLATE,
    BULK_EXPLANATION_PROMPT_TEMPLATE,
    get_audit_context
)


class GeminiClient:
    """
    Production-ready Gemini client with error handling and retries.
    """
    
    def __init__(self):
        """Initialize Gemini client with validation."""
        
        if not GENAI_AVAILABLE:
            raise ImportError(
                "google-genai package not installed. "
                "Install with: pip install google-genai"
            )
        
        if not GEMINI_API_KEY or GEMINI_API_KEY == "":
            raise ValueError(
                "Gemini API key not set. "
                "Set environment variable: $env:GEMINI_API_KEY = 'your_key'"
            )
        
        try:
            # Initialize client
            self.client = genai.Client(api_key=GEMINI_API_KEY)
            self.model_name = GEMINI_MODEL
            
            # Generation config
            self.generation_config = types.GenerateContentConfig(
                temperature=GEMINI_TEMPERATURE,
                max_output_tokens=GEMINI_MAX_TOKENS,
                system_instruction=GENAI_SYSTEM_INSTRUCTION
            )
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Gemini client: {str(e)}")
    
    
    def _generate_with_retry(self, prompt, max_retries=2):
        """
        Generate content with retry logic.
        
        Args:
            prompt: User prompt
            max_retries: Maximum retry attempts
        
        Returns:
            Generated text
        
        Raises:
            RuntimeError: If all retries fail
        """
        
        last_error = None
        
        for attempt in range(max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=self.generation_config
                )
                
                # Validate response
                if not response or not response.text:
                    raise ValueError("Empty response from Gemini API")
                
                text = response.text.strip()
                
                # Sanity check: response should be substantial
                if len(text) < 30:
                    raise ValueError(f"Response too short: {text}")
                
                return text
            
            except Exception as e:
                last_error = e
                
                if attempt < max_retries:
                    # Exponential backoff
                    wait_time = (2 ** attempt) * 0.5
                    time.sleep(wait_time)
                    continue
                else:
                    break
        
        # All retries failed
        raise RuntimeError(f"Gemini API failed after {max_retries+1} attempts: {str(last_error)}")
    
    
    def explain_risk(self, prediction_dict):
        """
        Generate explanation for single sub-module with error handling.
        """
        
        # Validate input
        required_fields = [
            'Risk_Level', 'Confidence', 'Submodule_Name',
            'Historical_Defect_Count', 'Avg_Defect_Severity',
            'Avg_Time_To_Fix_Days', 'Change_Frequency', 'Dependency_Impact'
        ]
        
        for field in required_fields:
            if field not in prediction_dict:
                raise ValueError(f"Missing required field: {field}")
        
        # Get audit context
        module_name = prediction_dict.get('Module_Name', '')
        audit_ctx = get_audit_context(module_name)
        
        # Format prompt with audit context
        prompt = EXPLANATION_PROMPT_TEMPLATE.format(
            risk_level=prediction_dict['Risk_Level'],
            confidence=int(prediction_dict['Confidence'] * 100),
            submodule_name=prediction_dict['Submodule_Name'],
            module_name=module_name,
            audit_standard=prediction_dict.get('Audit_Standard', 'N/A'),
            defect_count=prediction_dict['Historical_Defect_Count'],
            severity=prediction_dict['Avg_Defect_Severity'],
            fix_days=prediction_dict['Avg_Time_To_Fix_Days'],
            change_freq=prediction_dict['Change_Frequency'],
            dependency=prediction_dict['Dependency_Impact'],
            relevant_standards=audit_ctx['standards'],
            key_risks=audit_ctx['key_risks'],
            assertions=audit_ctx['assertions'],
            common_defects=audit_ctx['common_defects']
        )
        
        # Generate with retry
        return self._generate_with_retry(prompt)
    
    
    def explain_bulk(self, predictions, module_name, audit_standard):
        """
        Generate bulk testing strategy with error handling.
        """
        
        # Validate inputs
        if not predictions or len(predictions) == 0:
            raise ValueError("Empty predictions list")
        
        if not module_name or not audit_standard:
            raise ValueError("Module name and audit standard required")
        
        # Get audit context
        audit_ctx = get_audit_context(module_name)
        
        # Count by risk level
        risk_counts = {'High': 0, 'Medium': 0, 'Low': 0}
        for pred in predictions:
            risk_level = pred.get('Risk_Level', 'Unknown')
            if risk_level in risk_counts:
                risk_counts[risk_level] += 1
        
        # Sort and get top 3
        sorted_preds = sorted(
            predictions,
            key=lambda x: (
                {'High': 0, 'Medium': 1, 'Low': 2}.get(x.get('Risk_Level', 'Medium'), 1),
                -x.get('Confidence', 0)
            )
        )
        
        top_3 = sorted_preds[:3]
        top_risks_text = "\n".join([
            f"  - {p.get('Submodule_Name', 'Unknown')}: {p.get('Risk_Level', 'Unknown')} risk "
            f"({int(p.get('Confidence', 0)*100)}% confidence, "
            f"{p.get('Historical_Defect_Count', 0)} defects)"
            for p in top_3
        ])
        
        # Format prompt with audit context
        prompt = BULK_EXPLANATION_PROMPT_TEMPLATE.format(
            total_count=len(predictions),
            module_name=module_name,
            audit_standard=audit_standard,
            high_count=risk_counts['High'],
            medium_count=risk_counts['Medium'],
            low_count=risk_counts['Low'],
            top_risks=top_risks_text,
            relevant_standards=audit_ctx['standards'],
            key_risks=audit_ctx['key_risks'],
            assertions=audit_ctx['assertions']
        )
        
        # Generate with retry
        return self._generate_with_retry(prompt)
    
    
    def test_connection(self):
        """
        Test Gemini API connection.
        
        Returns:
            tuple: (success: bool, message: str)
        """
        
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents="Reply with only: OK",
                config=self.generation_config
            )
            
            if response and response.text:
                return True, f"Gemini API connected ({self.model_name})"
            else:
                return False, "Empty response from Gemini"
        
        except Exception as e:
            error_msg = str(e)
            
            # Provide helpful error messages
            if "API_KEY_INVALID" in error_msg or "401" in error_msg:
                return False, "Invalid API key"
            elif "quota" in error_msg.lower():
                return False, "API quota exceeded"
            elif "timeout" in error_msg.lower():
                return False, "Connection timeout"
            else:
                return False, f"Connection failed: {error_msg[:100]}"


if __name__ == "__main__":
    """Test Gemini client."""
    
    print("\n" + "="*70)
    print("GEMINI CLIENT TEST")
    print("="*70)
    
    try:
        client = GeminiClient()
        
        # Test connection
        print("\nTesting connection...")
        success, msg = client.test_connection()
        print(f"  {msg}")
        
        if not success:
            print("\n✗ Cannot proceed with tests - connection failed")
            exit(1)
        
        # Test single explanation
        print("\n" + "="*70)
        print("TEST: Single Explanation")
        print("="*70)
        
        test_pred = {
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
        
        explanation = client.explain_risk(test_pred)
        print(f"\n{explanation}")
        
        print("\n" + "="*70)
        print("✓ Gemini client working correctly")
        print("="*70)
    
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        exit(1)