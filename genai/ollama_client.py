"""
Ollama Client - Production Ready for DeepSeek R1

Features:
- DeepSeek <think> tag removal
- Extended timeout for reasoning models
- Graceful error handling
- Connection validation
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import re
import time

from config import (
    OLLAMA_URL,
    OLLAMA_MODEL,
    OLLAMA_TEMPERATURE,
    OLLAMA_MAX_TOKENS,
    OLLAMA_TIMEOUT,
    GENAI_SYSTEM_INSTRUCTION,
    EXPLANATION_PROMPT_TEMPLATE,
    BULK_EXPLANATION_PROMPT_TEMPLATE,
    get_audit_context
)


class OllamaClient:
    """
    Production-ready Ollama client optimized for DeepSeek R1.
    """
    
    def __init__(self):
        """Initialize Ollama client."""
        
        self.url = OLLAMA_URL
        self.model = OLLAMA_MODEL
        self.temperature = OLLAMA_TEMPERATURE
        self.max_tokens = OLLAMA_MAX_TOKENS
        self.timeout = OLLAMA_TIMEOUT
        self.system_instruction = GENAI_SYSTEM_INSTRUCTION
    
    
    def _clean_deepseek_response(self, text):
        """
        Remove <think>...</think> tags from DeepSeek R1 responses.
        
        DeepSeek R1 outputs reasoning in <think> tags before the answer.
        We only want the final answer.
        
        Args:
            text: Raw response from DeepSeek
        
        Returns:
            Cleaned text without reasoning tags
        """
        
        if not text:
            return ""
        
        # Remove <think>...</think> blocks (case-insensitive, multiline)
        cleaned = re.sub(
            r'<think>.*?</think>', 
            '', 
            text, 
            flags=re.DOTALL | re.IGNORECASE
        )
        
        # Remove any remaining XML-like tags
        cleaned = re.sub(r'<[^>]+>', '', cleaned)
        
        # Clean up extra whitespace
        cleaned = re.sub(r'\n\s*\n\s*\n+', '\n\n', cleaned)
        cleaned = cleaned.strip()
        
        return cleaned
    
    
    def _call_ollama(self, prompt, retry_count=1):
        """
        Call Ollama API with error handling and retry logic.
        
        Args:
            prompt: User prompt
            retry_count: Number of retries on failure
        
        Returns:
            Generated text (cleaned)
        
        Raises:
            ConnectionError: If cannot connect to Ollama
            TimeoutError: If request times out
            RuntimeError: If API returns error
        """
        
        # Combine system instruction with user prompt
        full_prompt = f"{self.system_instruction}\n\n{prompt}"
        
        payload = {
            "model": self.model,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens
            }
        }
        
        last_error = None
        
        for attempt in range(retry_count + 1):
            try:
                # Make request with extended timeout
                response = requests.post(
                    f"{self.url}/api/generate",
                    json=payload,
                    timeout=self.timeout
                )
                
                response.raise_for_status()
                
                # Parse response
                result = response.json()
                raw_text = result.get('response', '')
                
                if not raw_text:
                    raise ValueError("Empty response from Ollama")
                
                # Clean DeepSeek reasoning tags
                cleaned_text = self._clean_deepseek_response(raw_text)
                
                # Validate cleaned text is substantial
                if len(cleaned_text) < 30:
                    raise ValueError(f"Response too short after cleaning: {cleaned_text[:50]}")
                
                return cleaned_text
            
            except requests.exceptions.Timeout:
                last_error = TimeoutError(
                    f"Ollama request timed out after {self.timeout} seconds. "
                    f"DeepSeek reasoning models can take 1-3 minutes for complex queries."
                )
                
                if attempt < retry_count:
                    time.sleep(2)
                    continue
                else:
                    raise last_error
            
            except requests.exceptions.ConnectionError:
                raise ConnectionError(
                    f"Cannot connect to Ollama at {self.url}. "
                    f"Ensure Ollama is running: 'ollama serve' and model is pulled: 'ollama pull {self.model}'"
                )
            
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 404:
                    raise RuntimeError(
                        f"Model '{self.model}' not found. "
                        f"Pull it with: ollama pull {self.model}"
                    )
                else:
                    raise RuntimeError(f"Ollama API error: {str(e)}")
            
            except Exception as e:
                last_error = RuntimeError(f"Ollama error: {str(e)}")
                
                if attempt < retry_count:
                    time.sleep(2)
                    continue
                else:
                    raise last_error
        
        # Should not reach here
        raise last_error if last_error else RuntimeError("Unknown error")
    
    
    def explain_risk(self, prediction_dict):
        """
        Generate explanation for single sub-module.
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
        
        return self._call_ollama(prompt)
    
    
    def explain_bulk(self, predictions, module_name, audit_standard):
        """
        Generate bulk testing strategy.
        """
        
        # Validate inputs
        if not predictions or len(predictions) == 0:
            raise ValueError("Empty predictions list")
        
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
            f"  - {p.get('Submodule_Name', 'Unknown')}: {p.get('Risk_Level', 'Unknown')} "
            f"({p.get('Historical_Defect_Count', 0)} defects)"
            for p in top_3
        ])
        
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
        
        return self._call_ollama(prompt)
    
    
    def test_connection(self):
        """
        Test Ollama server connection and model availability.
        
        Returns:
            tuple: (success: bool, message: str)
        """
        
        try:
            # Try to list models
            response = requests.get(f"{self.url}/api/tags", timeout=5)
            response.raise_for_status()
            
            models_data = response.json()
            available_models = [m['name'] for m in models_data.get('models', [])]
            
            # Check if our model is available
            if self.model in available_models:
                return True, f"Ollama connected ({self.model} ready)"
            else:
                return False, (
                    f"Ollama connected but model '{self.model}' not found. "
                    f"Pull it with: ollama pull {self.model}"
                )
        
        except requests.exceptions.ConnectionError:
            return False, (
                f"Cannot connect to Ollama at {self.url}. "
                f"Start Ollama: 'ollama serve'"
            )
        
        except Exception as e:
            return False, f"Connection test failed: {str(e)[:100]}"


if __name__ == "__main__":
    """Test Ollama client."""
    
    print("\n" + "="*70)
    print("OLLAMA CLIENT TEST (DeepSeek R1)")
    print("="*70)
    
    client = OllamaClient()
    
    # Test connection
    print("\nTesting connection...")
    success, msg = client.test_connection()
    print(f"  {msg}")
    
    if not success:
        print("\n✗ Cannot proceed - Ollama not available")
        print("\nTo fix:")
        print("  1. Install Ollama: https://ollama.ai")
        print("  2. Start server: ollama serve")
        print(f"  3. Pull model: ollama pull {OLLAMA_MODEL}")
        exit(1)
    
    # Test single explanation
    print("\n" + "="*70)
    print("TEST: Single Explanation")
    print("="*70)
    print("(This may take 30-90 seconds for DeepSeek reasoning)")
    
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
    
    try:
        start = time.time()
        explanation = client.explain_risk(test_pred)
        elapsed = time.time() - start
        
        print(f"\nGenerated in {elapsed:.1f}s:")
        print(f"\n{explanation}")
        
        print("\n" + "="*70)
        print("✓ Ollama client working correctly")
        print("="*70)
    
    except TimeoutError as e:
        print(f"\n⚠ Timeout: {str(e)}")
        print("Increase timeout in config.py if needed")
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        exit(1)