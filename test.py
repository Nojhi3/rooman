import requests
import sys
import os
import json

def check_gemini_api_key(api_key):
    # Updated to current stable model - gemini-2.0-flash [web:17][web:23]
    url = "https://generativelanguage.googleapis.com/v1/models/gemini-2.0-flash:generateContent?key=" + api_key
    
    headers = {"Content-Type": "application/json"}
    data = {
        "contents": [{
            "parts": [{"text": "Say 'API key working!'"}]
        }]
    }
    
    try:
        response = requests.post(url, headers=headers, json=data, timeout=30)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("✅ API Key is WORKING!")
            print("Response:", result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', 'No text'))
            return True
        else:
            print("❌ API Key FAILED!")
            print("Error:", response.text)
            return False
            
    except requests.exceptions.RequestException as e:
        print("❌ Request failed:", str(e))
        return False
    except Exception as e:
        print("❌ Unexpected error:", str(e))
        return False

# List available models function
def list_available_models(api_key):
    url = f"https://generativelanguage.googleapis.com/v1/models?key={api_key}"
    try:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            models = response.json().get('models', [])
            print("\n📋 Available models that support generateContent:")
            for model in models:
                if 'generateContent' in model.get('supportedGenerationMethods', []):
                    print(f"  • {model['name']}")
        else:
            print("Failed to list models:", response.text)
    except Exception as e:
        print("Error listing models:", str(e))

if __name__ == "__main__":
    api_key = "AIzaSyDnIERqObCqx0nG9jGquUvskoN5A2Xs98A"
    
    if not api_key:
        print("❌ No API key provided!")
        sys.exit(1)
    
    print("🔍 Testing Gemini API key with gemini-2.0-flash...")
    success = check_gemini_api_key(api_key)
    
    if not success:
        print("\n🔄 Trying to list available models...")
        list_available_models(api_key)
    
    sys.exit(0 if success else 1)