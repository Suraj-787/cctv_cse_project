#!/usr/bin/env python3
"""
Standalone script to verify already saved alert frames using AI (OpenRouter or Gemini).
Use this to re-verify frames without re-running the entire detection process.
"""

import os
import sys
import glob
import json

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from verifier.gemini_verifier import verify_event, provider_label, parse_verdict, PROVIDER, OPENROUTER_API_KEY, GEMINI_API_KEY

def verify_violations(alerts_dir, violation_type):
    """Verify saved frames for a specific violation type"""
    
    print(f"\n{'='*60}")
    print(f"🔍 VERIFYING {violation_type.upper()} FRAMES")
    print(f"{'='*60}")
    print(f"📂 Looking in: {alerts_dir}")
    
    # Get all saved alert images from the specified directory
    image_paths = sorted(glob.glob(os.path.join(alerts_dir, "*.jpg")))
    
    if not image_paths:
        print(f"⚠️  No {violation_type} alert frames found")
        print(f"   Expected location: {alerts_dir}")
        return False
    
    print(f"📸 Found {len(image_paths)} frames to verify\n")
    
    try:
        verification_result = verify_event(image_paths, violation_type=violation_type)
        
        print("="*60)
        print(f"🤖 {provider_label().upper()} AI RESPONSE - {violation_type.upper()}")
        print("="*60)
        
        if 'text' in verification_result:
            response_text = verification_result['text']
            print(f"Model: {verification_result.get('model')}")
            print(f"\nRaw Response:\n{response_text}\n")
            
            result = parse_verdict(response_text)
            if result:
                print("="*60)
                print("📊 VERIFICATION SUMMARY")
                print("="*60)
                print(f"   Violation Type: {result.get('violation', 'unknown').upper()}")
                print(f"   Confidence: {result.get('confidence', 0):.1%}")
                print(f"   Reason: {result.get('reason', 'N/A')}")
                print(f"   Frames Analyzed: {verification_result.get('frames_sent', len(image_paths))} of {len(image_paths)} saved")
                print("="*60)
                
                violation = result.get('violation', 'none').lower()
                confidence = result.get('confidence', 0)
                
                if violation == violation_type.lower() and confidence > 0.6:
                    print(f"\n✅ VERDICT: {violation_type.upper()} CONFIRMED by AI")
                    print(f"   Confidence Level: {confidence:.1%}")
                elif violation == violation_type.lower():
                    print(f"\n⚠️  VERDICT: Possible {violation_type.lower()} but low confidence")
                    print(f"   Confidence Level: {confidence:.1%}")
                else:
                    print(f"\n❌ VERDICT: No actual {violation_type.lower()} detected")
                    print(f"   AI Classification: {violation}")
                
                return True
            else:
                print(f"Could not parse a verdict. Full response:\n{response_text}")
                return True
        elif 'error' in verification_result:
            err = verification_result['error']
            print(f"❌ {provider_label()} API error {err.get('code')} ({err.get('status')}): {err.get('message')}")
            return False
        else:
            print("⚠️  Unexpected response format:")
            print(json.dumps(verification_result, indent=2))
            return False
            
    except Exception as e:
        print(f"❌ Error during verification: {e}")
        print("   Please check the API key for your verifier provider in .env")
        return False

def main():
    """Main function to verify all saved frames"""
    
    print("\n" + "="*60)
    print("AI FRAME VERIFICATION TOOL")
    print("="*60)
    print("\nThis tool verifies already saved alert frames")
    print("without re-running the detection process.\n")
    
    # Get project root
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # Define alert directories
    fight_alerts_dir = os.path.join(project_root, "data", "alerts", "fight")
    phone_alerts_dir = os.path.join(project_root, "data", "alerts", "phone")
    
    # Check if directories exist
    if not os.path.exists(fight_alerts_dir) and not os.path.exists(phone_alerts_dir):
        print("❌ Error: No alert directories found")
        print(f"   Expected: {fight_alerts_dir}")
        print(f"   Expected: {phone_alerts_dir}")
        print("\n   Please run the detection script first to generate alert frames.")
        sys.exit(1)
    
    # Check for API key
    key_name = "OPENROUTER_API_KEY" if PROVIDER == "openrouter" else "GEMINI_API_KEY"
    api_key = OPENROUTER_API_KEY if PROVIDER == "openrouter" else GEMINI_API_KEY
    
    if not api_key:
        print(f"❌ Error: {key_name} not found in .env file")
        print("   Please add your API key to the .env file")
        sys.exit(1)
    
    print(f"✅ API Key found")
    
    # Verify fight frames
    fight_verified = False
    if os.path.exists(fight_alerts_dir):
        fight_verified = verify_violations(fight_alerts_dir, "Fight")
    
    # Verify phone frames
    phone_verified = False
    if os.path.exists(phone_alerts_dir):
        phone_verified = verify_violations(phone_alerts_dir, "Phone")
    
    # Final summary
    print("\n" + "="*60)
    print("VERIFICATION COMPLETE")
    print("="*60)
    
    if fight_verified or phone_verified:
        print("✅ All available frames have been verified")
    else:
        print("⚠️  Verification completed with issues")
    
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
