import cv2
import time
import sys
import os

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from detectors.fight_detector import (
    FightDetector, 
    pose_detector, 
    normalize_coordinates,
    mp_drawing,
    mp_pose,
    mp_drawing_styles
)
from detectors.phone_detector import (
    HybridPhoneDetector,
    hand_detector,
    yolo_model
)
from utils.frame_saver import send_alert
from verifier.gemini_verifier import verify_event, provider_label, parse_verdict
import glob
import json

def process_video(video_path, max_frames=None, show_output=True):
    """Process video and detect fights and phone usage"""
    
    # Get project root and setup alerts directories
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fight_alerts_dir = os.path.join(project_root, "data", "alerts", "fight")
    phone_alerts_dir = os.path.join(project_root, "data", "alerts", "phone")
    
    # Also check src/data/alerts locations
    src_fight_alerts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "alerts", "fight")
    src_phone_alerts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "alerts", "phone")
    
    # Clear previous alert frames from all possible locations
    for alert_path in [fight_alerts_dir, phone_alerts_dir, src_fight_alerts_dir, src_phone_alerts_dir]:
        if os.path.exists(alert_path):
            for file in glob.glob(os.path.join(alert_path, "*.jpg")):
                os.remove(file)
            print(f"🗑️  Cleared previous alert frames from {alert_path}")
    
    # Ensure directories exist
    os.makedirs(fight_alerts_dir, exist_ok=True)
    os.makedirs(phone_alerts_dir, exist_ok=True)

    # Open video
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Error: Could not open video")
        return

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"📹 Video Info:")
    print(f"   Resolution: {frame_width}x{frame_height}")
    print(f"   FPS: {fps}")
    print(f"   Total Frames: {total_frames}")
    print(f"   Duration: {total_frames/fps:.2f} seconds\n")

    # Initialize detectors
    fight_detector = FightDetector()
    phone_detector = HybridPhoneDetector()

    frame_num = 0
    start_time = time.time()

    print("🔍 Starting detection...\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if max_frames and frame_num >= max_frames:
            break

        frame_num += 1
        # Use video time (not wall-clock) so alert cooldowns mean real seconds of footage,
        # independent of processing speed or the pause while an alert is displayed
        current_time = frame_num / fps if fps > 0 else time.time()

        # Keep original frame for saving (without landmarks)
        original_frame = frame.copy()

        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect pose (for both fight and phone detection)
        pose_results = pose_detector.process(rgb_frame)
        
        # Detect hands (for phone detection)
        hand_results = hand_detector.process(rgb_frame)
        
        # Run YOLO detection (for phone detection)
        yolo_results = yolo_model(frame, verbose=False)

        # Extract pose coordinates for fight detection
        coords = None
        if pose_results.pose_landmarks:
            coords = normalize_coordinates(pose_results.pose_landmarks, frame_width, frame_height)

            # Draw pose landmarks
            mp_drawing.draw_landmarks(
                frame,
                pose_results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
            )

        # FIGHT DETECTION
        is_fight, fight_score, features = fight_detector.detect(coords, frame_num, current_time)
        
        # PHONE DETECTION
        pose_landmarks = pose_results.pose_landmarks.landmark if pose_results.pose_landmarks else None
        hand_landmarks_list = hand_results.multi_hand_landmarks if hand_results.multi_hand_landmarks else []
        is_phone, phone_score, phone_method, phone_boxes = phone_detector.detect(
            frame, pose_landmarks, hand_landmarks_list, yolo_results
        )

        # Draw information on frame
        fight_color = (0, 0, 255) if fight_score >= 0.75 else (0, 255, 0) if fight_score > 0.4 else (255, 255, 255)
        phone_color = (255, 0, 255) if phone_score >= 0.65 else (180, 180, 180)

        cv2.putText(frame, f"Fight: {fight_score:.2%}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, fight_color, 2)
        
        cv2.putText(frame, f"Phone: {phone_score:.2%}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, phone_color, 2)

        cv2.putText(frame, f"Frame: {frame_num}/{total_frames}", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw phone bounding boxes if detected
        for phone_box in phone_boxes:
            x1, y1, x2, y2 = phone_box['bbox']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(frame, f"Phone {phone_box['confidence']:.2f}", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

        # FIGHT ALERT - detector returns True once per event (score >= FIGHT_THRESHOLD, with cooldown)
        if is_fight:
            # Save completely clean frame without any text or landmarks
            send_alert(original_frame.copy(), current_time, fight_score, fight_detector.detection_count, output_dir=fight_alerts_dir, violation_type="fight")
            
            # For display, add text to the frame with landmarks
            cv2.putText(frame, "FIGHT DETECTED!", (10, frame_height - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            if show_output:
                print(f"🥊 Fight detected at frame {frame_num}/{total_frames}\n")
                cv2.imshow('Dual Detection - ALERT', frame)
                cv2.waitKey(1500)
        
        # PHONE ALERT - Send alert if phone_score >= 0.65 (65%)
        if is_phone and phone_detector.should_send_alert(current_time):
            # Save completely clean frame without any text, landmarks, or annotations
            send_alert(original_frame.copy(), current_time, phone_score, phone_detector.detection_count, output_dir=phone_alerts_dir, violation_type="phone")
            
            # For display, add text to the frame with landmarks
            cv2.putText(frame, "PHONE DETECTED!", (10, frame_height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 255), 3)

            if show_output:
                print(f"📱 Phone detected at frame {frame_num}/{total_frames}\n")
                cv2.imshow('Dual Detection - ALERT', frame)
                cv2.waitKey(1500)

        # Print progress every 50 frames (but don't show video)
        if frame_num % 50 == 0:
            print(f"Processing... Frame {frame_num}/{total_frames} - Current Score: {fight_score:.2%}")

        # Allow user to quit with 'q' key
        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'):
            print("\n⚠️ User interrupted processing")
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    processing_time = time.time() - start_time

    print(f"\n✅ Processing complete!")
    print(f"   Total frames processed: {frame_num}")
    print(f"   Processing time: {processing_time:.2f} seconds")
    print(f"   Average FPS: {frame_num/processing_time:.2f}")
    print(f"   Total fights detected: {fight_detector.detection_count}")
    print(f"   Total phone usages detected: {phone_detector.detection_count}")
    
    # Return alert directories and detection counts for verification
    return fight_alerts_dir, phone_alerts_dir, fight_detector.detection_count, phone_detector.detection_count

if __name__ == "__main__":
    print("\n" + "="*60)
    print("DUAL DETECTION SYSTEM - READY")
    print("="*60)
    print("\nPress 'q' to quit during processing\n")
    
    # Set video path (relative to project root)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    video_path = os.path.join(project_root, "data", "input", "test.mp4")
    
    # Check if video exists
    if not os.path.exists(video_path):
        print(f"❌ Error: Video not found at {video_path}")
        print("Please place your video file in data/input/test.mp4")
        sys.exit(1)
    
    print(f"✅ Video found: {video_path}")
    print("\n🚀 Starting dual detection (Fight + Phone)...\n")
    
    result = process_video(video_path, max_frames=3000, show_output=True)
    if result is None:
        print("❌ Processing aborted - could not read the video")
        sys.exit(1)
    fight_alerts_dir, phone_alerts_dir, fight_count, phone_count = result
    
    print("\n" + "="*60)
    print("PROCESSING COMPLETE")
    print("="*60)
    
    # Helper function to verify with the configured AI provider
    def verify_violations(alerts_dir, violation_type, detection_count):
        if detection_count == 0:
            print(f"\n✅ No {violation_type} violations detected - verification not needed")
            return
        
        print(f"\n🔍 Verifying {violation_type} detections with {provider_label()} AI...\n")
        print(f"📂 Looking for {violation_type} frames in: {alerts_dir}")
        
        # Get all saved alert images from the specified directory
        image_paths = sorted(glob.glob(os.path.join(alerts_dir, "*.jpg")))
        
        if not image_paths:
            print(f"⚠️  No {violation_type} alert frames found in {alerts_dir}")
            return
        
        print(f"📸 Found {len(image_paths)} {violation_type} frames to verify")
        
        try:
            verification_result = verify_event(image_paths, violation_type=violation_type)
            
            print("\n" + "="*60)
            print(f"🤖 {provider_label().upper()} AI VERIFICATION - {violation_type.upper()}")
            print("="*60)
            
            if 'text' in verification_result:
                response_text = verification_result['text']
                print(f"Model: {verification_result.get('model')}")
                print(f"\nRaw Response:\n{response_text}\n")
                
                result = parse_verdict(response_text)
                if result:
                    print("📊 Verification Summary:")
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
                        print(f"   Classification: {violation}")
                else:
                    print(f"Could not parse a verdict. Full response:\n{response_text}")
            elif 'error' in verification_result:
                err = verification_result['error']
                print(f"❌ {provider_label()} API error {err.get('code')} ({err.get('status')}): {err.get('message')}")
            else:
                print("Unexpected response format:")
                print(json.dumps(verification_result, indent=2))
        except Exception as e:
            print(f"❌ Error during verification: {e}")
            print("   Please check the API key for your verifier provider in .env")
    
    # Verify both fight and phone detections
    verify_violations(fight_alerts_dir, "Fight", fight_count)
    verify_violations(phone_alerts_dir, "Phone", phone_count)
    
    print("\n" + "="*60)
    print("ALL PROCESSING COMPLETE")
    print("="*60)